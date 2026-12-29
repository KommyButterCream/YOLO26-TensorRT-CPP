#include "InferenceSessionImpl.h"

#include "InferenceRequest.h"
#include "RequestPool.h"

#include <cstddef>      // for std::size_t
#include <filesystem>   // for std::filesystem::path
#include <memory>       // for std::shared_ptr
#include <mutex>        // for std::mutex, std::lock_guard, std::unique_lock
#include <new>          // for std::bad_alloc
#include <span>         // for std::span
#include <system_error> // for std::system_error
#include <thread>       // for std::thread
#include <utility>      // for std::exchange, std::move
#include <vector>       // for std::vector

namespace VisionInference::Detail
{
	InferenceSessionImpl::~InferenceSessionImpl() noexcept
	{
		static_cast<void>(Close());
	}

	Status InferenceSessionImpl::Open(const std::filesystem::path& enginePath, const ModelOptions& options) noexcept
	{
		std::lock_guard<std::mutex> lifecycleLock(m_lifecycleMutex);

		const Status closeStatus = CloseLocked();

		if (closeStatus != Status::Ok)
		{
			return closeStatus;
		}

		if (options.maxPendingRequests == 0 || options.maxBatchSize == 0)
		{
			return Status::InvalidArgument;
		}

		if (options.taskKind == TaskKind::Segmentation)
		{
			// 0은 배경이므로 8비트 클래스 맵은 최대 255클래스를 표현한다.
			if (options.segmentationClassCount <= 0 || options.segmentationClassCount > 255 ||
				options.segmentationMaxPixels == 0)
			{
				return Status::InvalidArgument;
			}
		}

		const std::size_t requestCapacity =
			options.requestCapacity == 0 ? options.maxPendingRequests : options.requestCapacity;

		if (requestCapacity < options.maxPendingRequests)
		{
			return Status::InvalidArgument;
		}

		try
		{
			m_enableGpuTiming = options.enableGpuTiming;
			const Status openStatus = m_instance.Open(enginePath, options);

			if (openStatus != Status::Ok)
			{
				return openStatus;
			}

			// SEG는 모델 후보 수가 아니라 반환 클래스 맵의 최대 픽셀 수를 확보한다.
			const std::size_t resultCapacity = m_instance.ResultCapacity();

			if (resultCapacity == 0)
			{
				static_cast<void>(CloseLocked());

				return Status::UnsupportedModel;
			}

			auto pool = RequestPool::Create(
				requestCapacity,
				options.taskKind,
				resultCapacity,
				options.maxBatchSize,
				options.resultBufferBudgetBytes,
				options.UsesOutputStream());

			if (!pool)
			{
				static_cast<void>(CloseLocked());

				return Status::ResourcePreparationFailed;
			}

			std::vector<std::shared_ptr<InferenceRequest>> queue(options.maxPendingRequests);

			{
				std::lock_guard<std::mutex> queueLock(m_queueMutex);

				m_pool = std::move(pool);
				m_queue.swap(queue);

				m_head = 0;
				m_tail = 0;
				m_queued = 0;
				m_pending = 0;
				m_stopping = false;

				m_worker = std::thread(
					&InferenceSessionImpl::WorkerLoop,
					this,
					options.UsesInputStream(),
					options.UsesOutputStream());

				m_accepting = true;
			}

			return Status::Ok;
		}
		catch (const std::bad_alloc&)
		{
			static_cast<void>(CloseLocked());

			return Status::OutOfMemory;
		}
		catch (const std::system_error&)
		{
			// 스레드 생성 등 시스템 자원 준비 실패.
			static_cast<void>(CloseLocked());

			return Status::ResourcePreparationFailed;
		}
		catch (...)
		{
			static_cast<void>(CloseLocked());

			return Status::InternalError;
		}
	}

	Status InferenceSessionImpl::Close() noexcept
	{
		std::lock_guard<std::mutex> lifecycleLock(m_lifecycleMutex);

		return CloseLocked();
	}

	RequestToken InferenceSessionImpl::InferenceAsync(
		std::span<const cv::Mat> images,
		const InferenceOptions& options) noexcept
	{
		RequestToken token;

		try
		{
			{
				std::lock_guard<std::mutex> queueLock(m_queueMutex);

				// 접수가 중단된 동안에는 Open·Close가 모델을 변경할 수 있다.
				// 따라서 이 검사보다 먼저 m_instance에 접근하지 않는다.
				if (!m_accepting)
				{
					token.m_submitStatus = m_stopping ? Status::QueueStopped : Status::ModelNotOpen;

					return token;
				}

				if (m_failed)
				{
					token.m_submitStatus = Status::ExecutionFailed;

					return token;
				}

				const Status optionStatus = m_instance.ValidateRequest(images.size(), options);

				if (optionStatus != Status::Ok)
				{
					token.m_submitStatus = optionStatus;

					return token;
				}

				if (!m_pool || m_queue.empty())
				{
					token.m_submitStatus = Status::InternalError;

					return token;
				}

				if (m_pending >= m_queue.size())
				{
					// 대기 중 + 실행 중 요청이 maxPendingRequests에 도달
					token.m_submitStatus = Status::QueueFull;

					return token;
				}

				auto request = m_pool->Acquire();

				if (!request)
				{
					// 접수 한도에는 여유가 있지만,
					// 완료된 요청의 토큰이나 결과를 caller가 보관하여 풀에 빈 슬롯이 없음
					token.m_submitStatus = Status::ResourceExhausted;

					return token;
				}

				const Status inputStatus = request->SetInput(images, options);

				if (inputStatus != Status::Ok)
				{
					token.m_submitStatus = inputStatus;

					return token;
				}

				// 토큰과 큐가 같은 요청을 공유
				token.m_request = request;
				token.m_submitStatus = Status::Ok;

				m_queue[m_tail] = std::move(request);

				++m_tail;

				if (m_tail == m_queue.size())
				{
					m_tail = 0;
				}

				++m_queued;
				++m_pending;
			}

			// worker가 큐 잠금을 얻을 수 있도록 잠금 해제 후 깨운다.
			m_workAvailable.notify_one();
		}
		catch (const std::bad_alloc&)
		{
			token.m_submitStatus = Status::OutOfMemory;
		}
		catch (...)
		{
			token.m_submitStatus = Status::InternalError;
		}

		return token;
	}

	Status InferenceSessionImpl::CloseLocked() noexcept
	{
		{
			std::lock_guard<std::mutex> queueLock{ m_queueMutex };

			m_accepting = false;
			m_stopping = true;
		}

		// Worker 를 종료한 다음 모델과 큐를 정리해야 한다.
		m_workAvailable.notify_all();

		if (m_worker.joinable())
		{
			m_worker.join();
		}

		const Status status = m_instance.Close();
		std::shared_ptr<RequestPool> retiredPool;

		{
			std::lock_guard<std::mutex> queueLock{ m_queueMutex };

			std::vector<std::shared_ptr<InferenceRequest>>().swap(m_queue);

			// 마지막 참조라면 큐 잠금을 벗어난 뒤 CUDA 메모리 등록을 해제한다.
			retiredPool = std::move(m_pool);

			m_head = 0;
			m_tail = 0;
			m_queued = 0;
			m_pending = 0;

			m_failed = false;
			m_stopping = false;
		}

		return status;
	}

	void InferenceSessionImpl::WorkerLoop(bool useInputStream, bool useOutputStream) noexcept
	{
		// 큐 잠금 안에서만 호출한다. pending은 실제 완료 시점까지 유지한다.
		const auto dequeue = [this]() noexcept {
			auto item = std::move(m_queue[m_head]);
			if (++m_head == m_queue.size())
			{
				m_head = 0;
			}
			--m_queued;

			return item;
		};

		// 결과 다운로드가 진행 중인 요청
		std::shared_ptr<InferenceRequest> downloadingRequest;

		// 입력 데이터를 미리 업로드할 요청
		std::shared_ptr<InferenceRequest> nextRequest;

		for (;;)
		{
			// 현재 추론을 수행할 요청
			// 미리 확보한 요청이 있으면 next -> current 로 이동시키고
			// next 에는 새로운 Request 를 미리 받는다.
			// 미리 받는 이유는 A 를 추론하는 동안 B를 GPU 로 전송시키기 위함.
			// 
			// 미리 확보한 요청이 없으면 큐를 대기하다가 Request 가 들어오면 하나 받는다.
			// 이때, 미리 확보한 요청이 없는 경우에는 next 도 없으므로 next Request 도 하나 받는다.
			// 미리 받는 이유는 A 를 추론하는 동안 B를 GPU 로 전송시키기 위함.

			std::shared_ptr<InferenceRequest> request;
			bool failed = false;

			{
				std::unique_lock<std::mutex> queueLock(m_queueMutex);

				if (nextRequest)
				{
					// 미리 확보한 요청이 있는 경우
					// 종료 중에도 이미 확보한 요청부터 처리한다.
					request = std::exchange(nextRequest, nullptr);
				}
				else
				{
					// 미리 확보한 요청이 없는 경우
					// 대기를 하다가 큐에 확보된 Request 가 있으면 깨어나서
					// Request 하나를 Dequeue 후 처리한다.
					m_workAvailable.wait(queueLock, [this] { return m_stopping || m_queued > 0; });

					if (m_queued == 0)
					{
						return;
					}

					request = dequeue();
				}

				// 다음 요청이 도착할 때까지 현재 추론을 지연시키지 않는다.
				failed = m_failed;
				if (useInputStream && !failed && !m_stopping && m_queued > 0)
				{
					// Queued Request 가 있으면 nextRequest 에 미리 준비해둔다.
					nextRequest = dequeue();
				}
			}

			// 현재 추론할 이미지 목록
			const auto images = request->Images();

			// 현재 추론 결과를 저장할 공간
			const auto results = request->Results();
			auto* timing = m_enableGpuTiming ? &request->m_timing : nullptr;

			// 다음에 추론할 이미지 목록
			const auto nextImages = nextRequest ? nextRequest->Images() : std::span<const cv::Mat>{};

			if (!useOutputStream)
			{
				// CLS, OBJ, 일반 순차 처리 경로는 이곳을 타고 인퍼런스를 준비한다.
				// 이미지 복사, 전처리, 추론, 후처리 및 결과 복사를 Inference 함수 안에서 모두 수행.
				const auto status =
					failed ? Status::ExecutionFailed
				           : m_instance.Inference(images, request->m_options, results, timing, nextImages);

				// 인퍼런스 완료 후 해당 Request 를 Complete 시켜 Token 소유자가 결과를 받아갈 수 있도록 한다.
				CompleteRequest(*request, status);

				continue;
			}

			// useOutputStream == true
			// SEG OverlapTransfer 경로는 이곳을 타고 인퍼런스를 준비한다.
			// 현재 요청의 추론을 먼저 등록하고 이전 요청의 다운로드를 기다린다
			
			// 현재 요청 추론 등록
			Status status = failed
			                    ? Status::ExecutionFailed
			                    : m_instance.BeginInference(images, request->m_options, results, timing, nextImages);

			// 이전 요청 다운로드 완료 처리
			if (downloadingRequest)
			{
				FinishDownload(*downloadingRequest);
				downloadingRequest.reset();
			}

			// 현재 요청 결과 다운로드 등록
			if (status == Status::Ok)
			{
				status = m_instance.HasExecutionFailed()
				             ? Status::ExecutionFailed
				             : m_instance.QueueDownload(images, request->m_options, results, timing);
			}

			if (status != Status::Ok)
			{
				// 추론 실패 -> 즉시 실패 통지
				CompleteRequest(*request, status);
			}
			else if (nextRequest)
			{
				// 성공했고 다음 요청이 있음 -> 다운로드 완료 처리를 다음 반복으로 넘김
				downloadingRequest = std::move(request);
			}
			else
			{
				// 성공했지만 다음 요청이 없음 -> 현재 다운로드를 기다리고 완료 통지
				FinishDownload(*request);
			}
		}
	}

	void InferenceSessionImpl::CompleteRequest(InferenceRequest& request, Status status) noexcept
	{
		// 외부에 공개하기 전에 실패한 부분 결과와 빌린 입력 참조를 정리한다.
		for (std::size_t i = 0; i < request.m_batchSize; ++i)
		{
			if (status != Status::Ok)
			{
				// 실패한 경우 불완전 결과가 외부에 노출되는 것을 방지하기 위해 clear 한다.
				request.m_results[i].Clear();
			}

			// 원본 이미지의 참조를 정리한다.
			request.m_images[i].release();
		}

		{
			std::lock_guard<std::mutex> queueLock(m_queueMutex);
			m_failed = m_failed || m_instance.HasExecutionFailed();
			--m_pending;
		}

		{
			std::lock_guard<std::mutex> requestLock(request.m_mutex);
			request.m_status = status;
			request.m_ready = true;
		}

		request.m_completed.notify_all();
	}

	void InferenceSessionImpl::FinishDownload(InferenceRequest& request) noexcept
	{
		const auto images = request.Images();
		const auto results = request.Results();
		auto* timing = m_enableGpuTiming ? &request.m_timing : nullptr;
		const auto status = m_instance.CompleteDownload(images, request.m_options, results, timing);
		CompleteRequest(request, status);
	}
}
