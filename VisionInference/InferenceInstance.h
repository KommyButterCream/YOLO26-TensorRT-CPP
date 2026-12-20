#pragma once

#include "InferenceRequest.h"
#include "InferenceTypes.h"
#include "InferenceOptions.h"

#include <opencv2/core/mat.hpp> // for cv::Mat

#include <cstddef>    // for std::size_t
#include <filesystem> // for std::filesystem::path
#include <memory>     // for std::unique_ptr
#include <span>       // for std::span

namespace VisionInference::Detail
{
	struct TensorRTResources;
	class InferenceInterface;
	struct OutputSlot;

	// CUDA ElapsedTime 측정 결과
	struct GpuTiming
	{
		// 측정 OFF 또는 측정값이 유효하지 않은 경우 false다.
		bool m_valid = false;

		float m_hostToDeviceMs = 0.0f;
		float m_preprocessMs = 0.0f;
		float m_inferenceMs = 0.0f;
		// CPU 후보 수집과 정렬을 제외한 GPU 후처리 구간.
		float m_postprocessMs = 0.0f;
		float m_deviceToHostMs = 0.0f;
	};

	class InferenceInstance final
	{
	public:
		InferenceInstance() noexcept;
		~InferenceInstance() noexcept;

		InferenceInstance(const InferenceInstance&) = delete;
		InferenceInstance& operator=(const InferenceInstance&) = delete;

		InferenceInstance(InferenceInstance&&) = delete;
		InferenceInstance& operator=(InferenceInstance&&) = delete;

	public:
		// 엔진을 열고 모델에 맞는 Task와 추론에 필요한 자원을 준비한다.
		[[nodiscard]] Status Open(const std::filesystem::path& enginePath, const ModelOptions& options) noexcept;

		// 진행 중인 GPU 작업이 끝날 때까지 기다린 뒤 Task와 실행 자원을 해제한다.
		[[nodiscard]] Status Close() noexcept;

		// TensorRT 자원과 Task가 모두 준비되었는지 확인한다.
		[[nodiscard]] bool IsOpen() const noexcept;

		// 실행 상태는 Worker에서만 확인한다.
		[[nodiscard]] bool HasExecutionFailed() const noexcept;

		// 한 요청의 전처리부터 추론, 다운로드, 최종 결과 확정까지 순서대로 수행한다.
		[[nodiscard]] Status Inference(
			std::span<const cv::Mat> images,
			const InferenceOptions& options,
			std::span<TaskResult> results,
			GpuTiming* timing = nullptr,
			std::span<const cv::Mat> nextImages = {}) noexcept;

		// 요청 풀에서 이미지 한 장당 예약할 결과 원소 수를 반환한다.
		[[nodiscard]] std::size_t ResultCapacity() const noexcept;

		// 모델이 열려 있는지 확인하고 요청의 배치 크기와 Task별 옵션을 검증한다.
		[[nodiscard]] Status ValidateRequest(std::size_t batchSize, const InferenceOptions& options) const noexcept;

	private:
		// 단일 Worker만 요청 사이에서 실행 단계를 교차할 수 있다.
		friend class InferenceSessionImpl;

		// 입력 준비, 전처리, TensorRT 추론 실행 등록
		[[nodiscard]] Status BeginInference(
			std::span<const cv::Mat> images,
			const InferenceOptions& options,
			std::span<TaskResult> results,
			GpuTiming* timing,
			std::span<const cv::Mat> nextImages) noexcept;

		// GPU 후처리 및 결과 다운로드 등록
		[[nodiscard]] Status QueueDownload(
			std::span<const cv::Mat> images,
			const InferenceOptions& options,
			std::span<TaskResult> results,
			GpuTiming* timing) noexcept;

		// 선행 업로드 정보를 비우고 스트림을 동기화한 뒤 실행 실패 여부를 기록한다.
		[[nodiscard]] Status FinishWithError(Status status) noexcept;

		// 지정한 GPU에서 엔진 파일을 역직렬화하고 TensorRT 실행 컨텍스트를 생성한다.
		Status PrepareEngine(const std::filesystem::path& enginePath, int deviceId, TensorRTResources& resources);

		// 업로드와 전처리는 같은 원본 슬롯을 사용한다.
		[[nodiscard]] Status PrepareInputSlots(std::span<const cv::Mat> images) noexcept;

		// CUDA Graph 또는 enqueueV3로 추론 스트림에 TensorRT 실행을 등록한다.
		[[nodiscard]] bool Execute() noexcept;

		// 원본 이미지의 행 간격을 고려해 입력 슬롯으로 GPU 복사를 요청한다.
		[[nodiscard]] Status Upload(
			const cv::Mat& image,
			std::size_t slotIndex,
			std::size_t imageIndex,
			bool measure) noexcept;

		// 현재 추론의 실행을 등록한 이후 다음 요청의 이미지를 미리 GPU로 전송
		[[nodiscard]] Status Prefetch(std::span<const cv::Mat> nextImages) noexcept;

		// GPU에 있는 결과 데이터를 CPU로 복사하도록 등록
		[[nodiscard]] Status Download(const cv::Mat& image, TaskResult& result, const OutputSlot& slot) noexcept;

		// 다운로드 완료 대기, CPU 후처리 및 결과 확정
		[[nodiscard]] Status CompleteDownload(
			std::span<const cv::Mat> images,
			const InferenceOptions& options,
			std::span<TaskResult> results,
			GpuTiming* timing) noexcept;

		// 입력 슬롯의 원본 이미지를 GPU에서 전처리해 입력 텐서의 해당 배치 위치에 쓴다.
		[[nodiscard]] Status PreprocessUploadedImage(
			std::size_t slotIndex,
			std::size_t imageIndex,
			bool measure) noexcept;

		// 입력 텐서의 고정 차원을 검증하고 엔진이 지원하는 배치 범위를 확인한다.
		[[nodiscard]] Status PrepareBatch(TensorRTResources& resources, const char* inputName) noexcept;

		// 현재 요청의 배치 크기에 맞춰 실행 컨텍스트와 입출력 텐서의 유효 크기를 갱신한다.
		[[nodiscard]] Status SetBatchSize(TensorRTResources& resources, std::size_t batchSize) noexcept;

		// 엔진에서 입출력 텐서 정보를 읽어 입력과 출력 버퍼 목록을 구성한다.
		Status PrepareTensorInfo(TensorRTResources& resources);

		// CUDA 스트림과 슬롯을 준비하고 입출력 텐서 메모리를 할당해 실행 컨텍스트에 등록한다.
		Status PrepareExecution(
		    TensorRTResources& resources,
		    HostMemoryMode hostMemoryMode,
		    std::size_t outputSlotBytes);

		// Graph 캡처 전에 입력을 초기화하고 TensorRT 실행 준비를 완료한다.
		[[nodiscard]] Status WarmupExecution(TensorRTResources& resources) noexcept;

		// 워밍업 후 TensorRT 추론을 캡처하고 실행 Graph를 준비한다.
		[[nodiscard]] Status PrepareCudaGraph(TensorRTResources& resources) noexcept;

	private:
		std::unique_ptr<TensorRTResources> m_resources;
		std::unique_ptr<InferenceInterface> m_task;
	};
}
