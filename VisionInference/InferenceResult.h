#pragma once

#include "Export.h"
#include "InferenceTypes.h"

#include <cstddef> // for std::size_t
#include <cstdint> // for std::int32_t, std::uint8_t
#include <memory> // for std::shared_ptr
#include <span> // for std::span

namespace VisionInference
{
	namespace Detail
	{
		struct InferenceRequest;
	}

	class RequestToken;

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

	struct ClassificationScore
	{
		std::int32_t classId = -1;
		float score = 0.0f;
	};

	struct DetectionBox
	{
		std::int32_t classId = -1;
		float score = 0.0f;

		float left = 0.0f;
		float top = 0.0f;
		float right = 0.0f;
		float bottom = 0.0f;
	};

	struct SegmentationMap
	{
		std::int32_t width = 0;
		std::int32_t height = 0;

		std::size_t strideBytes = 0;

		std::span<const std::uint8_t> pixels;
	};

	class InferenceResult final
	{
	public:
		VI_API InferenceResult() noexcept;
		VI_API ~InferenceResult() noexcept;

		VI_API InferenceResult(const InferenceResult& other) noexcept;
		VI_API InferenceResult& operator=(const InferenceResult& other) noexcept;

		VI_API InferenceResult(InferenceResult&& other) noexcept;
		VI_API InferenceResult& operator=(InferenceResult&& other) noexcept;

	public:
		[[nodiscard]] VI_API Status GetStatus() const noexcept;
		[[nodiscard]] VI_API std::size_t BatchSize() const noexcept;

		// 요청 전체의 GPU 구간별 시간이다. 겹치는 구간의 합은 응답 시간과 다르다.
		[[nodiscard]] VI_API GpuTiming GetGpuTiming() const noexcept;

		[[nodiscard]] VI_API std::span<const ClassificationScore> Classification(std::size_t imageIndex = 0) const noexcept;
		[[nodiscard]] VI_API std::span<const DetectionBox> Detection(std::size_t imageIndex = 0) const noexcept;
		[[nodiscard]] VI_API SegmentationMap Segmentation(std::size_t imageIndex = 0) const noexcept;

	private:
		friend class RequestToken;

		Status m_status = Status::InvalidArgument;

		std::shared_ptr<const Detail::InferenceRequest> m_request;
	};
}
