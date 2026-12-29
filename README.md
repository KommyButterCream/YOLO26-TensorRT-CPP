# YOLO26-TensorRT-CPP

**English** · [한국어](README.ko.md)

![C++20](https://img.shields.io/badge/C%2B%2B20-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![YOLO26](https://img.shields.io/badge/YOLO26-111F68?style=flat-square)
![TensorRT 11.5](https://img.shields.io/badge/TensorRT%2011.5-547B0C?style=flat-square&logo=nvidia&logoColor=white)
![CUDA 13.5](https://img.shields.io/badge/CUDA%2013.5-547B0C?style=flat-square&logo=nvidia&logoColor=white)
![OpenCV 5.1](https://img.shields.io/badge/OpenCV%205.1-512BD4?style=flat-square&logo=opencv&logoColor=white)
![Multi-Stream](https://img.shields.io/badge/Multi--Stream-07689F?style=flat-square)
![CUDA Graphs](https://img.shields.io/badge/CUDA%20Graphs-547B0C?style=flat-square&logo=nvidia&logoColor=white)
[![MIT License](https://img.shields.io/badge/License-MIT-238636?style=flat-square)](LICENSE.txt)

`VisionInference` is a Windows C++20 DLL for running YOLO26 TensorRT engines. Pass a single BGR image or a batch of OpenCV `cv::Mat` objects to get **classification scores (CLS), object detections (OBJ) or a segmentation class map (SEG)**. The solution, DLL and C++ namespace all use the name `VisionInference`.

[Build](#build-and-runtime-setup) · [C++ examples](#c-examples) · [Async and batch inference](#async-and-batch-inference) · [API](#architecture-and-api) · [Methodology](#benchmark-methodology)

## Performance at a glance

On an RTX 4060 with FHD source images, YOLO26n peaked at **3,600 FPS for classification, 890 FPS for detection and 656 FPS for segmentation**. Follow a comparison to see its chart and test conditions.

| Throughput comparison | CLS | OBJ | SEG | Test conditions |
|---|---:|---:|---:|---|
| [Baseline → best per task](#throughput) | **3.20×** | **2.77×** | **5.50×** | Batch size and multiple settings changed |
| [FP32 → FP16](#fp32-vs-fp16) | +21.7% | +44.3% | +39.7% | Fixed batch 1, Graph on |
| [CPU → GPU processing](#cpu-vs-gpu-preprocessing-and-postprocessing) | −26.8% | +11.7% | +96.1% | FP32, dynamic batch 1, Graph off |
| [CUDA Graph off → on](#cuda-graph-off-vs-on) | +29.2% | +29.2% | +20.6% | FP16, fixed batch 1 |
| [Sequential → OverlapTransfer](#multi-stream-inference) | — | — | +41.3% | SEG only, FP16, fixed batch 4 |

Each row uses its own baseline, so the gains are not additive. CLS kept postprocessing on the CPU and changed only preprocessing in the CPU/GPU comparison. **For latency-sensitive applications**, check the P95 request latency table below before choosing a batch size.

## Throughput

![FHD asynchronous throughput gains of 3.20× for CLS, 2.77× for OBJ and 5.50× for SEG](assets/benchmark-throughput.svg)

The benchmark kept up to eight requests in flight with 1920×1080 source images. FPS measures **images processed per second**, including preprocessing, memory transfers, TensorRT execution, postprocessing and result retrieval.

- **Baseline** — FP32 engine, dynamic batch size 1, CPU preprocessing and postprocessing, pageable host memory, CUDA Graph disabled and `Sequential` execution.
- **Best configuration per task** — The highest median throughput over three runs among the asynchronous FHD configurations tested. All three used FP16 internally, FP32 inputs and outputs, a fixed batch size, pinned host memory and CUDA Graph.

| Task | Batch | Pre / post | PipelineMode | Baseline → best FPS | Gain | Less time per image |
|---|---:|---|---|---:|---:|---:|
| CLS | 8 | CPU / CPU | Sequential | 1,126 → **3,600** | +219.6% | 68.7% |
| OBJ | 4 | GPU / GPU | Sequential | 321 → **890** | +177.1% | 63.9% |
| SEG | 4 | GPU / GPU | OverlapTransfer | 119 → **656** | +450.0% | 81.8% |

**Throughput and request latency moved in different directions for CLS and OBJ.** Larger batches reduced the average time per image, but callers waited longer for a submitted request to complete.

| Task | Time per image (ms) | Mean batch interval (ms) | P95 request latency (ms) |
|---|---:|---:|---:|
| CLS | 0.89 → 0.28 | 0.89 → 2.22 | 7.62 → 18.90 |
| OBJ | 3.11 → 1.12 | 3.11 → 4.49 | 25.46 → 36.44 |
| SEG | 8.39 → 1.52 | 8.39 → 6.10 | 68.80 → 49.63 |

CPU preprocessing was faster for CLS. At FP16, batch 8 and CUDA Graph enabled, uploading the original FHD images took 4.03 ms per batch. Resizing and preprocessing on the CPU to 224×224 and transferring the resulting tensors took 1.51 ms in total.

## Multi-stream inference

![Sequential execution and overlapping upload, inference and download streams for SEG](assets/pipeline.svg)

One worker schedules work on three CUDA streams. While the GPU processes the current request, the next input uploads and the previous class map downloads. CUDA events order work across streams. Two alternating output slots prevent the next result from overwriting a download in progress.

### Comparing pipeline modes

Each row compares `Sequential` and `OverlapTransfer` for YOLO26n-SEG with FHD input, FP16, fixed batch size, CUDA preprocessing and postprocessing, pinned memory, CUDA Graph enabled and up to eight asynchronous requests in flight.

![SEG throughput by batch size and a 47.6% reduction in the gap between TensorRT executions at batch 4](assets/benchmark-multistream.svg)

| Batch | Sequential FPS | OverlapTransfer FPS | Throughput gain |
|---:|---:|---:|---:|
| 1 | 371 | 506 | +36.3% |
| 2 | 432 | 600 | +38.7% |
| **4** | **464** | **656** | **+41.3%** |
| 8 | 448 | 624 | +39.2% |

At batch 4, TensorRT execution time went from 3.02 to 3.16 ms. Throughput improved because **the gap between the end of one inference and the start of the next** shrank. That gap includes GPU preprocessing and postprocessing.

| Batch 4 metric | Sequential | OverlapTransfer | Change |
|---|---:|---:|---:|
| Gap between TensorRT executions | 6.009 ms | 3.151 ms | −47.6% |
| Mean batch interval | 8.617 ms | 6.100 ms | −29.2% |
| P95 request latency | 69.76 ms | 49.63 ms | −28.9% |
| GPU utilization | 93% | 99% | +6 percentage points |

### Results across resolutions and execution settings

- Throughput improved in **all 80 asynchronous comparisons** across five source resolutions, two precisions, four batch sizes and two CUDA Graph settings. The median gain was **25.8%**. The largest was **53.9%** at UHD, FP32, batch 1 with CUDA Graph enabled.
- The median gain across 80 synchronous comparisons was **4.7%**. Waiting for each result before submitting the next request limits transfer overlap.
- For each of the 160 synchronous and asynchronous comparisons, the first class map from a separate synchronous request was saved for each configuration. All paired samples matched byte for byte.
- `OverlapTransfer` currently requires SEG, CUDA preprocessing and postprocessing, and pinned host memory. Measurements include the pinned registration of SEG output buffers enabled by this mode. Upload and download contributions were not measured separately.

## Throughput by setting

All three comparisons used one FHD image per request, up to eight requests in flight, pinned host memory and `Sequential` execution. Bars scale independently for each task. Percentages compare the last row with the first.

### FP32 vs FP16

![FP16 increased throughput by 21.7% for CLS, 44.3% for OBJ and 39.7% for SEG](assets/benchmark-precision.svg)

Both engines used fixed batch 1, CUDA Graph and FP32 input and output tensors. **OBJ gained the most at 44.3%** when internal precision changed to FP16.

### CPU vs GPU preprocessing and postprocessing

![Throughput by processing backend. CLS peaked with CPU preprocessing and SEG with both stages on the GPU](assets/benchmark-processing.svg)

The FP32 dynamic batch engine ran one image per request with CUDA Graph off. Read each label as **preprocessing → postprocessing**.

- **CLS** kept postprocessing on the CPU. Moving preprocessing to the GPU reduced throughput by 26.8%.
- **OBJ** with GPU preprocessing delivered nearly identical throughput with CPU and GPU postprocessing, 360.0 and 359.6 FPS respectively.
- **SEG** rose from 119.7 to 219.3 FPS with GPU postprocessing alone and reached 234.7 FPS with both stages on the GPU.

### CUDA Graph off vs on

![CUDA Graph increased throughput by 29.2% for CLS, 29.2% for OBJ and 20.6% for SEG](assets/benchmark-cuda-graph.svg)

Only TensorRT execution was captured, using FP16 and fixed batch 1. Graph ON here is the same configuration as FP16 in the precision chart.

## Benchmark methodology

| Item | Configuration |
|---|---|
| Hardware | AMD Ryzen 7 9800X3D · GeForce RTX 4060 · driver 610.88 |
| Software | Windows x64 Release · CUDA 13.5 · TensorRT 11.5.0.63 · OpenCV 5.1.0 |
| Model input | YOLO26n CLS 224×224, OBJ and SEG 640×640 · FP32 input and output |
| Source resolutions | 640×640, 1024×1024, 1920×1080, 2560×1440, 3840×2160 |
| Requests | One synchronous or up to eight asynchronous requests · 10 request pool slots |
| Coverage | 868 configurations · 2,604 runs · 2,328,289 requests · 7,078,712 images |

Each configuration ran 100 warm-up iterations. Submissions stopped after 1,000 requests or 10 seconds, whichever came first, and all remaining results were collected. Tables report medians of three runs. Gains use unrounded values. Elapsed time divided by completed images gives time per image. Dividing by completed requests gives the mean batch interval. P95 measures the 95th percentile from submission through result retrieval, including queue time.

All requests and batches reused the same `bus.jpg` in memory. Timings exclude file loading, model opening, camera acquisition and copying results into external buffers. Stage timings came from separate runs using CUDA events and CPU timers. Performance varies with scene content and detection count. The byte comparisons check sample consistency only and do not measure model accuracy.

## Architecture and API

![Session worker, request queue, pool, tokens and TensorRT resources](assets/architecture.svg)

- Each [InferenceSession](VisionInference/InferenceSession.h) owns one model and one worker. `Open()` loads the TensorRT engine. `Close()` stops accepting requests, drains existing work and releases resources.
- `Inference()` and `InferenceAsync()` accept one BGR8 `cv::Mat` or a batch. For asynchronous work, call `GetResult()` on the [RequestToken](VisionInference/RequestToken.h). **Keep the input pixels alive and unchanged until the request completes.**
- [InferenceResult](VisionInference/InferenceResult.h) exposes classification scores, bounding boxes or an 8-bit class map at the original resolution. Keep the result alive while reading its data. A pool slot becomes reusable when the last request reference held by tokens and results is released.
- [ModelOptions](VisionInference/InferenceOptions.h) configures preprocessing, postprocessing, batching, CUDA Graph and the pipeline. GPU preprocessing supports all three tasks. GPU postprocessing supports OBJ and SEG. Use CUDA Graph with a fixed execution batch size.
- To measure GPU stages, set `ModelOptions::enableGpuTiming` to `true` before `Open()`. It defaults to `false`. When `InferenceResult::GetGpuTiming()` returns a value with `m_valid` set, it reports upload, preprocessing, inference, postprocessing and download times in milliseconds for the entire request.

## Build and runtime setup

### Requirements

Install Visual Studio 2026 with **Desktop development with C++**, MSVC v145, the Windows SDK and CUDA 13.5 Visual Studio integration. The [project](VisionInference/VisionInference.vcxproj) imports `CUDA 13.5.props` and `CUDA 13.5.targets` and targets `compute_89,sm_89` by default. Check the code generation settings for your GPU.

| SDK used for testing | MSBuild property | Expected under the SDK root |
|---|---|---|
| [CUDA Toolkit 13.5](https://developer.nvidia.com/cuda-toolkit-archive) | [ViCudaRoot](VisionInference/PropertySheets/CUDA.props) | `include`, `lib/x64/cudart.lib`, `bin/x64/cudart64_13.dll` |
| [TensorRT 11.5.0.63](https://developer.nvidia.com/tensorrt/download) | [ViTensorRTRoot](VisionInference/PropertySheets/TensorRT.props) | `include`, `lib/nvinfer_11.lib`, `bin/nvinfer_11.dll` |
| [OpenCV 5.1.0](https://opencv.org/releases/) | [ViOpenCVRoot](VisionInference/PropertySheets/OpenCV.props) | `build/include`, `build/x64/vc16/lib`, `build/x64/vc16/bin` |

### Build the DLL

Open **Developer PowerShell for VS 2026** at the repository root. Replace the sample paths with your SDK directories. If `CUDA_PATH_V13_5` is missing, set `ViCudaRoot` to your CUDA 13.5 installation directly. These variables override the machine-specific defaults for this terminal session.

```powershell
$env:ViCudaRoot = $env:CUDA_PATH_V13_5
$env:ViTensorRTRoot = 'C:\SDKs\TensorRT-11.5.0.63'
$env:ViOpenCVRoot = 'C:\SDKs\opencv-5.1.0'

$env:PATH = "$env:ViCudaRoot\bin\x64;$env:ViTensorRTRoot\bin;$env:ViOpenCVRoot\build\x64\vc16\bin;$env:PATH"

msbuild VisionInference.sln /p:Configuration=Release /p:Platform=x64 /p:PreferredToolArchitecture=x64
```

The [solution](VisionInference.sln) builds `x64/Release/VisionInference.dll` and its import library `VisionInference.lib`. For Debug, use `/p:Configuration=Debug`, the `x64/Debug` output, `/MDd` and `opencv_world510d.lib`. To use the IDE, open the solution from the configured terminal in a new Visual Studio process.

If library filenames differ, check `ViTensorRTMajorVersion` (default `11`) and `ViOpenCVVersion` (default `510`). The caller must not define `VISIONINFERENCE_EXPORTS`.

### Prepare an engine

Supply a compatible serialized TensorRT `.engine` file for the task and batch range in the example. The solution builds the library only. Model weights, engine files, sample images and SDK binaries are not included. Start with the single-image CLS example below, then try batching or asynchronous submission.

## C++ examples

Each example is a standalone `main.cpp`. Choose the one matching your model. In an application, open the model once, call `Inference()` for successive frames and call `Close()` when finished.

| Application setting | Release x64 example |
|---|---|
| Language and runtime | C++20 · `/MD` · MSVC and OpenCV versions compatible with the DLL |
| Additional include directories | The repository’s `VisionInference/` directory and OpenCV’s `build/include` |
| Additional library directories | The repository’s `x64/Release/` and OpenCV’s `build/x64/vc16/lib` |
| Linker inputs | `VisionInference.lib` and `opencv_world510.lib` for OpenCV 5.1.0 |
| Runtime | Place `VisionInference.dll` next to the executable and add the OpenCV, TensorRT and CUDA runtime DLL directories to `PATH`. |

Place `data/bus.jpg` and the corresponding `models/*.engine` under the working directory or change the paths in the example. The first three examples process one image at a time and print a [Status](VisionInference/InferenceTypes.h) code on inference errors.

### CLS · Image classification

Print the top score and class ID among candidates scoring at least 0.01. The result can be empty.

```cpp
#include "InferenceSession.h"

#include <opencv2/core.hpp> // for cv::Mat
#include <opencv2/imgcodecs.hpp> // for cv::imread, cv::IMREAD_COLOR

#include <cstdio> // for std::fprintf, std::printf, std::puts

namespace VI = VisionInference;

int main()
{
	const auto image = cv::imread("data/bus.jpg", cv::IMREAD_COLOR);
	if (image.empty())
	{
		return 1;
	}

	VI::ModelOptions model;
	model.taskKind = VI::TaskKind::Classification;

	VI::InferenceSession session;
	const auto status = session.Open("models/yolo26n-cls-fp32.engine", model);
	if (status != VI::Status::Ok)
	{
		std::fprintf(stderr, "Open failed (%d)\n", static_cast<int>(status));

		return 1;
	}

	VI::ClassificationOptions options;
	options.threshold = 0.01f;

	const auto result = session.Inference(image, options);
	if (result.GetStatus() != VI::Status::Ok)
	{
		std::fprintf(stderr, "Inference failed (%d)\n", static_cast<int>(result.GetStatus()));

		return 1;
	}

	const auto scores = result.Classification();
	if (scores.empty())
	{
		std::puts("No class above threshold");
	}
	else
	{
		const auto& top = scores.front();
		std::printf("Class %d (%.2f%%)\n", top.classId, top.score * 100.0f);
	}

	return session.Close() == VI::Status::Ok ? 0 : 1;
}
```

### OBJ · Object detection

Use an NMS-free engine with GPU preprocessing and postprocessing. Boxes are already in source image coordinates. Do not undo letterboxing a second time.

```cpp
#include "InferenceSession.h"

#include <opencv2/core.hpp> // for cv::Mat
#include <opencv2/imgcodecs.hpp> // for cv::imread, cv::IMREAD_COLOR

#include <cstdio> // for std::fprintf, std::printf

namespace VI = VisionInference;

int main()
{
	const auto image = cv::imread("data/bus.jpg", cv::IMREAD_COLOR);
	if (image.empty())
	{
		return 1;
	}

	VI::ModelOptions model;
	model.taskKind = VI::TaskKind::Detection;
	model.preprocessBackend = VI::ProcessingBackend::Cuda;
	model.postprocessBackend = VI::ProcessingBackend::Cuda;

	VI::InferenceSession session;
	const auto status = session.Open("models/yolo26n-obj-fp32.engine", model);
	if (status != VI::Status::Ok)
	{
		std::fprintf(stderr, "Open failed (%d)\n", static_cast<int>(status));

		return 1;
	}

	VI::DetectionOptions options;
	options.threshold = 0.25f;

	const auto result = session.Inference(image, options);
	if (result.GetStatus() != VI::Status::Ok)
	{
		std::fprintf(stderr, "Inference failed (%d)\n", static_cast<int>(result.GetStatus()));

		return 1;
	}

	const auto boxes = result.Detection();
	std::printf("Detections: %zu\n", boxes.size());
	for (const auto& box : boxes)
	{
		std::printf(
			"Class %d (%.2f%%) L=%.1f T=%.1f R=%.1f B=%.1f\n",
			box.classId,
			box.score * 100.0f,
			box.left,
			box.top,
			box.right,
			box.bottom);
	}

	return session.Close() == VI::Status::Ok ? 0 : 1;
}
```

### SEG · Save a class map

Save a single-channel 8-bit PNG at the original resolution. Pixel value 0 means background. Other values equal the class ID plus one. Raw labels may look dark in an image viewer. Set `segmentationClassCount` to your trained class count (80 for COCO) and size `segmentationMaxPixels` for the largest source image. Copy each row into application-owned memory before releasing the result.

```cpp
#include "InferenceSession.h"

#include <opencv2/core.hpp> // for cv::Mat, CV_8UC1
#include <opencv2/imgcodecs.hpp> // for cv::imread, cv::IMREAD_COLOR, cv::imwrite

#include <cstdio> // for std::fprintf
#include <cstring> // for std::memcpy

namespace VI = VisionInference;

int main()
{
	const auto image = cv::imread("data/bus.jpg", cv::IMREAD_COLOR);
	if (image.empty())
	{
		return 1;
	}

	VI::ModelOptions model;
	model.taskKind = VI::TaskKind::Segmentation;
	model.preprocessBackend = VI::ProcessingBackend::Cuda;
	model.postprocessBackend = VI::ProcessingBackend::Cuda;
	model.segmentationClassCount = 80;
	model.segmentationMaxPixels = image.total();

	VI::InferenceSession session;
	const auto status = session.Open("models/yolo26n-seg-fp32.engine", model);
	if (status != VI::Status::Ok)
	{
		std::fprintf(stderr, "Open failed (%d)\n", static_cast<int>(status));

		return 1;
	}

	VI::SegmentationOptions options;
	options.scoreThreshold = 0.25f;
	options.maskThreshold = 0.5f;

	const auto result = session.Inference(image, options);
	if (result.GetStatus() != VI::Status::Ok)
	{
		std::fprintf(stderr, "Inference failed (%d)\n", static_cast<int>(result.GetStatus()));

		return 1;
	}

	const auto map = result.Segmentation();
	if (map.pixels.empty())
	{
		return 1;
	}

	cv::Mat labels(map.height, map.width, CV_8UC1);
	for (int y = 0; y < map.height; ++y)
	{
		std::memcpy(labels.ptr(y), map.pixels.data() + y * map.strideBytes, map.width);
	}

	if (!cv::imwrite("class-map.png", labels))
	{
		return 1;
	}

	return session.Close() == VI::Status::Ok ? 0 : 1;
}
```

## Async and batch inference

**Batch size** counts images per request. **Concurrency** counts submitted requests whose results are still pending. Each example below is also a standalone `main.cpp`.

### Asynchronous CLS inference

Check the token returned by `InferenceAsync()` for submission status, then use `GetResult()` for the execution result. `WaitFor()` is optional. A timeout leaves the request running. **Do not change or release the input buffer until completion.**

```cpp
#include "InferenceSession.h"

#include <opencv2/core.hpp> // for cv::Mat
#include <opencv2/imgcodecs.hpp> // for cv::imread, cv::IMREAD_COLOR

#include <chrono> // for std::chrono::milliseconds
#include <cstdio> // for std::fprintf, std::printf, std::puts

namespace VI = VisionInference;

int main()
{
	const auto image = cv::imread("data/bus.jpg", cv::IMREAD_COLOR);
	if (image.empty())
	{
		return 1;
	}

	VI::ModelOptions model;
	model.taskKind = VI::TaskKind::Classification;

	VI::InferenceSession session;
	const auto status = session.Open("models/yolo26n-cls-fp32.engine", model);
	if (status != VI::Status::Ok)
	{
		std::fprintf(stderr, "Open failed (%d)\n", static_cast<int>(status));

		return 1;
	}

	VI::ClassificationOptions options;
	options.threshold = 0.01f;

	const auto token = session.InferenceAsync(image, options);
	if (!token)
	{
		std::fprintf(stderr, "Submit failed (%d)\n", static_cast<int>(token.SubmitStatus()));

		return 1;
	}

	if (token.WaitFor(std::chrono::milliseconds{ 1 }) == VI::WaitStatus::Timeout)
	{

		std::puts("Still processing");
	}

	const auto result = token.GetResult();
	if (result.GetStatus() != VI::Status::Ok)
	{
		std::fprintf(stderr, "Inference failed (%d)\n", static_cast<int>(result.GetStatus()));

		return 1;
	}

	const auto scores = result.Classification();
	if (scores.empty())
	{
		std::puts("No class above threshold");
	}
	else
	{
		const auto& top = scores.front();
		std::printf("Class %d (%.2f%%)\n", top.classId, top.score * 100.0f);
	}

	return session.Close() == VI::Status::Ok ? 0 : 1;
}
```

### Dynamic batching for OBJ

Submit three images to an engine that supports batches of 1–8. This example also reads `data/dog.jpg` and `data/fruits.jpg`. `maxBatchSize` sets the session limit. The array length determines the actual batch size. `Detection(i)` returns detections for image `i`. Use `Classification(i)` or `Segmentation(i)` for the other tasks.

```cpp
#include "InferenceSession.h"

#include <opencv2/core.hpp> // for cv::Mat
#include <opencv2/imgcodecs.hpp> // for cv::imread, cv::IMREAD_COLOR

#include <array> // for std::array
#include <cstddef> // for std::size_t
#include <cstdio> // for std::fprintf, std::printf

namespace VI = VisionInference;

int main()
{
	const std::array<cv::Mat, 3> images{
		cv::imread("data/bus.jpg", cv::IMREAD_COLOR),
		cv::imread("data/dog.jpg", cv::IMREAD_COLOR),
		cv::imread("data/fruits.jpg", cv::IMREAD_COLOR)
	};
	for (const auto& image : images)
	{
		if (image.empty())
		{
			return 1;
		}
	}

	VI::ModelOptions model;
	model.taskKind = VI::TaskKind::Detection;
	model.batchMode = VI::BatchMode::Dynamic;
	model.maxBatchSize = 8;
	model.preprocessBackend = VI::ProcessingBackend::Cuda;
	model.postprocessBackend = VI::ProcessingBackend::Cuda;

	VI::InferenceSession session;
	const auto status = session.Open("models/yolo26n-obj-fp16-batch1-8.engine", model);
	if (status != VI::Status::Ok)
	{
		std::fprintf(stderr, "Open failed (%d)\n", static_cast<int>(status));

		return 1;
	}

	VI::DetectionOptions options;
	options.threshold = 0.25f;

	const auto result = session.Inference(images, options);
	if (result.GetStatus() != VI::Status::Ok)
	{
		std::fprintf(stderr, "Inference failed (%d)\n", static_cast<int>(result.GetStatus()));

		return 1;
	}

	if (result.BatchSize() != images.size())
	{
		return 1;
	}

	for (std::size_t i = 0; i < result.BatchSize(); ++i)
	{
		std::printf("Image %zu: %zu boxes\n", i, result.Detection(i).size());
	}

	return session.Close() == VI::Status::Ok ? 0 : 1;
}
```

### Fixed batch SEG with OverlapTransfer

This example uses the fastest SEG configuration in the [FHD benchmark](#multi-stream-inference). It fixes the execution batch size at **4** with an FP16 engine, CUDA Graph and overlapping transfers. It fills the queue with eight requests, submits one replacement whenever the oldest result is collected, then drains the remaining results.

- The example repeatedly reads the same resized FHD image. A live camera app may have **8 requests × 4 images = 32 images** in use at once. Keep each frame alive until its request completes. Declare the input buffers before the session so they outlive it on an early return. Match `segmentationClassCount` to your model.
- `maxPendingRequests = 8` includes queued and executing requests. `requestCapacity = 10` leaves spare pool slots so the next request can be accepted while the worker releases references after completion.
- Submit exactly four images for every fixed batch. For variable input counts, use dynamic batching as above with `useCudaGraph = false`.

```cpp
#include "InferenceSession.h"

#include <opencv2/core.hpp> // for cv::Mat, cv::Size
#include <opencv2/imgcodecs.hpp> // for cv::imread, cv::IMREAD_COLOR
#include <opencv2/imgproc.hpp> // for cv::resize

#include <array> // for std::array
#include <cstddef> // for std::size_t
#include <cstdio> // for std::fprintf, std::printf

namespace VI = VisionInference;

int main()
{
	constexpr std::size_t batchSize = 4;
	constexpr std::size_t depth = 8;
	constexpr std::size_t requestCount = 100;

	const auto source = cv::imread("data/bus.jpg", cv::IMREAD_COLOR);
	if (source.empty())
	{
		return 1;
	}

	cv::Mat frame;
	cv::resize(source, frame, cv::Size(1920, 1080));
	std::array<cv::Mat, batchSize> images;
	images.fill(frame);

	VI::ModelOptions model;
	model.taskKind = VI::TaskKind::Segmentation;
	model.preprocessBackend = VI::ProcessingBackend::Cuda;
	model.postprocessBackend = VI::ProcessingBackend::Cuda;
	model.segmentationClassCount = 80;
	model.segmentationMaxPixels = frame.total();
	model.batchMode = VI::BatchMode::Fixed;
	model.maxBatchSize = batchSize;
	model.maxPendingRequests = depth;
	model.requestCapacity = depth + 2;
	model.hostMemoryMode = VI::HostMemoryMode::Pinned;
	model.pipelineMode = VI::PipelineMode::OverlapTransfer;
	model.useCudaGraph = true;

	VI::InferenceSession session;
	const auto status = session.Open("models/yolo26n-seg-fp16-batch1-8.engine", model);
	if (status != VI::Status::Ok)
	{
		std::fprintf(stderr, "Open failed (%d)\n", static_cast<int>(status));

		return 1;
	}

	VI::SegmentationOptions options;
	options.scoreThreshold = 0.25f;
	options.maskThreshold = 0.5f;

	std::array<VI::RequestToken, depth> tokens{};
	std::size_t submitted = 0;
	std::size_t completed = 0;
	while (completed < requestCount)
	{

		while (submitted < requestCount && submitted - completed < depth)
		{
			auto& token = tokens[submitted % depth];
			token = session.InferenceAsync(images, options);
			if (!token)
			{
				std::fprintf(stderr, "Submit %zu failed (%d)\n", submitted, static_cast<int>(token.SubmitStatus()));

				return 1;
			}
			++submitted;
		}

		auto& oldest = tokens[completed % depth];
		const auto result = oldest.GetResult();
		if (result.GetStatus() != VI::Status::Ok || result.BatchSize() != batchSize)
		{
			std::fprintf(stderr, "Batch %zu failed (%d)\n", completed, static_cast<int>(result.GetStatus()));

			return 1;
		}

		for (std::size_t i = 0; i < batchSize; ++i)
		{
			const auto map = result.Segmentation(i);
			if (map.pixels.size() != frame.total())
			{
				return 1;
			}

		}

		oldest = {};
		++completed;
	}

	std::printf("Completed %zu batches (%zu images)\n", completed, completed * batchSize);

	return session.Close() == VI::Status::Ok ? 0 : 1;
}
```

This example checks only class map dimensions to demonstrate submission and retrieval. Holding on to tokens or results can exhaust the pool and return `ResourceExhausted`. If you need to save or display results later, copy the required data and process it separately. The loop clears each token after use and lets the corresponding result go out of scope.

## License

The original code in this repository is available under the [MIT License](LICENSE.txt). NVIDIA SDKs, OpenCV, models and datasets remain subject to their respective terms.

Copyright (c) 2026 RYLYNN
