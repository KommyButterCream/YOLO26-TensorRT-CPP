# YOLO26-TensorRT-CPP

[English](README.md) · **한국어**

![C++20](https://img.shields.io/badge/C%2B%2B20-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![YOLO26](https://img.shields.io/badge/YOLO26-111F68?style=flat-square)
![TensorRT 11.5](https://img.shields.io/badge/TensorRT%2011.5-547B0C?style=flat-square&logo=nvidia&logoColor=white)
![CUDA 13.5](https://img.shields.io/badge/CUDA%2013.5-547B0C?style=flat-square&logo=nvidia&logoColor=white)
![OpenCV 5.1](https://img.shields.io/badge/OpenCV%205.1-512BD4?style=flat-square&logo=opencv&logoColor=white)
![Multi-Stream](https://img.shields.io/badge/Multi--Stream-07689F?style=flat-square)
![CUDA Graphs](https://img.shields.io/badge/CUDA%20Graphs-547B0C?style=flat-square&logo=nvidia&logoColor=white)
[![MIT License](https://img.shields.io/badge/License-MIT-238636?style=flat-square)](LICENSE.txt)

`VisionInference`는 Windows C++20 환경에서 YOLO26 TensorRT 엔진을 실행하는 DLL입니다. OpenCV `cv::Mat` 형식의 BGR 이미지 한 장 또는 배치를 입력하면 **분류 점수(CLS), 객체 검출 박스(OBJ), 분할 클래스 맵(SEG)**을 반환합니다. 솔루션과 DLL, C++ 네임스페이스 이름은 모두 `VisionInference`입니다.

[빌드 및 실행](#빌드-및-실행) · [C++ 예제](#c-앱에서-dll-사용하기) · [비동기와 배치](#비동기와-배치-추론) · [구조와 사용법](#구조와-사용법) · [측정 방법](#측정-환경과-방법)

## 성능 요약

RTX 4060에서 FHD 원본을 처리한 YOLO26n의 최고 처리량은 **분류 3,600 FPS, 검출 890 FPS, 분할 656 FPS**였습니다. 아래 표에서 비교 항목을 선택하면 해당 그래프와 실행 조건을 볼 수 있습니다.

| 처리량 비교 | CLS | OBJ | SEG | 비교 조건 |
|---|---:|---:|---:|---|
| [기준 → 모델별 최고 설정](#전체-최적화-효과) | **3.20배** | **2.77배** | **5.50배** | 배치와 실행 옵션을 함께 변경 |
| [FP32 → FP16](#fp32와-fp16) | +21.7% | +44.3% | +39.7% | 고정 배치 1, Graph ON |
| [CPU → GPU 전후처리](#cpu와-gpu-전후처리) | −26.8% | +11.7% | +96.1% | FP32, 동적 배치 1, Graph OFF |
| [CUDA Graph OFF → ON](#cuda-graph-적용-효과) | +29.2% | +29.2% | +20.6% | FP16, 고정 배치 1 |
| [Sequential → OverlapTransfer](#multi-stream-적용-효과) | — | — | +41.3% | SEG 전용, FP16, 고정 배치 4 |

각 행은 기준 설정이 달라 증가율을 합산할 수 없습니다. CLS는 후처리를 CPU에 두고 전처리만 변경했습니다. **응답 시간이 중요한 경우** 아래의 요청 지연 P95도 함께 확인하세요.

## 전체 최적화 효과

![FHD 비동기 처리량 비교. CLS 3.20배, OBJ 2.77배, SEG 5.50배](assets/benchmark-throughput.svg)

원본 1920×1080 이미지로 최대 8개 요청을 유지했습니다. FPS는 전처리, 메모리 전송, TensorRT 실행, 후처리와 결과 회수를 모두 포함한 **초당 처리 이미지 수**입니다.

- **공통 기준**은 FP32 엔진, Dynamic Batch 1, CPU 전처리·후처리, Pageable, CUDA Graph OFF, Sequential입니다.
- **모델별 최고 처리량**은 측정한 FHD 비동기 조합 중 3회 중앙값이 가장 높은 설정입니다. 모두 내부 FP16 엔진, FP32 입출력, Fixed Batch, Pinned, CUDA Graph ON을 사용했습니다.

| 모델 | Batch | 전처리 / 후처리 | PipelineMode | 기준 → 최고 FPS | 증가율 | 장당 시간 감소 |
|---|---:|---|---|---:|---:|---:|
| CLS | 8 | CPU / CPU | Sequential | 1,126 → **3,600** | +219.6% | 68.7% |
| OBJ | 4 | GPU / GPU | Sequential | 321 → **890** | +177.1% | 63.9% |
| SEG | 4 | GPU / GPU | OverlapTransfer | 119 → **656** | +450.0% | 81.8% |

**처리량과 응답시간은 다르게 움직였습니다.** CLS와 OBJ는 한 번에 처리하는 장수가 늘면서 장당 시간은 줄었지만, 제출한 요청의 결과를 받기까지 걸린 시간은 길어졌습니다.

| 모델 | 장당 처리 시간(ms) | 배치당 평균 처리 간격(ms) | 요청 지연 P95(ms) |
|---|---:|---:|---:|
| CLS | 0.89 → 0.28 | 0.89 → 2.22 | 7.62 → 18.90 |
| OBJ | 3.11 → 1.12 | 3.11 → 4.49 | 25.46 → 36.44 |
| SEG | 8.39 → 1.52 | 8.39 → 6.10 | 68.80 → 49.63 |

CLS는 CPU 전처리가 유리했습니다. FP16·Batch 8·Graph ON에서 FHD 원본을 GPU로 전송하는 데 배치당 4.03ms가 걸렸습니다. CPU에서 224×224로 전처리한 뒤 텐서를 전송하면 두 단계의 합이 1.51ms였습니다.

## Multi-Stream 적용 효과

![SEG에서 단일 스트림으로 순차 처리하는 방식과 입력·연산·출력 스트림을 중첩하는 방식의 개념도](assets/pipeline.svg)

한 Worker가 세 CUDA 스트림에 작업을 등록합니다. 현재 요청을 처리하는 동안 다음 요청의 원본을 업로드하고 이전 요청의 클래스 맵을 다운로드합니다. CUDA Event로 스트림 간 실행 순서를 맞추고, 두 개의 출력 슬롯을 번갈아 사용해 다운로드 중인 결과를 보호합니다.

### 동일 조건에서 PipelineMode 비교

**YOLO26n-SEG · FHD · FP16 · Fixed Batch · CUDA 전후처리 · Pinned · Graph ON · 비동기 최대 8요청**을 유지하고 각 배치에서 `Sequential`과 `OverlapTransfer`를 비교했습니다.

![배치별 SEG 처리량 증가율과 Batch 4에서 TensorRT 실행 사이 간격 47.6% 감소](assets/benchmark-multistream.svg)

| Batch | Sequential FPS | OverlapTransfer FPS | 처리량 증가율 |
|---:|---:|---:|---:|
| 1 | 371 | 506 | +36.3% |
| 2 | 432 | 600 | +38.7% |
| **4** | **464** | **656** | **+41.3%** |
| 8 | 448 | 624 | +39.2% |

Batch 4에서 TensorRT 실행 구간은 3.02 → 3.16ms였습니다. **한 추론이 끝나고 다음 추론이 시작될 때까지의 간격**이 짧아지면서 전체 처리량이 늘었습니다. 이 간격에는 GPU 전후처리도 포함됩니다.

| Batch 4 측정 항목 | Sequential | OverlapTransfer | 변화 |
|---|---:|---:|---:|
| TensorRT 실행 사이 간격 | 6.009 ms | 3.151 ms | −47.6% |
| 배치당 평균 처리 간격 | 8.617 ms | 6.100 ms | −29.2% |
| 요청 지연 P95 | 69.76 ms | 49.63 ms | −28.9% |
| GPU 사용률 | 93% | 99% | +6%p |

### 해상도와 실행 조건을 바꾼 결과

- 원본 해상도 5종 × 정밀도 2종 × 배치 4종 × Graph ON/OFF의 **비동기 80쌍 모두 처리량이 증가**했습니다. 증가율 중앙값은 **25.8%**였고, 최대 **53.9%**는 UHD·FP32·Batch 1·Graph ON에서 측정했습니다.
- 동기 호출 80쌍의 증가율 중앙값은 **4.7%**였습니다. 한 요청이 끝나야 다음 요청을 제출하므로 요청 간 전송 중첩 기회가 줄어듭니다.
- 동기·비동기 160쌍에서 조건별로 별도 동기 요청의 첫 번째 클래스 맵을 저장해 비교했고, 모든 쌍의 표본이 바이트 단위로 일치했습니다.
- 현재 `OverlapTransfer`는 SEG의 CUDA 전후처리와 Pinned 조합에서 지원합니다. 이 모드에서 활성화되는 SEG 결과 버퍼의 Pinned 등록도 측정에 포함했습니다. H2D와 D2H 각각의 기여도는 분리하지 않았습니다.

## 설정별 처리량 비교

세 비교 모두 요청당 FHD 이미지 한 장, 최대 8개 비동기 요청, 고정 호스트 메모리, `Sequential`로 측정했습니다. 막대 눈금은 모델별로 다르며 증감률은 각 열의 첫 행과 마지막 행을 비교합니다.

### FP32와 FP16

![FP16 내부 연산으로 CLS 21.7%, OBJ 44.3%, SEG 39.7% 처리량 증가](assets/benchmark-precision.svg)

고정 배치 1과 CUDA Graph를 사용하고 입출력 텐서는 FP32로 유지했습니다. 내부 연산을 FP16으로 바꿨을 때 **OBJ의 처리량 증가폭이 44.3%로 가장 컸습니다.**

### CPU와 GPU 전후처리

![전처리와 후처리 조합별 처리량. CLS는 CPU 전처리, SEG는 GPU 전후처리가 가장 빠름](assets/benchmark-processing.svg)

FP32 동적 배치 엔진에 한 장씩 요청하고 CUDA Graph를 껐습니다. 화살표는 **전처리 → 후처리** 순서입니다.

- **CLS**는 CPU 후처리를 유지했습니다. GPU 전처리로 바꾸자 처리량이 26.8% 감소했습니다.
- **OBJ**는 GPU 전처리에서 CPU 후처리 360.0 FPS, GPU 후처리 359.6 FPS로 거의 같았습니다.
- **SEG**는 후처리만 GPU로 옮겨도 119.7에서 219.3 FPS로 증가했고, 전처리까지 옮기면 234.7 FPS에 도달했습니다.

### CUDA Graph 적용 효과

![CUDA Graph 적용으로 CLS 29.2%, OBJ 29.2%, SEG 20.6% 처리량 증가](assets/benchmark-cuda-graph.svg)

FP16 고정 배치 1에서 TensorRT 실행 구간만 캡처했습니다. 위 정밀도 비교의 FP16과 여기의 Graph ON은 같은 설정입니다.

## 측정 환경과 방법

| 항목 | 조건 |
|---|---|
| 시스템 | AMD Ryzen 7 9800X3D · GeForce RTX 4060 · 드라이버 610.88 |
| 소프트웨어 | Windows x64 Release · CUDA 13.5 · TensorRT 11.5.0.63 · OpenCV 5.1.0 |
| 모델 입력 | YOLO26n CLS 224×224, OBJ·SEG 640×640 · FP32 입출력 |
| 원본 이미지 | 640×640, 1024×1024, 1920×1080, 2560×1440, 3840×2160 |
| 요청 | 동기 1개 또는 비동기 최대 8개 · 요청 풀 10슬롯 |
| 측정 규모 | 868조건 · 2,604회 · 2,328,289요청 · 7,078,712장 처리 |

조건별로 100회 워밍업 후 1,000요청 또는 10초 중 먼저 도달한 시점에 접수를 종료하고 남은 결과를 회수했습니다. 표에는 3회 중앙값을 표시했고, 개선율은 반올림 전 수치로 계산했습니다. 전체 경과 시간을 완료 이미지 수로 나누면 장당 시간, 완료 요청 수로 나누면 배치당 평균 처리 간격입니다. P95는 큐 대기를 포함한 요청 제출부터 결과 회수까지의 95백분위수입니다.

본 측정은 메모리에 준비한 동일한 `bus.jpg`를 배치와 요청에서 반복 참조했습니다. 파일 로딩, 모델 Open, 카메라 취득 및 외부 결과 복사는 제외했습니다. 구간별 시간은 별도 실행에서 CUDA Event 및 CPU 타이머로 측정했습니다. 실제 장면과 검출 후보 수에 따라 성능이 달라지며, 표본 비교는 모델 정확도 평가를 대체하지 않습니다.

## 구조와 사용법

![세션별 Worker, 요청 큐, RequestPool, 토큰과 TensorRT 실행 자원의 관계](assets/architecture.svg)

- [InferenceSession](VisionInference/InferenceSession.h) 하나가 모델 하나와 Worker 하나를 관리합니다. `Open()`으로 TensorRT 엔진을 열고 `Close()`로 접수를 중단한 뒤 기존 요청을 처리하고 자원을 정리합니다.
- `Inference()`와 `InferenceAsync()`는 BGR8 `cv::Mat` 한 장 또는 배치를 받습니다. 비동기 요청은 [RequestToken](VisionInference/RequestToken.h)의 `GetResult()`로 결과를 받습니다. **호출자는 요청이 완료될 때까지 원본 픽셀을 유지하고 변경하지 않아야 합니다.**
- [InferenceResult](VisionInference/InferenceResult.h)는 분류 점수, 검출 박스 또는 원본 크기의 8비트 클래스 맵을 제공합니다. 결과를 참조하는 동안 결과 객체를 유지합니다. 토큰과 결과가 보유한 마지막 요청 참조가 해제되면 풀 슬롯을 재사용합니다.
- [ModelOptions](VisionInference/InferenceOptions.h)에서 전후처리 방식, 배치, CUDA Graph와 파이프라인을 설정합니다. GPU 전처리는 세 모델 모두, GPU 후처리는 OBJ와 SEG에서 지원합니다. CUDA Graph는 실행 배치 크기가 고정된 경우에 사용합니다.
- GPU 구간별 시간을 확인하려면 `Open()` 전에 `ModelOptions::enableGpuTiming`을 켜세요. 기본값은 `false`입니다. `InferenceResult::GetGpuTiming()`의 `m_valid`가 참이면 요청 전체의 업로드, 전처리, 추론, 후처리, 다운로드 시간을 밀리초 단위로 읽을 수 있습니다.

## 빌드 및 실행

### 요구 사항

Windows x64에 Visual Studio 2026의 **C++를 사용한 데스크톱 개발** 워크로드, MSVC v145, Windows SDK와 CUDA 13.5 Visual Studio 통합 구성 요소를 설치합니다. [프로젝트](VisionInference/VisionInference.vcxproj)는 `CUDA 13.5.props`와 `CUDA 13.5.targets`를 사용합니다. CUDA 코드 생성 기본값은 `compute_89,sm_89`이므로 사용할 GPU에 맞는지 확인하세요.

| 검증에 사용한 SDK | MSBuild 속성 | SDK 루트 아래 필요한 경로 |
|---|---|---|
| [CUDA Toolkit 13.5](https://developer.nvidia.com/cuda-toolkit-archive) | [ViCudaRoot](VisionInference/PropertySheets/CUDA.props) | `include`, `lib/x64/cudart.lib`, `bin/x64/cudart64_13.dll` |
| [TensorRT 11.5.0.63](https://developer.nvidia.com/tensorrt/download) | [ViTensorRTRoot](VisionInference/PropertySheets/TensorRT.props) | `include`, `lib/nvinfer_11.lib`, `bin/nvinfer_11.dll` |
| [OpenCV 5.1.0](https://opencv.org/releases/) | [ViOpenCVRoot](VisionInference/PropertySheets/OpenCV.props) | `build/include`, `build/x64/vc16/lib`, `build/x64/vc16/bin` |

### DLL 빌드

저장소 루트에서 **VS 2026용 개발자 PowerShell**을 열고 예시 경로를 실제 SDK 폴더로 바꿔 실행합니다. `CUDA_PATH_V13_5`가 없다면 `ViCudaRoot`에 CUDA 13.5 설치 경로를 직접 지정하세요. 아래 환경변수는 현재 터미널에서만 속성 시트의 PC별 기본 경로를 대체합니다.

```powershell
$env:ViCudaRoot = $env:CUDA_PATH_V13_5
$env:ViTensorRTRoot = 'C:\SDKs\TensorRT-11.5.0.63'
$env:ViOpenCVRoot = 'C:\SDKs\opencv-5.1.0'

$env:PATH = "$env:ViCudaRoot\bin\x64;$env:ViTensorRTRoot\bin;$env:ViOpenCVRoot\build\x64\vc16\bin;$env:PATH"

msbuild VisionInference.sln /p:Configuration=Release /p:Platform=x64 /p:PreferredToolArchitecture=x64
```

[솔루션](VisionInference.sln)을 빌드하면 `x64/Release/VisionInference.dll`과 가져오기 라이브러리 `VisionInference.lib`가 생성됩니다. Debug는 `/p:Configuration=Debug`, `x64/Debug` 출력 폴더, `/MDd`와 `opencv_world510d.lib`를 사용합니다. IDE에서 빌드하려면 위 환경변수를 설정한 터미널에서 새 Visual Studio 프로세스로 솔루션을 여세요.

라이브러리 파일 이름이 다르면 `ViTensorRTMajorVersion`(기본값 `11`)과 `ViOpenCVVersion`(기본값 `510`)을 확인하세요. 호출 프로젝트에는 `VISIONINFERENCE_EXPORTS`를 정의하지 않습니다.

### 엔진 준비

예제의 작업 종류와 배치 범위에 맞는 TensorRT `.engine` 파일을 별도로 준비합니다. 솔루션은 DLL만 빌드합니다. 모델 가중치, 변환된 엔진, 테스트 이미지와 외부 SDK 바이너리는 저장소에 포함하지 않습니다. 아래 단일 이미지 분류 예제부터 확인한 뒤 배치나 비동기 호출을 시도하세요.

## C++ 앱에서 DLL 사용하기

아래 예제는 각각 독립적인 `main.cpp`입니다. 모델별로 하나를 선택해 실행합니다. 실제 앱에서는 모델을 한 번 열고 여러 프레임에 대해 `Inference()`를 반복한 뒤 종료할 때 `Close()`를 호출합니다.

| 호출 프로젝트 설정 | Release x64 예시 |
|---|---|
| 언어 표준 / 런타임 | C++20 · `/MD` · DLL과 호환되는 MSVC 및 OpenCV 버전 |
| 추가 포함 디렉터리 | 저장소의 `VisionInference/`와 OpenCV의 `build/include` |
| 추가 라이브러리 디렉터리 | 저장소의 `x64/Release/`와 OpenCV의 `build/x64/vc16/lib` |
| 추가 종속성 | `VisionInference.lib`, `opencv_world510.lib` (OpenCV 5.1.0 기준) |
| 실행 환경 | `VisionInference.dll`을 앱 실행 파일 옆에 두고 OpenCV, TensorRT, CUDA 런타임 DLL 경로를 `PATH`에 추가 |

작업 디렉터리에 `data/bus.jpg`와 해당 모델의 `.engine` 파일을 준비하거나 예제의 경로를 변경합니다. 현재 예제는 한 번에 한 장을 처리하며 실패 시 [Status](VisionInference/InferenceTypes.h) 값을 출력합니다.

### CLS · 이미지 분류

점수가 0.01 이상인 후보 중 가장 높은 점수와 클래스 ID를 출력합니다. 조건을 통과한 후보가 없을 수도 있습니다.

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

### OBJ · 객체 검출

NMS-Free 엔진을 사용해 GPU 전처리와 후처리를 수행합니다. 반환 좌표는 원본 이미지 기준이므로 앱에서 Letterbox 보정을 다시 할 필요가 없습니다.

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

### SEG · 클래스 맵 저장

원본 크기의 8비트 단일 채널 PNG를 저장합니다. 픽셀 값 0은 배경이고 나머지는 클래스 ID에 1을 더한 값입니다. 라벨 값을 그대로 저장하므로 일반 뷰어에서는 어둡게 보일 수 있습니다.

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
	model.segmentationClassCount = 80; // COCO 기준이며 커스텀 모델은 학습한 클래스 수로 변경한다.
	model.segmentationMaxPixels = image.total(); // 여러 크기를 받을 때는 가장 큰 원본의 픽셀 수를 지정한다.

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

	// 결과 객체가 소멸해도 사용할 수 있도록 앱 소유 메모리에 행 단위로 복사한다.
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

## 비동기와 배치 추론

**배치 크기**는 한 요청에 담는 이미지 수이고 **동시 요청 수**는 결과를 기다리지 않고 접수해 두는 요청 수입니다. 아래 예제도 각각 독립적인 `main.cpp`입니다.

### CLS 비동기 추론

`InferenceAsync()`가 반환한 토큰으로 접수 성공 여부를 확인하고 `GetResult()`로 실행 결과를 받습니다. `WaitFor()`는 선택 사항입니다. 제한 시간이 지나도 요청은 계속되므로 **완료 전에 입력 버퍼를 수정하거나 해제하지 마세요.**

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
		// 타임아웃 이후에도 Worker가 image를 읽을 수 있다.
		std::puts("Still processing");
	}

	// 아직 완료되지 않았다면 여기서 기다린다.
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

### OBJ 동적 배치 추론

Batch 1~8을 지원하는 엔진에 `data/bus.jpg`, `data/dog.jpg`, `data/fruits.jpg` 세 장을 한 번에 전달합니다. `maxBatchSize`는 세션의 상한이며 실제 배치 크기는 전달한 배열의 길이입니다. `Detection(i)`는 입력 배열의 i번째 이미지에 대응합니다. 같은 방식으로 CLS는 `Classification(i)`, SEG는 `Segmentation(i)`를 사용합니다.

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

### SEG 고정 배치와 OverlapTransfer

[FHD 벤치마크](#multi-stream-적용-효과)에서 가장 높은 SEG 처리량을 기록한 설정입니다. FP16 엔진을 **Batch 4로 고정**하고 CUDA Graph와 전송 중첩을 사용합니다. 요청 8개를 먼저 채운 뒤 가장 오래된 결과를 하나 회수할 때마다 새 요청을 접수합니다. 마지막에는 남은 결과까지 모두 회수합니다.

- 예제는 FHD로 변환한 동일 이미지를 읽기 전용으로 반복 사용합니다. 실제 카메라 앱에서는 최대 **8요청 × 4장 = 32장**의 입력이 동시에 사용될 수 있습니다. 각 프레임의 메모리는 해당 요청이 완료될 때까지 유지합니다.
- `maxPendingRequests = 8`은 대기와 실행을 합친 한도입니다. `requestCapacity = 10`은 완료 직후 Worker가 참조를 정리하는 동안에도 다음 요청을 받을 수 있도록 여유 슬롯을 둔 벤치마크 설정입니다.
- 고정 배치에는 매번 정확히 4장을 전달합니다. 입력 수가 가변적이라면 위의 동적 배치 방식과 `useCudaGraph = false`를 사용합니다.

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

	// 세션보다 먼저 선언해 오류로 조기 반환하더라도 세션 종료까지 원본을 유지한다.
	cv::Mat frame;
	cv::resize(source, frame, cv::Size(1920, 1080));
	std::array<cv::Mat, batchSize> images;
	images.fill(frame);

	VI::ModelOptions model;
	model.taskKind = VI::TaskKind::Segmentation;
	model.preprocessBackend = VI::ProcessingBackend::Cuda;
	model.postprocessBackend = VI::ProcessingBackend::Cuda;
	model.segmentationClassCount = 80; // COCO 기준이며 커스텀 모델은 학습한 클래스 수로 변경한다.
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
		// 먼저 큐를 채우고 이후에는 회수한 요청 수만큼 보충한다.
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

			// 여기서 map.pixels를 처리한다. 나중에 사용할 데이터는 별도로 복사한다.
		}

		// 토큰을 비우고 반복이 끝나면 result도 소멸해 슬롯을 반환할 수 있다.
		oldest = {};
		++completed;
	}

	std::printf("Completed %zu batches (%zu images)\n", completed, completed * batchSize);

	return session.Close() == VI::Status::Ok ? 0 : 1;
}
```

이 예제는 요청과 결과 회수 흐름을 보여주기 위해 클래스 맵 크기만 확인합니다. 토큰이나 결과를 계속 보관하면 풀 슬롯이 반환되지 않아 `ResourceExhausted`가 발생할 수 있습니다. 파일 저장이나 화면 출력이 필요하면 필요한 데이터만 복사해 별도로 처리합니다.

## 라이선스

이 저장소의 자체 코드는 [MIT 라이선스](LICENSE.txt)를 따릅니다. NVIDIA SDK, OpenCV, 모델과 데이터에는 각 제공자의 조건이 적용됩니다.

Copyright (c) 2026 RYLYNN
