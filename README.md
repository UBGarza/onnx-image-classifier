# ONNX Image Classifier

A minimal sample C# console app that identifies what's in a photo, using the pre-trained ResNet50 v2 model and [ONNX Runtime](https://onnxruntime.ai/). No Python required.

It is based on the ONNX Runtime tutorial [Image recognition with ResNet50v2 in C#](https://onnxruntime.ai/docs/tutorials/csharp/resnet50_csharp.html) updated for current .NET.

## Quick start

ResNet50 is a 50-layer neural network for image recognition, pre-trained on the ImageNet photo collection. This app uses the ONNX version of it.

You need:

- The [.NET 10 SDK](https://dotnet.microsoft.com/download)
- Access to [Hugging Face](https://huggingface.co/onnxmodelzoo/resnet50-v2-7), so the app can download the ResNet50 model on first run (no API key needed)

```shell
git clone https://github.com/UBGarza/onnx-image-classifier.git
cd onnx-image-classifier
curl -o dog.jpeg https://onnxruntime.ai/images/dog.jpeg
dotnet run dog.jpeg
```

The first run downloads the model (about 100 MB). Example output:

```text
Top 10 predictions for ResNet50 v2...
--------------------------------------------------------------
Label: Golden Retriever, Confidence: 0.77337456
Label: Kuvasz, Confidence: 0.1433981
Label: Otterhound, Confidence: 0.0128515065
...
```

Confidence runs from 0 to 1. The model always picks from the 1,000 ImageNet categories in `LabelMap.cs`, so a subject outside that list gets the closest match.

## Usage

```shell
dotnet run <image> [model.onnx]
```

| Argument | Description |
|---|---|
| `image` | The photo to classify, such as a JPEG or PNG. Any size works. |
| `model.onnx` | Optional. Your own model file, used instead of the downloaded one. |

Your own model must have an input named `data` with shape `[1, 3, 224, 224]`, and return raw scores (not probabilities) for the same 1,000 categories in the same order.

### Where the model is stored

The model comes from [onnxmodelzoo/resnet50-v2-7](https://huggingface.co/onnxmodelzoo/resnet50-v2-7) on Hugging Face. The download is pinned to a specific commit and checked against a SHA-256 checksum, then saved in an `OnnxImageClassifier` folder inside your local application data folder (`%LOCALAPPDATA%` on Windows, usually `~/.local/share` on Linux). Delete the file to download it again.

### Platforms

Tested on Windows x64 and, using Docker, Linux x64. Alpine Linux isn't supported, because ONNX Runtime's standard Linux build doesn't target it.

## Docker

Run the app on Linux without installing the .NET SDK. From the project folder, with a photo named `dog.jpeg` in it:

```shell
docker build -t onnx-image-classifier .
docker run --rm -v "${PWD}:/images:ro" onnx-image-classifier /images/dog.jpeg
```

`docker build` downloads the model from Hugging Face, verifies it, and includes it in the Docker image. After that, running the container doesn't need access to Hugging Face. The `-v` option shares the current folder with the container so it can read your photo. These commands work in PowerShell, Bash and Zsh.

## How it works

Each step is a function in `Program.cs`:

| Function | What it does |
|---|---|
| `ReadPaths` | Reads the command-line arguments |
| `ReadImage` | Loads the photo |
| `ResizeImage` | Crops the center square and scales it to 224×224, the size the model expects |
| `PreprocessImage` | Converts the pixels to normalized numbers, grouped by color channel |
| `SetupInput` | Wraps those numbers as a model input |
| `DownloadModelAsync` | Downloads the model on first use |
| `RunInference` | Runs the model |
| `PostprocessOutput` | Turns raw scores into probabilities (softmax) |
| `ExtractTop10` | Picks the ten most likely labels |
| `PrintResults` | Prints them |

## Why ONNX Runtime?

An `.onnx` file is only data: trained weights and a description of the calculations. It needs a runtime to execute it. Compared with running the model in a training framework such as PyTorch, ONNX Runtime offers:

- **No Python:** the model runs inside the C# app.
- **A small footprint:** the native library is about 20 MB on Windows x64, without the parts of a framework needed for training.
- **Automatic optimization:** it simplifies the model's calculations when loading, and uses fast CPU instructions and multiple threads.
- **Model flexibility:** models from PyTorch, TensorFlow, scikit-learn and others can be converted to ONNX and run through the same API.
- **Hardware flexibility:** the same model file can run on CPUs, GPUs and phones, usually by changing the package and session setup. This app uses the CPU.

For training, fine-tuning or inspecting a model's internals, a framework such as PyTorch is the better choice. A common workflow is to train there, export to ONNX, and run the result with ONNX Runtime.

## Modern .NET features

The app targets .NET 10, a long-term support release, and uses these modern C# and .NET features:

| Feature | Used for | Available since |
|---|---|---|
| `Convert.ToHexStringLower` | Checking the model's checksum | .NET 9 |
| `TensorPrimitives.SoftMax` | Hardware-accelerated softmax | `System.Numerics.Tensors` package |
| Collection expressions (`[1, 3, 224, 224]`) | Shapes, constants and labels | C# 12 / .NET 8 |
| `SHA256.HashDataAsync` | Hashing the download without loading it all into memory | .NET 7 |
| `Span<T>` | Reading pixels and model output without extra copies | .NET Core 2.1 |
| Records, pattern matching, nullable reference types, file-scoped namespaces | Shorter, safer code | C# 8–10 |

None of these is exclusive to .NET 10. Targeting it also brings its runtime performance improvements.

## Dependencies

- [Microsoft.ML.OnnxRuntime](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime) runs the model (MIT)
- [SkiaSharp](https://www.nuget.org/packages/SkiaSharp) loads and resizes images (MIT)

## Contributing

Issues and pull requests are welcome. Before opening a pull request, check that `dotnet build -c Release` gives no warnings and that the dog photo is still identified as a Golden Retriever.

## Acknowledgments

- The code is based on Microsoft's [ResNet50 v2 sample](https://github.com/microsoft/onnxruntime/tree/main/csharp/sample/Microsoft.ML.OnnxRuntime.ResNet50v2Sample), and `LabelMap.cs` is adapted from it. Copyright (c) Microsoft Corporation, MIT License. See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
- The model is from the [ONNX Model Zoo](https://github.com/onnx/models) (Apache 2.0).

## License

[MIT](LICENSE)
