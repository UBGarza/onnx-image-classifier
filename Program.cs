// Based on https://onnxruntime.ai/docs/tutorials/csharp/resnet50_csharp.html
using System.Numerics.Tensors;
using System.Security.Cryptography;
using Microsoft.ML.OnnxRuntime;
using SkiaSharp;

namespace OnnxImageClassifier;

internal record Prediction(string Label, float Confidence);

internal static class Program
{
    private const int ImageSize = 224;

    // Pinned to a specific commit so the file always matches the checksum.
    private const string ModelUrl =
        "https://huggingface.co/onnxmodelzoo/resnet50-v2-7/resolve/7f3795d17e7b4eebf717b03e03bc2e2007760d23/resnet50-v2-7.onnx";
    private const string ModelSha256 = "79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31";

    private static async Task<int> Main(string[] args)
    {
        if (args.Length is < 1 or > 2)
        {
            Console.Error.WriteLine("Usage: dotnet run <image> [model.onnx]");
            return 1;
        }

        var (imagePath, customModelPath) = ReadPaths(args);
        if (customModelPath is not null && !File.Exists(customModelPath))
        {
            Console.Error.WriteLine($"Model file not found: {customModelPath}");
            return 1;
        }

        using SKBitmap? image = ReadImage(imagePath);
        if (image is null)
        {
            Console.Error.WriteLine($"Could not read image: {imagePath}");
            return 1;
        }

        using SKBitmap resized = ResizeImage(image);
        float[] tensor = PreprocessImage(resized);

        using OrtValue input = SetupInput(tensor);
        string modelPath = customModelPath ?? await DownloadModelAsync();
        using var session = new InferenceSession(modelPath);
        using IDisposableReadOnlyCollection<OrtValue> outputs = RunInference(session, input);

        float[] probabilities = PostprocessOutput(outputs);
        PrintResults(ExtractTop10(probabilities));
        return 0;
    }

    #region Path functions
    private static (string ImagePath, string? ModelPath) ReadPaths(string[] args) =>
        (args[0], args.Length > 1 ? args[1] : null);

    // Downloads the model from Hugging Face on first use; later runs reuse the cached file.
    private static async Task<string> DownloadModelAsync()
    {
        string modelPath = Path.Combine(
            Environment.GetFolderPath(
                Environment.SpecialFolder.LocalApplicationData, Environment.SpecialFolderOption.Create),
            "OnnxImageClassifier", "resnet50-v2-7.onnx");
        if (File.Exists(modelPath))
            return modelPath;

        Console.WriteLine($"Downloading model to {modelPath} (about 100 MB)...");
        Directory.CreateDirectory(Path.GetDirectoryName(modelPath)!);

        // Download to a temporary name so an interrupted download is never used as the model.
        string tempPath = modelPath + ".download";
        using (var http = new HttpClient())
        await using (Stream source = await http.GetStreamAsync(ModelUrl))
        await using (FileStream target = File.Create(tempPath))
            await source.CopyToAsync(target);

        string hash;
        await using (FileStream file = File.OpenRead(tempPath))
            hash = Convert.ToHexStringLower(await SHA256.HashDataAsync(file));

        if (hash != ModelSha256)
        {
            File.Delete(tempPath);
            throw new InvalidDataException("The downloaded model failed its checksum.");
        }

        File.Move(tempPath, modelPath, overwrite: true);
        return modelPath;
    }

    #endregion

    #region Image functions

    // Returns null if the file is missing or isn't a supported image.
    private static SKBitmap? ReadImage(string path) => SKBitmap.Decode(path);

    // Scale and center-crop to the 224x224 input the model expects.
    private static SKBitmap ResizeImage(SKBitmap image)
    {
        // The largest centered square in the source image.
        float side = Math.Min(image.Width, image.Height);
        var crop = SKRect.Create((image.Width - side) / 2, (image.Height - side) / 2, side, side);

        var resized = new SKBitmap(new SKImageInfo(ImageSize, ImageSize, SKColorType.Rgba8888, SKAlphaType.Opaque));
        using var canvas = new SKCanvas(resized);
        using SKImage source = SKImage.FromBitmap(image);

        // Transparent areas become white. Mipmaps avoid artifacts when shrinking large photos.
        canvas.Clear(SKColors.White);
        canvas.DrawImage(source, crop, SKRect.Create(ImageSize, ImageSize),
            new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.Linear));
        return resized;
    }

    // Convert to NCHW layout (all reds, then greens, then blues),
    // normalized with the ImageNet mean and standard deviation.
    private static float[] PreprocessImage(SKBitmap image)
    {
        ReadOnlySpan<float> mean = [0.485f, 0.456f, 0.406f];
        ReadOnlySpan<float> stddev = [0.229f, 0.224f, 0.225f];

        const int pixelCount = ImageSize * ImageSize;
        var tensor = new float[3 * pixelCount];
        ReadOnlySpan<byte> pixels = image.GetPixelSpan(); // 4 bytes per pixel: R, G, B, A

        for (int i = 0; i < pixelCount; i++)
        {
            for (int channel = 0; channel < 3; channel++)
                tensor[channel * pixelCount + i] =
                    (pixels[i * 4 + channel] / 255f - mean[channel]) / stddev[channel];
        }

        return tensor;
    }

    #endregion

    #region Inference functions

    // Wraps the array's memory without copying it.
    private static OrtValue SetupInput(float[] tensor) =>
        OrtValue.CreateTensorValueFromMemory(tensor, [1, 3, ImageSize, ImageSize]);

    private static IDisposableReadOnlyCollection<OrtValue> RunInference(InferenceSession session, OrtValue input)
    {
        // "data" is the name of the model's input node.
        var inputs = new Dictionary<string, OrtValue> { ["data"] = input };
        using var runOptions = new RunOptions();
        return session.Run(runOptions, inputs, session.OutputNames);
    }

    // The model outputs raw scores, so apply softmax to get probabilities.
    private static float[] PostprocessOutput(IDisposableReadOnlyCollection<OrtValue> outputs)
    {
        ReadOnlySpan<float> scores = outputs[0].GetTensorDataAsSpan<float>();
        var probabilities = new float[scores.Length];
        TensorPrimitives.SoftMax(scores, probabilities);
        return probabilities;
    }

    #endregion

    #region Output functions

    private static IEnumerable<Prediction> ExtractTop10(float[] probabilities) =>
        probabilities
            .Select((p, i) => new Prediction(LabelMap.Labels[i], p))
            .OrderByDescending(p => p.Confidence)
            .Take(10);

    private static void PrintResults(IEnumerable<Prediction> predictions)
    {
        Console.WriteLine("Top 10 predictions for ResNet50 v2...");
        Console.WriteLine("--------------------------------------------------------------");
        foreach (Prediction p in predictions)
            Console.WriteLine($"Label: {p.Label}, Confidence: {p.Confidence}");
    }

    #endregion
}
