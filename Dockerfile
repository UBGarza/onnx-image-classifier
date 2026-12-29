# Build
FROM mcr.microsoft.com/dotnet/sdk:10.0 AS build
WORKDIR /src
COPY OnnxImageClassifier.csproj .
RUN dotnet restore --use-current-runtime
COPY *.cs .
RUN dotnet publish --no-restore --use-current-runtime --self-contained false -c Release -o /app

# Run
FROM mcr.microsoft.com/dotnet/runtime:10.0

# Run as the image's built-in non-root user.
USER app

# Include the model where the app looks for it, so it isn't downloaded at run time.
# Keep the URL and checksum in sync with Program.cs.
# The folder is created first because --chmod would also apply to any folders ADD creates.
RUN mkdir -p /home/app/.local/share/OnnxImageClassifier
ADD --chmod=644 \
    --checksum=sha256:79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31 \
    https://huggingface.co/onnxmodelzoo/resnet50-v2-7/resolve/7f3795d17e7b4eebf717b03e03bc2e2007760d23/resnet50-v2-7.onnx \
    /home/app/.local/share/OnnxImageClassifier/resnet50-v2-7.onnx

WORKDIR /app
COPY --from=build /app .

ENTRYPOINT ["dotnet", "OnnxImageClassifier.dll"]
