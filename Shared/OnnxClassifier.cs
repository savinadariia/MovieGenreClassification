using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Text.Json;

namespace MovieGenre.Shared;
public sealed record ModelMetadata(string FeatureVersion, int FeatureCount, string[] Genres, string InputName, string ScoreName);

public sealed class OnnxClassifier : IDisposable
{
    private readonly InferenceSession session;
    public ModelMetadata Metadata { get; }

    public OnnxClassifier(string modelFile, ModelMetadata metadata)
    {
        Metadata = metadata;
        if (metadata.FeatureVersion != PosterFeatures.Version || metadata.FeatureCount != PosterFeatures.Length)
            throw new InvalidDataException("Incompatible image feature version.");
        session = new InferenceSession(modelFile);
        try
        {
            if (session.InputMetadata.Count != 1 || !session.InputMetadata.TryGetValue(metadata.InputName, out var input) ||
                input.ElementType != typeof(float) || input.Dimensions.Length != 2 ||
                (input.Dimensions[0] != 1 && input.Dimensions[0] > 0) ||
                (input.Dimensions[1] > 0 && input.Dimensions[1] != metadata.FeatureCount))
                throw new InvalidDataException("Expected one float feature tensor of shape [1, featureCount].");
            if (!session.OutputMetadata.TryGetValue(metadata.ScoreName, out var output) ||
                output.ElementType != typeof(float)) throw new InvalidDataException("ONNX score tensor is missing.");
        }
        catch { session.Dispose(); throw; }
    }
    public static OnnxClassifier Load(string modelFile, string metadataFile) =>
        new(modelFile, JsonSerializer.Deserialize<ModelMetadata>(File.ReadAllText(metadataFile))
            ?? throw new InvalidDataException("Invalid model metadata."));

    public float[] Predict(float[] features)
    {
        if (features.Length != Metadata.FeatureCount) throw new ArgumentException("Feature length mismatch.");
        var tensor = new DenseTensor<float>(features, new[] { 1, features.Length });
        using var results = session.Run(new[] { NamedOnnxValue.CreateFromTensor(Metadata.InputName, tensor) });
        // Flatten [1,C] (or [1,1,C]); never bind a tensor to a scalar.
        var scores = results.Single(x => x.Name == Metadata.ScoreName).AsTensor<float>().ToArray();
        if (scores.Length != Metadata.Genres.Length || scores.Any(x => !float.IsFinite(x) || x < -1e-6 || x > 1.000001) ||
            Math.Abs(scores.Sum(x => (double)x) - 1) > 0.002)
            throw new InvalidDataException("ONNX scores are not a probability vector in the saved genre order.");
        return scores;
    }
    public void Dispose() => session.Dispose();
}
