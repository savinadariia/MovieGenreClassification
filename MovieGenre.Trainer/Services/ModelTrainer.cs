using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Transforms;
using Microsoft.ML.OnnxRuntime;
using MovieGenre.Shared;

namespace MovieGenre.Trainer;
public sealed class TrainingRow
{
    public string Genre { get; set; } = "";
    [VectorType(PosterFeatures.Length)] public float[] Features { get; set; } = [];
}
public sealed class FeatureRow
{
    [VectorType(PosterFeatures.Length)] public float[] Features { get; set; } = [];
}
public sealed class ScoredRow
{
    public uint PredictedLabel { get; set; }
    public float[] Score { get; set; } = [];
}

public static class ModelTrainer
{
    public static void Train(string dataset, string output, int iterations)
    {
        var samples = PreparedDataset.Read(dataset);
        var trainSamples = samples.Where(x => x.Split == "train").ToArray();
        var testSamples = samples.Where(x => x.Split == "test").ToArray();
        if (trainSamples.Select(s => s.Genre).Distinct().Count() < 2) throw new InvalidDataException("At least two genres are required.");
        var train = trainSamples.Select(x => new TrainingRow { Genre = x.Genre, Features = x.Features }).ToArray();
        var test = testSamples.Select(x => new TrainingRow { Genre = x.Genre, Features = x.Features }).ToArray();
        var ml = new MLContext(seed: 42);
        var rawTrain = ml.Data.LoadFromEnumerable(train);
        var rawTest = ml.Data.LoadFromEnumerable(test);
        // Use ML.NET's fitted string-to-key mapping rather than injecting raw key values.
        var labelMapper = ml.Transforms.Conversion.MapValueToKey("Label", "Genre",
            keyOrdinality: ValueToKeyMappingEstimator.KeyOrdinality.ByValue).Fit(rawTrain);
        var trainData = labelMapper.Transform(rawTrain);
        var testData = labelMapper.Transform(rawTest);
        VBuffer<ReadOnlyMemory<char>> keyValues = default;
        trainData.Schema["Label"].GetKeyValues(ref keyValues);
        var genres = keyValues.DenseValues().Select(x => x.ToString()).ToArray();
        var key = genres.Select((g, i) => (g, key: (uint)(i + 1))).ToDictionary(x => x.g, x => x.key, StringComparer.Ordinal);
        var actual = test.Select(x => key[x.Genre]).ToArray();
        if (actual.Distinct().Count() != genres.Length) throw new InvalidDataException("Missing test classes.");
        var featureData = ml.Data.LoadFromEnumerable(new[] { new FeatureRow { Features = train[0].Features } });
        Console.WriteLine($"Training SdcaMaximumEntropy: train={train.Length}, test={test.Length}, classes={genres.Length}, features={PosterFeatures.Length}");
        // Normalization is performed upstream by PosterFeatures. No target data is present at inference.
        var trainer = ml.MulticlassClassification.Trainers.SdcaMaximumEntropy(
            labelColumnName: "Label", featureColumnName: "Features", maximumNumberOfIterations: iterations);
        var model = trainer.Fit(trainData);
        var scored = model.Transform(testData);
        var mlMetrics = ml.MulticlassClassification.Evaluate(scored, labelColumnName: "Label");
        var predictions = ml.Data.CreateEnumerable<ScoredRow>(scored, reuseRowObject: false).ToArray();

        // Stage all outputs. Do not replace existing artifacts unless export and parity succeed.
        Directory.CreateDirectory(output);
        string stage = Path.Combine(output, ".staging-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(stage);
        try
        {
            ModelEvaluator.Write(stage, genres, actual, predictions, mlMetrics, train.Length);
            ml.Model.Save(model, featureData.Schema, Path.Combine(stage, "model.zip"));
            string onnx = Path.Combine(stage, "model.onnx");
            using (var stream = File.Create(onnx))
                ml.Model.ConvertToOnnx(model, featureData, stream);
            string inputName, scoreName;
            using (var session = new InferenceSession(onnx))
            {
                // Inspect actual exported tensor names; no assumption that "Score" is the exact ONNX name.
                inputName = session.InputMetadata.Keys.Single();
                scoreName = session.OutputMetadata.Keys.Single(n =>
                    n.Equals("Score", StringComparison.OrdinalIgnoreCase) || n.StartsWith("Score.", StringComparison.OrdinalIgnoreCase));
            }
            var metadata = new MovieGenre.Shared.ModelMetadata(PosterFeatures.Version, PosterFeatures.Length, genres, inputName, scoreName);
            Paths.WriteJson(Path.Combine(stage, "model_metadata.json"), metadata);
            // Compare probabilities against native ML.NET on held-out data.
            double maxDifference = 0;
            int checks = Math.Min(32, test.Length);
            using (var classifier = new OnnxClassifier(onnx, metadata))
            {
                for (int i = 0; i < checks; i++)
                {
                    var probs = classifier.Predict(test[i].Features);
                    for (int c = 0; c < genres.Length; c++)
                        maxDifference = Math.Max(maxDifference, Math.Abs(probs[c] - predictions[i].Score[c]));
                }
            }
            if (maxDifference > 0.001) throw new InvalidDataException($"ONNX/ML.NET score mismatch: {maxDifference}");
            Paths.WriteJson(Path.Combine(stage, "onnx_validation.json"), new { checkedRows = checks, maxAbsoluteScoreDifference = maxDifference, tolerance = 0.001, passed = true });
            Console.WriteLine($"ONNX verified against ML.NET ({checks} held-out samples), max probability difference {maxDifference:G6}.");
            foreach (var file in Directory.EnumerateFiles(stage)) File.Move(file, Path.Combine(output, Path.GetFileName(file)), true);
            Console.WriteLine($"Artifacts written to {output}");
        }
        finally { Directory.Delete(stage, true); }
    }
}
