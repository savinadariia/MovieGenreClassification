using MovieGenre.Shared;

try
{
    if (args.Length is < 1 or > 2 || args[0] is "--help" or "-h")
    {
        Console.WriteLine("Usage: MovieGenre.Predictor <poster-path> [artifact-directory]\nRelative paths are resolved from the solution root.");
        return args.Length == 0 || args[0] is "--help" or "-h" ? 0 : 1;
    }
    string poster = Paths.At(args[0]);
    string artifacts = Paths.At(args.Length == 2 ? args[1] : "artifacts");
    using var model = OnnxClassifier.Load(Path.Combine(artifacts, "model.onnx"), Path.Combine(artifacts, "model_metadata.json"));
    var probabilities = model.Predict(PosterFeatures.Extract(poster).Values);
    var ranks = model.Metadata.Genres.Select((genre, i) => (genre, probability: probabilities[i]))
        .OrderByDescending(x => x.probability).ToArray();
    Console.WriteLine($"Poster: {poster}\nPredicted genre: {ranks[0].genre} ({ranks[0].probability:P2})");
    Console.WriteLine("\nClass probabilities:");
    foreach (var rank in ranks) Console.WriteLine($"{rank.genre,-20} {rank.probability:P4}");
    return 0;
}
catch (Exception ex) { Console.Error.WriteLine(ex); return 1; }
