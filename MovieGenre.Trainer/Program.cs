using MovieGenre.Shared;
using MovieGenre.Trainer;

try
{
    if (args.Length == 0 || args[0] is "--help" or "-h")
    {
        Console.WriteLine("""
            MovieGenre.Trainer
              prepare [--csv data/raw/MovieGenre.csv] [--min-class-count 30] [--parallel 8] [--offline] [--limit N]
              train [--iterations 100] [--dataset data/processed/dataset.bin] [--output artifacts]
              all [prepare options] [train options]
            Relative paths are resolved from the solution root.
            """);
        return 0;
    }
    string cmd = args[0].ToLowerInvariant();
    if (cmd is not ("prepare" or "train" or "all")) throw new ArgumentException($"Unknown command: {cmd}");
    var allowed = new HashSet<string>();
    if (cmd is "prepare" or "all") allowed.UnionWith(["--csv", "--min-class-count", "--parallel", "--offline", "--limit"]);
    if (cmd is "train" or "all") allowed.UnionWith(["--iterations", "--dataset", "--output"]);
    var options = new Dictionary<string, string>();
    for (int i = 1; i < args.Length; i++)
    {
        string option = args[i];
        if (!allowed.Contains(option) || options.ContainsKey(option)) throw new ArgumentException($"Unknown or repeated option: {option}");
        if (option == "--offline") { options.Add(option, "true"); continue; }
        if (++i == args.Length || args[i].StartsWith("--")) throw new ArgumentException($"Missing value: {option}");
        options.Add(option, args[i]);
    }
    string Get(string name, string fallback) => options.GetValueOrDefault(name, fallback);
    int Number(string name, int fallback, int min, int max) =>
        int.TryParse(Get(name, fallback.ToString()), out int v) && v >= min && v <= max ? v :
        throw new ArgumentException($"{name} must be between {min} and {max}.");
    if (cmd is "prepare" or "all")
        await DatasetPreprocessor.Prepare(Paths.At(Get("--csv", "data/raw/MovieGenre.csv")),
            Number("--min-class-count", 30, 2, 100000), Number("--parallel", 8, 1, 32),
            options.ContainsKey("--offline"), options.ContainsKey("--limit") ? Number("--limit", 0, 2, 1000000) : null);
    if (cmd is "train" or "all")
        ModelTrainer.Train(Paths.At(Get("--dataset", "data/processed/dataset.bin")),
            Paths.At(Get("--output", "artifacts")), Number("--iterations", 100, 1, 10000));
    return 0;
}
catch (Exception ex) { Console.Error.WriteLine(ex); return 1; }
