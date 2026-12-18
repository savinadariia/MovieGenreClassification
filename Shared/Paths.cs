using System.Text.Json;

namespace MovieGenre.Shared;
public static class Paths
{
    public static string Root { get; } = FindRoot();
    private static string FindRoot()
    {
        foreach (var start in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory })
            for (var d = new DirectoryInfo(start); d != null; d = d.Parent)
                if (File.Exists(Path.Combine(d.FullName, "MovieGenreClassification.sln"))) return d.FullName;
        throw new DirectoryNotFoundException("Run from the extracted solution tree (MovieGenreClassification.sln).");
    }
    public static string At(string path) => Path.GetFullPath(path, Root);
    public static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true };
    public static void WriteJson<T>(string path, T obj) =>
        File.WriteAllText(path, JsonSerializer.Serialize(obj, JsonOptions));
    public static string Csv(string value) => "\"" + value.Replace("\"", "\"\"") + "\"";
}
