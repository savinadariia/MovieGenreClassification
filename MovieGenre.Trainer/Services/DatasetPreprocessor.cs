using Microsoft.VisualBasic.FileIO;
using MovieGenre.Shared;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Net;


namespace MovieGenre.Trainer;
public sealed record PreparedRow(string Id, string Genre, string Hash, string PosterPath, float[] Features);
public sealed record MovieRecord(string Id, string Genre, string Url);
public static class DatasetPreprocessor
{
    private static readonly HashSet<string> Missing = new(StringComparer.OrdinalIgnoreCase)
        { "", "NaN", "N/A", "NA", "null", "none", "\\N", "-" };

    public static async Task Prepare(string csv, int minCount, int parallelism, bool offline, int? limit)
    {
        string raw = Path.GetDirectoryName(csv)!;
        string cache = Paths.At("data/raw/poster-cache");
        string output = Paths.At("data/processed");
        Directory.CreateDirectory(cache);
        Directory.CreateDirectory(output);
        var candidates = new List<MovieRecord>();
        int missing = 0, malformed = 0, total = 0;
        // Kaggle CSV is commonly Latin-1. Prefer UTF-8 when valid; otherwise decode Latin-1.
        byte[] bytes = File.ReadAllBytes(csv);
        string content;
        try { content = new UTF8Encoding(false, true).GetString(bytes); }
        catch (DecoderFallbackException) { content = Encoding.Latin1.GetString(bytes); }
        using (var parser = new TextFieldParser(new StringReader(content.TrimStart('\uFEFF'))))
        {
            parser.SetDelimiters(",");
            parser.HasFieldsEnclosedInQuotes = true;
            var header = parser.ReadFields() ?? throw new InvalidDataException("CSV is empty.");
            int id = Index(header, "imdbId", "IMDB Id", "id");
            int genre = Index(header, "Genre", "Genres");
            int poster = Index(header, "Poster", "Poster URL", "PosterUrl");
            while (!parser.EndOfData)
            {
                total++;
                string[]? row;
                try { row = parser.ReadFields(); }
                catch (MalformedLineException) { malformed++; continue; }
                if (row == null || row.Length <= Math.Max(id, Math.Max(genre, poster))) { malformed++; continue; }
                string movieId = CanonicalId(row[id]);
                string label = row[genre].Split('|')[0].Trim();
                if (Missing.Contains(movieId) || Missing.Contains(label)) { missing++; continue; }
                label = CultureInfo.InvariantCulture.TextInfo.ToTitleCase(label.ToLowerInvariant());
                candidates.Add(new(movieId, label, row[poster].Trim()));
            }
        }

        // Existing Kaggle sample images or user-provided posters named by IMDb ID.
        var local = Directory.EnumerateFiles(raw, "*", System.IO.SearchOption.AllDirectories)
            .Where(p => !p.StartsWith(cache + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
            .Where(p => new[] { ".jpg", ".jpeg", ".png", ".webp", ".bmp" }.Contains(Path.GetExtension(p), StringComparer.OrdinalIgnoreCase))
            .OrderBy(p => p, StringComparer.Ordinal)
            .GroupBy(p => CanonicalId(Path.GetFileNameWithoutExtension(p)))
            .Where(g => g.Key.Length > 0)
            .ToDictionary(g => g.Key, g => g.First(), StringComparer.Ordinal);
        if (limit.HasValue)
        {
            // Deterministic diagnostic sampling, not the full training dataset.
            var rng = new Random(42);
            candidates = candidates.OrderBy(_ => rng.Next()).Take(limit.Value).ToList();
        }
        var results = new PreparedRow?[candidates.Count];
        var failures = new string?[candidates.Count];
        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(35) };
        http.DefaultRequestHeaders.UserAgent.ParseAdd("MovieGenreClassification/1.0");
        int done = 0;
        await Parallel.ForEachAsync(Enumerable.Range(0, candidates.Count),
            new ParallelOptions { MaxDegreeOfParallelism = parallelism }, async (i, ct) =>
        {
            var movie = candidates[i];
            try
            {
                if (local.TryGetValue(movie.Id, out var localPath))
                {
                    try { results[i] = Extract(movie, localPath); return; }
                    catch (Exception ex) when (IsImageFailure(ex)) { /* fall back to cached/remote image */ }
                }
                if (!Uri.TryCreate(movie.Url, UriKind.Absolute, out var uri) ||
                    (uri.Scheme != Uri.UriSchemeHttps && uri.Scheme != Uri.UriSchemeHttp))
                    throw new InvalidDataException("Missing or invalid poster URL.");
                var key = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(uri.AbsoluteUri)));
                string file = Path.Combine(cache, key + ".img");
                if (File.Exists(file))
                {
                    try { results[i] = Extract(movie, file); return; }
                    catch (Exception ex) when (IsImageFailure(ex)) { if (!offline) File.Delete(file); }
                }
                if (offline) throw new InvalidDataException("No valid local/cached poster.");
                string temp = file + "." + Guid.NewGuid().ToString("N") + ".tmp";
                try
                {
                    for (int attempt = 0; ; attempt++)
                    {
                        try { await Download(http, uri, temp, ct); break; }
                        catch (Exception ex) when (attempt < 1 && (ex is HttpRequestException or TaskCanceledException))
                        { await Task.Delay(750, ct); }
                    }
                    var extracted = Extract(movie, temp);
                    File.Move(temp, file, overwrite: true);
                    results[i] = extracted with { PosterPath = Path.GetRelativePath(Paths.Root, file) };
                }
                finally { if (File.Exists(temp)) File.Delete(temp); }
            }
            catch (Exception ex) when (IsImageFailure(ex) || ex is HttpRequestException or TaskCanceledException)
            { failures[i] = ex.Message.ReplaceLineEndings(" "); }
            finally
            {
                int n = Interlocked.Increment(ref done);
                if (n % 250 == 0 || n == candidates.Count) Console.WriteLine($"Processed {n}/{candidates.Count} poster records.");
            }
        });

        // Deterministic first valid occurrence per IMDb ID, then per canonical resized pixel hash.
        var ids = new HashSet<string>(StringComparer.Ordinal);
        var hashes = new HashSet<string>(StringComparer.Ordinal);
        var unique = new List<PreparedRow>();
        int duplicate = 0;
        foreach (var row in results.OfType<PreparedRow>())
        {
            if (ids.Contains(row.Id) || hashes.Contains(row.Hash)) { duplicate++; continue; }
            ids.Add(row.Id); hashes.Add(row.Hash); unique.Add(row);
        }
        var before = unique.GroupBy(x => x.Genre).ToDictionary(g => g.Key, g => g.Count(), StringComparer.Ordinal);
        var kept = unique.Where(x => before[x.Genre] >= minCount).ToList();
        var split = StratifiedSplit(kept);
        using (var errs = new StreamWriter(Path.Combine(output, "rejected_posters.csv")))
        {
            errs.WriteLine("imdb_id,genre,reason");
            for (int i = 0; i < failures.Length; i++)
                if (failures[i] is string failure)
                    errs.WriteLine(string.Join(",", Paths.Csv(candidates[i].Id), Paths.Csv(candidates[i].Genre), Paths.Csv(failure)));
        }
        Paths.WriteJson(Path.Combine(output, "preparation.json"), new
        {
            source = csv, total, malformed, missing, attempted = candidates.Count, invalidPoster = failures.Count(x => x != null),
            duplicate, rareClassRemoved = unique.Count - kept.Count, retained = kept.Count,
            minCount, offline, limit, featureVersion = PosterFeatures.Version, featureCount = PosterFeatures.Length,
            classCountsBeforeRareFiltering = before,
            trainCount = split.Count(x => x.Split == "train"), testCount = split.Count(x => x.Split == "test")
        });
        if (kept.Select(x => x.Genre).Distinct().Count() < 2)
            throw new InvalidDataException("Fewer than two eligible genres. Check rejected_posters.csv, CSV path and poster availability; adjust --min-class-count if appropriate.");
        string binary = Path.Combine(output, "dataset.bin");
        string manifest = Path.Combine(output, "manifest.csv");
        using (var writer = new BinaryWriter(File.Create(binary + ".tmp")))
        using (var list = new StreamWriter(manifest + ".tmp"))
        {
            writer.Write(PosterFeatures.Version); writer.Write(PosterFeatures.Length); writer.Write(split.Count);
            list.WriteLine("imdb_id,genre,poster_path,pixel_sha256,split");
            foreach (var (row, subset) in split)
            {
                writer.Write(row.Id); writer.Write(row.Genre); writer.Write(subset);
                foreach (float value in row.Features) writer.Write(value);
                list.WriteLine(string.Join(",", Paths.Csv(row.Id), Paths.Csv(row.Genre), Paths.Csv(row.PosterPath), row.Hash, subset));
            }
        }
        File.Move(binary + ".tmp", binary, true);
        File.Move(manifest + ".tmp", manifest, true);
        Console.WriteLine($"Prepared {kept.Count} rows in {split.Count(x => x.Split == "train")} train / {split.Count(x => x.Split == "test")} test.");
    }
    private static bool IsImageFailure(Exception ex) =>
        ex is InvalidDataException or IOException or UnauthorizedAccessException or NotSupportedException or ArgumentException;
    private static PreparedRow Extract(MovieRecord movie, string file)
    {
        var (values, hash) = PosterFeatures.Extract(file);
        return new(movie.Id, movie.Genre, hash, Path.GetRelativePath(Paths.Root, file), values);
    }
    private static int Index(string[] header, params string[] names)
    {
        int index = Array.FindIndex(header, h => names.Contains(h.Trim(), StringComparer.OrdinalIgnoreCase));
        return index >= 0 ? index : throw new InvalidDataException($"CSV missing column: {names[0]}");
    }
    private static string CanonicalId(string value)
    {
        value = value.Trim();
        if (value.StartsWith("tt", StringComparison.OrdinalIgnoreCase)) value = value[2..];
        return value.Length > 0 && value.All(char.IsAsciiDigit) ? value.TrimStart('0') : "";
    }
    private static List<(PreparedRow Row, string Split)> StratifiedSplit(List<PreparedRow> rows)
    {
        var rng = new Random(42);
        var split = new List<(PreparedRow, string)>();
        foreach (var group in rows.GroupBy(x => x.Genre).OrderBy(g => g.Key, StringComparer.Ordinal))
        {
            var items = group.OrderBy(x => x.Id, StringComparer.Ordinal).ToArray();
            rng.Shuffle(items.AsSpan());
            int nTest = Math.Clamp((int)Math.Round(items.Length * 0.2, MidpointRounding.AwayFromZero), 1, items.Length - 1);
            split.AddRange(items.Select((x, i) => (x, i < nTest ? "test" : "train")));
        }
        var shuffled = split.ToArray();
        rng.Shuffle(shuffled.AsSpan());
        return shuffled.ToList();
    }
    private static async Task Download(HttpClient http, Uri uri, string temp, CancellationToken ct)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeout.CancelAfter(TimeSpan.FromSeconds(35));
        using var response = await http.GetAsync(uri, HttpCompletionOption.ResponseHeadersRead, timeout.Token);
        response.EnsureSuccessStatusCode();
        if (response.Content.Headers.ContentLength > PosterFeatures.MaxBytes) throw new InvalidDataException("Poster too large.");
        await using var source = await response.Content.ReadAsStreamAsync(timeout.Token);
        await using var dest = File.Create(temp);
        byte[] buffer = new byte[81920];
        long bytes = 0;
        int n;
        while ((n = await source.ReadAsync(buffer, timeout.Token)) > 0)
        {
            bytes += n;
            if (bytes > PosterFeatures.MaxBytes) throw new InvalidDataException("Poster too large.");
            await dest.WriteAsync(buffer.AsMemory(0, n), timeout.Token);
        }
    }
}
