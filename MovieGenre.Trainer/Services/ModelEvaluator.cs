using System.Globalization;
using Microsoft.ML.Data;
using MovieGenre.Shared;

namespace MovieGenre.Trainer;
public sealed record ClassMetric(string Genre, long Support, double Accuracy, double LogLoss);

public static class ModelEvaluator
{
    public static void Write(string output, string[] genres, uint[] actual, ScoredRow[] predictions,
        MulticlassClassificationMetrics mlMetrics, int trainCount)
    {
        if (actual.Length == 0 || actual.Length != predictions.Length) throw new InvalidDataException("Missing test predictions.");
        int k = genres.Length;
        var matrix = Enumerable.Range(0, k).Select(_ => new long[k]).ToArray();
        var losses = new double[k];
        for (int i = 0; i < actual.Length; i++)
        {
            int a = checked((int)actual[i] - 1), p = checked((int)predictions[i].PredictedLabel - 1);
            float[] scores = predictions[i].Score;
            if ((uint)a >= k || (uint)p >= k || scores.Length != k ||
                scores.Any(s => !float.IsFinite(s) || s < 0 || s > 1) ||
                Math.Abs(scores.Sum(s => (double)s) - 1) > 0.002)
                throw new InvalidDataException("Invalid class key or probability vector.");
            matrix[a][p]++;
            losses[a] -= Math.Log(Math.Clamp((double)scores[a], 1e-15, 1.0));
        }
        var classes = genres.Select((name, i) =>
        {
            long count = matrix[i].Sum();
            if (count == 0) throw new InvalidDataException("Every genre must occur in the test split.");
            return new ClassMetric(name, count, (double)matrix[i][i] / count, losses[i] / count);
        }).ToArray();
        double macroLogLoss = classes.Average(x => x.LogLoss);
        double logLoss = losses.Sum() / actual.Length;
        // Cross-check the human-readable confusion matrix and losses against ML.NET.
        double micro = (double)Enumerable.Range(0, k).Sum(i => matrix[i][i]) / actual.Length;
        double macro = classes.Average(x => x.Accuracy);
        if (Math.Abs(micro - mlMetrics.MicroAccuracy) > 1e-6 || Math.Abs(macro - mlMetrics.MacroAccuracy) > 1e-6 ||
            (predictions.All(x => x.Score.All(p => p >= 1e-8)) && Math.Abs(logLoss - mlMetrics.LogLoss) > 1e-3))
            throw new InvalidDataException("Computed metrics disagree with ML.NET; investigate label/score ordering.");
        Console.WriteLine($"Micro Accuracy: {mlMetrics.MicroAccuracy:F6}");
        Console.WriteLine($"Macro Accuracy: {mlMetrics.MacroAccuracy:F6}");
        Console.WriteLine($"Log Loss: {logLoss:F6}");
        Console.WriteLine($"Macro Log Loss: {macroLogLoss:F6}");
        Console.WriteLine($"ML.NET Log Loss: {mlMetrics.LogLoss:F6}");
        Console.WriteLine($"ML.NET Log Loss Reduction: {mlMetrics.LogLossReduction:F6}");
        Console.WriteLine("\nPer-class log loss:");
        foreach (var c in classes) Console.WriteLine($"{c.Genre,-20} n={c.Support,6}  log loss={c.LogLoss:F6}  recall={c.Accuracy:F6}");
        Console.WriteLine("\nConfusion matrix (rows=actual, columns=predicted, genre indices below):");
        Console.WriteLine("          " + string.Join(" ", Enumerable.Range(0, k).Select(i => $"{i + 1,6}")));
        for (int i = 0; i < k; i++) Console.WriteLine($"{i + 1,9} " + string.Join(" ", matrix[i].Select(c => $"{c,6}")));
        Console.WriteLine(string.Join("; ", genres.Select((g, i) => $"{i + 1}={g}")));
        Paths.WriteJson(Path.Combine(output, "metrics.json"), new
        {
            trainer = "SdcaMaximumEntropy", trainCount, testCount = actual.Length,
            microAccuracy = mlMetrics.MicroAccuracy, macroAccuracy = mlMetrics.MacroAccuracy,
            logLoss, macroLogLoss, logLossReduction = double.IsFinite(mlMetrics.LogLossReduction) ? (double?)mlMetrics.LogLossReduction : null,
            mlNetLogLoss = mlMetrics.LogLoss, mlNetPerClassLogLoss = mlMetrics.PerClassLogLoss,
            perClass = classes, genres, confusionMatrix = matrix,
            confusionMatrixOrientation = "rows=actual, columns=predicted"
        });
        using (var csv = new StreamWriter(Path.Combine(output, "confusion_matrix.csv")))
        {
            csv.WriteLine("actual/predicted," + string.Join(",", genres.Select(Paths.Csv)));
            for (int i = 0; i < k; i++) csv.WriteLine(Paths.Csv(genres[i]) + "," + string.Join(",", matrix[i]));
        }
        using (var csv = new StreamWriter(Path.Combine(output, "per_class_log_loss.csv")))
        {
            csv.WriteLine("genre,support,accuracy,log_loss");
            foreach (var c in classes) csv.WriteLine(FormattableString.Invariant($"{Paths.Csv(c.Genre)},{c.Support},{c.Accuracy:R},{c.LogLoss:R}"));
        }
        using (var csv = new StreamWriter(Path.Combine(output, "metrics.csv")))
        {
            csv.WriteLine("metric,value");
            foreach (var (name, value) in new[] { ("micro_accuracy", mlMetrics.MicroAccuracy), ("macro_accuracy", mlMetrics.MacroAccuracy),
                ("log_loss", logLoss), ("macro_log_loss", macroLogLoss), ("log_loss_reduction", mlMetrics.LogLossReduction) })
                csv.WriteLine($"{name},{value.ToString("R", CultureInfo.InvariantCulture)}");
        }
    }
}
