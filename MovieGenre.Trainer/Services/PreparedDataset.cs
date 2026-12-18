using MovieGenre.Shared;

namespace MovieGenre.Trainer;
public sealed record Sample(string Id, string Genre, string Split, float[] Features);
public static class PreparedDataset
{
    public static List<Sample> Read(string file)
    {
        using var reader = new BinaryReader(File.OpenRead(file));
        if (reader.ReadString() != PosterFeatures.Version || reader.ReadInt32() != PosterFeatures.Length)
            throw new InvalidDataException("Stale prepared feature dataset. Run prepare again.");
        int count = reader.ReadInt32();
        if (count < 2 || count > 1_000_000) throw new InvalidDataException("Invalid dataset row count.");
        var rows = new List<Sample>(count);
        var ids = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < count; i++)
        {
            string id = reader.ReadString(), genre = reader.ReadString(), subset = reader.ReadString();
            if (!ids.Add(id) || (subset != "train" && subset != "test") || string.IsNullOrWhiteSpace(genre))
                throw new InvalidDataException("Invalid ID, label or partition.");
            var features = new float[PosterFeatures.Length];
            for (int j = 0; j < features.Length; j++)
            {
                features[j] = reader.ReadSingle();
                if (!float.IsFinite(features[j]) || features[j] < 0 || features[j] > 1) throw new InvalidDataException("Invalid feature value.");
            }
            rows.Add(new(id, genre, subset, features));
        }
        if (reader.BaseStream.Position != reader.BaseStream.Length) throw new InvalidDataException("Unexpected trailing bytes.");
        return rows;
    }
}
