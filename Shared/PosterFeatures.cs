using System.Security.Cryptography;
using SkiaSharp;

namespace MovieGenre.Shared;

public static class PosterFeatures
{
    public const string Version = "rgb-spatial-gradient-v1";
    public const int Width = 64, Height = 96;
    public const int Length = 16 * 24 * 3 + 4 * 6 * (3 * 8 + 8);
    public const long MaxBytes = 20 * 1024 * 1024;
    public static (float[] Values, string Hash) Extract(string path)
    {
        if (new FileInfo(path).Length > MaxBytes) throw new InvalidDataException("Poster too large.");
        using var codec = SKCodec.Create(path) ?? throw new InvalidDataException("Unsupported or corrupt image.");
        var original = codec.Info;
        if (original.Width < 8 || original.Height < 8 || (long)original.Width * original.Height > 20_000_000)
            throw new InvalidDataException("Invalid or excessive poster dimensions.");
        var info = new SKImageInfo(original.Width, original.Height, SKColorType.Rgba8888, SKAlphaType.Unpremul);
        using var bitmap = new SKBitmap(info);
        var result = codec.GetPixels(info, bitmap.GetPixels());
        if (result != SKCodecResult.Success) throw new InvalidDataException($"Image decoding failed: {result}");
        // Bilinear sampling in the EXIF-oriented image coordinate system, composited on black.
        var bytes = new byte[Width * Height * 3];
        for (int y = 0; y < Height; y++)
            for (int x = 0; x < Width; x++)
            {
                float u = (x + 0.5f) / Width, v0 = (y + 0.5f) / Height;
                var (sx, sy) = (int)codec.EncodedOrigin switch
                {
                    2 => (1-u, v0), 3 => (1-u, 1-v0), 4 => (u, 1-v0),
                    5 => (v0, u), 6 => (v0, 1-u), 7 => (1-v0, 1-u), 8 => (1-v0, u),
                    _ => (u, v0)
                };
                float px = Math.Clamp(sx * original.Width - 0.5f, 0, original.Width - 1),
                      py = Math.Clamp(sy * original.Height - 0.5f, 0, original.Height - 1);
                int x0 = (int)px, y0 = (int)py;
                int x1 = Math.Min(x0 + 1, original.Width - 1), y1 = Math.Min(y0 + 1, original.Height - 1);
                float fx = px - x0, fy = py - y0;
                var c00 = bitmap.GetPixel(x0, y0); var c10 = bitmap.GetPixel(x1, y0);
                var c01 = bitmap.GetPixel(x0, y1); var c11 = bitmap.GetPixel(x1, y1);
                int p = (y * Width + x) * 3;
                for (int channel = 0; channel < 3; channel++)
                {
                    float Get(SKColor c) => (channel == 0 ? c.Red : channel == 1 ? c.Green : c.Blue) * (c.Alpha / 255f);
                    float top = Get(c00) * (1-fx) + Get(c10) * fx, bottom = Get(c01) * (1-fx) + Get(c11) * fx;
                    bytes[p + channel] = (byte)Math.Clamp(MathF.Round(top * (1-fy) + bottom * fy), 0, 255);
                }
            }
        var v = new float[Length];
        var gray = new float[Width * Height];
        // 16x24 spatial RGB averages (4x4 pixels per block).
        for (int y = 0; y < Height; y++)
            for (int x = 0; x < Width; x++)
            {
                int p = (y * Width + x) * 3;
                int block = ((y / 4) * 16 + x / 4) * 3;
                for (int c = 0; c < 3; c++)
                    v[block + c] += bytes[p + c] / (255f * 16);
                gray[y * Width + x] = (0.299f * bytes[p] + 0.587f * bytes[p + 1] + 0.114f * bytes[p + 2]) / 255f;
            }
        // 4x6 cells. RGB histograms: 8 bins/channel, L1-normalized by pixel count.
        const int offset = 16 * 24 * 3;
        var gradSum = new float[24];
        for (int y = 0; y < Height; y++)
            for (int x = 0; x < Width; x++)
            {
                int cell = (y / 16) * 4 + x / 16;
                int b = offset + cell * 32;
                int p = (y * Width + x) * 3;
                for (int c = 0; c < 3; c++)
                    v[b + c * 8 + bytes[p + c] / 32] += 1f / 256;
                // Central difference; unsigned orientation weighted by magnitude.
                if (x == 0 || y == 0 || x == Width - 1 || y == Height - 1) continue;
                int g = y * Width + x;
                float dx = gray[g + 1] - gray[g - 1], dy = gray[g + Width] - gray[g - Width];
                float magnitude = MathF.Sqrt(dx * dx + dy * dy);
                float angle = MathF.Atan2(dy, dx);
                if (angle < 0) angle += MathF.PI;
                int bin = Math.Min(7, (int)(angle * 8 / MathF.PI));
                v[b + 24 + bin] += magnitude;
                gradSum[cell] += magnitude;
            }
        for (int cell = 0; cell < 24; cell++)
            for (int i = 0; i < 8; i++)
                if (gradSum[cell] > 0) v[offset + cell * 32 + 24 + i] /= gradSum[cell];
        for (int i = 0; i < v.Length; i++) v[i] = Math.Clamp(v[i], 0f, 1f);
        return (v, Convert.ToHexString(SHA256.HashData(bytes)));
    }
}
