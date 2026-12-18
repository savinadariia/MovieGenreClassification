# MovieGenreClassification

Visual Studio solution targeting **.NET 10**. Two console projects: an ML.NET multiclass trainer and a separate ONNX Runtime predictor. Shared source files make training and prediction use exactly the same feature extractor.

## 1. Prerequisites

- .NET 10 SDK (check with `dotnet --version`), Visual Studio with .NET 10 support if using the IDE.
- Internet for initial NuGet restore, Kaggle download and missing poster downloads.
- Kaggle dataset: [Movie Genre from its Poster](https://www.kaggle.com/datasets/neha1703/movie-genre-from-its-poster). The dataset is not redistributed here; download it yourself under Kaggle's terms. Allow disk space for several GB of poster cache and hundreds of MB for prepared features.

## 2. Download the dataset

Download/extract the Kaggle archive and put `MovieGenre.csv` in `data/raw/`. Leave any included sample poster directory under `data/raw/` (local image filenames must match IMDb IDs, e.g. 12345.jpg or tt0012345.jpg). The CSV contains the IMDb identifier, genre(s), poster URL and other metadata.

Alternatively, if the Kaggle CLI is installed and authenticated:

```powershell
cd .\MovieGenreClassification
.\scripts\GetDataset.ps1
```

IMDb/Amazon poster URLs may be expired, blocked or missing. The program tries local images, then a URL-hash cache, then HTTP(S) downloads, with bounded concurrency and timeout. It skips invalid, oversized or undecodable images rather than inventing data. For a previously downloaded dataset, `--offline` disables HTTP requests. Review `rejected_posters.csv`; download failures can bias the retained dataset. The utility does not bypass website restrictions.

## 3. Build and run (PowerShell)

From the solution directory:

```powershell
dotnet restore .\MovieGenreClassification.sln
dotnet build .\MovieGenreClassification.sln -c Release

# Prepare the full dataset: clean, extract normalized features, split.
dotnet run --project .\MovieGenre.Trainer -c Release -- prepare

# Train and export (reuses prepared data, no poster re-download).
dotnet run --project .\MovieGenre.Trainer -c Release -- train

# Copy a new poster into data/raw/ or use an absolute path.
dotnet run --project .\MovieGenre.Predictor -c Release -- data/raw/example.jpg
```

Or run all preparation and training in one command:

```powershell
dotnet run --project .\MovieGenre.Trainer -c Release -- all --min-class-count 30 --parallel 8 --iterations 100
```

Visual Studio: open `MovieGenreClassification.sln`, select MovieGenre.Trainer as startup project and pass `prepare` or `train` as command-line arguments. Then select MovieGenre.Predictor and pass a poster path. Both projects resolve relative paths against the solution directory (searched upwards from working directory or executable directory), not bin/Debug.

### Options

| Command | Option | Default |
|---|---|---|
| prepare | --csv PATH | data/raw/MovieGenre.csv |
| prepare | --min-class-count N | 30 valid unique posters per class (minimum 2) |
| prepare | --parallel N | 8 concurrent workers |
| prepare | --offline | false |
| prepare | --limit N | all rows (diagnostic random subset if specified) |
| train | --dataset PATH | data/processed/dataset.bin |
| train | --iterations N | 100 |
| train | --output PATH | artifacts |
| predictor | second positional argument | artifacts |

Training on all available posters can take substantial time. For a quick diagnostic run, use e.g. `prepare --limit 500 --min-class-count 5` (not a representative full experiment); rerun without --limit for the real experiment. Do not use old artifacts if preparation fails.

## 4. Dataset cleaning and normalization

1. Parse quoted CSV fields; accept UTF-8 or Latin-1. Only IMDb ID, genre and poster URL are used. Metadata such as title and IMDb rating is deliberately excluded from predictors.
2. Canonicalize numeric IMDb IDs, trim genre strings, remove missing IDs/genres and malformed rows.
3. **Single-label assumption:** take the first listed genre before the pipe (`|`), e.g. `Action|Adventure|Sci-Fi` becomes `Action`. This is a reproducible simplification, not evidence that the first label is the actual primary genre. This model does not predict multiple genres.
4. Reuse available images; download missing posters into a persistent cache. Reject corrupt or excessive-size files. Apply EXIF orientation and bilinear resize to 64×96 RGB using SkiaSharp; transparency is composited on black.
5. Deduplicate by canonical IMDb ID and SHA-256 of the resized decoded RGB bytes before splitting (first valid occurrence retained). This prevents exact duplicate leakage, but does not guarantee detection of visually similar posters.
6. Remove classes with fewer than 30 valid unique samples by default.
7. Produce a fixed 1,920-dimensional vector: 1,152 normalized spatial RGB averages (16×24×3); 576 normalized RGB histogram values (4×6 cells, 8 bins per channel); 192 gradient-orientation values (4×6 cells, 8 magnitude-weighted unsigned orientation bins). Values are in [0,1], and each nonempty histogram is normalized by its total. No statistics from the test set are fitted. Feature version and order are fixed in PosterFeatures.cs.
8. Stratify by genre using seed 42, assigning approximately 80% to train and 20% to test (integer rounding, at least one sample of each class in both subsets). Shuffle both subsets. Store split assignments and use the same partitions on repeated training.

The normalized features are stored in `data/processed/dataset.bin` (binary float32 vectors with ID, genre, split and schema version); `manifest.csv` is a human-readable metadata/split inventory, not a feature CSV. `preparation.json` gives cleaning counts and class distribution. `rejected_posters.csv` lists poster errors. Preparation and training should not be launched concurrently.

## 5. Trainer and ONNX integration

Microsoft Learn: [SdcaMaximumEntropyMulticlassTrainer](https://learn.microsoft.com/en-us/dotnet/api/microsoft.ml.trainers.sdcamaximumentropymulticlasstrainer?view=ml-dotnet), [ConvertToOnnx](https://learn.microsoft.com/en-us/dotnet/api/microsoft.ml.onnxexportextensions.converttoonnx?view=ml-dotnet-preview), [MulticlassClassificationMetrics](https://learn.microsoft.com/en-us/dotnet/api/microsoft.ml.data.multiclassclassificationmetrics?view=ml-dotnet).

SDCA maximum entropy is a regularized linear multiclass classifier, producing softmax probabilities. It requires numeric normalized features, works on CPU, and is ONNX-exportable. It is a deliberately simple baseline; hand-engineered visual features cannot fully represent semantics or text and the model may classify genres poorly.

The label keys are generated by ML.NET MapValueToKey (ByValue) fitted on training labels only; the exact key order is read from its schema and saved (ML.NET key 1 corresponds to score index 0). Only feature vectors are exported as ONNX inputs, not labels or filenames. The image feature extractor remains C# code outside the ONNX graph. The predictor loads the saved input and score names from model_metadata.json, submits a float32 tensor [1,1920], flattens the returned scores into a probability vector, checks its length and sum, and maps each index back to its saved genre name. Do not use a scalar output binding for this multiclass tensor.

Training first uses ML.NET Evaluate on the held-out data, then exports the ML.NET model and ONNX file. It opens ONNX with ONNX Runtime and compares its class probabilities to native ML.NET predictions for up to 32 held-out rows; the maximum absolute difference must be <= 0.001. If this fails, new artifacts are not published. Preserve model.onnx and model_metadata.json together.

## 6. Metrics

All metrics are computed on the held-out test set, not training data.

- **Confusion matrix**: rows actual genre, columns predicted genre, diagonal correct predictions.
- **Log Loss**: mean of -ln(p_true) across test samples (smaller is better).
- **Per-Class Log Loss**: mean of -ln(p_true) within each true genre.
- **Macro Log Loss**: arithmetic mean of per-class values, giving every class equal importance. Not the same as ML.NET's MacroAccuracy or LogLossReduction.
- **Micro Accuracy**: overall correct predictions / N.
- **Macro Accuracy**: mean of class recall (correct / actual genre support).
- **Log Loss Reduction**: ML.NET's relative improvement over a baseline.

The custom loss calculations clip probabilities at 1e-15 to avoid log(0); ML.NET's built-in LogLoss and PerClassLogLoss are also saved for comparison (small numerical differences from clipping are possible).

Generated artifacts after successful training:
| Filename | Contents |
|---|---|
| model.zip | Native ML.NET model (numeric features to classification) |
| model.onnx | Portable ONNX classifier |
| model_metadata.json | Label order, feature version/length, real tensor names |
| metrics.json | All metrics, class labels, confusion matrix and test support |
| metrics.csv | Scalar metrics |
| confusion_matrix.csv | Labeled confusion matrix |
| per_class_log_loss.csv | Per-class metrics including support |
| onnx_validation.json | Runtime validation against ML.NET |

No genuine Kaggle model or metrics are shipped. Train on the downloaded poster dataset to obtain them.

## 7. Optional smoke test

Run in a **fresh extracted copy**, since preparation writes the default processed dataset and metrics are from synthetic data only. Python 3 is optional for this test (no additional Python packages).
```powershell
python .\scripts\MakeSmokeDataset.py data/raw/smoke
dotnet run --project .\MovieGenre.Trainer -c Release -- prepare --csv data/raw/smoke/MovieGenre.csv --offline --min-class-count 3
dotnet run --project .\MovieGenre.Trainer -c Release -- train --output artifacts/smoke
dotnet run --project .\MovieGenre.Predictor -c Release -- data/raw/smoke/1.bmp artifacts/smoke
```
Expect 36 retained synthetic posters across 3 labels, 30 training and 6 test rows. Duplicate IDs and duplicate decoded images, a rare class, missing genre and invalid posters are deliberately included to exercise cleaning. Do not report synthetic metrics as actual movie classification performance.

## 8. Verification performed for this archive

- .NET SDK 10.0.100, Linux x64: solution restore and Release compilation succeeded with zero warnings and zero errors.
- Synthetic smoke test: input 42 CSV records, 36 unique valid retained posters, 30 train / 6 test across three classes. Cleaning, feature extraction, class filtering, stratified split, native model save, metric generation and ONNX export all executed.
- ML.NET metrics and independently calculated labeled metrics were cross-checked. ONNX Runtime evaluated six held-out feature vectors and matched native ML.NET class probabilities within tolerance 0.001 (observed maximum difference about 2.4e-7). Separate predictor successfully classified a synthetic poster using the generated ONNX model and label metadata.
- Actual Kaggle download, full-dataset training and Windows/Visual Studio execution were not performed. Synthetic data/model artifacts are intentionally excluded from this archive. The first actual run requires the dataset, poster availability, .NET 10 SDK and NuGet access.
