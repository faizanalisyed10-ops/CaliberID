# CaliberID

CaliberID is a local mechanical watch acoustic analysis and machine-learning
project using Python 3.12. It provides bounded local WAV loading, optional
filtering and normalization, tick detection, heuristic VPH estimation, and
acoustic feature extraction, plus Phase 4 supervised training, watch-separated
evaluation, and local prediction. An interactive application remains planned.
No real-watch dataset has been evaluated as part of implementation; no
real-world caliber classification performance is claimed.

## Installation

Use Python 3.12. From the project root in Windows PowerShell, create a virtual
environment if one does not already exist:

```powershell
py -3.12 -m venv .venv
```

Install the package and development dependencies into that environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

On macOS/Linux, create the environment with `python3.12 -m venv .venv` and use
`.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.

Runtime dependencies are NumPy, SciPy, librosa, soundfile, scikit-learn,
Matplotlib, Streamlit, and skops for model persistence. Development dependencies
are pytest and Ruff.
Installation may access the package registry; package imports do not start a
server, download a model, or process recordings. Streamlit is reserved for a
future local interface; there is no application entry point yet.

## Development checks

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

Tests cover installed-package imports and deterministic synthetic WAV fixtures,
including 21,600/28,800 VPH, noise, silence, missing/duplicate impacts, stereo,
invalid files, resource limits, filtering, plots, and CLI behavior. Feature tests
also check known frequencies, spectral mixtures, analytic envelopes, feature
dimensions, segmentation quality, and deterministic aggregation. They use no
private recordings, network services, or model training. Ruff checks Python 3.12
syntax conventions, imports, common errors, and formatting.

## Analyze a recording

From the project root, using the existing environment:

```powershell
.\.venv\Scripts\python.exe -m caliber_id data/raw/watch.wav
.\.venv\Scripts\python.exe -m caliber_id data/raw/watch.wav --filter --normalize --plot
```

After installing the updated editable package, the equivalent executable is
`.\.venv\Scripts\caliber-id.exe`. It displays duration, sample rate, detected
tick count, and estimated vibrations per hour, or an explicit reliability
warning. Invalid inputs exit with status 2; a valid recording without a usable
VPH estimate exits with status 0 and a warning. Plotting is optional and opens
a local Matplotlib window; it does not save or transmit anything.

The reusable functions in `caliber_id.audio` are:

- `load_wav`: returns mono samples, sample rate, source channel count, and
  duration in an `AudioRecording`.
- `filter_noise`: a fourth-order zero-phase Butterworth bandpass, with default
  cutoffs of 300–3000 Hz. Filtering is opt-in because it may remove useful
  signal outside that band. Short inputs and invalid cutoffs are rejected.
- `normalize_amplitude`: returns a new array with a default peak of 0.95;
  silence remains silent. Normalization also amplifies noise and is not denoising.
- `detect_ticks`: returns observed timestamps, consecutive intervals in seconds,
  an optional VPH estimate, and warnings in a `TickDetection`.
- `plot_waveform`: returns a figure with an amplitude-preserving min/max overview
  and detected tick markers, without showing or saving it.

The loader requires a regular `.wav` file with a valid, complete little-endian
RIFF/WAVE container and uncompressed PCM or floating-point data. It rejects
network and symlink/junction paths, compressed or disguised files, malformed/truncated data,
nonfinite samples, and decoded amplitudes outside [-1, 1]. Default limits are
64 MiB on disk, 60 seconds, 8–96 kHz, one or two channels, and 6 million decoded
samples across all channels. Header limits are checked before decoding a
bounded in-memory file snapshot. Callers can supply `AudioLimits` for ingestion;
the downstream processing functions retain the default sample/rate limits.
This reduces resource exposure but is not process isolation or a hard timeout.

Stereo is averaged to mono without resampling. Opposite-phase channels can
cancel; the detector then withholds an estimate if evidence is insufficient.
Processing functions accept nonempty, finite mono arrays and preserve input
arrays. No files are overwritten.

Tick detection centers the signal, builds a 3 ms RMS energy envelope, and uses
SciPy peak detection with a median/MAD noise threshold. A refractory period
merges nearby subimpacts and echoes. Defaults cover 14,400–43,200 VPH; callers
can configure the bounds through the Python API. Each tick **or** tock is one
vibration, so VPH is `3600 / beat_interval_seconds`, without an extra factor of
two and without rounding to standard caliber rates.

Reliability requires at least eight ticks spanning 1.5 seconds, at least 85%
of intervals within 12% of a period or its supported multiples, at least 60%
single-period intervals, 70% event coverage, and median timing deviation no
greater than 4% of a period. A median period supports occasional gaps
of up to four beats while keeping the original observed timestamps and count.
The estimator warns about possible missed ticks and full-scale samples. It
withholds VPH for insufficient, irregular, or out-of-range evidence. Synthetic
fixtures validate these behaviors; they do not establish real-watch accuracy.
Periodic background interference can resemble ticks, and regularly absent
alternating beats can resemble a slower watch. Reliability is a heuristic,
not a calibrated confidence score or caliber identification.

## Acoustic feature extraction (Phase 3)

```powershell
.\.venv\Scripts\python.exe -m caliber_id data/raw/watch.wav --features
.\.venv\Scripts\python.exe -m caliber_id data/raw/watch.wav --features --filter --plot
.\.venv\Scripts\python.exe -m caliber_id data/raw/watch.wav --features --tick-before-ms 15 --tick-after-ms 45 --mfcc-count 20
```

`--features` reuses the secure WAV loader, optional bandpass/normalization, and
tick detector. It displays recording-level numerical features and quality counts.
Missing measurements display as `unavailable`. With `--plot`, it shows a single
retained tick's waveform, spectrum, and spectrogram. A valid recording with no
usable ticks produces warnings and missing statistics; malformed inputs or
invalid configurations exit with status 2. Files are never automatically saved.

Use the same pipeline directly from Python:

```python
from caliber_id.features import FeatureConfig, extract_wav_features

result = extract_wav_features(
    "data/raw/watch.wav",
    config=FeatureConfig(before_seconds=0.010, after_seconds=0.040, n_mfcc=13),
    apply_filter=False,
    normalize=False,
)
names = result.feature_names
X = result.as_array()  # float64, shape (1, 93) with the default configuration
tick_rows = result.tick_features
rejections = result.segmentation.rejected
issues = [segment.issues for segment in result.segmentation.segments]
```

The pipeline contains no identity, caliber, watch identifier, or recording label
lookup. Keep external watch provenance separately for later group-based splits.
`segment_ticks`, `frequency_spectrum`, `extract_tick_features`, and
`aggregate_features` can also be called independently. Segmentation and input
validation reuse the existing audio implementation; `audio.py` is unchanged.

### Segments, quality, and resource bounds

Default windows contain 10 ms before and 40 ms after the detected peak. Durations
are rounded to sample counts without resampling. Configurable total window
lengths range from 5 to 250 ms. All segments retain their sample rate, original
timestamp, start sample, and quality flags.

- Incomplete windows are rejected by default. `FeatureConfig(boundary="pad")`
  retains fixed-size zero-padded windows with a quality flag for inspection.
- Out-of-recording timestamps and silent/constant windows are rejected with
  reasons. Invalid, unordered, duplicate, or nonfinite timestamp arrays raise
  validation errors.
- Padded windows, windows containing multiple detected ticks, full-scale samples,
  and globally unreliable tick detections are marked unreliable. Original
  full-scale samples stay flagged after filtering or normalization.
- Only reliable segments contribute to aggregates. Features for other retained
  windows remain available for inspection. Missing ticks are never synthesized.
- Processing allows at most 1000 timestamps and 6 million total segment samples.
  The existing loader and mono-array resource limits still apply. These are
  bounded local computations, not a hostile-file processing sandbox.

### Feature definitions and mathematical choices

For each segment, subtract its mean and apply a Hann window before computing
the real FFT. Let `P[k] = |FFT[k]|^2`, doubling interior positive-frequency bins
for one-sided spectral energy. Normalize `p[k] = P[k] / sum(P)` for spectral
descriptors. The FFT uses the next power of two at or above the window length,
with a minimum of 1024 points. Zero-padding interpolates frequency bins; true
frequency resolution is still limited by the recorded window duration.

| Feature | Implemented definition | Potential acoustic information |
| --- | --- | --- |
| Dominant frequency | Frequency of the largest power bin | Strongest resonance or impact component |
| Spectral centroid | `sum(f[k] * p[k])`, in Hz | Balance of low and high frequency energy |
| Spectral bandwidth | `sqrt(sum((f[k] - centroid)^2 * p[k]))`, in Hz | Spread of resonance and broadband impact energy |
| Spectral rolloff | First frequency containing 85% of cumulative power by default | Upper extent of substantial spectral energy |
| Spectral flatness | Geometric mean of power divided by its arithmetic mean | Tonal/ringing versus noise-like impact character |
| RMS | `sqrt(mean(x[n]^2))` on original, untapered samples | Signal amplitude; sensitive to gain and microphone placement |
| Zero-crossing rate | Sign changes of DC-centered samples divided by `N - 1` | Rapid oscillation/noisiness, also sensitive to background noise |
| MFCCs | Orthonormal DCT-II of log Mel-band power; 13 coefficients by default | Compact description of spectral shape |
| Envelope rise | Time from 10% to 90% of baseline-corrected peak envelope | Attack sharpness |
| Envelope decay | Time from 90% to 10% after the peak | Ring-down/damping characteristics |

The spectral moments and rolloff deliberately use **power** weights. This differs
from the magnitude-weighted centroid convention used by some libraries. Flatness
uses a `1e-20` floor on normalized power before taking logarithms. Silence has
undefined spectral features rather than fabricated zero-frequency measurements.

MFCCs use one whole-segment Hann-windowed power spectrum, divided by the Hann
window's squared sum. Librosa maps it to 40 Slaney-normalized Mel bands from
0 Hz to Nyquist, converts power to dB with reference 1, floor `1e-12`, and no
dynamic-range clipping, then applies DCT-II with orthonormal scaling and no
liftering. Coefficients are named `mfcc_00` through `mfcc_12` by default. No
per-tick gain normalization is applied. These choices are explicit and differ
from averaging MFCCs over overlapping STFT frames. See the official
[Mel spectrum](https://librosa.org/doc/0.11.0/generated/librosa.feature.melspectrogram.html)
and [MFCC](https://librosa.org/doc/0.11.0/generated/librosa.feature.mfcc.html)
definitions.

Envelope timings use a 0.5 ms smoothed RMS envelope, with the first 2 ms as a
baseline estimate. They require a peak at least five times that baseline,
resolved threshold crossings, and a quiet baseline without substantial earlier
or later re-excitation. Timing resolution is one sample plus smoothing bias.
Truncated decays and unresolved attacks are `NaN`; they are not extrapolated.
For an ideal exponential amplitude decay `A*exp(-t/tau)`, a 90–10% decay spans
`tau * ln(9)`. The reported measurement is a threshold duration, not a fitted
decay constant.

### Recording vectors and missing values

Schema version `1.0` has 22 tick columns by default: seven spectral/time-domain
descriptors, two envelope timings, and 13 MFCCs. Each gets `__mean`, `__std`
(population standard deviation, `ddof=0`), `__median`, and `__valid_count` across
reliable ticks. Five quality counts make **93 recording columns** in fixed order.
Changing `n_mfcc` changes dimensions explicitly: `5 + 4 * (9 + n_mfcc)`.

An unavailable measurement has `NaN` statistics and a valid count of zero.
Means and other statistics use finite measurements only. `as_array()` is shaped
for scikit-learn, but missing values require an estimator that supports them or
an explicit imputer. Fit future imputers and scalers on training watches only.
Do not replace missing measurements with unexplained zeros or treat quality
counts as evidence of caliber identity.

Retain schema version, feature names, sample rate, `FeatureConfig`, filtering and
normalization flags, data provenance, and dependency versions with future
feature datasets. Use identical settings and controlled recording conditions
for comparisons. The pipeline does not resample; Nyquist limits, microphone
response, case construction, mounting, noise, and gain affect the fingerprint.
These features may capture repeatable movement acoustics, but usefulness for
caliber identification must be established on held-out physical watches.

### Local feature plots and recording comparisons

```python
from matplotlib import pyplot as plt
from caliber_id.features import extract_wav_features, plot_tick, plot_feature_comparison

first = extract_wav_features("data/raw/first.wav")
second = extract_wav_features("data/raw/second.wav")

if first.segmentation.segments:
    tick_figure = plot_tick(first.segmentation.segments[0])
comparison = plot_feature_comparison(
    {"Recording A": first, "Recording B": second},
    feature="spectral_centroid_hz",
)
plt.show()
plt.close("all")
```

`plot_tick` shows waveform, relative power spectrum, and a Hann STFT spectrogram.
`plot_feature_comparison` shows one feature's mean and standard deviation in its
own units, annotating unavailable measurements. It accepts up to 20 recordings
with the same sample rate, schema, config, and preprocessing flags. Display names
do not enter the feature vectors. Plot functions return figures without showing,
saving, or sending them; callers own figure cleanup.

## Supervised training and evaluation (Phase 4)

Start with [the manifest template](docs/dataset-manifest.example.csv). Copy it to
`data/manifest.csv` and replace the illustrative row with your permitted local
recordings. The example names are placeholders and are not a usable dataset.
The entire `data/` content, including private manifests, is ignored by Git.

Required CSV columns are `recording_id`, `watch_id`, `caliber`, and `audio_path`.
Each `watch_id` denotes **one physical watch**, reused across all its sessions,
microphones, orientations, crops, and derived recordings. Watch and recording
IDs are compared without case distinctions. Caliber labels are trimmed,
case-sensitive strings; one watch cannot have contradictory labels. Optional
metadata columns include `microphone`, `recording_date`, `orientation`, and
`case_type`. Metadata and identities are retained for audit, never predictors.

`audio_path` must be relative to the manifest directory (or the explicit
`--audio-root`), for example `raw/watch_001_session_01.wav`. Absolute/network
paths, parent traversal, links/junctions, nonexistent paths, repeated paths,
duplicate recording IDs, and duplicate decoded mono audio are rejected. Exact
duplicates are detected across different container encodings/metadata too.
Declare known near duplicates or related crops with an optional `duplicate_group`
column; every member must belong to the same physical watch. Automatic discovery
of all near duplicates is not implemented. Provenance review must resolve uncertain
watch identity before evaluation; do not claim verified absence of leakage when
provenance is uncertain.

The loader extracts features using the existing audio and feature modules,
rejects recordings with no reliable ticks instead of silently dropping them,
and requires one sample rate across the dataset. Missing individual numerical
features are allowed. Limits include 2000 manifest rows and a 2 MiB manifest,
in addition to the existing per-audio resource limits. Extraction is local and
sequential; long datasets can still take substantial time.

```powershell
.\.venv\Scripts\python.exe -m caliber_id validate-dataset data/manifest.csv
.\.venv\Scripts\python.exe -m caliber_id train data/manifest.csv --algorithm random_forest --run-dir models/rf_run_001 --seed 42
.\.venv\Scripts\python.exe -m caliber_id train data/manifest.csv --algorithm svm --run-dir models/svm_run_001 --seed 42
```

Training/validation also accept `--filter`, `--normalize`, `--tick-before-ms`,
`--tick-after-ms`, and `--mfcc-count`. When using synthetic fixtures, pass
`--synthetic`; stored reports then say `synthetic_functionality_only`.
Other datasets are labeled `unverified_recordings`, not automatically certified
as real, representative, or suitable for a performance claim.

### Frozen watch splits and preprocessing

At least two calibers and **three independent physical watches per caliber**
are required with the default holdout fraction. The seeded holdout selects
`ceil(watches_in_class * test_fraction)` whole watches per caliber (at least one),
leaving at least two development watches per caliber. Defaults are seed 42 and
`--test-fraction 0.25`; larger fractions may require more watches. Every recording
from a held-out watch remains in the holdout. There is no recording-level random
split fallback.

Development CV uses `StratifiedGroupKFold` over unique watch units and maps the
watch assignments back to recordings. This balances caliber coverage by physical
watch rather than by a watch's recording count. It defaults to up to three folds,
limited by independent development watches per caliber; `--cv-folds` can explicitly
request 2–5. Every fold is checked for watch separation, complete partitioning,
and all-caliber coverage. Invalid or infeasible splits fail.

Random forest uses 100 trees, maximum depth 12, balanced subsample class weights,
one worker, and a fixed random seed. RBF SVC uses `C=1`, `gamma="scale"`, balanced
class weights, and a fixed seed. Its fitting budget is capped; convergence failure
is an error. These defaults are fixed before evaluation; no parameter search or
automatic selection between algorithms is performed.

Both use `SimpleImputer(strategy="median", keep_empty_features=True)` **inside**
the sklearn Pipeline. SVC additionally uses `StandardScaler` inside its Pipeline.
Each fold fits its own preprocessing on its fitting watches only. An entirely
missing training column is retained with sklearn's explicit zero placeholder;
this is a model-input convention, not a claimed acoustic measurement. Source
measurements and Phase 3 validity counts remain unchanged.

Use development CV to choose configurations and the algorithm. Train runs save
development CV reports, then fit the final pipeline on development watches only;
they do not compute the final holdout score or refit on holdout watches.
Freeze all choices before running:

```powershell
.\.venv\Scripts\python.exe -m caliber_id evaluate models/rf_run_001 data/manifest.csv --trusted-local --evaluation-dir models/rf_run_001/evaluation_001
```

Evaluation requires the exact original manifest, ordered recordings, audio
hashes, extracted values, sample rate, and extraction settings. It uses only the
saved holdout assignments. Each invocation requires a new evaluation directory
and records its run ID, time, test recording IDs, and protocol. Reusing the same
holdout does not create fresh evidence. If test scores guide development or
algorithm selection, obtain a fresh independent holdout for a final claim.

Reports include accuracy, balanced accuracy (mean class recall), per-class
precision/recall/F1/support, macro/weighted averages, a confusion matrix with
explicit label order, recording counts, unique-watch counts per split and
caliber, and a majority-class baseline chosen from **training labels only**.
Metrics weight recordings equally; multiple recordings from one watch remain
correlated. Many recordings from few watches do not supply many independent
evaluation units. Few holdout watches give unstable estimates and cannot establish
deployment performance; fold spread is descriptive, not a confidence interval.

### Reproducible private run artifacts

Runs require a new directory and never overwrite earlier runs. `split.json` and
`configuration.json` are written before any learned preprocessing or classifier
fit. Runs contain development fold assignments/scores, fixed hyperparameters,
seed, feature config/schema, sample rate, content/manifest/feature fingerprints,
class mapping, dependency/Python versions, OS/CPU information, source revision
and dirty status when available, package hashes, and a package source snapshot.
The source snapshot captures uncommitted application code; it contains no audio
or secret configuration. Preserve the repository/dependency records as well.

Successful runs contain `model.skops`, `model.json`, and `complete.json`.
Fitting/persistence failures produce `failed.json`; interrupted or partially
prepared directories without a completion marker are incomplete, not successful
experiments. Run metadata contains private watch provenance and should stay in
the ignored `models/` tree or another explicitly private local directory.

### Persistence and inference

Models use [skops serialization](https://scikit-learn.org/stable/model_persistence.html#skops-io),
with no pickle/joblib loading. Loading requires `--trusted-local` for a known
local run, rejects types outside the fixed code-reviewed allowlist, checks archive
size limits and an estimator SHA-256, and verifies the exact supported Pipeline,
class mapping, feature dimensions, extractor source hash, and recorded Python
and numerical-library versions. Changed environments require reproduction or
retraining. A checksum detects accidental corruption, not malicious replacement
of both model and metadata. This is not a general untrusted-artifact sandbox.
The allowlist includes `numpy.dtype` and `sklearn.tree._tree.Tree` state required
by these supported models. Skops deliberately flags tree state because malicious
child/feature indices can crash native inference. Basic forest-state checks are
performed, but do not load downloaded or otherwise untrusted models even with
skops; the local trust requirement is essential.

```powershell
.\.venv\Scripts\python.exe -m caliber_id predict models/rf_run_001 data/raw/new_watch.wav --trusted-local
.\.venv\Scripts\python.exe -m caliber_id predict models/rf_run_001 data/raw/new_watch.wav --trusted-local --probabilities
```

Python entry points include `dataset.load_dataset`, `training.train_model`,
`training.evaluate_model`, `model_io.load_model`, and `prediction.predict_wav`.
Prediction reuses saved extraction settings and the fitted Pipeline. Invalid or
silent audio, no reliable ticks, incompatible sample rates, and schema/config
mismatches are rejected. Optional random-forest class probabilities are explicitly
**uncalibrated estimates**, not validated confidence or authenticity probabilities.
SVC probabilities are disabled: its ordinary internal probability fitting would
not enforce the watch groups. No group-aware calibration is claimed.

Predictions are closed-set candidates among training calibers. Per-feature ranges
learned from development watches flag extrapolation or newly observed values;
missing measurements trigger imputation warnings. This simple diagnostic is not
a validated OOD detector: an unknown caliber can fall inside all ranges and still
receive a known label. Microphone, mounting, case, gain, quality counts, and
collection differences can confound predictions. Unknown-caliber recognition,
calibration, broad source robustness, and real-watch generalization require
separate evaluation. No output authenticates a watch or proves ownership,
condition, provenance, or monetary value. Synthetic metrics test functionality
only and must never be presented as real-world caliber classification results.

## Project structure

```text
.
|-- AGENTS.md                 # Engineering and experiment requirements
|-- docs/SECURITY.md          # Local security rules and future architecture
|-- pyproject.toml            # Packaging, dependencies, pytest, and Ruff
|-- requirements-dev.lock.txt # Resolved Windows/Python 3.12 dependency versions
|-- src/caliber_id/
|   |-- __init__.py
|   |-- audio.py              # WAV ingestion, preprocessing, ticks, and plots
|   |-- cli.py                # Local audio analysis command
|   |-- __main__.py           # python -m caliber_id entry point
|   |-- features.py           # Tick segments, acoustic features, aggregation, plots
|   |-- dataset.py            # CSV validation and recording feature datasets
|   |-- training.py           # Watch holdout, development CV, and supervised fit
|   |-- model_io.py           # Restricted trusted-local skops persistence
|   |-- ml_cli.py             # Dataset/train/evaluate/predict commands
|   `-- prediction.py         # Schema-checked local inference and warnings
|-- tests/test_import.py      # Installed-package import smoke tests
|-- tests/test_audio.py       # Synthetic audio, validation, and CLI tests
|-- tests/test_features.py    # Feature mathematics, quality, and pipeline tests
|-- tests/test_training.py    # Synthetic ML, leakage, artifact, and CLI tests
|-- data/raw/.gitkeep         # Private source recordings (contents ignored)
|-- data/processed/.gitkeep   # Generated data (contents ignored)
|-- models/.gitkeep           # Model artifacts (contents ignored)
`-- app/.gitkeep              # Reserved for a future local interface
```

## Planned capabilities and experiment discipline

- Establish real-watch performance across recording sources and case types.
- Evaluate unknown-caliber rejection and watch-aware probability calibration.
- Add an optional loopback-only Streamlit interface.

All recordings, segments, sessions, derived features, and augmentations from the
same physical watch must stay in one train/validation/test partition. Persist
watch identifiers and split manifests before training. Fit learned preprocessing
on training data only, use validation for model selection, and reserve test data
for the fixed evaluation protocol. Claims about unseen calibers require an
additional caliber-level holdout protocol.

Record source revision, dataset provenance and hashes, split manifests, seeds,
configuration, exact dependency versions, hardware, artifact checksums, and metric
definitions for each future experiment. Dependency ranges in `pyproject.toml`
are compatibility constraints, not a fully pinned environment. The checked-in
`requirements-dev.lock.txt` records the resolved Windows amd64 / Python 3.12.10
development dependencies; it is a version snapshot, not a hashed lockfile.
Capture updated resolved versions after intentional dependency changes:

```powershell
.\.venv\Scripts\python.exe -m pip freeze --exclude-editable > requirements-dev.lock.txt
```

Review that record for local paths or credentials before sharing it. To reproduce
a recorded environment, install its pinned dependencies before the editable
package using `pip install -r requirements-dev.lock.txt` followed by
`pip install --no-deps -e ".[dev]"` inside a Python 3.12 environment. Record the
operating system as binary dependencies can be platform-specific.

Never invent results or describe planned behavior as implemented. Predictions
must not be presented as proof of authenticity, ownership, condition, or value.

## Local security and privacy

Read [AGENTS.md](AGENTS.md) and [docs/SECURITY.md](docs/SECURITY.md) before making
changes. Their general engineering and security rules apply to acoustic data as
well as images. The audio ingestion limits above implement local validation;
the future-service security requirements remain design guidance.

Keep private recordings and generated artifacts in the ignored directories.
Audio may capture speech or background information: obtain permission, minimize
collection, and avoid exposing identifying metadata. Do not transmit recordings
or features to external services without explicit authorization. Only use
trusted model artifacts; untrusted executable serialization must not be loaded.

The project currently uses local files and the operating-system user boundary.
No database, authentication, external API integration, or cloud infrastructure
is included. Keep secrets out of source control and logs. The `.gitignore`
excludes local environments, credentials, audio, datasets, and models; it cannot
remove data that has already been committed.
