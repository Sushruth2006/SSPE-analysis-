# SSPE-Transformer: Multimodal Computational Neurology Suite

A deep learning and biophysical signal-processing suite for detecting Radermecker complexes, differentiating neurological mimics, and staging **Subacute Sclerosing Panencephalitis (SSPE)** from 19-channel 10–20 EEG recordings.

## Architecture Overview (v3: 14D FiLM / 4-Class)

All shared preprocessing, biophysical feature extraction, neural architecture, hardware runtime routing, differential staging, and storage live in **`sspe_core/`** so auto-labelling (`autolabel.py`), training (`train.py`), evaluation (`evalmetric.py`, `benchmark_neuro.py`), cohort inference (`compneuro.py`), and the clinical dashboard (`gendash.py`) share exact parity:

- **`sspe_core/config.py`**: Frozen configuration dataclasses (`SignalConfig`, `ModelConfig`, `InferenceConfig`, `StagingConfig`), 4-class label map (`SSPE=0`, `ARTIFACT=1`, `BACKGROUND=2`, `NON_SSPE_NEURO=3`), and canonical 14D `FEATURE_SCHEMA` (`FEATURE_SCHEMA_8D` + `spatial_generality`, `electrode_pop_ratio`, `frontal_eog_ratio`, `emg_hf_ratio`, `macro_periodicity_4_16s`, `fast_rhythmicity_05_35hz`).
- **`sspe_core/preprocessing.py`**: Case-insensitive EDF deduplication, BIDS `_events.tsv` normalization, 10–20 alias mapping (`T7->T3`, `T8->T4`, `P7->T5`, `P8->T6`), `raw.pick` selection, pre-LPF 30–70 Hz EMG RMS envelope extraction, Windows-safe MNE filtering/resampling (`n_jobs=1`), bounded spherical-spline interpolation (`0 < bads <= 4`), patient-grouped `StratifiedGroupKFold` manifest builder, and $O(N)$ block-max/min sieve.
- **`sspe_core/biophysics.py`**: Full-recording Morlet CWT (`tfr_array_morlet`, `n_jobs=1`) and recording-context summary precomputation (`precompute_recording_context_features`), batched 14D FiLM vector extraction (`extract_window_features_batch`), bounded discrete spectral entropy, FWHM burst width, reference-invariant **8-pair Double-Banana BSI**, Suppression Ratio, and the cross-patient commonality engine (polarity-aligned ERP template, Eigenburst PCA, Numba Sample Entropy, patient-pooled Tort PAC + comodulogram, **FOOOF-style aperiodic $1/f$ spectral decomposition**, and 171-pair Delta wPLI + NMF archetypes).
- **`sspe_core/autolabel.py` & `sspe_core/mimic_benchmarks.py`**: 4-stage neurophysiology auto-labeller (`harvest_edf_annotations` -> `detect_stage2_artifacts` -> 2-pass `detect_stage3_sspe` with mimic vetoes and `AMBIGUOUS_SKIP` isolation -> zero-contamination `generate_background_intervals`) plus disjoint biophysical mimic generators (CJD 1 Hz GPDs, 3 Hz Absence, focal seizures, electrode pops, EMG, eye blinks, burst-suppression).
- **`sspe_core/model.py` & `sspe_core/checkpoint.py`**: 4-class 14D `RadermeckerTransformer` (Multiscale 1D CNN + Sinusoidal Positional Encoding + `zscore`/`layernorm` FiLM conditioning + 3-layer Transformer Encoder + GRL adversarial patient discriminator), `FlattenedTransformer` (NPU/ONNX-safe static MHA), `FocalLoss`, and `weights_only=True`-safe `.pth` save/load with full backward compatibility for v2 and legacy 8D/3-class `sspe_transformer_weights.pth`.
- **`sspe_core/runtime.py`**: `InferenceEngine` with ordered OpenVINO routing (`GPU -> NPU -> CPU`), hash-cached single-file ONNX export (`npu_cache/`), `ov.AsyncInferQueue`, temperature-scaled calibrated softmax with optional class bias, polarity-agnostic TTA (`0.5 * (P(x) + P(-x))`), and PyTorch fallback.
- **`sspe_core/staging.py`**: NMS/stitching on `true_burst_time`, `verify_recording_sspe_differential` (`CONFIRMED_SSPE`, `POSSIBLE_ATYPICAL_SSPE`, `NON_SSPE_EPILEPTIFORM_MIMIC`, `ARTIFACT_DOMINATED`, `NORMAL_OR_NONSPECIFIC`), Periodicity Index (`100 - 120 * CoV`), 4-stage Jabbour clinical classification, BIC/silhouette-validated GMM clustering, sticky `GaussianHMM` Viterbi smoothing, and PaCMAP projection.
- **`sspe_core/storage.py`, `xai.py`, `stats.py`, `reporting.py`**: Per-patient `float32` sharded archives (`waveforms/<Patient_ID>.npz` + `index.parquet`), attention rollout + FiLM attribution + FitzHugh–Nagumo fitting, patient-level FDR/Cliff's delta statistics, and printable HTML/PDF clinical reports.

## Environment Setup (Windows 11 / VS Code PowerShell)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **Optional Intel XPU Acceleration:** PyTorch training defaults to `--device auto` (`CUDA -> XPU -> CPU`). On Intel Arc/Core Ultra GPUs with `intel-extension-for-pytorch` or PyTorch XPU builds installed, pass `--device xpu` to `train.py`.

## Key Workflows & Entry Points

- **4-Stage Auto-Labelling (`autolabel.py`):**
  ```powershell
  .\.venv\Scripts\python.exe autolabel.py --validate-against-human
  .\.venv\Scripts\python.exe autolabel.py --generate --workers 4
  ```
- **4-Class 14D Training, Warm-Start & Calibration (`train.py`):**
  ```powershell
  .\.venv\Scripts\python.exe train.py --out-weights sspe_transformer_v3.pth
  .\.venv\Scripts\python.exe train.py --warm-start sspe_transformer_v3.pth --epochs 5 --out-weights sspe_transformer_v3.pth
  .\.venv\Scripts\python.exe train.py --calibrate-only sspe_transformer_v3.pth --out-weights sspe_transformer_v3.pth
  ```
- **Clinical Evaluation & Differential Diagnosis Suite (`evalmetric.py`, `benchmark_neuro.py`, `scripts/benchmark_icu_mimics.py`, `scripts/benchmark_tuh_mimics.py`):**
  ```powershell
  .\.venv\Scripts\python.exe evalmetric.py --weights sspe_transformer_v3.pth
  .\.venv\Scripts\python.exe benchmark_neuro.py --weights sspe_transformer_v3.pth --out-json eval_results/benchmark_neuro_report.json
  .\.venv\Scripts\python.exe scripts\benchmark_icu_mimics.py --weights sspe_transformer_v3.pth
  .\.venv\Scripts\python.exe scripts\benchmark_tuh_mimics.py --weights sspe_transformer_v3.pth
  ```
- **Cohort Extraction with `--resume` & Differential Gating (`compneuro.py`):**
  ```powershell
  .\.venv\Scripts\python.exe compneuro.py --mode auto --data-dir data/test --weights sspe_transformer_v3.pth --out-dir . --device auto --auto-accept --resume
  .\.venv\Scripts\python.exe compneuro.py --mode single --data-dir data/benchmarks/siena_epilepsy/PN12-3.edf --weights sspe_transformer_v3.pth --out-dir eval_results/smoke_epilepsy --auto-accept
  ```
- **Interactive Clinical Dashboard, Documentation & Tests:**
  ```powershell
  .\.venv\Scripts\streamlit.exe run gendash.py
  .\.venv\Scripts\python.exe -m pytest -v tests/
  ```
  See [`docs/MASTER_TECHNICAL_AND_CLINICAL_GUIDE.md`](docs/MASTER_TECHNICAL_AND_CLINICAL_GUIDE.md) for the complete architecture, mathematical, and thesis-defense reference manual.
