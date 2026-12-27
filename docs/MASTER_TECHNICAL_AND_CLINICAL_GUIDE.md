# SSPE Computational Neurology Suite — Complete Master Documentation & Thesis/Publication Defense Handbook

> **Purpose of This Handbook:** This document is a complete, bottom-to-top technical, neurophysiological, mathematical, and clinical reference for the **SSPE Computational Neurology Suite (v3)**. Every architecture dimension, equation, threshold, design decision, scientific discovery, empirical benchmark, limitation, and hostile peer-review defense is documented verbatim from the verified codebase and audit logs—explained first in plain intuition, then in full mathematical and clinical rigor.

---

## Table of Contents

1. [Clinical Neurology Foundation: What Is SSPE & Why Build This Suite?](#part-1--clinical-neurology-foundation)
2. [End-to-End System Architecture & Codebase Map](#part-2--end-to-end-system-architecture--codebase-map)
3. [Signal Processing & Preprocessing Pipeline](#part-3--signal-processing--preprocessing-pipeline)
4. [The 14-Dimensional Biophysical Feature Engine & Reference-Invariant BSI](#part-4--the-14-dimensional-biophysical-feature-engine--reference-invariant-bsi)
5. [4-Stage Neurophysiology Auto-Labeller & Zero-Leakage Data Governance](#part-5--4-stage-neurophysiology-auto-labeller--zero-leakage-data-governance)
6. [Deep Learning Architecture: 14D Multi-Scale CNN + FiLM-Gated Transformer, Adversarial GRL & Calibration](#part-6--deep-learning-architecture-14d-multi-scale-cnn--film-gated-transformer-adversarial-grl--calibration)
7. [Recording-Level Differential Diagnosis Gate & Quantitative Clinical Staging](#part-7--recording-level-differential-diagnosis-gate--quantitative-clinical-staging)
8. [Cross-Patient Commonality Engine & Novel Neurophysiological Discoveries](#part-8--cross-patient-commonality-engine--novel-neurophysiological-discoveries)
9. [Explainable AI (XAI), Clinical Dashboard & Reproducibility Engineering](#part-9--explainable-ai-xai-clinical-dashboard--reproducibility-engineering)
10. [Complete Verified Empirical Results Ledger (Every Number Ready to Cite)](#part-10--complete-verified-empirical-results-ledger)
11. [Hostile Thesis Defense & IEEE/JNE Peer-Review Q&A Playbook](#part-11--hostile-thesis-defense--ieeejne-peer-review-qa-playbook)
12. [Verified Peer-Reviewed Literature & Benchmark Compendium](#part-12--verified-peer-reviewed-literature--benchmark-compendium)

---

## Part 1 — Clinical Neurology Foundation

### 1.1 What Is Subacute Sclerosing Panencephalitis (SSPE)?
**Subacute Sclerosing Panencephalitis (SSPE)** is a rare, relentlessly progressive, and almost universally fatal neurodegenerative disorder caused by a persistent, hypermutated (matrix-protein-defective) **measles virus** infection inside the central nervous system. Unlike acute measles encephalitis, SSPE typically emerges **6 to 10 years** (occasionally 2–20+ years) after a primary childhood measles infection—most commonly affecting children and adolescents between **5 and 15 years of age**, particularly in regions with historic immunization gaps.

Pathologically, the virus spreads trans-synaptically across cortical gray matter, subcortical nuclei (thalamus and basal ganglia), and deep cerebral white matter, provoking chronic neuroinflammation, progressive demyelination ("sclerosing"), synaptic loss, and cortical atrophy.

Clinically, diagnosis follows **Dyken's Criteria (Dyken, 1985)**, combining:
- **Clinical progression:** Subacute behavioral/cognitive decline followed by stereotypical periodic myoclonic jerks, extrapyramidal rigidity, and eventual akinetic mutism/vegetative state.
- **Laboratory confirmation:** Elevated cerebrospinal fluid (CSF) anti-measles IgG antibodies (CSF:serum index).
- **Electrophysiological hallmark:** Characteristic **periodic high-voltage slow-wave complexes on scalp EEG**—first described by **Joseph Radermecker (1949)** and formally characterized by **William Cobb (1966)**—known clinically as **Radermecker complexes**.

### 1.2 What Is a Radermecker Complex?
Imagine watching a calm 19-channel scalp EEG trace. Every **4 to 16 seconds**, almost like a slow metronome, a massive, bilaterally synchronous wave (`200–1,200 µV` peak-to-peak, lasting `0.5–3.0 s`) erupts simultaneously across the scalp (often peaking over central-midline `C3/Cz/C4` and frontocentral derivations), frequently time-locked 1:1 with a clinical myoclonic jerk, and then immediately drops back into a quiet or increasingly flat ("suppressed") inter-burst background.

**Four biophysical signatures define a true Radermecker complex:**
1. **Stereotypy:** Within a given patient, consecutive complexes look remarkably like carbon copies of one another (high cross-burst waveform correlation $R$).
2. **Macro-Periodicity (`4–16 s` IBI):** Complexes recur at slow, semi-regular inter-burst intervals (IBIs), distinct from faster rhythmic discharges (`0.5–3.5 Hz`).
3. **Bilateral Generalized Synchrony:** Unlike focal epileptic spikes restricted to one lobe or electrode pops isolated to one pin, Radermecker complexes engage both hemispheres broadly (`Spatial Generality`, `Double-Banana BSI`, `Delta PLV`).
4. **Delta-Dominant High-Voltage Morphology:** Energy concentrates heavily in the slow delta band (`1–4 Hz`, median `Relative_Delta_Ratio ≈ 0.95`), with progressive inter-burst background flattening as cortical tissue degenerates.

### 1.3 Clinical Disease Progression: Jabbour Stages I–IV (Jabbour et al., 1969)
Neurologists classify SSPE into four clinical stages:

| Jabbour Stage | Clinical Bedside Presentation | Classic EEG Trajectory |
|---|---|---|
| **Stage I (Early)** | Subtle behavioral shifts, declining school performance, irritability, mild personality changes | Background mildly slowed; periodic complexes sparse, irregular (`PI < 60`), or only emerging |
| **Stage II (Classic)** | Hallmark repetitive myoclonic jerks, ataxia, dyspraxia, progressive cognitive decline | Classic high-voltage (`>250 µV`), highly periodic (`PI ≥ 60–70`, `IBI 4–14 s`) Radermecker complexes on relatively preserved background (`SR < 40%`) |
| **Stage III (Severe)** | Rigidity, extrapyramidal signs, dysphagia, loss of ambulation, stupor/coma | Severe inter-burst cortical flattening (`Suppression Ratio > 40%`), lengthening/irregular IBIs, dropping burst amplitude, and **pronounced aperiodic $1/f$ spectral flattening** |
| **Stage IV (Terminal)** | Akinetic mutism, autonomic instability, vegetative state | Markedly attenuated ("burned-out") low-voltage EEG (`<25–60 µV`), severe suppression (`SR ≥ 75%`), loss of rhythmic periodicity |

### 1.4 Why Standard Visual EEG Review & Naive AI Fail (The Core Problem)
1. **The Differential Diagnosis Trap:** Many neurological emergencies mimic individual SSPE bursts inside an 8-second window:
   - **Creutzfeldt–Jakob Disease (CJD) GPDs (`~1 Hz`)**: Periodic generalized complexes, *but* repeating every `~1 s` instead of `4–16 s`.
   - **3 Hz Absence Epilepsy**: High-voltage bilaterally synchronous generalized discharges, *but* oscillating continuously at `3 Hz`.
   - **Focal/Generalized Seizures & LPDs**: High-amplitude rhythmic discharges, *but* lateralized or rapidly evolving in frequency (`0.5–3.5 Hz`).
   - **ICU Hypoxic-Ischemic Burst-Suppression / Encephalopathy**: High-voltage bursts separated by flat background, *but* polymorphic (lower burst-to-burst stereotypy) and/or ictal mimic patterns.
   - **Dementia Slowing (Alzheimer's / FTD) & Artifacts**: Frontal eye blinks (`EOG`), chewing/jaw muscle (`EMG`), head movement, and loose-electrode pops can easily fool amplitude-threshold detectors or pure-CNN classifiers.
2. **The Clinical Montage Confound:** Hospital archives contain mixed reference montages (e.g., plain referential `Fp1` vs. Average-Reference `Fp1-AR` or linked-ears). Naive pipelines extract severely biased synchrony (`BSI`, `PLV`) and amplitude biomarkers across montages.
3. **Lack of Quantitative Progression Biomarkers:** Traditional EEG reports are qualitative ("periodic complexes seen every ~6 s"). Neurologists lack scale-invariant, automated biomarkers that quantify cortical degeneration objectively without being confounded by skull thickness, amplifier gain, or reference choice.

**Our Mission:** Build a unified, clinically interpretable, hardware-accelerated deep learning + computational biophysics suite that (a) detects Radermecker complexes with research-grade precision, (b) rejects non-SSPE neurological disorders and artifacts at the recording level, (c) uncovers scale-invariant quantitative biomarkers of SSPE neurodegeneration, and (d) presents explainable evidence directly to neurologists.

---

## Part 2 — End-to-End System Architecture & Codebase Map

### 2.1 High-Level Pipeline Flow

```mermaid
flowchart TD
    A["Raw 19-Ch Clinical EEG (.edf)"] --> B["Unified Preprocessing (sspe_core/preprocessing.py)\n10-20 Map | Pre-LPF 30-70Hz EMG | 256Hz | 50Hz Notch\n0.5-30Hz Bandpass | Spline Interp (<=4) | Common Avg Ref"]
    B --> C["Recording-Wide Precomputation (sspe_core/biophysics.py)\nFull-Rec Morlet CWT (1-30Hz) + Prefix Sums\n16Hz Context Envelope: Macro (4-16s) & Fast (0.5-3.5Hz) ACF"]
    C --> D["O(N) Fast Block-Max/Min Sieve\n8.0s Windows (2048 samples), 0.25s Step (64 samples)"]
    D --> E["Batched 14D Physics + Robust IQR Window Norm\n8D Morphology/CWT + 6D Spatial/Artifact/Rhythmicity\nReference-Invariant Double-Banana BSI + SR"]
    E --> F["14D Multi-Scale CNN + FiLM-Gated Transformer (198,309 Params)\nMultiscale CNN (k=15,31,63) + FiLM + 3L Transformer\nOpenVINO (GPU->NPU->CPU) / Intel Arc XPU / CUDA"]
    F --> G["Calibrated Softmax (T*=1.1505) + Polarity TTA\nPAZ Ambiguity Flag [0.40, 0.60] + NMS (2.5s) & Stitch (3.0s)"]
    G --> H["Recording-Level Biophysical Differential Gate\nTop-24 Stereotypy R | SSPE Score vs Mimic Score\n5 Clinical Verdicts (CONFIRMED / ATYPICAL / MIMIC / ART / NORMAL)"]
    H --> I["Cross-Patient Commonality Engine (31,787 Bursts)\nCanonical Template | Eigenburst PCA | FOOOF 1/f Exponent\nPooled Tort PAC + Comodulogram | SampleEn | 171-Pair Delta wPLI NMF"]
    I --> J["Staging & Manifold Engine (sspe_core/staging.py)\nRobust MAD IBI CoV & PI | Jabbour Stage I-IV\nBIC/Silhouette GMM -> Sticky HMM Viterbi -> PaCMAP"]
    J --> K["6-Tab Streamlit Clinical Dashboard (gendash.py)\nXAI Attention Rollout + FiLM + FitzHugh-Nagumo ODE\nDirect EDF Upload | HTML/PDF Clinical Reports | IEEE/JNE Assets"]
```

### 2.2 Single-Source-of-Truth Module Architecture (`sspe_core/`)

A critical engineering achievement of this suite is **Zero Train–Inference Skew**: every script (`autolabel.py`, `train.py`, `evalmetric.py`, `benchmark_neuro.py`, `compneuro.py`, `gendash.py`) imports the exact same functions from `sspe_core/`:

| Module | Exact Responsibility | Key Functions / Classes |
|---|---|---|
| [config.py](../sspe_core/config.py) | Single source of truth for all schemas & constants | `SignalConfig` (`montage_mode="average"`), `ModelConfig`, `InferenceConfig`, `StagingConfig`, `FEATURE_SCHEMA_14D`, `STANDARD_10_20`, `CLASS_NAMES_4` |
| [preprocessing.py](../sspe_core/preprocessing.py) | EDF loading, BIDS parsing, CAR standardization, splits, sieve | `load_and_preprocess_edf`, `parse_bids_events`, `fast_block_max_sieve`, `build_patient_split_manifest` |
| [biophysics.py](../sspe_core/biophysics.py) | Morlet CWT, 14D FiLM physics, Double-Banana BSI, Cross-Patient Engine | `precompute_recording_cwt_summaries`, `precompute_recording_context_features`, `extract_window_features_batch`, `compute_aperiodic_1f_features`, `compute_tort_pac_with_surrogates`, `compute_pac_comodulogram`, `compute_delta_wpli_nmf`, `compute_sample_entropy_numba`, `compute_cross_patient_features` |
| [autolabel.py](../sspe_core/autolabel.py) | 4-stage neurophysiology-first auto-labeller | `AutoLabelConfig`, `harvest_edf_annotations`, `detect_stage2_artifacts`, `detect_stage3_sspe`, `generate_background_intervals` |
| [mimic_benchmarks.py](../sspe_core/mimic_benchmarks.py) | Disjoint train/test synthetic neurological mimic generators | `build_mimic_suite` (CJD 1 Hz GPDs, 3 Hz Absence, Focal Seizures, Burst Suppression, Electrode Pops, EMG, Eye Blinks) |
| [model.py](../sspe_core/model.py) | Neural architecture & ONNX/NPU flattening | `RadermeckerTransformer`, `MultiscaleCNNBlock`, `FiLMLayer`, `GradientReversalLayer`, `FlattenedTransformer`, `FocalLoss` |
| [checkpoint.py](../sspe_core/checkpoint.py) | Self-describing `.pth` serialization (`weights_only=True` safe) | `save_checkpoint`, `load_checkpoint` (stores weights, `model_config`, `signal_config`, `feature_schema`, `patient_map`, `calibration`, `metrics`) |
| [runtime.py](../sspe_core/runtime.py) | Hardware-accelerated batched inference | `InferenceEngine` (`OpenVINO GPU→NPU→CPU` hash-cached ONNX + `AsyncInferQueue`, Intel Arc `XPU`, CUDA, calibrated softmax, polarity TTA) |
| [staging.py](../sspe_core/staging.py) | NMS, Periodicity, Differential Gate, Jabbour, GMM/HMM/PaCMAP | `deduplicate_and_compute_ibi`, `compute_ibi_cov`, `compute_periodicity_index`, `verify_recording_sspe_differential`, `classify_jabbour_stage`, `fit_cohort_staging_models` |
| [xai.py](../sspe_core/xai.py) | Explainable AI & biophysical ODE fitting | `compute_attention_rollout_and_film`, `fit_fitzhugh_nagumo` |
| [stats.py](../sspe_core/stats.py) | Anti-pseudoreplication cohort statistics & LaTeX tables | `aggregate_patient_level`, `run_cohort_hypothesis_tests` (KW + Mann-Whitney + BH-FDR $q$ + Cliff's $\delta$), `build_differential_biomarker_atlas`, `export_latex_table1` |
| [storage.py](../sspe_core/storage.py) | Sharded per-patient waveform storage | `WaveformStore` (`waveforms/<Patient_ID>.npz` + `index.parquet`, float32, memory-safe streaming) |
| [reporting.py](../sspe_core/reporting.py) | Clinical printable report generator | Single-patient HTML/PDF report builder (Jabbour stage, confidence ring, biomarkers, ERSP, 3D topography) |

---

## Part 3 — Signal Processing & Preprocessing Pipeline

Every single EEG—whether from your hospital archive, PhysioNet Siena Epilepsy, OpenNeuro AD/FTD, RepOD Schizophrenia, EEGMAT, EEGMMIDB, or Helsinki Hospital ICU—passes through the exact same deterministic signal chain in [sspe_core/preprocessing.py](../sspe_core/preprocessing.py) (`load_and_preprocess_edf`):

### 3.1 Step-by-Step Signal Conditioning (and Why Order Matters)
1. **Case-Insensitive Path Deduplication & Channel Alias Standardization:**
   - Windows filesystems treat `SUB_7.EDF` and `sub_7.edf` identically; `deduplicate_edf_paths` prevents duplicate loading.
   - Hospital EEG amplifiers label channels inconsistently (`EEG Fp1-REF`, `Fp1-Av`, `FP1`, `T7`, `T8`, `P7`, `P8`). `clean_channel_name` strips prefixes/reference suffixes and maps modern 10–10 aliases (`T7→T3`, `T8→T4`, `P7→T5`, `P8→T6`) onto the exact canonical **19-channel International 10–20 order**:
     `[Fp1, Fp2, F7, F3, Fz, F4, F8, T3, C3, Cz, C4, T4, T5, P3, Pz, P4, T6, O1, O2]` (with `Cz` at index `9`).
   - Recordings missing essential midline/core channels (or having `>4` bad/missing channels) are safely rejected rather than fabricated (`8/375` hospital EDFs cleanly skipped for incomplete montages).
2. **Pre-LPF Wideband Muscle (`30–70 Hz`) EMG Envelope Extraction *(Critical Ordering Detail!)*:**
   - **Why BEFORE low-pass filtering?** Standard clinical EEG analysis low-passes at `30 Hz`, which wipes out high-frequency skeletal muscle (`EMG`) energy (`30–70 Hz`). If you check for EMG *after* low-passing at `30 Hz`, jaw clenching and myogenic artifacts become invisible!
   - Therefore, whenever the native sampling rate $f_s \ge 130\text{ Hz}$ (Nyquist $\ge 65\text{ Hz}$), we apply a 4th-order zero-phase Butterworth bandpass (`30–70 Hz`, `sosfiltfilt`) to the raw signal *first*, take the spatial median squared power across channels, smooth over `0.25 s`, and store the continuous RMS envelope `emg_hf_rms_uv`. This single engineering decision gives our auto-labeller and 14D FiLM feature `emg_hf_ratio` true wideband EMG rejection.
3. **Resampling to `256 Hz` & Clinical Filtering:**
   - Resampled cleanly to `fs = 256 Hz` (`n_jobs=1` for Windows stability).
   - **50 Hz Notch filter** (removes AC power-line hum) + **0.5–30.0 Hz zero-phase bandpass** (removes DC baseline drift below `0.5 Hz` and high-frequency EMG/aliasing above `30 Hz` without distorting waveform phase or peak timing!).
4. **Bounded Spherical-Spline Bad-Channel Interpolation (`0 < bads ≤ 4`):**
   - Channels that are flatlined ($\sigma < 10^{-6}\text{ µV}$), saturated/railed (`>2,000 µV`), or non-finite are flagged as bad and reconstructed using MNE's spherical-spline interpolation (`standard_1020` 3D coordinates)—strictly capped at **$\le 4$ bad channels** so the pipeline never hallucinates brain signals from a broken cap.
5. **Unified Common Average Reference (CAR, `montage_mode = "average"`):**
   - **Why this mattered massively:** Your institutional cohort originally contained two recording formats: `PLAIN` (`n = 253` subjects, non-AR referential) and `-AR` (`n = 67` subjects, already average-referenced). Before unifying to CAR, `PLAIN` vs `-AR` produced severe artificial montage bias across biomarkers (`BSI` Cliff's $\delta = +0.583$, `Delta PLV` $\delta = +0.453$, `Peak-to-Peak` $\delta = +0.238$, `SR` $\delta = -0.201$).
   - **Mathematical elegance of CAR:** For any recording originally referenced to an arbitrary electrode $R(t)$ (ear, mastoid, vertex, or already CAR), subtracting the instantaneous 19-channel spatial mean at every sample $t$:
     $$x_i^{\text{CAR}}(t) = (v_i(t) - R(t)) - \frac{1}{19}\sum_{j=1}^{19}(v_j(t) - R(t)) = v_i(t) - \bar{v}(t)$$
     **cancels $R(t)$ identically!** Applying CAR uniformly across *every* training, validation, test, and external clinical recording completely eliminated the `PLAIN` vs `-AR` montage confound across all 7 biomarkers ($p = 0.15\text{–}0.96$, all $|\delta| \le 0.113$).
6. **$O(N)$ Fast Block-Max/Min Sieve (`fast_block_max_sieve`):**
   - Scanning every 0.25 s step of an hour-long EEG through a Transformer would waste compute on completely flat quiet segments. Using NumPy's zero-copy `sliding_window_view`, the sieve identifies candidate `8.0 s` windows (`2,048` samples, `0.25 s` / `64`-sample step) where good channels exceed `amp_threshold_uv = 120 µV` (configurable; `75 µV` optional sensitive mode) peak-to-peak in linear $O(N)$ C-level time.
7. **Per-Window Robust IQR Waveform Normalization:**
   - Inside each `8.0 s` window (`19 × 2048`), each channel $c$ is centered and scaled using its robust median and interquartile range (IQR), floored at `10.0 µV`:
     $$\tilde{x}_c(t) = \frac{x_c(t) - \text{median}(x_c)}{\max(\text{IQR}(x_c),\, 10.0\text{ µV})}$$
   - **Why IQR instead of Z-score?** A giant `800 µV` Radermecker burst inflates standard deviation $\sigma$ dramatically, squashing the burst's own shape if z-scored. Median/IQR is anchored by the inter-burst background, preserving the true burst morphology cleanly! Meanwhile, the true absolute voltage in microvolts is preserved separately inside the 14D FiLM physics vector (`scaled_absolute_v`) so the network never loses amplitude awareness.

---

## Part 4 — The 14-Dimensional Biophysical Feature Engine & Reference-Invariant BSI

### 4.1 Why Combine Raw Waveforms with 14 Handcrafted Biophysical Features?
Deep 1D CNNs/Transformers excel at fine-grained multi-channel morphology inside an `8.0 s` window, **but** after per-window IQR normalization they lose (a) absolute microvolt scale, (b) recording-wide SNR context, and (c) macro-temporal periodicity over `±30 s` (`60 s` total context—much wider than an `8 s` window!). By computing **14 exact neurophysiological descriptors** and injecting them via **FiLM gating**, the neural network sees *both* the micro-morphology and the macro-biophysics simultaneously.

### 4.2 Recording-Wide Precomputation (`O(1)` Prefix-Sum Acceleration)
Before extracting any window features, two recording-wide summaries are precomputed **once per EDF** (avoiding redundant FFTs/CWTs on overlapping windows):
1. **Morlet Continuous Wavelet Transform (`precompute_recording_cwt_summaries`):**
   - Complex Morlet CWT across `1–30 Hz` (`1 Hz` steps) on `Cz` (instantaneous power `power_cz_full`), delta-band (`1–4 Hz`) phase-locking across hemispheres (`csum_plv` complex cumulative prefix sum), and fast-band (`13–30 Hz`) power cumulative prefix sum (`csum_fast`).
   - Using cumulative prefix sums (`csum[end] - csum[start]`), extracting exact window-level Delta PLV and peak-relative post-burst ERSP suppression drop takes **$O(1)$ time per window**!
2. **Macro/Fast Rhythmicity & Wideband EMG Context (`precompute_recording_context_features`):**
   - Computes a `16 Hz` 75th-percentile spatial amplitude envelope across good channels and runs a **Numba-JIT sliding autocorrelation peak detector** (`_sliding_acf_peak_numba`) at two neurophysiological timescales:
     - **Macro-periodicity (`±30 s` window, lags `3.5–18.0 s`):** High ONLY when periodic bursts repeat every `4–16 s` separated by deep quiet troughs (`SSPE` signature!).
     - **Fast rhythmicity (`±15 s` window, lags `0.25–2.50 s`, i.e., `0.4–4.0 Hz`):** High during **CJD 1 Hz GPDs, 3 Hz Absence, and continuous rhythmic ictal seizures**!

### 4.3 Complete Specification of All 14 FiLM Biophysical Features

| # | Feature Name | Mathematical Definition | Scale / FiLM Transform | Clinical & Differential Meaning |
|---:|---|---|---|---|
| **0** | `scaled_absolute_v` | $\max_{c \in \text{good}} (\max_t x_c - \min_t x_c) / 1000$ (in mV) | `log1p` + z-score | Restores absolute microvolt scale lost during IQR norm; true Radermecker complexes typically exceed `200–1000 µV` |
| **1** | `relative_amplitude` | $\text{P2P}_{\text{burst}} / \text{P2P}_{\text{global\_bg}}$ | `log1p` + z-score | Signal-to-noise prominence over the patient's own quiet background (scale-invariant across skull thickness/gain) |
| **2** | `delta_ratio` | $\frac{\sum_{f \in [1,4]} P_{Cz}(f, t_{\text{peak}})}{\sum_{f=1}^{30} P_{Cz}(f, t_{\text{peak}})}$ | z-score | Fraction of instantaneous Morlet CWT energy in delta (`1–4 Hz`); SSPE median `≈ 0.95` vs low for EMG/pops |
| **3** | `spec_entropy` | $-\frac{1}{\log_2 30}\sum_{f=1}^{30} p(f)\log_2 p(f) \in [0,1]$ | z-score | Spectral concentration at burst peak; narrowband slow-wave complexes have low entropy (`~0.35–0.41`), broadband noise approaches `1.0` |
| **4** | `burst_width_sec` | Contiguous FWHM of spatial abs-voltage envelope around $t_{\text{peak}}$ (sec) | z-score | Distinguishes slow `0.5–2.5 s` Radermecker complexes from ultra-brief `<0.15 s` spikes/pops or sustained `>5 s` seizure runs |
| **5** | `sharpness` | $\frac{\max_{c,t}|x_c(t+1)-x_c(t)|}{\max_t \text{env}(t)}$ | `log1p` + z-score | Peak slew-rate normalized by amplitude; catches sharp step-discontinuities (electrode pops) & interictal spikes |
| **6** | `cwt_delta_plv` | $\frac{1}{N_{\text{pairs}}}\sum \left|\frac{1}{W}\sum_{t=s}^{s+W} e^{i\Delta\phi_{\delta}(t)}\right|$ (Lachaux et al., 1999) | z-score | Inter-hemispheric delta-band phase locking over the `8 s` window; high during generalized thalamocortical synchronization |
| **7** | `cwt_suppression_db` | $10 \log_{10}\!\left(\frac{\bar{P}_{13\text{–}30\text{Hz}}[t_p+0.5,\, t_p+2.5]}{\bar{P}_{13\text{–}30\text{Hz}}[t_p-2.5,\, t_p-0.5]}\right)$ | z-score | Post-burst event-related desynchronization / attenuation (dB drop in fast activity immediately following a Radermecker complex) |
| **8** | `spatial_generality` | $\text{mean}_{c \in \text{good}}\!\left[\text{P2P}_c^{\text{core}} \ge 0.35 \cdot Q_{80}(\text{P2P}^{\text{core}})\right]$ | z-score | Fraction of scalp electrodes actively participating within `±1.5 s` of burst peak (`~1.0` for generalized SSPE; low for focal spikes/pops) |
| **9** | `electrode_pop_ratio` | $\ln\!\left(1 + \frac{\max_c \text{P2P}_c^{\text{core}}}{\text{median}_c \text{P2P}_c^{\text{core}}}\right)$ | z-score | Spikes when a single loose electrode explodes relative to the rest of the cap (`ELECT_POP` veto) |
| **10** | `frontal_eog_ratio` | $\ln\!\left(1 + \frac{\text{mean}(\text{P2P}_{Fp1,Fp2})}{\text{mean}(\text{P2P}_{P3,Pz,P4,O1,O2})}\right)$ | z-score | Anterior-to-posterior gradient; large during eye blinks (`EOG`) and vertical eye movements |
| **11** | `emg_hf_ratio` | $0.65 \cdot \frac{\text{EMG}_{30\text{–}70\text{Hz}}^2}{\text{EEG}^2 + \text{EMG}^2} + 0.35 \cdot \frac{P_{20\text{–}30\text{Hz}}}{P_{0.5\text{–}30\text{Hz}}}$ | z-score | Wideband myogenic muscle artifact indicator (uses pre-LPF `30–70 Hz` RMS fused with high-beta ratio) |
| **12** | `macro_periodicity_4_16s` | Sliding `±30 s` envelope ACF prominence at lags `3.5–18.0 s` | z-score | Signature macro-periodicity of SSPE Radermecker trains (`4–16 s` IBI) |
| **13** | `fast_rhythmicity_05_35hz` | Sliding `±15 s` envelope ACF prominence at lags `0.25–2.50 s` (`0.4–4 Hz`) | z-score | Signature fast-rhythmicity detector for **CJD 1 Hz GPDs, 3 Hz Absence, and rhythmic ictal seizures** |

### 4.4 The Reference-Invariant Double-Banana Bilateral Symmetry Index (`BSI`)
> [!IMPORTANT]
> **One of the best signal-processing discoveries you can explain in a thesis defense!**

Under a **Common Average Reference (CAR)**, the 19 channels satisfy the exact linear constraint $\sum_{i=1}^{19} x_i(t) = 0$ at every instant $t$. Therefore, if you naively compute Left-hemisphere mean $L(t) = \frac{1}{8}\sum_{i \in \text{Left}} x_i(t)$ and Right-hemisphere mean $R(t) = \frac{1}{8}\sum_{j \in \text{Right}} x_j(t)$:
$$8 L(t) + 8 R(t) + \big(Fz(t) + Cz(t) + Pz(t)\big) = 0 \implies L(t) \approx -R(t)$$
Even on **pure independent white noise**, `corr(L, R)` is algebraically forced to **`-0.73` to `-0.86`**! We caught this bug during our own audit (it showed `-0.859` on CAR SSPE recordings).

**Our Reference-Invariant Fix (Standard Clinical Longitudinal Bipolar "Double-Banana" BSI):**
Instead of correlating raw referential hemisphere averages, [sspe_core/biophysics.py](../sspe_core/biophysics.py) computes the mean Pearson correlation across the **8 canonical homologous longitudinal bipolar chains**:
- Parasagittal pairs: `(Fp1-F3 vs Fp2-F4)`, `(F3-C3 vs F4-C4)`, `(C3-P3 vs C4-P4)`, `(P3-O1 vs P4-O2)`
- Temporal pairs: `(Fp1-F7 vs Fp2-F8)`, `(F7-T3 vs F8-T4)`, `(T3-T5 vs T4-T6)`, `(T5-O1 vs T6-O2)`

Because $(x_a - R) - (x_b - R) = x_a - x_b$, **any common reference $R(t)$ (ear, mastoid, vertex, or CAR) cancels algebraically to exact floating-point zero**:
- CAR vs. original-montage difference: **`0.000000`**
- Independent white noise under CAR: **`-0.0024`** (true zero!)
- Unilateral focal LPD mimic: **`+0.0066`** (true asymmetry!)
- Real SSPE cohort median: **`+0.530` [IQR `0.401–0.642`]**, with `PLAIN` (`0.535`) vs `-AR` (`0.523`) completely invariant ($p = 0.55$, $\delta = +0.048$), and human ground-truth fidelity $\rho = 0.798$ ($p = 1.58 \times 10^{-8}$)!

### 4.5 Suppression Ratio (`SR`) & Background Index
Inside each `8 s` window over `good_mask` channels:
$$\text{SR} (\%) = 100 \times \frac{\sum_{c \in \text{good}} \sum_{t=1}^{2048} \mathbb{I}\!\left(|x_c(t)| < 15.0\text{ µV}\right)}{|\text{good}| \times 2048}, \qquad \text{Background Index} = 1 - \frac{\text{SR}}{100}$$
Note that `Background_Index` is strictly $1 - \text{SR}/100$, so we deliberately exclude `Background_Index` from GMM clustering distance metrics to avoid double-counting `SR`.

---

## Part 5 — 4-Stage Neurophysiology Auto-Labeller & Zero-Leakage Data Governance

### 5.1 Why Build a Neurophysiology Auto-Labeller?
Manually annotating thousands of hours of 19-channel EEG across `375` hospital recordings is prohibitive, yet training a deep Transformer on only `23` human-annotated training patients risks overfitting to a handful of morphologies. Our **4-stage deterministic neurophysiology auto-labeller** ([sspe_core/autolabel.py](../sspe_core/autolabel.py)) scales clean weak supervision across all `352` train/val patients **without ever touching the `12` held-out human-annotated test patients**:

1. **Stage 1 — Embedded Clinician EDF+ Annotation Harvester:** Parses native EDF+ technologist markers (`EYE BLINK`, `MOVEMENT`, `ELECT. ARTIFACT`, `PHOTIC`, `JERK`, `SLEEPING`, `AWAKE`). Myoclonic `JERK` markers act as clinical anchors (`-3.5 s` to `+1.5 s` search window) vetted by artifact/generality filters.
2. **Stage 2 — Pre-LPF Multi-Domain Artifact Scanner (`0.5 s` steps):** Flags `FLATLINE_SKIP`, `ELECT_POP` (pop ratio `> 3.5` & `≥ 90 µV`), `EMG_MUSCLE` (pre-LPF `30–70 Hz` RMS `> 3.5×` baseline & `≥ 10 µV`), `EYE_BLINK` (frontal/posterior ratio `> 2.8`, `Fp ≥ 65 µV`, `Fp1–Fp2` corr `≥ 0.65`), and `MOVEMENT_DRIFT`.
3. **Stage 3 — Patient-Adaptive 2-Pass Radermecker Complex Detector:**
   - **Pass 1:** Detects patient-adaptive envelope peaks (`prominence ≥ 2.0×`, `flank contrast ≥ 1.45×`, duration `0.25–6.0 s`, `spatial_generality ≥ 0.50`, `delta_ratio ≥ 0.65`, `BSI ≥ 0.12`, plus strict pop/EOG/EMG vetoes).
   - **Pass 2:** Centers & polarity-aligns all Pass-1 candidates, computes the patient's own 19-channel median template, requires template similarity `r ≥ 0.45`, vetoes fast/rhythmic mimics (`fast_rhythmicity ≥ 0.38` or 3 Hz absence spike-wave), and cleanly quarantines borderline bursts (`0.40 ≤ conf < 0.735`) as **`AMBIGUOUS_SKIP`** so noisy boundary labels never pollute training!
4. **Stage 4 — Zero-Contamination `BACKGROUND` Sampling:** Emits quiet segments (`≥ 3.0 s` duration, cleared by `±3.0 s` safety margin from ALL SSPE, `AMBIGUOUS_SKIP`, `JERK`, `NON_SSPE_NEURO`, and `ARTIFACT` events).

### 5.2 Strict Zero-Leakage Data Split & Multi-Cohort Inventory (`splits/autolabel_manifest_v4.json`)

> [!CAUTION]
> **Critical Integrity Catch Made During Our Own Audit:** Hashing raw EDF patient headers revealed **two unlabeled archive recordings (`sub_c_078`, `sub_c_196`)** that shared identical hospital patient headers with held-out human test patients! Our clean v4 split builder ([build_clean_v4_splits.py](../scripts/build_clean_v4_splits.py)) **automatically quarantined both sibling EDFs out of training**, reducing cross-split human/header overlap to **strictly `0`**.

| Dataset Partition | Source | Recordings | Unique Subjects / Role |
|---|---|---:|---|
| **Institutional SSPE Train/Val Pool** | Hospital Archive (`auto_labels_v4/` + `23` human TSVs) | `352` | Strictly disjoint 5-fold CV (`280` train / `72` val in Fold 0; `21,875` train & `5,625` val windows) |
| **Held-Out Human SSPE Test Set** | Neurologist-annotated BIDS TSVs (`test_patients_human`) | **`12`** | Untouched gold-standard SSPE test (`243` human-labeled windows); `2` shared-header siblings quarantined |
| **PhysioNet Siena Epilepsy** *(Detti et al., 2020)* | Public `512 Hz` clinical focal/generalized seizures | `10` (`6` tr / **`4`** test) | Real clinical epilepsy mimics (strict patient-disjoint split) |
| **OpenNeuro `ds004504` Dementia** *(Miltiadous et al., 2023)* | Public `500 Hz` 19-ch Nihon Kohden | `32` (`18` tr / **`14`** test) | **`6` Alzheimer's**, **`4` Frontotemporal Dementia (FTD)**, **`4` Elderly Controls** in test |
| **RepOD Schizophrenia/Controls** *(Olejarczyk & Jernajczyk, 2017)* | Public `250 Hz` 19-ch psychiatric clinic | `16` (`12` tr / **`4`** test) | **`2` Schizophrenia** + **`2` Clinical Controls** in test |
| **PhysioNet EEGMAT** *(Zyma et al., 2019)* | Public `500 Hz` 19-ch mental arithmetic | `24` (`16` tr / **`8`** test) | High-rate healthy active EEG controls |
| **PhysioNet EEGMMIDB** *(Schalk et al., 2004)* | Public `160 Hz` motor imagery | `34` (`21` tr / **`13`** test) | Low-rate (`160 Hz`) healthy controls (also tests resampling invariance) |
| **Disjoint Synthetic Mimic Suite** | [mimic_benchmarks.py](../sspe_core/mimic_benchmarks.py) | **`6`** test (disjoint seeds) | CJD `1 Hz` GPDs, `3 Hz` Absence, Focal Seizures, Polymorphic Burst-Suppression, Electrode Pops, EMG/EOG |
| **Helsinki Hospital ICU *(Zero-Shot Unseen)*** *(Stevenson et al., 2019)* | Zenodo `4940267` (`CC-BY-4.0`, `256 Hz` 19-ch) | **`16`** (`~17 hrs`, **0% seen in training**) | **`8` Severe HIE / Cerebral Edema / Burst-Suppression** + **`8` Meningitis / Sepsis / Stroke / Hemorrhage** (`4.1 hrs` 3/3 consensus ICU seizures) |
| **Temple University Hospital (TUH) *(Zero-Shot Unseen)*** *(Obeid & Picone, 2016; Harati et al., 2015; Shah et al., 2018; von Weltin et al., 2017)* | Credentialed NEDC DUA (`TUEV v2.0.1`, `TUSZ v2.0.6`, `TUSL v2.0.1`; AR & LE montages) | **`44`** unique waveforms (`12.5 hrs`, **0% seen in training**; `3` hidden TUEV eval duplicates removed via post-header SHA-256) | **`11` GPED**, **`10` PLED/SPSW**, **`13` Adult/Pediatric Seizures** (`ABSZ`/`TCSZ`/`GNSZ`/`FNSZ`/`CPSZ`), **`10` Diffuse Encephalopathy Slowing** |
| **Full Institutional Cohort Scan** | `compneuro.py --montage average` across `375` EDFs | **`324` kept** (`51` excluded) | **`320` unique de-identified IDs**, **`31,787` verified bursts**, **`35/35` human EDFs matched** |

---
## Part 6 — Deep Learning Architecture: 14D Multi-Scale CNN + FiLM-Gated Transformer, Adversarial GRL & Calibration

### 6.1 Exact Neural Architecture (`RadermeckerTransformer`, `198,309` Parameters)
Defined in [sspe_core/model.py](../sspe_core/model.py), the production `sspe_transformer_v3.pth` model is deliberately compact (**`198,309` total trainable parameters**, `< 1 MB` in FP32) to prevent overfitting across 280 training patients while running in real time on hospital laptops, Intel Arc XPU, or Intel OpenVINO NPU/GPU.

#### Tensor-by-Tensor Dataflow
1. **Input Tensors:**
   - Normalized 19-channel waveform: $\mathbf{X} \in \mathbb{R}^{B \times 19 \times 2048}$ (`8.0 s` at `256 Hz`)
   - 14D biophysical feature vector: $\mathbf{p} \in \mathbb{R}^{B \times 14}$
2. **Multiscale 1D CNN Front-End (`MultiscaleCNNBlock`):**
   - Processes $\mathbf{X}$ through **four parallel morphological receptive fields** (each producing $d_{\text{model}}/4 = 16$ channels):
     - **Branch 1 (`kernel=15`, `58.6 ms`):** Captures fast spikes, sharp transients, and electrode pops.
     - **Branch 2 (`kernel=31`, `121.1 ms`):** Captures epileptiform spike-and-wave complexes and intermediate slopes.
     - **Branch 3 (`kernel=63`, `246.1 ms`):** Captures broad high-voltage delta Radermecker slow waves.
     - **Branch 4 (`MaxPool(3) → Conv1d(1)`):** Preserves peak local envelope morphology.
   - Concatenates to `(B, 64, 2048)` → `1×1` pointwise projection → `BatchNorm1d(64)` → `ReLU` → **`MaxPool1d(kernel=8, stride=8)`**, compressing `2,048` raw samples into **`256` temporal tokens** (`31.25 ms` per token): $\mathbf{H}_0 \in \mathbb{R}^{B \times 256 \times 64}$.
3. **Sinusoidal Positional Encoding (`PositionalEncoding`, Vaswani et al., 2017):**
   - Adds deterministic sine/cosine temporal coordinates so self-attention knows exact relative timing (e.g., burst onset vs. post-burst suppression).
4. **14D Feature-wise Linear Modulation (`FiLMLayer`, Perez et al., 2018):**
   - **Plain-English intuition:** Think of FiLM as a soundboard mixing desk controlled by the 14 biophysical meters. Before the Transformer inspects the waveform tokens, FiLM scales and shifts each of the 64 feature channels based on absolute microvolts, macro-periodicity, fast rhythmicity, wideband EMG, and spatial generality.
   - **Exact Math (`norm_mode="zscore"`):** Heavy-tailed non-negative features at indices `(0, 1, 5)` (`scaled_absolute_v`, `relative_amplitude`, `sharpness`) undergo $u_j = \ln(1 + \max(p_j, 0))$. All 14 dimensions are then standardized using frozen training-set buffers (`phys_mean`, `phys_std`) stored inside the `.pth` checkpoint:
     $$\mathbf{z} = \frac{\mathbf{u} - \boldsymbol{\mu}_{\text{train}}}{\max(\boldsymbol{\sigma}_{\text{train}}, 10^{-6})}, \qquad \boldsymbol{\gamma} = \mathbf{W}_\gamma \mathbf{z} + \mathbf{b}_\gamma, \qquad \boldsymbol{\beta} = \mathbf{W}_\beta \mathbf{z} + \mathbf{b}_\beta$$
     $$\mathbf{H}_{\text{FiLM}} = \big(\mathbf{1} + \boldsymbol{\gamma}\big) \odot \mathbf{H}_0 + \boldsymbol{\beta}$$
     Weights $\mathbf{W}_\gamma, \mathbf{W}_\beta$ are initialized near zero ($\mathcal{N}(0, 0.01^2)$) so training starts smoothly as an identity map (`1 + 0 = 1`) and smoothly learns biophysical modulation!
   - **Why `"zscore"` beat `"layernorm"`:** LayerNorm normalizes *across the 14 features of a single sample*, erasing cross-sample absolute voltage differences! Train-fit z-scoring preserves absolute microvolt magnitude across patients.
5. **3-Layer Transformer Encoder (`d_model=64`, `nhead=4`, `dim_feedforward=256`, `dropout=0.2`):**
   - Multi-head self-attention relates every `31.25 ms` token to every other token across the full `8.0 s` window (capturing pre-burst quietness → sudden synchronized complex → post-burst attenuation).
   - Mean-pools over the 256 tokens to form a compact 64-dimensional clinical latent embedding $\mathbf{z}_{\text{lat}} \in \mathbb{R}^{B \times 64}$.
6. **Dual Output Heads & Adversarial Patient Gradient Reversal Layer (GRL, Ganin et al., 2016):**
   - **Clinical Classifier Head:** `Linear(64 → 64) → ReLU → Linear(64 → 4)` predicting logits over the 4 clinical classes: `0 = SSPE`, `1 = ARTIFACT`, `2 = BACKGROUND`, `3 = NON_SSPE_NEURO`.
   - **Adversarial Patient Discriminator Head:** `Linear(64 → 64) → ReLU → Linear(64 → 280)` (one logit per training patient), connected through a **Gradient Reversal Layer (GRL)**:
     $$\text{Forward: } \text{GRL}_\alpha(\mathbf{z}) = \mathbf{z}, \qquad \text{Backward: } \frac{\partial \mathcal{L}_{\text{pat}}}{\partial \mathbf{z}} \leftarrow -\alpha \frac{\partial \mathcal{L}_{\text{pat}}}{\partial \mathbf{z}}$$
   - **Plain-English intuition for GRL:** During training, the patient discriminator *tries its hardest* to guess WHICH patient an EEG window came from (based on electrode impedance, skull thickness, or background idiosyncrasies). Because the GRL flips the sign of the gradient flowing back into the encoder, the encoder is actively punished whenever its latent features leak patient identity! The total training objective is:
     $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{clinical}} + \lambda_{\text{pat}} \mathcal{L}_{\text{patient}} \quad (\lambda_{\text{pat}} = 0.05,\; \alpha \text{ ramped } 0 \to 0.20 \text{ after epoch 5})$$
   - **Empirical proof (Part 10):** Removing GRL dropped held-out unseen-patient SSPE sensitivity by **`-9.6` percentage points** (`92.2% → 82.6%`) and **more than doubled calibration error** (`ECE: 0.0437 → 0.1061`).

### 6.2 Training Recipe, Physics-Consistent Augmentation & Hard-Negative Mining ([train.py](../train.py))
- **Stratified Epoch Sampling (`StratifiedSSPEEpochSampler`):** Caps dominant SSPE positives at `1,400` per epoch while repeating rare human `BACKGROUND` and `NON_SSPE_NEURO` mimic windows (`extra_repeats=2`) so no class drowns out rare epilepsy/mimic negatives.
- **Class-Balanced Cross-Entropy (`label_smoothing=0.04`, clipped inverse-frequency weights `[0.65, 2.0]`) + AdamW (`lr=3e-4`, `weight_decay=1e-4`, 3-epoch linear warmup + cosine decay).**
- **Physics-Consistent GPU/XPU Batch Augmentation:** Every waveform augmentation updates affected FiLM physics scalars on the fly (e.g., random polarity flip preserves unsigned features; random amplitude gain updates `scaled_absolute_v`; channel dropout updates `spatial_generality`) plus light physics noise/dropout—preventing train-time waveform/FiLM contradiction!
- **2-Stage Hard-Negative Mining (`20` Stage-1 epochs + `2 × 6` Hard-Negative epochs):** After Stage 1, the model scans all training negatives; any `ARTIFACT`, `BACKGROUND`, or `NON_SSPE_NEURO` window scoring $P(\text{SSPE}) \ge 0.20$ gets `3×` oversampling weight in two `lr=1e-4` fine-tuning rounds. This sharpens the boundary against Siena seizures, FTD slowing, and eye blinks.

### 6.3 Post-Hoc Calibration, PAZ & Polarity-Inversion TTA
1. **Temperature Scaling (Guo et al., 2017):** Neural networks are notoriously overconfident. On the untouched patient-disjoint validation set, we optimize a single scalar temperature $T^* > 0$ minimizing negative log-likelihood (`L-BFGS`), preserving exact argmax rankings while aligning probabilities to real empirical frequencies:
   $$\hat{p}_k = \frac{\exp(\ell_k / T^*)}{\sum_{j=0}^{3} \exp(\ell_j / T^*)}, \qquad T^* = 1.1505 \text{ (in } \texttt{sspe\_transformer\_v3.pth}\text{)}$$
   On the 12 untouched held-out human SSPE test patients, this achieves **`ECE = 0.0693`** and **`Brier = 0.0871`** (`0.0542` / `0.0905` on the pre-audit `splits/heldout_eval_cache_v4_avg.npz` snapshot).
2. **Predictive Ambiguity Zone (`PAZ: [0.40, 0.60]`):** Any burst whose calibrated $P(\text{SSPE})$ falls inside `[0.40, 0.60]` is explicitly flagged (`PAZ_Warning = True`) in the CSV and Streamlit clinical dashboard so neurologists visually verify borderline events rather than blindly trusting a hard `0.50` cutoff.
3. **Polarity-Inversion Test-Time Augmentation (TTA):** Because dipole orientation on scalp EEG can invert depending on cortical sulcal geometry or montage polarity, every inference batch evaluates both $\mathbf{X}$ and $-\mathbf{X}$:
   $$\hat{\mathbf{p}}_{\text{TTA}} = \frac{1}{2}\Big(\text{softmax}\big(f(\mathbf{X}, \mathbf{p}) / T^*\big) + \text{softmax}\big(f(-\mathbf{X}, \mathbf{p}) / T^*\big)\Big)$$
4. **Hardware Runtime Routing (`FlattenedTransformer` + OpenVINO / Intel Arc XPU, [sspe_core/runtime.py](../sspe_core/runtime.py)):** PyTorch's fused `MultiheadAttention` produces dynamic graph ops that fail on Intel NPUs. `FlattenedTransformer` decomposes MHA into pure static matrix multiplications (`QKV` projection → transpose → scaled dot-product → softmax → `out_proj`), exports a hash-cached single-file ONNX graph (`npu_cache/`), and executes via `ov.AsyncInferQueue` across `GPU → NPU → CPU` (or direct PyTorch Intel Arc `XPU` / NVIDIA `CUDA`).

---

## Part 7 — Recording-Level Differential Diagnosis Gate & Quantitative Clinical Staging

### 7.1 Why Window-Level Classification Alone Is Insufficient
Suppose a 1-hour epilepsy or dementia EEG contains `14,000` overlapping `0.25 s` sliding windows. Even at an extraordinary **`99.8%` window specificity**, `0.2% × 14,000 = 28` isolated windows could randomly cross `0.50`—and a naive rule like *"≥3 detected bursts = SSPE"* drops recording-level accuracy from `100%` down to **`85.25%` (`52/61`, `81.63%` Non-SSPE specificity)**! Real clinical neurology NEVER diagnoses SSPE from 3 isolated waves—it integrates **recording-wide stereotypy, macro-periodicity, and absence of epileptic/rhythmic mimic trains**.

### 7.2 NMS Deduplication & Chronological Stitching (`deduplicate_and_compute_ibi`)
1. Candidate windows exceeding $P(\text{SSPE}) \ge 0.50$ are localized to their exact physical peak timestamp `true_burst_time_sec` (fixing duplicate-window `0.0 s` IBI artifacts).
2. **Confidence-ordered Non-Maximum Suppression (NMS):** Keeps the highest-confidence burst and suppresses neighbors within a `2.5 s` refractory radius.
3. **Chronological Stitching (`3.0 s`):** Merges any adjacent peaks within `≤ 3.0 s`, retaining the higher-confidence detection, then computes sequential inter-burst intervals $\text{IBI}_k = t_k - t_{k-1}$.

### 7.3 Recording-Level Biophysical Differential Gate (`verify_recording_sspe_differential`)
Operating across all NMS candidate bursts and all sliding-window probabilities in a recording:
1. **Top-24 Polarity-Aligned Waveform Stereotypy ($R \in [0, 1]$):**
   - Takes up to the top `24` highest-confidence candidates, centers each on its `Cz` peak (`±1.0 s` core = `512` samples), applies 2-pass polarity alignment, and computes the median pairwise Pearson correlation across all $\binom{m}{2}$ burst pairs on both `Cz` ($R_{Cz}$) and all 19 channels ($R_{\text{MC}}$):
     $$R_{\text{stereo}} = \text{clip}\!\left(0.5\, R_{Cz} + 0.5\, R_{\text{MC}},\; 0,\; 1\right)$$
   - True SSPE complexes are stereotyped (`median R = 0.376`, up to `0.887`), whereas polymorphic seizures, artifacts, and dementia slow waves have low $R$.
2. **Composite SSPE Score vs. Non-SSPE Mimic Score:**
   Let $M = \text{median}(\text{Macro}_{4\text{–}16\text{s}})$, $F = \text{median}(\text{Fast}_{0.5\text{–}3.5\text{Hz}})$, $\bar{p}_s = \text{mean}(P_{\text{SSPE}})$, and $b = \min(N_{\text{bursts}}/4, 1)$:
   $$\text{SSPE\_Score} = \text{clip}\!\Big(\big(0.35 R_{\text{stereo}} + 0.25 M + 0.25 \bar{p}_s + 0.15(1-F)\big)(0.4 + 0.6 b)\cdot\max(0,\, 1 - 0.65 F),\; 0,\; 1\Big)$$
   $$\text{Mimic\_Score} = \text{clip}\!\Big(0.45\, p_{\text{non}}^{\text{eff}} + 0.35\, F + 0.20\,(1 - R_{\text{stereo}}),\; 0,\; 1\Big)$$
   where $p_{\text{non}}^{\text{eff}}$ also catches localized **ictal non-SSPE clusters** (`≥6` windows predicted Class 3 with top-8 mean `≥ 0.65` or 16-window rolling mean `≥ 0.55`—crucial for catching a brief 40-second focal seizure inside a 1-hour Siena epilepsy EEG!).
3. **5 Clinical Verdicts:**
   - **`CONFIRMED_SSPE`:** $N \ge 3$, $R_{\text{stereo}} \ge 0.45$, $\text{SSPE\_Score} \ge 0.50$, and ($M \ge 0.25$ or $\bar{p}_s \ge 0.60$).
   - **`POSSIBLE_ATYPICAL_SSPE`:** Explicit clinician-review tier (`N ≥ 2`, moderate stereotypy `R ≥ 0.30` or sustained burst rate `≥ 2/min` without ictal mimic cluster, `SSPE_Score ≥ 0.35`).
   - **`NON_SSPE_EPILEPTIFORM_MIMIC`:** Triggered when `Mimic_Score ≥ 0.42` exceeds `SSPE_Score`, an ictal non-SSPE cluster dominates, or fast `0.5–3.5 Hz` rhythmicity dominates macro periodicity (`0` bursts kept).
   - **`ARTIFACT_DOMINATED`:** Dominant artifact probability/fraction (`0` bursts kept).
   - **`NORMAL_OR_NONSPECIFIC`:** Quiet/healthy or non-periodic EEG (`0` bursts kept).

### 7.4 Robust MAD Periodicity Index, Jabbour Staging & Unsupervised Manifold
1. **Outlier-Trimmed Gaussian-Calibrated MAD IBI Dispersion (`compute_ibi_cov`):**
   - Plain standard deviation ($\sigma / \mu$) explodes whenever a single missed burst creates one `2×` IBI gap! Our rolling 11-burst centered window trims isolated outliers outside `[0.50×, 1.75×]` of the rolling median (when $\ge 60\%$ remain inliers—otherwise falling back to untrimmed MAD on genuinely chaotic series so irregularity is never hidden) and computes Gaussian-calibrated MAD:
     $$\widehat{\text{CoV}}_{\text{IBI}} = \frac{1.4826 \cdot \text{median}\big(|\text{IBI}_i - \tilde{m}|\big)}{\tilde{m}}, \qquad \text{PI} = \text{clip}\!\left(100 - 120 \cdot \widehat{\text{CoV}}_{\text{IBI}},\; 0,\; 100\right)$$
   - This upgrade lifted human ground-truth PI correlation from $\rho = 0.370$ (bias `-5.99`) to **$\rho = 0.598$ (`bias = -0.57`, `7.7%` median relative error)**!
2. **Unified 4-Stage Jabbour Classification (`classify_jabbour_stage`):**
   - **Stage IV (Terminal):** `Amp < 25 µV` OR (`Amp < 60 µV` and [`SR ≥ 75%` or `PI < 15`]).
   - **Stage III (Severe):** `SR > 40%` OR `BG < 0.5` OR (`40 ≤ PI ≤ 70` and `Amp < 200 µV`).
   - **Stage II (Classic):** (`PI ≥ 70`, `IBI ∈ [3, 20] s`, `CoV < 0.25`, `Amp > 150 µV`) OR (`PI ≥ 60` and `Amp > 250 µV`).
   - **Stage I (Early):** Remaining early/irregular cases.
   - Also outputs transparent bounded `[0, 1]` rule-alignment weights across all 4 stages (no artificial confidence inflation).
3. **Unsupervised Disease Manifold (`fit_cohort_staging_models`):**
   - Fuses `17` standardized biophysical + cross-patient features (`log10` on heavy-tailed columns, winsorized `[P1, P99.5]`, `Background_Index` excluded, unbiased `PAC_Patient_Pooled_MI` used instead of noisy single-burst PAC) with 12-PC Transformer latent embeddings → **3-component Gaussian Mixture Model (GMM)** validated by BIC & Silhouette → deterministically rank-ordered (`Classic → Transitional → Burnout`) → smoothed chronologically per patient via a **Sticky GaussianHMM Viterbi decoder** (high diagonal self-transition prior preventing impossible 1-second stage flips) → projected to 2D via **PaCMAP** (Wang et al., 2021) for global + local topology preservation.

---

## Part 8 — Cross-Patient Commonality Engine & Novel Neurophysiological Discoveries

### 8.1 Streaming Cross-Patient Architecture (`31,787` Bursts, `320` Unique Subjects)
For large cohorts (`> 4,000` bursts), [sspe_core/biophysics.py](../sspe_core/biophysics.py) runs a **memory-bounded 2-pass streaming engine** that never blows up RAM:
- **Peak Centering without Circular Wrap-Around:** Aligns every burst to its `Cz` peak using direct slicing + edge padding (**never** `np.roll`, which would wrap post-burst suppression onto the pre-burst edge!).
- **Two-Pass Polarity Alignment (`align_burst_polarities`):** Anchors on the highest-energy `Cz` burst, flips inversely polarized dipoles so complexes reinforce rather than cancel out, computes the median template, and runs a second alignment pass against the median template.
- **Canonical Template & Eigenburst PCA:** Computes the 19-channel median **Universal Radermecker Complex** and top principal morphological modes (`Eigenburst PC1–PC4`), exported to `universal_sspe_grammar.npz`.

### 8.2 Every Cross-Patient Biomarker — Math, Pitfalls & What Survived Hostile Testing

#### Discovery 1 (Major Novel Finding): Scale- & Montage-Invariant FOOOF Aperiodic $1/f$ Spectral Flattening ($\chi$)
- **Intuition:** Every cortical EEG power spectrum $P(f)$ decays roughly as a power law $P(f) \propto 1 / f^\chi$, which forms a straight line with slope $-\chi$ on a $\log_{10} P$ vs. $\log_{10} f$ plot. Seminal neuroscience (**Gao et al., 2017, *NeuroImage***; **Donoghue et al., 2020, *Nature Neuroscience***) demonstrated that the **aperiodic $1/f$ exponent $\chi$ tracks cortical synaptic excitation-to-inhibition (E/I) balance**: steeper $\chi$ reflects stronger slow inhibitory/GABAergic synaptic dominance, whereas **flattening (lower $\chi$) reflects loss of synchronized inhibitory synaptic currents and increased asynchronous broadband/excitatory noise**.
- **Exact Method (`compute_aperiodic_1f_features`):** Computes Welch PSD (`nperseg=512`) on `Cz` inside the flat passband `2–26 Hz`, fits Pass-1 OLS $\log_{10} P(f) = b - \chi \log_{10} f$, masks positive narrowband oscillatory peaks exceeding $\text{median}(r) + 1.5 \cdot \text{MAD}(r)$ (FOOOF-style iterative floor masking), and refits $\chi$ on the true aperiodic floor. Crucially, because multiplying voltage by any constant $c$ only shifts the *intercept* $b \to b + 2\log_{10} c$, **$\chi$ is strictly 100% invariant to voltage scale and amplifier gain!**
- **Verified Finding Across $N = 320$ Unique SSPE Subjects:**
  - **Stage I (Early, $n=23$):** $\chi = 3.49$ [IQR `3.30–3.59`]
  - **Stage II (Classic, $n=190$):** $\chi = 3.47$ [IQR `3.05–3.73`]
  - **Stage III (Severe, $n=107$):** $\chi = 2.42$ [IQR `2.09–2.92`]
  - **Non-circular Jabbour Kruskal–Wallis:** **$H = 127.4$, $p = 2.16 \times 10^{-28}$, FDR $q = 1.01 \times 10^{-27}$**!
  - **Survives EVERY Hostile Control:**
    - vs. `Suppression Ratio` raw: $\rho = -0.696$ ($p = 1.1 \times 10^{-47}$)
    - Controlling for Burst Amplitude (`Peak_to_Peak_uV`): $\rho = -0.413$ ($p = 1.4 \times 10^{-14}$)
    - **Noise-floor stress test (restricted strictly to huge bursts $\ge 400\text{ µV}$, $n=239$):** $\rho = -0.361$ ($p = 9.2 \times 10^{-9}$) — proves $1/f$ flattening is NOT an amplifier thermal noise-floor artifact!
    - **Controlling for BOTH Amplitude AND pre-LPF `30–70 Hz` EMG:** $\rho = -0.244$ ($p = 9.8 \times 10^{-6}$) — proves $1/f$ flattening is NOT hidden jaw/scalp muscle contamination!
    - **Montage invariance (`PLAIN` vs `-AR`):** Null ($p = 0.101$, negligible effect).

#### Discovery 2 (Self-Correction & Refutation): Debunking Spurious Delta–Beta PAC & Oscillatory Beta Excess
> [!TIP]
> **Reviewers respect scientists who test and refute their own early hypotheses!**

Early single-burst `8 s` Tort Phase-Amplitude Coupling (`PAC_Modulation_Index`, `1–4 Hz` phase vs `13–30 Hz` amplitude, 18 phase bins, Tort et al., 2010) showed an apparent drop from Stage I (`0.0061`) to Stage III (`0.0036`). However, when we ran **4 synthetic physics nulls + FOOOF decomposition + pooled multi-frequency comodulograms** (`thesis_defense_cross_exam.py` Attack 3):
1. **Single-burst `8 s` windows contain only 8–24 delta cycles**, creating a positive finite-sample floor bias (`~0.003` even on pure smooth delta with ZERO beta!).
2. **FOOOF `Beta_Excess_Over_1f_dB`** (`13–26 Hz` power above the $1/f$ floor) is **completely flat (`+0.15 dB` median; Jabbour stage $p = 0.178$, null)**—there is NO narrowband oscillatory beta rhythm riding on Radermecker complexes!
3. **Patient-Pooled Unbiased `PAC_Patient_Pooled_MI`** drops to `0.0001–0.0003` and becomes **null vs. SR after controlling for burst amplitude + sharpness ($p = 0.97$)**, while the pooled comodulogram shows broadband harmonic coupling (`6 Hz × 28 Hz`, $Z = 13.54$) characteristic of non-sinusoidal sharp slow-wave morphology rather than independent nested beta oscillations.
- **Why this makes our paper bulletproof:** Instead of overclaiming spurious PAC, we mathematically separate **true aperiodic $1/f$ flattening** (which survives every control!) from **spurious short-window harmonic PAC** (which vanishes under FOOOF and pooled controls).

#### Discovery 3: Four Reproducible, Volume-Conduction-Resistant Delta wPLI Network Archetypes
- **Why wPLI instead of Coherence or PLV?** Standard coherence and PLV are inflated by instantaneous (`0°` / `180°` phase lag) **volume conduction** across the skull. The **Weighted Phase Lag Index (wPLI, Vinck et al., 2011)** weights only the *imaginary* part of the cross-spectrum $\Im\{S_{xy}\}$, which is mathematically zero for instantaneous volume-conducted sources:
  $$\text{wPLI}_{ij} = \frac{\left|\mathbb{E}\!\big[\Im\{Z_i(t) Z_j^*(t)\}\big]\right|}{\mathbb{E}\!\big[|\Im\{Z_i(t) Z_j^*(t)\}|\big]} \in [0, 1]$$
- Computed across all $\binom{19}{2} = 171$ electrode pairs in the delta band (`1–4 Hz`) per burst and factorized via **Non-Negative Matrix Factorization (`NMF`, `n_components=4`, `init="nndsvda"`)**, revealing **4 spatially distinct functional network hubs** (fronto-temporal, fronto-central, centro-posterior, temporo-occipital).
- **Hostile Validation Passed:**
  - **Patient split-half reproducibility:** Cosine similarity **`0.814–0.941`** across completely disjoint patient halves (`peak-to-median` sparsity `2.29–3.68×`).
  - **Surface Laplacian / Current Source Density (CSD) invariance:** Cosine similarity **`0.783–0.840`** comparing CAR wPLI against spherical-spline CSD wPLI—proving these 4 delta networks are genuine delayed cortico-cortical propagation patterns, not common-reference artifacts!

#### Discovery 4: Age-Dependent Cortical Suppression & $1/f$ Trajectory (`n = 114`, Ages `3–25 y`)
- Excluding 7 older/outlier recordings (`>25 y`), across strictly `3–25`-year-old SSPE patients ($n = 114$):
  - **Age vs. Inter-Burst Suppression Ratio (`SR`):** Raw $\rho = +0.498$ ($p = 1.7 \times 10^{-8}$); **survives controlling for burst amplitude** ($\rho = +0.387, p = 2.1 \times 10^{-5}$), as well as scale-invariant `Relative_Amplitude_SNR` ($\rho = +0.389, p = 7.5 \times 10^{-6}$) and `CWT_Suppression_dB` ($\rho = +0.268, p = 0.0025$).
  - **Age vs. Aperiodic $1/f$ Exponent ($\chi$):** Raw $\rho = -0.412$ ($p = 5.3 \times 10^{-6}$); controlling for Amplitude $\rho = -0.276$ ($p = 0.0029$); controlling for Amp + EMG $\rho = -0.175$ ($p = 0.062$ — honestly reported as borderline after EMG control, likely reflecting normal adolescent $1/f$ maturation combined with older-onset SSPE severity).
  - **Biological Sex:** Completely null across all biomarkers (`FDR q ≥ 0.14`).

#### Sample Entropy (`Sample_Entropy_Cz`, Richman & Moorman, 2000)
- Computed via Numba-JIT (`m = 2`, tolerance $r = 0.2 \cdot \sigma$) after anti-aliased decimation to `64 Hz` (`128` samples over the `2 s` core), rising monotonically from Stage I (`0.43`) → Stage II (`0.50`) → Stage III (`0.62`, $p < 0.001$)—consistent with loss of regular synchronized slow waves and increasing broadband irregularity in severe disease.

---

## Part 9 — Explainable AI (XAI), Clinical Dashboard & Reproducibility Engineering

### 9.1 Explainable AI (`sspe_core/xai.py`)
1. **3-Layer Transformer Attention Rollout (Abnar & Zuidema, 2020):**
   - Extracts raw attention matrices $\mathbf{A}^{(\ell)} \in \mathbb{R}^{4 \times 256 \times 256}$ across all 3 encoder layers, averages across the 4 heads, accounts for residual skip connections via $\tilde{\mathbf{A}}^{(\ell)} = 0.5\mathbf{I} + 0.5\bar{\mathbf{A}}^{(\ell)}$ (row-normalized), and multiplies recursively $\mathbf{R} = \tilde{\mathbf{A}}^{(3)}\tilde{\mathbf{A}}^{(2)}\tilde{\mathbf{A}}^{(1)}$.
   - Upsamples `8×` from `256` tokens back to `2,048` raw EEG samples (`[0, 1]` saliency) and overlays directly on the 19-channel raw EEG trace so neurologists can verify *which exact millisecond* drove the AI decision.
2. **FiLM Feature Attribution (`FiLMLayer.compute_attribution`):**
   - Quantifies each of the 14 biophysical features' contribution via $|\mathbf{z}_j| \cdot \big(\overline{|\mathbf{W}_{\gamma, :, j}|} + \overline{|\mathbf{W}_{\beta, :, j}|}\big)$ normalized to sum to `1.0`, displaying why a burst was accepted (e.g., high `macro_periodicity`, `delta_ratio`, `spatial_generality`) or rejected (e.g., high `fast_rhythmicity`, `frontal_eog_ratio`, `emg_hf_ratio`).
3. **FitzHugh–Nagumo (FHN) Neural-Mass Excitability Model (`fit_fitzhugh_nagumo`):**
   - Fits a canonical 2D excitable cortical neural-mass ODE (FitzHugh, 1961; Nagumo et al., 1962) with smooth Gaussian subcortical trigger $I_{\text{ext}}(t) = 1.5\exp\!\big(-\frac{(t - t_{\text{drive}})^2}{2(0.03)^2}\big)$ via `scipy.integrate.solve_ivp(..., method="RK45", max_step=0.01)` and bounded nonlinear least squares:
     $$\frac{dv}{dt} = 15\tau \left(v - \frac{v^3}{3} - w + I_{\text{ext}}(t)\right), \qquad \frac{dw}{dt} = 0.12\, w_{EI}\, (15\tau)\,(v + 0.7 - 0.8w)$$
   - Translates a patient's `Cz` Radermecker waveform into an interpretable biophysical **inhibitory recovery coupling parameter $w_{EI}$**, temporal scale $\tau$, $R^2$, and RMSE.

### 9.2 Interactive 6-Tab Streamlit Clinical Dashboard ([gendash.py](../gendash.py))
Verified via automated `Streamlit AppTest` (`0` exceptions, `38.0 s` end-to-end render):
- **Tab 1 — Cohort Overview & Latent Manifold:** PaCMAP 2D embedding with locked Okabe-Ito cluster colors (`Classic / Transitional / Burnout`), GMM vs. Sticky HMM comparison, longitudinal multi-visit patient trajectory arrows, and **Direct `.edf` Drag-and-Drop Live Inference** (runs full CAR preprocessing + `InferenceEngine` + Differential Gate live in the browser!).
- **Tab 2 — Burst Dynamics, ERSP & XAI:** Morlet CWT Event-Related Spectral Perturbation (ERSP), **Interactive Raw 19-Channel Burst Inspector + HITL Re-Labelling** (click any burst to inspect raw traces, Attention Rollout overlay, 14D FiLM attribution bar chart, FitzHugh–Nagumo ODE fit, and export clinician corrections directly to BIDS `_events.tsv`).
- **Tab 3 — 3D Topological Source Map & Connectivity:** 3D scalp dipole topography + 19-channel Delta wPLI network graph.
- **Tab 4 — Jabbour Clinical Staging & Confidence Ring:** Patient-level Jabbour stage card, transparent 4-stage rule-alignment ring, PAZ warning rate, and **One-Click Printable Clinical Summary Report Export (HTML/PDF)** via [sspe_core/reporting.py](../sspe_core/reporting.py).
- **Tab 5 — 3D Biophysical Decay Manifold & Radar:** 3D progression trajectory (`Amp × SR × IBI/1/f`) + multi-biomarker patient radar vs. cohort IQRs.
- **Tab 6 — Universal Viral Archetype & Research Discovery Atlas:** Canonical 19-ch Radermecker template (`universal_sspe_grammar.npz`), Eigenburst PCA, **FOOOF $1/f$ Log-Log PSD**, **Pooled Multi-Frequency Tort PAC Comodulogram**, 4 Delta wPLI network hubs, and anti-pseudoreplication Kruskal–Wallis / FDR statistical tables.

### 9.3 Software & Reproducibility Hygiene
- **Automated Verification Suite (`tests/`):** **`78 / 78` pytest unit & integration test cases passing** (`61` test functions across 10 test modules: `test_preprocessing`, `test_biophysics_parity`, `test_model_checkpoint`, `test_staging_nms`, `test_eval_metrics`, `test_cli_pipelines`, `test_v3_differential_autolabel`, `test_xai_stats_reporting`, `test_clinical_and_rater`, and `test_audit_regressions`), plus headless Streamlit `AppTest` on `gendash.py` (`0` exceptions), using deterministic synthetic 19-ch 256 Hz EEG fixtures.
- **Windows-First Stability:** `multiprocessing.freeze_support()`, `n_jobs=1` MNE filters, sharded `WaveformStore`, and `--resume` checkpointing in `compneuro.py`.
- **Self-Describing Checkpoints (`sspe_core/checkpoint.py`):** Every `.pth` file bundles `model_state_dict`, `model_config`, `signal_config`, `feature_schema`, `patient_map`, `calibration`, and `metrics` with `weights_only=True` safety.
- **Privacy & Blinding Safeguards:** `.gitignore` strictly blocks all `*.edf`, `data/`, `blind_rater_pack/`, `clinical_metadata/*.csv`, `.pth`, and `.npz` files; `link_clinical_metadata.py` enforces an automated **Zero-PII Column Guard**; `build_blind_rater_pack.py` re-exports canonical 19-channel EDFs with empty `Annotations`, dummy `meas_date` (`2000-01-01 00:00:00 UTC`), and scrubbed fixed ASCII header bytes `8..184`, with strict post-export verification of zero PII or annotation leaks.

---
## Part 10 — Complete Verified Empirical Results Ledger

Every metric below was executed reproducibly under unified Common Average Reference (`montage_mode="average"`), zero patient leakage (`0` cross-split human/header overlaps), and `sspe_transformer_v3.pth` (`198,309` parameters, $T^* = 1.1505$, `thr = 0.50`).

### 10.1 Controlled Ablation Study & Patient-Grouped 5-Fold Cross-Validation
Evaluated on untouched held-out cohorts (**`12` human SSPE + `49` external non-SSPE clinical EEGs**; [ablation_and_5fold_cv.json](../eval_results/ablation_and_5fold_cv.json), [Table2_Ablation_and_5FoldCV.tex](../paper_assets/Table2_Ablation_and_5FoldCV.tex)):

| Model / Variant | Val F1 | Held-Out SSPE PR-AUC | Held-Out SSPE ROC-AUC | SSPE Win. Sens. | 61-EEG Win. PR-AUC | 61-EEG Win. ROC-AUC | Non-SSPE Spec. (%) | SSPE ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 14D Physics-Only GBDT (Classical ML) | `0.793` | `0.785` | `0.632` | `83.8%` | `0.754` | `0.982` | `99.62%` | `0.1071` |
| 14D Physics-Only MLP | `0.865` | `0.781` | `0.639` | `94.6%` | `0.735` | `0.983` | `98.40%` | `0.1180` |
| Waveform-Only CNN+Transformer (No FiLM) | `0.786` | `0.940` | `0.895` | `77.8%` | `0.915` | `0.994` | `99.88%` | `0.1728` |
| CNN + FiLM-Transformer (No Adversarial GRL) | `0.850` | `0.940` | `0.904` | `82.6%` | `0.927` | `0.995` | `99.97%` | `0.1061` |
| Full CNN + FiLM-Transformer + GRL (No TTA) | `0.899` | `0.949` | `0.919` | `92.8%` | `0.936` | `0.996` | `99.77%` | `0.0437` |
| **Full CNN + FiLM-Transformer + GRL + TTA (Proposed)** | **`0.902`** | **`0.950`** | **`0.919`** | **`92.2%`** | **`0.937`** | **`0.996`** | `99.77%` | **`0.0542`** |
| **5-Fold Patient-Grouped CV (Mean ± SD)** | `0.804 ± 0.069` | **`0.946 ± 0.008`** | **`0.907 ± 0.010`** | `82.8% ± 5.7%` | `0.929 ± 0.013` | **`0.995 ± 0.001`** | **`99.90% ± 0.08%`** | `0.1135 ± 0.0382` |
| **5-Fold Probability Ensemble** | `--` | **`0.947`** | **`0.910`** | `83.8%` | `0.934` | **`0.995`** | **`99.92%`** | `0.1030` |

**Recording-Level Biophysical Differential Gate Ablation (`61` Untouched Clinical EEGs):**
- **Window-Only (`≥ 3` NMS Bursts, No Gate):** `100.0%` SSPE sensitivity (`12/12`), **`81.63%`** Non-SSPE specificity (`40/49`), **`85.25%` (`52/61`)** overall accuracy.
- **+ Biophysical Differential Gate (Proposed):** **`100.0%`** SSPE sensitivity (`12/12`), **`100.0%`** Non-SSPE specificity (`49/49`, **+18.4 pts**), **`100.0%` (`61/61`)** overall accuracy!

### 10.2 Multi-Cohort Differential Diagnosis Atlas (`61` Held-Out + `16` Helsinki ICU + `44` TUH Hospital = `121` Unique Clinical EEGs across 16 Cohorts)
Full reports: [benchmark_neuro_report.json](../eval_results/benchmark_neuro_report.json), [icu_mimics_report.json](../eval_results/icu_mimics_report.json), [tuh_mimics_report.json](../eval_results/tuh_mimics_report.json), [Table3_Differential_61EEG_Atlas.tex](../paper_assets/Table3_Differential_61EEG_Atlas.tex):

| Diagnostic Cohort | $N$ | SSPE vs. Non-SSPE Acc. (%) | `CONFIRMED_SSPE` Spec. | Med. SSPE Score | Med. Mimic Score | Med. Stereotypy $R$ | Mean Win. Spec. (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SSPE (Held-Out Human Test)** | 12 | **100.0%** | `--` | `0.571` | `0.142` | `0.381` | `--` |
| **Epilepsy (PhysioNet Siena)** | 4 | **100.0%** | 100% | `0.419` | `0.551` | `0.204` | `99.75%` |
| **Alzheimer's Disease (OpenNeuro `500 Hz`)** | 6 | **100.0%** | 100% | `0.061` | `0.187` | `0.000` | `100.00%` |
| **Frontotemporal Dementia (OpenNeuro `500 Hz`)** | 4 | **100.0%** | 100% | `0.154` | `0.200` | `0.061` | `98.44%` |
| **Elderly Controls (OpenNeuro `500 Hz`)** | 4 | **100.0%** | 100% | `0.069` | `0.168` | `0.000` | `100.00%` |
| **Schizophrenia (RepOD `250 Hz`)** | 2 | **100.0%** | 100% | `0.056` | `0.379` | `0.000` | `100.00%` |
| **Clinical Controls (RepOD `250 Hz`)** | 2 | **100.0%** | 100% | `0.066` | `0.352` | `0.000` | `100.00%` |
| **Healthy Controls (EEGMAT `500 Hz`)** | 8 | **100.0%** | 100% | `0.066` | `0.174` | `0.000` | `100.00%` |
| **Healthy Controls (EEGMMIDB `160 Hz`)** | 13 | **100.0%** | 100% | `0.063` | `0.182` | `0.000` | `100.00%` |
| **Neurological Mimics (6 Disjoint)** | 6 | **100.0%** | 100% | `0.054` | `0.589` | `0.000` | `100.00%` |
| **Locked 10-Cohort Suite Total** | **61** | **`100.0%` (`61/61`) binary; `95.1%` (`58/61`) exact 5-verdict** | **`100.0%` (`49/49`)** | **ROC-AUC `0.993`** | *[95% CI `0.976–1.000`]* | **Stereo $R$ AUC `0.990`** | **`99.85%`** |
| *Zero-Shot Real ICU: Severe HIE / Edema (Helsinki, `120 µV` sieve)* | 8 | `87.5%` (`7/8`) | **`100.0%` (`0/8` FP)** | `0.384` | `0.506` | `0.049` | `92.78%` |
| *Zero-Shot Real ICU: Meningitis / Sepsis / Stroke / Sz (`120 µV` sieve)* | 8 | `62.5%` (`5/8`) | **`100.0%` (`0/8` FP)** | `0.430` | `0.455` | `0.124` | `87.16%` |
| *Zero-Shot TUH TUEV: Generalized Periodic Discharges (`GPED`)* | 11 | **`100.0%` (`11/11`)** | **`100.0%` (`0/11` FP)** | `0.299` | `0.563` | `0.107` | `84.88%` |
| *Zero-Shot TUH TUEV: Lateralized Periodic / Spike-Wave (`PLED/SPSW`)* | 10 | **`100.0%` (`10/10`)** | **`100.0%` (`0/10` FP)** | `0.343` | `0.539` | `0.121` | `86.46%` |
| *Zero-Shot TUH TUSZ: Adult/Pediatric Seizures (`ABSZ/TCSZ/GNSZ/FNSZ`)* | 13 | `76.9%` (`10/13`) | **`100.0%` (`0/13` FP)** | `0.395` | `0.516` | `0.035` | `92.42%` |
| *Zero-Shot TUH TUSL: Diffuse Encephalopathy Slowing (AR + LE)* | 10 | `90.0%` (`9/10`) | **`100.0%` (`0/10` FP)** | `0.282` | `0.199` | `0.000` | `77.92%` |
| **Grand Total — 16 Cohorts, 7 International Centers (`~35+ hrs`)** | **121** | **`93.4%` (`113/121`)** | **`100.0%` (`109/109`)** | **Margin AUC `0.9862`** | **TUH AUC `0.9830` / ICU AUC `0.9531`** | `--` | `--` |

### 10.3 Human Ground-Truth Fidelity (`35/35` Human EDFs Matched; [data_reliability_audit.json](../eval_results/data_reliability_audit.json))

| Biomarker (AI-Extracted vs. Neurologist BIDS Ground Truth) | Matched $n$ | GT Median | AI Median | Bias (AI − GT) | Med. Rel. Err. | Spearman $\rho$ | $p$-value |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Suppression Ratio (`SR`, %)** | 34 | `21.33%` | `23.92%` | `+1.56%` | `10.3%` | **`0.951`** | $6.9 \times 10^{-18}$ |
| **Peak-to-Peak Amplitude (`µV`)** | 34 | `781.3` | `695.0` | `-10.3` | `3.8%` | **`0.936`** | $4.8 \times 10^{-16}$ |
| **Double-Banana `BSI`** | 34 | `0.551` | `0.542` | `-0.030` | `10.0%` | **`0.798`** | $1.6 \times 10^{-8}$ |
| **Relative Delta Ratio** | 34 | `0.949` | `0.953` | `+0.007` | `2.1%` | **`0.794`** | $2.1 \times 10^{-8}$ |
| **Spectral Entropy** | 34 | `0.406` | `0.354` | `-0.012` | `11.4%` | **`0.775`** | $7.2 \times 10^{-8}$ |
| **Post-Burst ERSP Drop (`dB`)** | 34 | `-2.09` | `-0.68` | `+0.43` | `51.4%` | **`0.664`** | $1.8 \times 10^{-5}$ |
| **Robust MAD Periodicity Index (`PI`, Active Span)** | 27 | `79.28` | `74.93` | `-0.57` | `7.7%` | **`0.598`** | $9.8 \times 10^{-4}$ |
| **Inter-Burst Interval (`IBI`, Active Span)** | 33 | `5.97 s` | `6.47 s` | `+0.14 s` | `6.7%` | **`0.596`** | $2.5 \times 10^{-4}$ |
| **CWT Delta PLV** | 34 | `0.265` | `0.252` | `-0.005` | `9.3%` | **`0.561`** | $5.5 \times 10^{-4}$ |

*(Note: On `CONFIRMED_SSPE` recordings, IBI correlation reaches $\rho = 0.909$, `MAE = 0.39 s`, bias `-0.01 s`.)*

### 10.4 Summary of All 7 Hostile Thesis-Defense Cross-Examination Attacks ([thesis_defense_cross_exam.json](../eval_results/thesis_defense_cross_exam.json))

| Hostile Attack | What Was Tested | Verified Verdict |
|---|---|---|
| **Attack 1 — Human Patient Leakage** | Cross-checked raw EDF header identity hashes across `352` train/val vs `12` test | **PASSED (`0` overlaps):** `sub_c_078` & `sub_c_196` cleanly quarantined |
| **Attack 2 — Name Collisions & Sex Coding** | Audited duplicate EDF groups (`20` groups: `3` verified same-human repeats, `17` ambiguous) & raw EDF+ sex tokens (`178 M, 21 F, 173 X`) | **PASSED:** Patient-level deduplication (`Base_Patient_ID`) prevents pseudoreplication; sex bias null (`q ≥ 0.14`) |
| **Attack 3 — PAC Physics & Harmonic Artifact** | 4 synthetic smooth/sharp nulls + FOOOF $1/f$ decomposition + pooled comodulogram | **SELF-CORRECTED & PASSED:** Refuted spurious short-window beta PAC; proved true scale-invariant FOOOF $1/f$ flattening ($H = 127.4, p = 2.16 \times 10^{-28}$) |
| **Attack 4 — Age Outliers & Missing-Age Bias** | Flagged `7` subjects `>25 y` (`25.1–60.2 y`), re-tested strictly on `3–25 y` ($n = 114$), tested missing-age bias | **PASSED:** Age vs. `SR` holds strongly ($\rho = +0.498$; ctrl Amp $\rho = +0.387, p = 2.1 \times 10^{-5}$) |
| **Attack 5 — "Clever Hans" `160 Hz` Resampling Shortcut** | Downsampled held-out `256 Hz` SSPE bursts to `160 Hz` (matching EEGMMIDB) and upsampled back to `256 Hz` | **PASSED:** `|ΔP(SSPE)| ≤ 0.0003` (`0.0000`–`0.0003`), `90–100%` recall retained—model is NOT using sampling-rate shortcuts! |
| **Attack 6 — Montage Confound & Volume Conduction** | `PLAIN` (`n=253`) vs `-AR` (`n=67`) across 7 biomarkers + CAR vs. Surface Laplacian (CSD) wPLI | **PASSED:** All 7 biomarkers null across montages ($p = 0.15\text{–}0.96$, $|\delta| \le 0.113$); CSD wPLI cosines `0.783–0.840` |
| **Attack 7 — Dropped Recordings Selection Bias** | Audited all `51` excluded recordings out of `375` EDFs | **PASSED (`0/35` human GT dropped):** `32` artifact-dominated, `8` incomplete 10–20 montage, `5` normal/nonspecific, `4` epileptiform mimic, `2` empty |

---

## Part 11 — Hostile Thesis Defense & IEEE/JNE Peer-Review Q&A Playbook

Study these **15 sharpest questions**—if you can answer all 15 cleanly, you will dominate any viva or IEEE TBME / JNE peer review:

1. **Q: Why didn't you just use XGBoost/GBDT on your 14 biophysical features instead of a Transformer?**
   - **A:** We ran the exact controlled ablation on the same Fold-0 split! `14D Physics-Only GBDT` collapsed to `0.632` held-out SSPE ROC-AUC (`32.9%` within-SSPE negative specificity) and `0.785` PR-AUC, whereas our `14D Multi-Scale CNN + FiLM-Gated Transformer` reached **`0.919` ROC-AUC (+28.7 pts)** (`0.922` post-hardening) and **`0.950` PR-AUC (+16.5 pts)**. Handcrafted summaries cannot capture the full 19-channel spatio-temporal morphology of Radermecker complexes vs. overlapping inter-burst slow waves and artifacts.

2. **Q: Conversely, why add 14D FiLM features if the CNN+Transformer sees the raw 19-channel waveform?**
   - **A:** Removing FiLM (`Waveform-Only CNN+Transformer`) dropped validation F1 by `-11.6 pts` (`0.902 → 0.786`), cut held-out SSPE sensitivity by `-14.4 pts` (`92.2% → 77.8%`), and tripled calibration error (`ECE: 0.0542 → 0.1728`). Because each `8 s` window is IQR-normalized to stabilize deep learning, the raw tensor loses absolute microvolt amplitude, wideband `30–70 Hz` EMG (removed by the `30 Hz` LPF), and `±30 s` macro-periodicity—precisely what 14D FiLM restores.

3. **Q: Did the Adversarial Patient Discriminator (GRL) actually help, or is it just theoretical decoration?**
   - **A:** Removing GRL (`lambda_pat=0`) on the exact same split reduced held-out unseen-patient SSPE sensitivity by **`-9.6 pts`** (`92.2% → 82.6%`), dropped Val F1 (`0.902 → 0.850`), and doubled calibration error (`ECE: 0.0437 → 0.1061`). GRL forces the encoder to ignore patient-specific impedance and background fingerprints, directly improving cross-patient generalization.

4. **Q: Your held-out human SSPE test set is `n = 12` patients. Isn't that small, and could any training patients be duplicates of those 12?**
   - **A:** Two defenses: (a) We hashed raw EDF patient headers across all `375` files, caught `2` unlabeled archive siblings (`sub_c_078`, `sub_c_196`) sharing headers with test patients, and quarantined them—proving **strictly `0` cross-split overlaps** (`Attack 1`). (b) To quantify variance beyond a single split, we executed **patient-grouped 5-fold cross-validation across all `352` train/val patients**, obtaining tight held-out PR-AUC (`0.946 ± 0.008`), ROC-AUC (`0.907 ± 0.010`), 61-EEG ROC-AUC (`0.995 ± 0.001`), and Non-SSPE specificity (`99.90% ± 0.08%`). We also transparently acknowledge single-center SSPE training as a limitation and built the blinded second-neurologist pack (`blind_rater_pack/`) to establish multi-rater $\kappa$.

5. **Q: Why did Folds 1–4 have slightly lower `Val F1` (`0.71–0.82`) than Fold 0 (`0.90`) at `thr = 0.50`?**
   - **A:** Threshold-independent discrimination across all 5 folds is virtually identical (`PR-AUC = 0.936–0.955`, SD `0.008`; Fold 2 actually beat Fold 0 at `0.9547` PR-AUC and `0.9959` 61-EEG ROC-AUC!). Folds 1–4 sat at a slightly more conservative operating point at fixed `thr = 0.50` (`99.89–99.97%` Non-SSPE specificity vs. `99.77%` on Fold 0), trading ~8% window sensitivity for even higher specificity while keeping identical ranking quality.

6. **Q: Why did you need a rule-based Recording-Level Differential Gate on top of your neural network?**
   - **A:** Ablating the gate on the 61 held-out EEGs dropped Non-SSPE specificity from **`100.0%` (`49/49`) to `81.63%` (`40/49`)** (`85.25%` overall). Even a `99.8%`-specific window classifier will occasionally fire on 3 isolated slow waves during a 1-hour epilepsy or dementia EEG. Clinical neurology diagnoses SSPE at the *recording* level via cross-burst stereotypy $R$, `4–16 s` macro-periodicity, and absence of ictal fast-rhythmic mimic clusters—which the differential gate encodes transparently with zero test-set overfitting.

7. **Q: Could your model be cheating via a "Clever Hans" shortcut—like noticing EEGMMIDB controls were originally recorded at `160 Hz` while SSPE was `256 Hz`?**
   - **A:** We directly tested this (`Attack 5`) by downsampling held-out `256 Hz` SSPE recordings to `160 Hz` and resampling back to `256 Hz` before inference. Median predicted probability shifted by **`≤ 0.0003`** (`0.9611 → 0.9610`, `0.9665 → 0.9666`), proving zero reliance on sampling-rate artifacts! Plus, our external test suite spans `160 Hz`, `250 Hz`, `256 Hz`, `500 Hz`, and `512 Hz` clinical hardware across 6 independent centers.

8. **Q: How did your model perform on real hospital ICU EEGs with GPEDs, burst-suppression, encephalopathy, and seizures?**
   - **A:** We evaluated our frozen model **100% zero-shot** (never trained on a single ICU, neonatal, or Temple University Hospital EEG) across **two independent hospital centers (`60` unseen recordings, `~30 continuous hours`)** at the production `120 µV` sieve:
     1. **Temple University Hospital (TUH, `44` waveform-deduplicated clinical EEGs, `12.5 hrs` across TUEV `v2.0.1`, TUSZ `v2.0.6`, TUSL `v2.0.1`; `3` hidden TUEV eval duplicates caught & removed via post-header SHA-256):** **`0 / 44` (`100.0%`) `CONFIRMED_SSPE` false alarms**, **`40 / 44` (`90.9%`)** rejected outright (`85.89%` mean window specificity, Differential Margin ROC-AUC = **`0.9830`** vs. held-out SSPE)—including **`11 / 11` (`100.0%`) on real hospital GPEDs** (the closest clinical mimic of SSPE!), **`10 / 10` (`100.0%`) on PLEDs/SPSW**, **`10 / 13` (`76.9%`, `92.42%` WinSpec) on adult/pediatric seizures** (incl. `98.0%` WinSpec / exact `NON_SSPE_EPILEPTIFORM_MIMIC` on a real 30-min human 3 Hz Absence seizure!), and **`9 / 10` (`90.0%`) on diffuse slowing**.
     2. **Helsinki University Hospital ICU (`16` NICU EEGs, `~17 hrs`, `4.1 hrs` 3-neurologist consensus seizures, severe HIE, cerebral edema, meningitis, sepsis, stroke):** **`0 / 16` (`100.0%`) `CONFIRMED_SSPE` false alarms**, **`12 / 16` (`75.0%`)** rejected outright (`87.5%` on Severe HIE / Cerebral Edema, `89.97%` mean WinSpec, Differential Margin ROC-AUC = **`0.9531`**).
     - Across **all `109` non-SSPE clinical EEGs (15 diagnostic cohorts across 7 centers)**, the system produced **`0 / 109` (`100.0%`) `CONFIRMED_SSPE` false alarms** (`113/121 = 93.4%` overall binary accuracy, 121-EEG Differential Margin ROC-AUC = **`0.9862`**), routing the 8 borderline ICU/seizure recordings strictly to clinician review (`POSSIBLE_ATYPICAL_SSPE`).

9. **Q: Isn't your FOOOF $1/f$ flattening discovery in Stage III SSPE just an artifact of smaller burst voltage hitting the amplifier noise floor—or hidden jaw muscle (`EMG`)?**
   - **A:** We ran both hostile controls explicitly! (1) Restricting strictly to giant bursts **$\ge 400\text{ µV}$** ($n = 239$, far above any microvolt noise floor) STILL preserved strong $1/f$ flattening vs. Suppression Ratio ($\rho = -0.361, p = 9.2 \times 10^{-9}$). (2) Controlling simultaneously for **both Burst Amplitude AND pre-LPF `30–70 Hz` EMG** STILL held ($\rho = -0.244, p = 9.8 \times 10^{-6}$). (3) Crucially, the $1/f$ exponent $\chi$ is mathematically scale-invariant and unaffected by `PLAIN` vs `-AR` montage ($p = 0.101$). Physiologically (Gao et al., 2017; Donoghue et al., 2020), progressive $1/f$ flattening reflects collapse of synchronized inhibitory synaptic currents and rising broadband cortical disorganization in advanced SSPE.

10. **Q: Why did you discard single-burst `PAC_Modulation_Index` from your headline claims?**
    - **A:** Because rigorous physics testing proved it was a finite-sample/sharp-waveform artifact! Synthetic pure delta waves with zero beta still yielded single-burst `MI ≈ 0.003`; FOOOF proved narrowband beta excess over the $1/f$ floor is flat (`+0.15 dB`, Jabbour $p = 0.18$); and unbiased patient-pooled `PAC_Patient_Pooled_MI` turned null vs. `SR` once controlled for burst sharpness and amplitude ($p = 0.97$). Catching and refuting that false lead strengthened our paper's credibility enormously.

11. **Q: Why did you replace standard Left-vs-Right `BSI` with Double-Banana Longitudinal Bipolar `BSI`?**
    - **A:** Under Common Average Reference ($\sum_{i=1}^{19} x_i = 0$), Left-mean and Right-mean are algebraically forced to be negatively correlated (`-0.73` to `-0.86` even on pure white noise!). Correlating the 8 homologous clinical longitudinal bipolar chains (`Fp1-F3` vs `Fp2-F4`, etc.) cancels any reference $R(t)$ identically (`0.000000` CAR-vs-original error), gives `~0.00` on white noise and focal LPDs, yields `+0.530` median on SSPE, eliminates montage bias ($p = 0.55$), and correlates strongly with human ground truth ($\rho = 0.798$).

12. **Q: Could your 4 Delta wPLI network archetypes just be scalp volume conduction or reference artifacts?**
    - **A:** No, for two independent reasons: (1) **wPLI** uses only the *imaginary* part of the cross-spectrum, which is mathematically zero for instantaneous zero-lag volume conduction (Vinck et al., 2011). (2) Recomputing the 4 NMF archetypes after applying a reference-free **Surface Laplacian / Current Source Density (CSD)** transform reproduced the CAR archetypes with cosine similarities **`0.783–0.840`**, and patient split-half reproducibility reached **`0.814–0.941`**.

13. **Q: On your dashboard, why did the raw IBI scatter plot look noisy across patients, and can IBI/PI still be trusted?**
    - **A:** Plotting all `320` patients' rolling IBIs simultaneously on one chart creates visual overlap—which is why individual patient curves and robust estimators matter. More importantly, replacing naive $\sigma/\mu$ with **two-sided outlier-trimmed Gaussian-calibrated MAD** (`1.4826 · MAD / median`) neutralized single missed-burst gaps, raising human ground-truth `PI` agreement from $\rho = 0.370$ (`bias -5.99`) to **$\rho = 0.598$ (`bias -0.57`)**, and achieving **$\rho = 0.909$ (`MAE = 0.39 s`)** for `IBI` on `CONFIRMED_SSPE` recordings.

14. **Q: Isn't correlating EEG biomarkers with Jabbour Stage circular because Jabbour Stage itself uses `Amp`, `SR`, and `PI`?**
    - **A:** Excellent point—and we handle it with 100% transparency! Features that do **NOT** enter the Jabbour rule (`Aperiodic_1f_Exponent`, `Sample_Entropy_Cz`, `Recording_Stereotypy_R`, `Double-Banana BSI`, `Delta wPLI`) are non-circular EEG tests, **and** we built **Upgrade B** (`clinical_metadata_template.csv` + `link_clinical_metadata.py`) specifically to validate every EEG biomarker against **independent bedside clinical Jabbour Stage, MRI white-matter grade, CSF anti-measles IgG, and mRS outcome**.

15. **Q: What are the honest limitations of the current system before clinical deployment?**
    - **A:** Four clear, transparent limitations: (1) SSPE training data come from a single institutional center (external multi-center SSPE validation is a priority next step); (2) held-out test ground truth currently reflects a single neurologist (our blinded `blind_rater_pack/` is ready to establish second-neurologist $\kappa$); (3) clinical outcome/MRI/CSF linkage awaits chart-review completion in `clinical_metadata.csv`; and (4) the model is explicitly positioned as a **clinical decision-support & screening aid** (with PAZ `[0.40, 0.60]` flags and `POSSIBLE_ATYPICAL_SSPE` review tier), never a standalone diagnostic replacement for Dyken's criteria and CSF measles serology—especially contraindicated in neonates where *tracé discontinu* mimics slow bursts.

---

## Part 12 — Verified Peer-Reviewed Literature & Benchmark Compendium

### Clinical Neurology & SSPE Foundations
- **Radermecker, J. (1949).** Aspects électroencéphalographiques dans un cas d'encéphalite subaiguë. *Acta Neurologica et Psychiatrica Belgica*, 49, 222–232. *(First description of periodic Radermecker complexes).*
- **Cobb, W. (1966).** The periodic events of subacute sclerosing leucoencephalitis. *Electroencephalography and Clinical Neurophysiology*, 21(3), 278–294. *(Classic electrophysiological characterization of periodicity and morphology).*
- **Jabbour, J. T., Garcia, J. H., Lemmi, H., Ragland, J., Duenas, D. A., & Sever, J. L. (1969).** Subacute sclerosing panencephalitis: A multidisciplinary study of eight cases. *JAMA*, 207(12), 2248–2254. *(Foundational clinical staging Stages I–IV).*
- **Dyken, P. R. (1985).** Subacute sclerosing panencephalitis: Current status. *Neurologic Clinics*, 3(1), 179–196. *(Standard clinical-EEG-CSF diagnostic criteria).*

### Computational Neuroscience & Quantitative EEG Signal Processing
- **Donoghue, T., Haller, M., Peterson, E. J., Varma, P., Sebastian, P., Gao, R., Noto, T., Lara, A. H., Wallis, J. D., Knight, R. T., Shestyuk, A., & Voytek, B. (2020).** Parameterizing neural power spectra into periodic and aperiodic components. *Nature Neuroscience*, 23(12), 1655–1665. *(FOOOF / SpecParam separating $1/f$ aperiodic slope from oscillatory peaks).*
- **Gao, R., Peterson, E. J., & Voytek, B. (2017).** Inferring synaptic excitation/inhibition balance from field potentials. *NeuroImage*, 158, 70–78. *(Physiological link between $1/f$ spectral slope $\chi$ and cortical E/I balance).*
- **Tort, A. B. L., Komorowski, R., Eichenbaum, H., & Kopell, N. (2010).** Measuring phase-amplitude coupling between neuronal oscillations of different frequencies. *Journal of Neurophysiology*, 104(2), 1195–1210. *(Kullback–Leibler Modulation Index & comodulograms).*
- **Vinck, M., Oostenveld, R., van Wingerden, M., Battaglia, F., & Pennartz, C. M. A. (2011).** An improved index of phase-synchronization for electrophysiological data in the presence of volume-conduction, noise and sample-size bias. *NeuroImage*, 55(4), 1548–1565. *(Weighted Phase Lag Index, wPLI).*
- **Lachaux, J.-P., Rodríguez, E., Martinerie, J., & Varela, F. J. (1999).** Measuring phase synchrony in brain signals. *Human Brain Mapping*, 8(4), 194–208. *(Phase-Locking Value, PLV).*
- **Richman, J. S., & Moorman, J. R. (2000).** Physiological time-series analysis using approximate entropy and sample entropy. *American Journal of Physiology – Heart and Circulatory Physiology*, 278(6), H2039–H2049. *(Sample Entropy).*
- **FitzHugh, R. (1961).** Impulses and physiological states in theoretical models of nerve membrane. *Biophysical Journal*, 1(6), 445–466; **Nagumo, J., Arimoto, S., & Yoshizawa, S. (1962).** An active pulse transmission line simulating nerve axon. *Proceedings of the IRE*, 50(10), 2061–2070. *(Neural-mass excitability ODE).*

### Deep Learning, Conditioning, Calibration, XAI & Clinical Reporting
- **Vaswani, A., et al. (2017).** Attention is all you need. *NeurIPS*, 30. *(Transformer encoder & sinusoidal positional encoding).*
- **Perez, E., Strub, F., de Vries, H., Dumoulin, V., & Courville, A. (2018).** FiLM: Visual reasoning with a general conditioning layer. *AAAI*, 32(1). *(Feature-wise Linear Modulation).*
- **Ganin, Y., Ustinova, E., Ajakan, H., Germain, P., Larochelle, H., Laviolette, F., Marchand, M., & Lempitsky, V. (2016).** Domain-adversarial training of neural networks. *Journal of Machine Learning Research*, 17(59), 1–35. *(Gradient Reversal Layer).*
- **Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017).** Focal loss for dense object detection. *ICCV*, 2980–2988. *(Focal Loss).*
- **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** On calibration of modern neural networks. *ICML (PMLR)*, 70, 1321–1330. *(Temperature scaling & Expected Calibration Error).*
- **Abnar, S., & Zuidema, W. (2020).** Quantifying attention flow in transformers. *ACL*, 4190–4197. *(Attention Rollout).*
- **Wang, Y., Huang, H., Rudin, C., & Shaposhnik, Y. (2021).** Understanding how dimension reduction tools work: An empirical approach to deciphering t-SNE, UMAP, TriMap, and PaCMAP. *JMLR*, 22(201), 1–73. *(PaCMAP).*
- **Benjamini, Y., & Hochberg, Y. (1995).** Controlling the false discovery rate. *JRSS-B*, 57(1), 289–300; **Cliff, N. (1993).** Dominance statistics: Ordinal analyses to answer ordinal questions. *Psychological Bulletin*, 114(3), 494–509. *(FDR $q$ & Cliff's $\delta$).*
- **Collins, G. S., et al. (2024).** TRIPOD+AI statement: Updated guidance for reporting clinical prediction models that use regression or machine learning methods. *The BMJ*, 385, e078378. *(Reporting standard).*

### External Clinical & Public Benchmark Datasets
- **Detti, P., Vatti, G., & Zabalo Manrique de Lara, G. (2020).** EEG synchronization analysis for seizure prediction. *Processes*, 8(7), 800. *(PhysioNet Siena Scalp EEG Database).*
- **Miltiadous, A., et al. (2023).** A dataset of scalp EEG recordings of Alzheimer's disease, frontotemporal dementia and healthy subjects from routine EEG. *Data*, 8(6), 95. *(OpenNeuro `ds004504`).*
- **Stevenson, N. J., Tapani, K., Lauronen, L., & Vanhatalo, S. (2019).** A dataset of neonatal EEG recordings with seizure annotations. *Scientific Data*, 6, 190039. *(Zenodo `4940267`, Helsinki University Hospital ICU, CC-BY-4.0).*
- **Obeid, I., & Picone, J. (2016).** The Temple University Hospital EEG Data Corpus. *Frontiers in Neuroscience*, 10, 196. *(TUH EEG Master Corpus).*
- **Harati, A., Golmohammadi, M., Lopez, S., Obeid, I., & Picone, J. (2015).** Improved EEG event classification using differential energy. *IEEE Signal Processing in Medicine and Biology Symposium (SPMB)*, 1–4. *(TUH EEG Events Corpus, TUEV `v2.0.1` — GPED/PLED/SPSW).*
- **Shah, V., von Weltin, E., Lopez, S., McHugh, J., Veloso, L., Golmohammadi, M., Obeid, I., & Picone, J. (2018).** The Temple University Hospital Seizure Detection Corpus. *Frontiers in Neuroinformatics*, 12, 83. *(TUH EEG Seizure Corpus, TUSZ `v2.0.6`).*
- **von Weltin, E., Ahsan, T., Shah, V., Jamshed, D., Golmohammadi, M., Obeid, I., & Picone, J. (2017).** Electroencephalographic slowing: A source of error in automatic seizure detection. *IEEE SPMB*, 1–5. *(TUH EEG Slowing Corpus, TUSL `v2.0.1`).*
- **Olejarczyk, E., & Jernajczyk, W. (2017).** Graph-based analysis of brain connectivity in schizophrenia. *PLoS ONE*, 12(11), e0188629. *(RepOD Schizophrenia/Controls).*
- **Zyma, I., et al. (2019).** Electroencephalograms during mental arithmetic task performance. *Data*, 4(1), 14. *(PhysioNet EEGMAT `500 Hz`).*
- **Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004).** BCI2000: A general-purpose BCI system. *IEEE TBME*, 51(6), 1034–1043. *(PhysioNet EEGMMIDB `160 Hz`).*
