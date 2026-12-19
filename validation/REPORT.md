# fixelMEG validation and benchmark report

Machine: 4-core x86-64 cloud container, no GPU. Native = Rust release build
(`target-cpu=native`). Browser = headless Chrome, WebAssembly with 4 threads + SIMD128.

## 1. Numerical agreement with reference implementations

| Component | Reference | Data | Result |
|---|---|---|---|
| FIF reader + calibration | MNE-Python 1.13.2 | sample_audvis_trunc_raw.fif | bit-identical channel data (rel. error < 1e-7) |
| FIR band-pass 1–40 Hz | `raw.filter(1, 40)` | same | max relative error 7e-8 |
| Sphere forward | `make_forward_solution(sphere)` | oct-4, 516 sources | rel. error 1.5e-7 |
| BEM forward (1-layer, 1280 tri) | `make_forward_solution(bem)` | same | rel. error 9.2e-8 |
| MNE / dSPM / sLORETA / eLORETA | `apply_inverse` (loose 0.2, depth 0.8) | evoked, sample | rel. error 6e-8 – 9e-8, r = 1.000000 (free and normal orientation) |
| coh, imCoh, PLV, PLI, wPLI, dwPLI² | MNE-Connectivity 0.9 `spectral_connectivity_epochs(mode='fourier')` | 60 epochs × 20 signals | max abs error ≤ 1.7e-16 |
| AEC, orthogonalized AEC | MNE-Connectivity `envelope_correlation` | same | max abs error ≤ 4.6e-9 |
| PDC / DTF / Granger | ground truth (simulated 3→4 coupling) | same | 3→4 = 0.53 / 0.53 / 0.49; 4→3 ≈ 0.007 / 0.007 / 0.000 |
| brainchop 18-class, CPU f32 | brainchop reference labels (`labels16`) | t1_crop | 99.996 % voxels, mean Dice 0.9993 |
| brainchop 18-class, CPU f16 (browser path) | same | same | 99.995 % voxels, mean Dice 0.9991 |
| brainchop 18-class, WebGPU (wgpu, Vulkan) | same | same | 99.995 % voxels, mean Dice 0.9991 |
| brainchop 104-class DK (mindsnap) | brainchop reference labels (`labels104`) | same | 99.958 % voxels, mean Dice 0.987 |
| Auto-coregistration | manual `sample_audvis_trunc-trans.fif` | MNE sample, dense head | 5.0 mm mean error on brain grid (MNE's own automatic ICP: 7.9 mm) |

Scripts: `val_fwd.py`, `val_inv.py`, `val_conn.py`, `dice.py`; native commands in `crates/fxcli`.

## 2. End-to-end, native (OpenNeuro ds000117 sub-01 run-01: 860 MB FIF, 395 channels, 491 s; 1 mm T1)

| Step | Time |
|---|---|
| Read FIF + apply SSP | 2.3 s |
| Band-pass 1–40 Hz (all 380 data channels, 3631 taps) | 3.2 s |
| FastICA 30 components (EOG comps found automatically) | 3.4 s |
| Epochs + evoked + noise covariance (189 epochs) | 0.5 s |
| brainchop mindsnap 104 classes (CPU) | 82 s |
| Anatomy: head, pial ×2, inner skull, 4667 sources, 5 atlases | 8.1 s |
| Coregistration | 0.4 s |
| BEM forward (2562-vertex inner skull, 306 channels) | 3.4 s |
| dSPM inverse (make + apply, 881 time points) | 1.4 s |
| wPLI, DK-68 / 120 / 451 regions | 0.35 / 0.53 / 2.5 s |

Face condition dSPM peak: left lateral occipital cortex at 134 ms.

## 3. In-browser (headless Chrome, 4 threads)

MNE sample (20 s) + ds000117 T1 (pipeline smoke test with mismatched subject):

| Step | Time |
|---|---|
| Load FIF | 0.24 s |
| Filter | 0.08 s |
| ICA (25 comps; EOG r = -0.94, ECG r = -0.90 flagged automatically) | 1.96 s |
| Epochs + evoked | 0.06 s |
| Conform MRI | 0.69 s |
| brainchop mindsnap 104 classes, CPU threads (f16) | 264 s |
| Anatomy | 14.6 s |
| Coregistration | 0.38 s |
| Forward + dSPM inverse | 5.8 s |
| wPLI DK-68 incl. label time courses + graph metrics | 0.24 s |

On machines with a WebGPU-capable GPU the segmentation runs through the wgpu
path instead of CPU threads.

## 4. Mixed source space, spectra and MNI atlases (December 2026)

| Check | Reference | Result |
|---|---|---|
| Mixed source space inverse (516 cortical oct-4 + 377 volume sources in aseg structures, 7 mm grid) | MNE `setup_volume_source_space(volume_label=…)` + `make_inverse_operator(loose={surface: 0.2, volume: 1.0})` + `apply_inverse` | rel. error MNE 6.9e-8, dSPM 6.4e-8, sLORETA 6.7e-8, eLORETA 6.0e-8; r = 1.0000000 (`val_mixed.py`) |
| Cortical-only inverse after the change | `val_inv.py` (unchanged reference) | rel. error 6.1e-8 – 8.8e-8, all methods and orientations |
| Source band power (band-limited sensor CSD) | integral of the Welch PSD of the same source | max rel. difference 4.7e-8 (cortical) / 5.2e-8 (mixed) over sampled sources |
| Band CSD unit test | Welch PSD of a random linear combination | rel. error < 1e-5 (`cargo test band_csd_matches_welch`) |
| MNI registration, MNE sample subject | 96 brainchop label centroids vs MNI152NLin2009cAsym aparc+aseg | weighted affine RMS 3.0 mm; affine + RBF warp RMS 1.6 mm; leave-one-out 2.7 mm |

Native timings on the MNE sample subject (5 mm spacing, 5273 cortical + 1685 volume sources): anatomy with
19 deep meshes 8.6 s; MNI registration < 0.1 s; sampling a cortical MNI atlas 0.8–1.4 s, a subcortical or
cerebellar atlas ~50 ms; region PSD for 219 regions (Schaefer 200 + deep) 0.32 s; source band-power map
0.8 s (cortical) / 1.4 s (mixed); wPLI on DK + 19 deep structures (87 regions) 5.4 s including the mixed inverse.

## 5. Brain-state HMM (TDE-HMM / AE-HMM)

`val_hmm.py` (results in `val_hmm.json`), run against `fxcli hmm`. osl-dynamic itself could not be installed in the validation
environment (no wheel for this Python), so each part is checked against the reference implementation of the same algorithm:

| Component | Reference | Result (max relative error) |
|---|---|---|
| Baum–Welch EM, zero-mean full-covariance states (TDE-HMM), 15 iterations | hmmlearn 0.3.3 `GaussianHMM` (scaling) | log-likelihood history 8e-13, transition matrix 2e-12, covariances 2e-12, state probabilities 1.6e-10 abs, Viterbi path identical |
| Baum–Welch EM, learned means (AE-HMM) | same | log-likelihood 3e-15, means 6e-16, covariances 8e-15, Viterbi identical |
| Time-delay embedding + PCA + standardisation | NumPy port of osl-dynamic `time_embed` / `pca` | embedded data identical, PCA scores 9e-13 |
| Fractional occupancy, lifetimes, intervals, switching rate | NumPy port of `osl_dynamic.analysis.modes` | ≤ 7e-16 |
| DPSS tapers (N=500, NW=4, 7 tapers) | `scipy.signal.windows.dpss` | 9e-12 |
| State multitaper spectra / coherence (α = 1) | direct SciPy multitaper | PSD 1e-12, coherence 2e-13 |
| Symmetric orthogonalisation (leakage correction) | SVD formula (Colclough 2015) | 8e-8 (f32 data) |
| WebGPU fitter vs CPU fitter (T=20 000, D=40, K=6, 12 EM iterations) | `fxcli hmmgpu` on Vulkan (lavapipe) | log-likelihood 1e-7, state probabilities 6e-6 abs, covariances 2e-6 abs (f32 GPU arithmetic) |
| State recovery on simulated data (K=4, D=6, T=20 000) | ground truth | > 95 % of samples assigned to the right state (unit test) |

Browser: sensor-space TDE-HMM on the 20 s MNE sample (203 gradiometers → 40 PCs → 15 lags → 80 PCs, 150 Hz, K=5):
data preparation 0.5 s, fit 14 s on WebGPU (SwiftShader software adapter in headless Chrome; a hardware GPU is much faster).

## 6. EEG

| Component | Script | Reference | Result |
|---|---|---|---|
| EDF, BDF (incl. mixed sampling rates and the BioSemi `Status` channel), BrainVision (INT_16, IEEE_FLOAT_32, nV export), EEGLAB `.set` + `.fdt` — 7 files from mne-testing-data | `val_eegio.py` | `mne.io.read_raw_*` | data ≤ 1.2e-7 relative per channel, sample counts and events identical |
| 3-layer BEM EEG forward (linear collocation, isolated-problem approach), MNE sample 1280-vertex BEM, 60 electrodes, oct-4 sources | `val_eegfwd.py` | `mne.make_forward_solution` | 8.3e-5 relative after average reference, per-source correlation ≥ 0.99999995; 0.7 s vs 4.3 s |
| Same, through the app session: BEM shells built by fixelMEG from the T1 (scalp ray-cast from the inner skull, outer skull between them; 3 × 642 vertices), electrodes projected onto the scalp, sample trans | `val_eegsession.py` (with `fxcli eege2e`) | MNE given the same three surfaces, sources and trans | 5e-14 relative after average reference |
| EEG minimum-norm inverse (MNE, dSPM, sLORETA, eLORETA; free and normal orientation), average-reference projector, 59 EEG channels | `val_eeginv.py` | `mne.minimum_norm.apply_inverse` | ≤ 9.6e-8 relative; projector identical (3.5e-18) |

EEG source imaging always adds the average-reference projector, as MNE requires, so results do not depend on the
recording reference. Forward models are compared after average referencing because MNE and fixelMEG add different
per-source constants to all electrodes (which the projector removes). The outer skull is estimated from the T1 (there is no
skull segmentation in brainchop), so the head model is a template-quality approximation even though the numerics match MNE.

## 7. Sleep

`val_sleep.py` (results in `val_sleep.json`): 10 min of synthetic sleep EEG (1/f background, 60 sigma bursts, 80 slow
oscillations) at 100 Hz, `fxcli sleepdet` against YASA 0.7 `spindles_detect` and `sw_detect` with default parameters.

| Detector | Events (YASA / fixelMEG) | Timing (start, peak, end, duration) | Properties |
|---|---|---|---|
| Spindles (Lacourse et al. 2018) | 38 / 38 | identical | amplitude, RMS, absolute and relative power, frequency ≤ 2e-15; oscillations and symmetry identical |
| Slow waves (Massimini 2004, Carrier 2011) | 35 / 35 | identical | negative / positive peak, PTP, slope ≤ 2e-15 |

Browser: a synthetic 2 h, 3-channel EDF with a 240-epoch hypnogram — spectrogram, band power, both detectors on two
channels, densities per stage and statistics in 0.9 s.

## 8. Time-frequency, beamformers, cluster statistics and decoding

`val_analyses.py` (results in `val_analyses.json`, `fxcli anaval`) on synthetic data, and `val_beam.py` (`val_beam.json`,
`fxcli inv`) on the MNE sample recording with the oct-4 MEG forward model.

| Component | Reference | Result |
|---|---|---|
| Morlet power and inter-trial coherence (20 epochs × 4 channels, 6–30 Hz, f/2 cycles) | `mne.time_frequency.tfr_array_morlet(output="avg_power_itc")` | power 1.1e-15 relative, ITC 1.1e-14 |
| One-sample spatio-temporal cluster test (8 observations, 40 times × 10 channels, exact sign-flip enumeration) | `mne.stats.permutation_cluster_1samp_test` with the same adjacency | 18 clusters identical, p-values identical, H0 2.8e-14 |
| Two-group F cluster test (4 + 4 observations, 2000 permutations) | `mne.stats.permutation_cluster_test` | F 4.3e-14, threshold 1e-14, clusters identical, p within 5e-4 (Monte Carlo) |
| Time-resolved decoding (60 trials × 12 channels × 30 times; StandardScaler + LDA lsqr with Ledoit–Wolf shrinkage, 5-fold stratified CV, ROC AUC) | MNE `SlidingEstimator` + scikit-learn | AUC 3.3e-16 |
| LCMV (unit-noise-gain, max-power orientation, reg 0.05, rank from info) | `mne.beamformer.make_lcmv` / `apply_lcmv` | filters 1.3e-12, source time courses 1.3e-10 relative |
| Morlet cross-spectral density (15–25 Hz, 3 cycles, 0.05–0.35 s) | `mne.time_frequency.csd_morlet` | 1.1e-8 relative (float32 data) |
| DICS source power (real filters, unit-noise-gain, max-power, noise-CSD whitening) | `mne.beamformer.make_dics` / `apply_dics_csd` | 2.5e-8 relative, same peak source |

The LCMV validation exposed an orientation bug in the earlier fixelMEG LCMV (power iteration on the non-symmetric 3 × 3
orientation matrix converged to the wrong eigenvector for a few percent of sources); the orientation is now the exact
generalized eigenvector, and the regularized covariance is inverted with the data rank as MNE does.

Browser (MNE sample, 6 + 6 trials, 305 MEG channels): time-frequency 0.6 s, F cluster test with 500 permutations 0.2 s,
decoding over 150 time points 0.8 s, group statistics 11 ms; DICS on 5273 cortical sources 1.1 s after the forward model.

## 9. fMRI

`val_fmri.py` (results in `val_fmri.json`, `fxcli fmrival`) against nilearn 0.14.1, `val_motion.py` (`val_motion.json`,
`fxcli mcval`) and `val_coreg_epi.py` (`val_coreg_epi.json`, `fxcli coregval`) on volumes built from the MNE sample T1
with known rigid motion.

| Component | Reference | Result |
|---|---|---|
| Signal cleaning: detrend, Butterworth band-pass 0.01–0.1 Hz, high-pass, low-pass, confound regression, z-scoring | `nilearn.signal.clean` | band 6.3e-13, high-pass 5.2e-15, low-pass 2.9e-15 relative |
| High-variance confounds (tCompCor) | `nilearn.image.high_variance_confounds` | components identical up to sign (abs corr 1.0) |
| First-level design matrix (SPM HRF, cosine drift, 3 conditions) | `nilearn.glm.first_level.make_first_level_design_matrix` | identical column names, 2.1e-15 relative |
| OLS GLM, t and z contrasts | `nilearn.glm.first_level.run_glm` + `compute_contrast` | effect 4.9e-14, t 4.8e-14 relative, z 1e-12 absolute |
| AR(1) GLM (Yule–Walker on residuals, prewhitened refit) | same, `noise_model="ar1"` | effect 2.4e-12, t 2.4e-12 relative, z 3.2e-11 absolute |
| Region connectivity: correlation and partial correlation (Ledoit–Wolf) | `nilearn.connectome.ConnectivityMeasure` | 1.1e-15 and 1.2e-13 absolute |
| Gaussian smoothing (FWHM 6 mm) | `nilearn.image.smooth_img` | 4.8e-8 relative |
| Rigid motion correction (24 frames, 70³ grid at 3 mm, true motion up to 2.3 mm / 2.5°) | known parameters | max error 0.07 mm and 0.022° |
| EPI-to-T1 registration (normalized mutual information, 4 random rigid offsets up to 6 mm / 5°) | known transforms | mean error 0.75 mm over brain voxels (max 1.8 mm) |

End to end (synthetic 52 × 60 × 40 × 160 BOLD, TR 2 s, simulated activations and a 1.2 mm head jerk): the motion jerk is
recovered, and the GLM peaks land within 4 mm of the simulated face (−20, −85, 5) and word (40, 30, 20) clusters.
Browser (headless, 4 threads): load 1.0 s, motion correction and smoothing 12 s, coregistration with GM/WM/CSF masks 1.2 s,
AR(1) GLM on 56 000 voxels 1.1 s, 68-region connectivity 0.4 s, seed map 0.9 s.

## 10. Multimodal MEG + fMRI

`val_multimodal.py` (results in `val_multimodal.json`, `fxcli inv` with `fmri_w`, `fxcli mmval`) on the MNE sample
recording (oct-4 MEG forward model).

| Component | Reference | Result |
|---|---|---|
| fMRI-weighted minimum norm (source variance × 1 in 38 "active" sources, × 0.1 elsewhere; loose 0.2, depth 0.8) for MNE, dSPM, sLORETA, eLORETA, free and normal orientation | MNE-Python `make_inverse_operator` with its depth prior multiplied by the same weights (where MNE-C `--fmri` applies them) | 6.1e-8 – 8.8e-8 relative |
| Edge correlation of two 30-region networks (Pearson, Spearman) | `scipy.stats.pearsonr`, `spearmanr` | 2.2e-16, exact |
| Mantel permutation test (20 000 permutations) | independent numpy permutation test | p 5.0e-5 vs 5.0e-5 (floor); weaker coupling 0.0029 vs 0.0030 |

Browser (MNE sample MEG + synthetic BOLD on the same T1): fMRI prior on 6958 sources 0.2 s; MNE without and with the prior
1.4 s (share of source power in fMRI-active sources 1.7% → 40%); network comparison on 68 Desikan–Killiany regions with
5000 permutations 0.06 s.

## 11. Brain foundation models (Universal Brain Model)

`val_ubm.py` (results in `val_ubm.json`; `fxcli ubmpre`, `ubmenc`, `fm`) against `universal_brain` 0.1.1 (Meta,
neuraltrain/neuralset, PyTorch 2, MNE 1.13) with the tiny checkpoint, on the MNE sample recording tiled to 60 s
(neuralset's 0.1 Hz FIR needs more than 20 s).

| Component | Reference | Result |
|---|---|---|
| Preprocessing: MNE FIR notch at line harmonics, 0.1–75 Hz FIR, FFT resample to 200 Hz, RobustScaler, clip ±20 | `universal_brain.load_processor` | MEG 9.5e-7, EEG 1.9e-6 max abs (scale 10–20) |
| Channel features (MNI305 position via `dev_head_t` + fsaverage, coil direction, mag/grad) | same | exact (0.0) |
| Encoder tokens (conv patch tokenizer, Fourier space/time embeddings, 12 Llama blocks) | `universal_brain.load_encoder` | MEG max abs 5.5e-5 on scale 7.3 (7.5e-6 relative); EEG 2.1e-5 (3.0e-6) |
| Ridge decoding of 4 conditions (5 folds, alphas 1–1e6) on tokens and on the preprocessed signal | sklearn `StandardScaler` + `RidgeClassifierCV` on the same folds | identical per-fold accuracy and chosen alpha (74.8% vs 73.5%, chance 25%) |
| PCA explained variance of the pooled embeddings | sklearn `PCA` | 3.2e-16 |
| Condition RDMs (1 − Pearson r) | NumPy | 4.9e-15 |
| t-SNE (exact, sklearn's schedule) | sklearn `TSNE(method="exact")` | not point-wise comparable (chaotic, sklearn in float32); trustworthiness 0.910 vs 0.887 |

Speed: native 3.3 s per 8 s MEG window (306 channels, 4896 tokens) on 4 threads vs PyTorch 1.4 s; 0.15 s per 1 s
epoch. Browser (headless Chromium, 4 threads): model download 3 s (22 MB), 7.9 s per 8 s window, 0.31 s per 1 s epoch.
On a recording with an injected 2 s movement artifact, the unusual-segment detector flags it (z ≈ 11); muscle bursts in
40 channels score z ≈ 1.5–2. Embedding distances did not identify the known bad channel (MEG 2443), so channel-level
artifact detection is left to a reconstruction model.

## 12. BrainOmni (MEG + EEG foundation model)

`val_brainomni.py` (results in `val_brainomni.json`; `fxcli bopre`, `bo`, `borec`) against the official
OpenTSLab/BrainOmni code (PyTorch) and checkpoints (Hugging Face `OpenTSLab/BrainOmni`, MIT), on the MNE sample
recording tiled to 60 s. The checkpoints are torch `.pt` files, read in Rust (`fm/pt.rs`: zip + a minimal pickle reader
that never runs code).

| Component | Reference | Result |
|---|---|---|
| Preprocessing: notch 50/60 Hz, resample 256 Hz, 0.1–96 Hz FIR | MNE as in BrainOmni `factory/utils.py` | relative error 1.3e-7 |
| Sensor features (position + orientation, per-modality normalisation), sensor types | `extract_pos_sensor_type`, `normalize_pos` | 1.8e-7, identical |
| BrainTokenizer: SEANet + LSTM encoder, backward-solution attention onto 16 sources, 4-level residual VQ | `BrainTokenizer.tokenize` | identical codebook indices; tokens exact |
| Reconstruction (forward solution + SEANet decoder), all channels / a quarter hidden from the encoder | `BrainTokenizer.visualize` / encoder on a channel subset | 2.0e-6 / 2.2e-6 relative |
| BrainOmni tiny / base transformer (11 spatial-temporal blocks, RoPE) on the same source tokens | `BrainOmni.encode` | 4.8e-7 / 5.4e-7 max abs |

End to end, one of 896 source tokens takes a different codebook entry (a near-tie with the bf16 weights inside
`BrainOmni.pt`), which moves the embeddings by a median 2–3e-4 (max 0.03). Two quirks of the reference: its attention
applies dropout (p = 0.1) even in eval mode, so the comparison sets it to 0 (the deterministic model); and the released
checkpoints store the RoPE table as real values (the imaginary part was lost in a bf16 cast), which the reference loads
as-is and the Rust port reproduces.

Detection (bad-channel list cleared, 4 channel groups, |z| > 3): on the clean recording the leave-out reconstruction
flags MEG 2443 (the channel MNE's sample data lists as bad; lowest MEG score) and EEG 060, and no segment; with an
injected 2 s movement-like drift on all MEG channels and 1 s of muscle-like noise on 40 channels, both windows are
flagged (z −12 and −4.8; other windows within ±2.1). The listed-bad EEG 053 is not flagged.

Speed (browser, 4 threads): tokenizer download 24 MB, BrainOmni Tiny 49 MB; 60 s of 366-channel MEG + EEG scored in
39 s; one channel's imputed and denoised trace (10 s) in 3 s; BrainOmni Tiny embeddings 0.64 s per 1 s epoch and 3.4 s
per 8 s window. Decoding the 4 sample conditions from BrainOmni source tokens (16 × 256 per epoch): 60% vs 72% from the
signal (chance 25%).

## 13. EEG foundation models (LaBraM, CBraMod, EEGPT, BIOT)

`val_eegfm.py` (results in `val_eegfm.json`; `fxcli eegfm`, `eegfmpre`, `eegfmrun`) against braindecode 2.1 and the
weights it hosts on the Hugging Face Hub (`braindecode/labram-pretrained`, `cbramod-pretrained`, `eegpt-pretrained`,
`biot-pretrained-six-datasets-18chs`; BSD-3-Clause), on the EEG of the MNE sample recording mirror-tiled to 60 s.

| Component | Reference | Result (max abs error / max abs value) |
|---|---|---|
| LaBraM: temporal-conv patch tokens, channel + time embeddings, 12 blocks (QK-norm, layer scale); tokens / pooled | `Labram(return_features)`, `forward_features` | 1.4e-5 / 1.1e-6 |
| CBraMod: conv + spectral patch embedding, conv positional encoding, 12 criss-cross blocks; tokens / mean | `CBraMod(return_features)` | 3.1e-6 / 6.6e-7 |
| CBraMod pretraining head rebuilding a random half of the patches | `proj_out(encoder(patch_embedding(x, mask)))` | 9.9e-7 |
| EEGPT target encoder: 4 summary tokens per patch (64 samples, stride 32) / mean | `EEGPT.target_encoder` | 1.5e-6 / 2.2e-7 |
| BIOT: STFT magnitude tokens, channel tokens, 4 linear-attention blocks; tokens / mean | `BIOT(return_features)` | 1.1e-6 / 1.8e-7 |
| Session preprocessing (mapping, EEGPT average reference, BIOT bipolar pairs, notch 50/60 Hz, resampling, band-pass) | MNE on the same channels | 8.3e-8 to 1.2e-7 |

LaBraM's tokens carry braindecode's freshly initialised `fc_norm` (unit affine): its loader drops the checkpoint's
`norm` for the mean-pooling head, and the port does the same. The sample cap is numbered (EEG 001–060), so channels
are matched to each model's 10-20 names by position (directions from fitted head-sphere centres, standard_1005 vs the
digitised electrodes, greedy nearest pairs within 15°): 58 of 60 for LaBraM's 128 names, 48 for EEGPT's 62, 11
bipolar BIOT channels (the cap has no FP1/FP2/F8/A1/A2). CBraMod has no channel embedding (its positional encoding is
a convolution over neighbouring rows), so it reads every channel, ordered front to back in bands like its 19
pretraining channels.

Detection with CBraMod (4 channel groups, |z| > 3): channels are scored with whole channel groups hidden (prediction
from the other channels only), segments with interleaved 1 s patches hidden (CBraMod's pretraining task, space and
time context). On the clean recording it flags EEG 053 (listed bad by MNE; r = −0.02) and EEG 057 (z −3.1), no
segment. With the bad list cleared and injected faults, it flags exactly the white-noise channel (EEG 025), the
drifting channel (EEG 040) and EEG 053 (r ≈ 0 for all three, next channel 0.21) and the 2 s muscle burst
(40–42 s); a smooth electrode-pop decay shared by ten neighbouring channels (20–21 s) is predictable from the
neighbours and not flagged.

Speed (browser, 4 threads): weights 23 / 20 / 101 / 14 MB; per 1 s epoch LaBraM 55 ms, CBraMod 49 ms, EEGPT 0.42 s,
BIOT 8 ms; CBraMod scores 60 s of 60-channel EEG in 9.8 s. Decoding the 4 sample conditions from 1 s epochs:
LaBraM 60%, CBraMod 59%, EEGPT 66% (signal 63%), BIOT 38% (11 bipolar channels; signal 72%); chance 25%.


## 14. UBM fMRI encoder and MEG/EEG ↔ fMRI alignment

`val_ubm_fmri.py` (results in `val_ubm_fmri.json`; `fxcli fslr`, `ubmfmri`, `fmrifm`) against universal-brain's
fMRI processor and encoder (`load_processor` / `load_encoder(device="fmri")`, tiny checkpoint) on a synthetic CIFTI
91k dense series (120 volumes, TR 0.8 s, one subcortical structure left empty).

| Component | Reference | Result |
|---|---|---|
| Grayordinate layout: 360 HCP-MMP1.0 areas sorted by distance to their mid-thickness centroid + 47 subcortical parts (recursive halving to ≤ 839 voxels), from the HCP template, hcp-utils and TemplateFlow files | neuraltrain `FsLRPatches(grid="glasser", subcortex=True)` | 407 × 839 indices identical, centroids identical (0.0) |
| CIFTI reading (NIfTI-2 + CIFTI-2 XML, standard order), detrend + z-score per grayordinate, 1 Hz resampling, 5 s BOLD delay | `load_processor(device="fmri")` windows | 1.9e-9 (values up to 5.1) |
| Per-area low-rank readout (407 × 1678 × 64, shared up-projection), Fourier centroid and time embeddings, 12 Llama blocks; empty subcortical patches left out | encoder tokens (valid patches) | 2.7e-5 / max 7.4 (3.6e-6 relative) |
| End to end: pooled window embeddings | mean of the reference tokens | 2.8e-6 relative |

The volume route (the fMRI step's series sampled at each grayordinate's MNI position, Gaussian average of the
voxels within one voxel size) has no reference; on a 3 mm MNI-space copy of a synthetic task series it reproduces the
CIFTI area time courses of responsive areas with r = 0.92–0.98 (median over all areas 0.54, where only independent
grayordinate noise is present).

Alignment uses the validated building blocks (condition RDMs, Spearman correlation and ridge decoding as in
§11). Speed (browser, 4 threads): weights 196 MB for the tiny model (the 175 MB per-area readout is the same for
every size) plus 2.5 MB of layout files; 3.8 s per 16 s window (3,256 tokens).

## 15. SleepFM automatic sleep staging

`val_sleepfm.py` (results in `val_sleepfm.json`; `fxcli sleepfm`) against braindecode 2.1's `SleepFMStager`
(weights `braindecode/SleepFMStager`, bit-identical to the upstream `model_base` + `model_sleep_staging` checkpoints)
on the SleepFM repository's demo PSG (2.4 h, 256 Hz: C3-A2, airflow, ECG, arm EMG), with the release's
preprocessing re-implemented in NumPy/SciPy (mne EDF reading, 4th-order Butterworth low-pass `filtfilt`, `np.interp`
to 128 Hz, standardisation).

| Component | Reference | Result |
|---|---|---|
| Preprocessing + tokenizer (6 conv blocks with BatchNorm, ELU, LayerNorm), channel pooling, 6-layer encoder over 5-minute chunks, modality pooling, night Transformer, BiLSTM, 5-class layer | `SleepFMStager` logits → softmax, 4 modalities | max abs 4.2e-7, identical argmax for all 1,745 patches and 290 epochs |
| Same, two channels in one modality and a missing modality | same | max abs 2.4e-7, identical stages |
| Agreement metrics (Cohen's κ, per-stage F1) | scikit-learn `cohen_kappa_score`, `f1_score` | identical |

Sleep-EDF Expanded (PhysioNet, cassette nights SC4001 and SC4002, a dataset SleepFM did not train on): the app's
automatic channel grouping (Fpz-Cz, Pz-Oz and EOG as EEG/EOG, oro-nasal respiration, submental EMG at 1 Hz upsampled
like MNE) and cropping of the 22–24 h recordings to the scored sleep period ±30 min give κ 0.74 and 0.76 against the
human scoring (accuracy 80 % and 82 %, macro F1 0.77 and 0.78, in the range the SleepFM paper reports on external
cohorts). Leaving out EEG/EOG collapses the staging (κ ≈ 0); leaving out respiration or EMG changes 3–6 % of epochs.

Speed (browser, 4 threads): 26 MB download, 7 h of PSG staged in 22 s including the modality ablation.


## 16. ICA component labels (ICLabel, MEGnet)

`val_icalabel.py` (results in `val_icalabel.json`; `fxcli icalabelval`, `onnxrun`, `icalabele2e`) against
mne-icalabel 0.10.0 on the MNE sample recording mirror-tiled to 80 s. Both networks are mne-icalabel's ONNX files,
executed by fixelMEG's own interpreter (`fm/onnx.rs`: protobuf reader, Conv/MaxPool/BatchNorm/MatMul/Softmax and
element-wise ops with broadcasting, lazy evaluation so MEGnet's spatial branch runs once per component).

| Component | Reference | Result |
|---|---|---|
| ICLabel scalp map (EEGLAB topoplotFast, v4 biharmonic gridding, 32×32) | `get_iclabel_features`, extended-infomax ICA of the sample EEG (60 ch, average reference, 1–100 Hz, 15 ICs) | max abs 6.0e-08 |
| ICLabel PSD (median of 1 s Hamming windows, dB, notch undo) and Welch autocorrelation (`resample_poly` to 100 lags) | same | max abs 4.1e-06 and 6.0e-08 |
| ICLabel probabilities (7 classes, 4 symmetries) | `run_iclabel` (onnxruntime) | max abs 2.4e-06, 15/15 labels identical |
| MEGnet layout (Brainstorm-like 2D projection, hull-based radial stretch) and Clough-Tocher field with head extrapolation | `_get_topomaps_data`, `mne.viz.topomap._setup_interp` | layout 4e-16, field 8.4e-06 relative |
| MEGnet topomap image (120×120 RGB, `bwr` on black, as matplotlib saves it) | `get_megnet_features` (MNE infomax ICA, 20 ICs, 250 Hz) | mean abs 0.42 of 255 (interior 0.36; 99th percentile 5.7, at the antialiased rim) |
| MEGnet probabilities with the 60 s chunk vote | `megnet_label_components` | max abs 5e-15 from the Rust image and 5e-15 from the reference image |
| ONNX interpreter | onnxruntime | ICLabel 1.3e-06, MEGnet logits 3.2e-06 relative |

The image is the one place without an exact reference: mne-icalabel draws the map with matplotlib and reads back the
PNG, so the renderer reproduces the fitted pixel geometry (centre, scale, outline radius), imshow's bilinear
resampling and the 256-level colour map; the differences are within a few grey levels at the rim and do not change
MEGnet's output on any component. End to end in the session (fixelMEG's FastICA, so no numeric reference), MEGnet
labels the components with the largest ECG and EOG correlations (|r| 0.91 and 0.93) as heart and eye blink, and
ICLabel the EOG-correlated EEG component (r 0.97) as eye with probability 1.00. Fitting ICA on EEG alone used to
fail (no EEG pre-whitening entry); it is fixed.

Speed (browser, 4 threads): ICLabel 1.0 s for 15 components; MEGnet 3.9 s for 20 components of 80 s, including the
first download of the networks (11.6 MB and 29.5 MB, cached afterwards by the browser).

## DBS engine (ported from FixeLead)

`validation/val_dbs.py` (needs antspyx 0.6.3, nibabel, pandas; data: mne-testing-data `subjects/sample/mri`, TemplateFlow
MNI152NLin2009cAsym brain T1w + FreeSurfer aseg). Results in `validation/val_dbs.json`.

**MNI normalisation on a real brain.** The `sample` brain is normalised to MNI152NLin2009cAsym and its FreeSurfer aseg
is carried into MNI, then compared with FreeSurfer's aseg of the template (16 subcortical structures incl. ventral DC,
which holds STN/SN). The aseg in the test data is 3 mm, which caps Dice for every method.

| method | time | mean Dice | centroid error mean |
|---|---|---|---|
| ANTs Affine (antspyx) | 13 s | 0.687 | 2.16 mm |
| ANTs SyN (antspyx default) | 41 s | 0.716 | 1.64 mm |
| fixelMEG linear | 0.15 s | 0.694 | 2.12 mm |
| fixelMEG ants_syn | 0.98 s | 0.725 | 1.74 mm |
| fixelMEG fireants | 0.51 s | 0.727 | 1.73 mm |
| fixelMEG elastix | 0.63 s | 0.708 | 1.91 mm |

The input must be skull-stripped (the session uses the brainchop labels): with the skull on, the affine stage lands
~6 mm off. The 2 mm template shipped in `web/dbs` gives the same accuracy as the 1 mm one (SyN centroid 1.71 mm).

**Co-registration with known motion** (random ±12°, ±15 mm, 0.7×0.7×1.5 mm post-op grid, 3 cases; error at four
STN/GPi-like points). The CT is a pseudo-CT built from the subject (HU per T1 tissue class, bone = T1-dark head voxels).

| | fixelMEG rigid | ANTs Rigid |
|---|---|---|
| post-op CT | 0.055 mm (max 0.068), 0.66 s | 0.110 mm, 25 s |
| post-op MRI | 0.021 mm (max 0.028), 0.61 s | 0.007 mm, 25 s |

Changes from FixeLead found by these tests: the NMI now uses partial-volume binning (FixeLead's hard bins made the cost
piecewise constant, so the search stalled) and the rigid search ends with a 2.5 mm-grid pass; post-op MRI error went
from 0.12 to 0.02 mm. FixeLead's CerebNet / uniGradICON / ACAPULCO modes were stand-ins that scored like the affine
(Dice 0.47–0.50 vs 0.46 with the skull on) and were not ported. A non-linear refinement after the rigid CT step added
~1 mm of error on the pseudo-CT, so co-registration should stay rigid by default.

In the browser (WASM, single-threaded engine code): normalisation linear 0.2 s, ants_syn 1.3 s; CT co-registration 1.1 s.

**Electrode reconstruction and orientation** (`validation/val_dbs_leads.py`, results in `val_dbs_leads.json`). Two
directional leads (FixeLead's artefact model: shaft bloom and an asymmetric marker 10.75 mm from the tip) are drawn
into the pseudo-CT, moved rigidly onto a 0.5×0.5×1 mm grid and reconstructed end to end (normalise, co-register,
detect, orient). 8 cases, 16 leads, none missed:

| | tip | axis | segment-A rotation (mean / median / max) |
|---|---|---|---|
| DiODe v3 (default) | 0.58 mm (max 0.79) | 0.18° | 2.0° / 2.0° / 4.7° |
| template NCC | | | 1.6° / 0.7° / 6.0° |
| DiODe v2 | | | 2.1° / 2.1° / 5.4° |
| centre of mass | | | 8.4° / 8.0° / 19.8° |

About 0.6 mm of the tip error is the simulated artefact itself, which starts 0.6 mm beyond the physical tip.
End to end takes 1.9 s natively. Changes from FixeLead found here: the tip is placed at the half-maximum of the
intensity profile along the axis (the 4th-percentile end sat 2 mm inside the lead); the axis is re-fitted with unit
weights on the inliers (the single RANSAC line and the bright marker tilted it by up to 8°); and the CT is
co-registered to the T1 **with** skull (co-registering it to the skull-stripped T1 left up to 2.8 mm error).
The session therefore keeps both: the full T1 for co-registration, the brainchop-stripped copy for normalisation.

**SynthMorph** (`crates/fxcore/src/dbs/synthmorph.rs`, `validation/val_synthmorph.py`, results in
`val_synthmorph.json`). The fp16 SynthMorph U-Net that FixeLead ships (`web/dbs/models/synthmorph_fp16.onnx`, 51 MB)
runs in Rust (3-D convolutions on tiles of output voxels, so memory stays bounded). Network output vs onnxruntime on a
(2, 32³) input: max abs difference 2.4e-6 (values up to 2.2), relative RMS 6.5e-7. On the aseg benchmark above:

| method | time (native) | mean Dice | centroid error mean |
|---|---|---|---|
| fixelMEG ants_syn | 1.0 s | 0.725 | 1.74 mm |
| SynthMorph 48³, FixeLead grid (centre 0, −44, −22) | 29 s | 0.696 | 1.92 mm |
| SynthMorph 64³, FixeLead grid | 84 s | 0.720 | 1.78 mm |
| SynthMorph 48³, grid centred on the basal ganglia (0, −18, 2) | 29 s | **0.732** | **1.66 mm** |

FixeLead's 96 mm grid sits on the cerebellum and misses most of the striatum, so fixelMEG centres it on the basal
ganglia. SynthMorph is offered as an optional method: slightly more accurate than SyN here, but about 30 times slower
(~80 s in the browser including the model download, vs 1.3 s for SyN).

**Atlas library.** FixeLead's 77 MNI152 surface-mesh atlases (`web/dbs/atlases`, FOCUS 100 µm by default) load on
demand on the DBS page. Contacts are labelled in Rust (`dbs/meshatlas.rs`): inside tests by ray parity on triangles
bucketed by their y–z extent (99.7 % of FOCUS's own interior sample points test inside, 37 k tests in 65 ms), exact
point-to-triangle distance for the nearest structure, and spherical-VTA overlap from inside tests on an r/6 grid.

**Registration QC** (`crates/fxcore/src/dbs/qc.rs`, `session_dbs_qc.rs`, `validation/val_dbs_qc.py`, results in
`val_dbs_qc.json`). Both images of each registration are resampled onto one 1 mm world grid (pre-op space for the
co-registration, MNI for the normalisation) and compared there: Studholme NMI and correlation (whole brain and the
subcortical box), thin-edge agreement (exact EDT, unit-tested against brute force), the Jacobian determinant of the
MNI → native map, the warp magnitude, the residual shift (the translation per axis that would still raise NMI, ±4 mm,
parabolic peak) and, when the patient has a segmentation (brainchop labels or a loaded aseg), the Dice overlap of the
patient's deep structures carried into MNI with TemplateFlow's aseg of the template. Case: the sample subject and a
pseudo-CT moved by a random rigid motion (as for the electrodes); SyN + rigid CT co-registration, QC in 5.8 s natively.

| | value |
|---|---|
| co-registration NMI (header alignment → result) | 1.008 → 1.101, residual shift 0.01 mm, status pass |
| normalisation: subcortical NCC / brain Dice / folding | 0.913 / 0.902 / 0 % |
| normalisation: Dice of 17 deep structures (mean) | 0.732 (val_dbs.py's independent evaluation of the same SyN: 0.725) |
| Dice recomputed in numpy from the exported label grids | identical (max difference 0) |
| residual shift after composing a known 1.5–3 mm translation into a transform (8 cases) | recovered within 0.29 mm on average (max 0.72 mm) |

Every perturbation leaves "pass" (1.5 mm → check, 2–3 mm → check or fail). Edge distances between a CT and a T1 (or a
template and another brain) mark different boundaries, so they are shown but not graded; the grades use the residual
shift, the NMI gain over the header alignment, subcortical correlation, folding and Dice.
