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
