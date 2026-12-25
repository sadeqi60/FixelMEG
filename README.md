# FixelFellow

MEG source imaging and functional connectivity that runs entirely in the browser.
Every computation is written in Rust and compiled to WebAssembly (multithreaded,
SIMD), with WebGPU acceleration for brain segmentation. Data never leaves the tab.

**Inputs:** a raw MEG/EEG recording (`.fif` from Elekta/MEGIN or MNE; MATLAB `.mat` from
FieldTrip, Brainstorm or a plain matrix; EEGLAB `.set`), a T1-weighted MRI (`.nii`, `.nii.gz`,
`.mgz` or a DICOM series), or a whole BIDS folder (runs, `events.tsv`, bad channels from
`channels.tsv`, the subject's T1w and its anatomical landmarks). No FreeSurfer, FSL or Python is needed.

**Design:** FixelFellow is the MEG and EEG sibling of [FixelLead](https://github.com/sadeqi60/FixeLead), the DBS app: same
typefaces, colors, layout and report, with its own mark (`web/js/brand.js`: two f's joined by a recorded trace). It opens on the brain (an MNI template until a subject is loaded), the steps run down
the left rail (Prepare, Analyze, Combine, Share), and the Inspector on the right holds the controls of the open step. Dark and
light themes cover every step, including the 3D views. Deep brain stimulation lives in FixelLead only.

**3D or flat:** every panel that shows values on the cortex has a 3D / Flat switch (`web/js/duo.js`), and so does the opening
Brain view. One drawing is on screen at a time; the exports, the report and the session file follow the choice.

**Viewing:** a brainchop-style MRI viewer (axial, coronal, sagittal and a 3D view of the head with
textured slice planes, cortex and deep structures, cut away at the crosshair) with T1 color maps,
window/level, overlay opacity or outlines, and per-label color and visibility. Channels, sensors,
channel types, regions, connectivity methods and frequency bands can all be multi-selected.

**Outputs:** every figure is zoomable, linked to the others (time cursor, hovered channel,
region, connection) and can carry pinned annotations; each section exports SVG, PDF, CSV and
JSON. A *Publication figure* export renders any figure at a journal column width (89/120/183 mm or
custom), 300–1200 dpi, with the base font set in points and adjustable line weights, as PNG (with DPI
metadata), TIFF, SVG or vector PDF; 3D views are re-rendered at the target resolution. A full report is typeset in the browser with Typst (WebAssembly) as PDF. A session
saves to JSON (pipeline steps, parameters, UI state, annotations and the segmentation) and
re-opens to rebuild the analysis.

**Optional inputs:** events.tsv, bad channels (channels.tsv / .txt), an empty-room FIF (noise covariance for the
inverse), `-trans.fif`, anatomical landmarks (BIDS T1w.json), electrode positions, a hypnogram, extra subjects for group
statistics, a BOLD series with its events, and FreeSurfer subject files (surfaces, curv/sulc/thickness, MGH overlays,
.annot, .label) read in Rust with [neuroformats-rs](https://github.com/dfsp-spirit/neuroformats-rs), which also exports any
3D view as glTF, PLY or OBJ. The Data page lists every input with its status; hovering any input explains what it is for.

**Report:** every figure, table and section has an "in report" switch, and the Report page lists them all; brain views print
as a 2×2 (left/right × lateral/medial) layout and region tables carry the atlas colors.

Input limits: MATLAB v7.3 (HDF5) files must be re-saved with `-v7`; DICOM supports
uncompressed, deflate, RLE and lossless JPEG (not lossy JPEG, JPEG 2000 or JPEG-LS); BIDS
recordings must be FIF, `.mat` or `.set` (no CTF/KIT/BTi readers yet).

## Pipeline

| Step | What runs (all Rust) |
|---|---|
| Read | FIF tag tree, channel info, digitization, SSP projectors, raw buffers (int16/int32/float/double) |
| Preprocess | MNE-identical zero-phase FIR band-pass and notch, SSP, FastICA with automatic EOG/ECG component detection, and **neural-network ICA component labels** without EOG/ECG channels: **ICLabel** for EEG (brain, muscle, eye, heart, line noise, channel noise, other) and **MEGnet** for MEG (brain/other, eye blink, heart, eye movement), the mne-icalabel networks run by a small ONNX interpreter in Rust, with their exact features (EEGLAB scalp map, PSD and autocorrelation; MEGnet's 120×120 topomap image and 60 s chunk voting); artifact components above a threshold are marked for removal |
| Epochs and ERF | Epoching with baseline and peak-to-peak rejection, averaging, noise covariance (regularized), topomaps (biharmonic spline) |
| MRI | NIfTI/MGZ reader, FreeSurfer-style conform to 256³ 1 mm, **brainchop MeshNet** (mindsnap 104-region DK, mindmap 18-class, fast 16-channel) on WebGPU (wgpu) or multithreaded CPU |
| Medical image models | **BiomedCLIP** (Microsoft, MIT, no account; PubMedBERT + ViT-B/16, the default) on CPU threads (~0.5–0.8 s per slice) or Google's **MedSigLIP** (google/medsiglip-448, Health AI Developer Foundations terms; gated, loaded with the user's own Hugging Face token or local files) with a WebGPU image encoder (tiled f16 GEMM + online-softmax attention). T1 slices are scored for left–right asymmetry and novelty against neighbouring slices, labeled with zero-shot prompts and searchable by free text. Research use only |
| Anatomy | Head surface, white/pial surfaces per hemisphere (marching tetrahedra and Taubin smoothing; draft / standard / HD / full-resolution meshes), shrink-wrapped inner skull (ico-4), 19 subcortical and cerebellar display meshes, **mixed source space**: cortical sources with patch-averaged normals + a volume grid in thalamus, basal ganglia, hippocampus, amygdala, accumbens, ventral DC, brain stem and cerebellum |
| Atlases | Subject: Desikan-Killiany 68, lobes 12, DK subdivided ~120/~228/~451, brainchop subcortical + cerebellum 19. MNI (sampled through a landmark affine + RBF warp to MNI152NLin2009cAsym): Schaefer 100/200/400 × 7/17 networks, Yeo 7/17, Harvard-Oxford cortical 96 and subcortical 15, thalamic nuclei (MIAL) 14, MASSP subcortical nuclei 56, cerebellar lobules (Diedrichsen) 34, Buckner cerebellar networks 7/17. Any cortical atlas can be combined with any deep atlas. |
| Coregistration | Multi-start robust point-to-plane ICP of digitized head shape to the MRI scalp, manual nudges, or load `-trans.fif` |
| Forward | Single-shell linear-collocation BEM with accurate coil integration (MNE port) |
| Inverse | MNE, dSPM, sLORETA, eLORETA (loose orientation for cortex, free orientation for volume sources, depth weighting) and LCMV beamformer |
| Spectra | Welch PSD of sensors (several channel types, selections, mean ± SD), of atlas regions (label time courses incl. PCA-flip for volume labels), band power per region (δ θ α β γ, relative, α peak above the 1/f trend), source band-power maps from the band-limited sensor cross-spectrum, PSD of any clicked source |
| Connectivity | Coherence, imaginary coherence, PLV, PLI, wPLI, debiased wPLI², AEC, orthogonalized AEC, correlation, PDC, DTF, conditional Granger causality, sliding-window dynamics |
| Graph theory | Strength, Onnela clustering, betweenness, global/local efficiency, characteristic path length, Louvain modularity |
| Foundation models | Meta's **Universal Brain Model** (UBM, xtiny/tiny/small/base) for MEG and EEG, run in Rust: only the tensors of one device are streamed from the Hugging Face Hub with HTTP range requests and cached in the browser (tiny MEG ≈ 22 MB). The transformer runs on the graphics card through WebGPU (`crates/fxgpu/src/ubm.rs`) and falls back to packed SIMD kernels on all CPU cores; windows that were already encoded are reused. Reference preprocessing (50/60 Hz notch, 0.1–75 Hz FIR, 200 Hz, robust scaling), MNI sensor positions. Analyses on the embeddings: t-SNE/PCA maps, unusual segments (robust z of distance to the median window, can be marked BAD), embedding states (k-means) with transitions, window similarity, channel-embedding geometry vs signal correlation (Mantel), and for epochs ridge decoding (model tokens vs signal), few-shot curves and RSA. **BrainOmni** (OpenTSLab, MIT; tiny/base) reads MEG and EEG together through 16 latent sources: its embeddings feed the same analyses, and its tokenizer's leave-out reconstruction scores every channel and 2 s window (bad-channel and artifact detection, markable as bad/BAD), imputes bad channels and gives a denoised copy. **EEG models** ported from braindecode (BSD-3-Clause): **LaBraM**, **CBraMod**, **EEGPT** and **BIOT**, with EEG channels matched to each model's 10-20 vocabulary by name or, for numbered caps, by electrode position, each model's own preprocessing, and their embeddings in the same analyses (a summary row compares decoding across models); CBraMod's pretraining head also rebuilds hidden channels and patches for EEG bad-channel and artifact detection. **UBM fMRI**: the model's fMRI encoder on HCP's CIFTI 91k grayordinates (360 HCP-MMP1.0 areas + 47 subcortical parts, 2 s tokens), fed a CIFTI .dtseries.nii or the fMRI step's volume series sampled at each grayordinate's MNI position (EPI → T1 → MNI152 or MNI-space input); continuous and event-locked windows in the same analyses, plus per-area decoding (shown on the fs_LR surface) and area-embedding geometry vs BOLD connectivity. **MEG/EEG ↔ fMRI alignment**: representational fusion of shared conditions (MEG/EEG token time × fMRI area), condition matching and CKA in UBM's shared space, and for simultaneous recordings cross-validated prediction of fMRI window embeddings from MEG/EEG embeddings |
| Sleep | EDF/EDF+ polysomnography, hypnograms (EDF+ annotations or text), whole-night spectrogram and band power, spindle and slow-wave detection reproducing YASA, densities per stage and sleep statistics. **Automatic staging with SleepFM** (Thapa et al., Nature Medicine 2026; CC BY-NC weights, 26 MB): EEG/EOG, respiration, ECG and EMG channels grouped as the model's four modalities (automatic by name, editable), the release's preprocessing, one prediction per 5 s averaged to 30 s epochs; hypnodensity, agreement with a scored hypnogram (κ, accuracy, F1 per stage, confusion matrix), modality ablation, and a night map of the staging features. The predicted hypnogram can drive the spindle and slow-wave analysis. Nights longer than the head's 11.4 h are cropped to the scored sleep period or a chosen time range |

## Validation (see `validation/`)

| Component | Reference | Result |
|---|---|---|
| FIR filtering (1–40 Hz) | MNE-Python 1.13 | max relative error 7e-8 |
| BEM forward | MNE `make_forward_solution` | relative error 9e-8 |
| MNE/dSPM/sLORETA/eLORETA | MNE `apply_inverse` | relative error 6e-8 to 9e-8, r = 1.0 |
| Spectral connectivity, AEC | MNE-Connectivity 0.9 | max absolute error 1e-16 to 5e-9 |
| BiomedCLIP (real weights) | open_clip 3.x `hf-hub:microsoft/BiomedCLIP-…` | image/text embeddings 3e-7, softmax probabilities 1e-7; WordPiece ids identical |
| MedSigLIP (SigLIP so400m, 448 px) | transformers 5.27 SiglipModel, same architecture | image/text embeddings 2e-7 (f32), 8e-5 (f16 weights); tokenizer ids identical; WebGPU vs CPU 2e-7 |
| brainchop 18-class (CPU f32 / f16 / WebGPU) | brainchop reference labels | 99.996% / 99.995% / 99.995% voxel agreement |
| brainchop 104-class DK | brainchop reference labels | 99.958% voxel agreement, mean Dice 0.987 |
| Auto-coregistration | manual MNE sample trans | 5 mm mean error (MNE's own auto-ICP: 7.9 mm on the same data) |
| Mixed (cortical + subcortical) inverse | MNE `setup_volume_source_space` + `apply_inverse`, loose = {surface 0.2, volume 1} | relative error 6e-8 to 7e-8 for all four methods, r = 1.0 |
| Source band power | integral of the Welch PSD of each source | relative error 5e-8 |
| MNI registration (sample subject) | 96 label centroids vs MNI152 | RMS 1.6 mm, leave-one-out 2.7 mm |
| Universal Brain Model (MEG, EEG) | `universal_brain` 0.1.1 PyTorch encoder and neuralset processor | tokens 7.5e-6 (MEG) and 3.0e-6 (EEG) relative; preprocessing ≤ 1.9e-6; positions exact |
| Embedding decoding, PCA, RSA | scikit-learn `RidgeClassifierCV`, `PCA`; NumPy | identical folds and alphas; 3e-16; 5e-15 |
| BrainOmni tokenizer and encoder (MEG + EEG) | official OpenTSLab/BrainOmni code (PyTorch) | reconstruction 2e-6 relative, identical codebook indices; transformer 5e-7 |
| LaBraM, CBraMod, EEGPT, BIOT encoders; CBraMod masked-patch head | braindecode 2.1 with the Hugging Face weights | tokens 1.1e-6 to 1.4e-5 relative, reconstruction 1e-6; preprocessing ≤ 1.2e-7 |
| UBM fMRI encoder and grayordinate layout | `universal_brain` fMRI processor and encoder (tiny) | layout identical, preprocessing 1.9e-9, tokens 3.6e-6 relative |
| SleepFM stager (encoder + staging head) | braindecode 2.1 `SleepFMStager` with the Hugging Face weights | probabilities 4e-7, identical 5 s and 30 s stages; Sleep-EDF SC4001/SC4002 vs human scoring κ 0.74 / 0.76 (κ and F1 match scikit-learn exactly) |
| ICLabel and MEGnet ICA labels | mne-icalabel 0.10 (features, onnxruntime networks) | ICLabel features ≤ 4e-6, probabilities 2.4e-6, all labels identical; MEGnet topomap image 0.4/255 mean, probabilities identical; networks vs onnxruntime ≤ 3.2e-6 relative |

## Build and run

```bash
# native tools + validation CLI
cargo build --release -p fxcli

# WebAssembly engine (needs nightly + rust-src + wasm-pack)
rustup toolchain install nightly --component rust-src --target wasm32-unknown-unknown
cargo install wasm-pack
./crates/fxwasm/build.sh          # writes web/pkg
./crates/fxreport/build.sh        # Typst PDF engine, writes web/pkg-report

# serve with cross-origin isolation headers (required for wasm threads)
./target/release/fxcli serve web 8080   # open http://localhost:8080
```

Any static host works: `web/coi-sw.js` adds the COOP/COEP headers through a service
worker when the server does not send them.

## Layout

- `crates/fxcore` — all algorithms (pure Rust, native and wasm32)
- `crates/fxgpu` — WebGPU inference via wgpu: MeshNet (f16 storage, chunked to device limits) and the UBM transformer
- `crates/fxwasm` — wasm-bindgen API and rayon thread pool
- `crates/fxreport` — Typst 0.15 compiled to wasm for the PDF report (fonts in `web/fonts`)
- `crates/fxcli` — native CLI: validation commands, end-to-end run, static server
- `web/` — the FixelFellow app (vanilla ES modules + three.js). UI motion lives in `web/js/motion.js` on a vendored Motion + anime.js bundle (`web/vendor/anim.js`, rebuilt by `tools/vendor/build-anim.sh`); it only animates transform/opacity and turns off under prefers-reduced-motion. The identity is drawn in `web/js/brand.js`, the design tokens are at the top of `web/css/app.css`
- `web/template` — the MNI152 brain shown before a subject is loaded, made by the app's own pipeline (`tools/template`)
- `validation/` — scripts comparing against MNE-Python, MNE-Connectivity and brainchop
- `assets/models` — brainchop MeshNet weights (MIT, from neuroneural/brainchop)

## Licenses

FixelFellow code: BSD-3-Clause. The name in the logo is drawn from the Outfit typeface (SIL Open Font License). brainchop models: MIT (neuroneural). MNE coil definitions: BSD-3-Clause.
Typst: Apache-2.0. KaTeX: MIT. Motion (motion.dev): MIT. anime.js: MIT. Fonts: see `web/fonts/LICENSES.md`.
MNI atlases in `web/atlases` (built by `tools/atlases/build_atlases.py` from TemplateFlow and the
Diedrichsen lab cerebellar atlas collection; licences and citations in `web/atlases/index.json`):
Schaefer/Yeo (MIT-style, CBIG), Harvard-Oxford (FSL, CC BY-SA 4.0 via TemplateFlow HOCPA/HOSPA),
MIAL thalamic nuclei (CC BY-SA 4.0), MASSP (CC BY 4.0), Diedrichsen cerebellar lobules (CC BY-SA 4.0, as in FSL),
Buckner cerebellar networks (research use; check the original terms before redistribution).
Universal Brain Model weights (facebook/universal-brain-*): CC BY-NC 4.0, non-commercial use only. They are not
redistributed: the browser downloads them from the Hugging Face Hub after the user accepts the licence.
BrainOmni weights (OpenTSLab/BrainOmni): MIT, downloaded from the Hugging Face Hub on demand.
ICLabel and MEGnet networks (web/models/ICLabelNet.onnx, megnet.onnx): copied unchanged from mne-icalabel, BSD-3-Clause (see web/models/ICALABEL-LICENSE.md).
LaBraM, CBraMod, EEGPT and BIOT weights (braindecode/*-pretrained on the Hugging Face Hub): BSD-3-Clause, downloaded on demand.
SleepFM stager weights (braindecode/SleepFMStager, mirror of zou-group/sleepfm-clinical): CC BY-NC 4.0, non-commercial
use only, downloaded from the Hugging Face Hub after the user accepts the licence.
The UBM fMRI grayordinate layout is built in the browser from files fetched on demand and checked by SHA-256, as
the reference code does: HCP Pipelines' 91282_Greyordinates template (HCP Pipelines licence), hcp-utils' HCP-MMP1.0
labels (mmp_1.0.npz; hcp-utils is MIT, the HCP-MMP1.0 parcellation by Glasser et al. 2016 is under the HCP data use
terms) and TemplateFlow's fs_LR 32k mid-thickness surfaces and medial-wall labels. None of them is redistributed.
