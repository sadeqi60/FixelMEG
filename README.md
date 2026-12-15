# fixelMEG

MEG source imaging and functional connectivity that runs entirely in the browser.
Every computation is written in Rust and compiled to WebAssembly (multithreaded,
SIMD), with WebGPU acceleration for brain segmentation. Data never leaves the tab.

**Inputs:** a raw MEG/EEG recording (`.fif` from Elekta/MEGIN or MNE; MATLAB `.mat` from
FieldTrip, Brainstorm or a plain matrix; EEGLAB `.set`), a T1-weighted MRI (`.nii`, `.nii.gz`,
`.mgz` or a DICOM series), or a whole BIDS folder (runs, `events.tsv`, bad channels from
`channels.tsv`, the subject's T1w and its anatomical landmarks). No FreeSurfer, FSL or Python is needed.

**Outputs:** every figure is zoomable, linked to the others (time cursor, hovered channel,
region, connection) and can carry pinned annotations; each section exports SVG, PDF, CSV and
JSON, and a full report is typeset in the browser with Typst (WebAssembly) as PDF. A session
saves to JSON (pipeline steps, parameters, UI state, annotations and the segmentation) and
re-opens to rebuild the analysis.

Input limits: MATLAB v7.3 (HDF5) files must be re-saved with `-v7`; DICOM supports
uncompressed, deflate, RLE and lossless JPEG (not lossy JPEG, JPEG 2000 or JPEG-LS); BIDS
recordings must be FIF, `.mat` or `.set` (no CTF/KIT/BTi readers yet).

## Pipeline

| Step | What runs (all Rust) |
|---|---|
| Read | FIF tag tree, channel info, digitization, SSP projectors, raw buffers (int16/int32/float/double) |
| Preprocess | MNE-identical zero-phase FIR band-pass and notch, SSP, FastICA with automatic EOG/ECG component detection |
| Epochs and ERF | Epoching with baseline and peak-to-peak rejection, averaging, noise covariance (regularized), topomaps (biharmonic spline) |
| MRI | NIfTI/MGZ reader, FreeSurfer-style conform to 256³ 1 mm, **brainchop MeshNet** (mindsnap 104-region DK, mindmap 18-class, fast 16-channel) on WebGPU (wgpu) or multithreaded CPU |
| Anatomy | Head surface, white/pial surfaces per hemisphere (marching tetrahedra and Taubin smoothing), shrink-wrapped inner skull (ico-4), cortical source space with patch-averaged normals |
| Atlases | Desikan-Killiany 68, lobes 12, DK subdivided ~120, ~228, ~451 (Lausanne-style multiscale) |
| Coregistration | Multi-start robust point-to-plane ICP of digitized head shape to the MRI scalp, manual nudges, or load `-trans.fif` |
| Forward | Single-shell linear-collocation BEM with accurate coil integration (MNE port) |
| Inverse | MNE, dSPM, sLORETA, eLORETA (loose orientation, depth weighting) and LCMV beamformer |
| Connectivity | Coherence, imaginary coherence, PLV, PLI, wPLI, debiased wPLI², AEC, orthogonalized AEC, correlation, PDC, DTF, conditional Granger causality, sliding-window dynamics |
| Graph theory | Strength, Onnela clustering, betweenness, global/local efficiency, characteristic path length, Louvain modularity |

## Validation (see `validation/`)

| Component | Reference | Result |
|---|---|---|
| FIR filtering (1–40 Hz) | MNE-Python 1.13 | max relative error 7e-8 |
| BEM forward | MNE `make_forward_solution` | relative error 9e-8 |
| MNE/dSPM/sLORETA/eLORETA | MNE `apply_inverse` | relative error 6e-8 to 9e-8, r = 1.0 |
| Spectral connectivity, AEC | MNE-Connectivity 0.9 | max absolute error 1e-16 to 5e-9 |
| brainchop 18-class (CPU f32 / f16 / WebGPU) | brainchop reference labels | 99.996% / 99.995% / 99.995% voxel agreement |
| brainchop 104-class DK | brainchop reference labels | 99.958% voxel agreement, mean Dice 0.987 |
| Auto-coregistration | manual MNE sample trans | 5 mm mean error (MNE's own auto-ICP: 7.9 mm on the same data) |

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
- `crates/fxgpu` — WebGPU MeshNet inference via wgpu (f16 storage, chunked to device limits)
- `crates/fxwasm` — wasm-bindgen API and rayon thread pool
- `crates/fxreport` — Typst 0.15 compiled to wasm for the PDF report (fonts in `web/fonts`)
- `crates/fxcli` — native CLI: validation commands, end-to-end run, static server
- `web/` — the fixelMEG app (vanilla ES modules + three.js)
- `validation/` — scripts comparing against MNE-Python, MNE-Connectivity and brainchop
- `assets/models` — brainchop MeshNet weights (MIT, from neuroneural/brainchop)

## Licenses

fixelMEG code: BSD-3-Clause. brainchop models: MIT (neuroneural). MNE coil definitions: BSD-3-Clause.
Typst: Apache-2.0. KaTeX: MIT. Fonts: see `web/fonts/LICENSES.md`.
