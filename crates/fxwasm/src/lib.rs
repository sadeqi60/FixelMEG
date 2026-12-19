//! WebAssembly bindings for fixelMEG. The whole engine runs inside a dedicated
//! Web Worker; heavy loops use a rayon thread pool backed by Web Workers
//! (wasm-bindgen-rayon, shared memory) and brainchop inference can run on
//! WebGPU through wgpu.

use fxcore::session::*;
use js_sys::{Float32Array, Function, Uint32Array, Uint8Array};
use serde_json::Value;
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
pub use wasm_bindgen_rayon::init_thread_pool;

fn jerr(e: String) -> JsValue {
    JsValue::from_str(&e)
}
fn js(v: Value) -> String {
    v.to_string()
}

struct SyncFn(Function);
unsafe impl Sync for SyncFn {}
unsafe impl Send for SyncFn {}
impl SyncFn {
    fn call(&self, a: u32, b: u32) {
        let _ = self.0.call2(&JsValue::NULL, &JsValue::from(a), &JsValue::from(b));
    }
}

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

#[wasm_bindgen]
pub fn threads() -> usize {
    rayon::current_num_threads()
}

#[wasm_bindgen]
pub struct Engine {
    s: Session,
}

#[wasm_bindgen]
impl Engine {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Engine {
        Engine { s: Session::new() }
    }

    // ---------------------------------------------------------------- MEG
    pub fn load_fif(&mut self, buf: &[u8]) -> Result<String, JsValue> {
        self.s.load_fif(buf).map(js).map_err(jerr)
    }
    pub fn load_mat(&mut self, buf: &[u8]) -> Result<String, JsValue> {
        self.s.load_mat(buf).map(js).map_err(jerr)
    }
    pub fn load_edf(&mut self, buf: &[u8]) -> Result<String, JsValue> {
        self.s.load_edf(buf).map(js).map_err(jerr)
    }
    pub fn load_brainvision(&mut self, vhdr: &str, eeg: &[u8], vmrk: Option<String>) -> Result<String, JsValue> {
        self.s.load_brainvision(vhdr, eeg, vmrk.as_deref()).map(js).map_err(jerr)
    }
    pub fn load_set(&mut self, set: &[u8], fdt: Option<Vec<u8>>) -> Result<String, JsValue> {
        self.s.load_set(set, fdt.as_deref()).map(js).map_err(jerr)
    }
    // ------------------------------------------------- foundation models
    pub fn fm_device(&self) -> Result<String, JsValue> {
        self.s.fm_device().map(|d| d.name().to_string()).map_err(jerr)
    }
    pub fn fm_install(&mut self, model_id: &str, config: &str, weights: &[u8], device: &str) -> Result<String, JsValue> {
        self.s.fm_install(model_id, config, weights, device).map(js).map_err(jerr)
    }
    pub fn fm_embed(&mut self, json: &str, progress: Function) -> Result<String, JsValue> {
        let r: fxcore::session_fm::FmEmbedRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.fm_embed(&r, &|s: &str, f: f64| {
            let _ = progress.call2(&JsValue::NULL, &JsValue::from_str(s), &JsValue::from(f));
        }).map(js).map_err(jerr)
    }
    pub fn bo_install(&mut self, model_id: &str, role: &str, config: &str, weights: &[u8]) -> Result<String, JsValue> {
        self.s.bo_install(model_id, role, config, weights).map(js).map_err(jerr)
    }
    pub fn bo_recon(&mut self, json: &str, progress: Function) -> Result<String, JsValue> {
        let r: fxcore::session_bo::BoReconRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.bo_recon(&r, &|s: &str, f: f64| {
            let _ = progress.call2(&JsValue::NULL, &JsValue::from_str(s), &JsValue::from(f));
        }).map(js).map_err(jerr)
    }
    pub fn bo_trace(&mut self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_bo::BoTraceRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.bo_trace(&r).map(js).map_err(jerr)
    }
    pub fn eeg_install(&mut self, model_id: &str, kind: &str, weights: &[u8]) -> Result<String, JsValue> {
        self.s.eeg_install(model_id, kind, weights).map(js).map_err(jerr)
    }
    pub fn eeg_channel_map(&mut self) -> Result<String, JsValue> {
        self.s.eeg_channel_map().map(js).map_err(jerr)
    }
    pub fn eeg_recon(&mut self, json: &str, progress: Function) -> Result<String, JsValue> {
        let r: fxcore::session_bo::BoReconRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.eeg_recon(&r, &|s: &str, f: f64| {
            let _ = progress.call2(&JsValue::NULL, &JsValue::from_str(s), &JsValue::from(f));
        }).map(js).map_err(jerr)
    }
    pub fn eeg_trace(&mut self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_bo::BoTraceRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.eeg_trace(&r).map(js).map_err(jerr)
    }
    // SleepFM automatic sleep staging
    pub fn icalabel_install(&mut self, kind: &str, onnx: &[u8]) -> Result<String, JsValue> {
        self.s.icalabel_install(kind, onnx).map(js).map_err(jerr)
    }
    pub fn icalabel_status(&self) -> Result<String, JsValue> {
        self.s.icalabel_status().map(js).map_err(jerr)
    }
    pub fn icalabel_run(&mut self, kind: &str) -> Result<String, JsValue> {
        self.s.icalabel_run(kind).map(js).map_err(jerr)
    }
    pub fn sleepfm_install(&mut self, weights: &[u8]) -> Result<String, JsValue> {
        self.s.sleepfm_install(weights).map(js).map_err(jerr)
    }
    pub fn sleepfm_channels(&self) -> Result<String, JsValue> {
        self.s.sleepfm_channels().map(js).map_err(jerr)
    }
    pub fn sleepfm_stage(&mut self, json: &str, progress: Function) -> Result<String, JsValue> {
        let r: fxcore::session_sleepfm::SleepFmRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.sleepfm_stage(&r, &mut |s: &str, f: f64| {
            let _ = progress.call2(&JsValue::NULL, &JsValue::from_str(s), &JsValue::from(f));
        }).map(js).map_err(jerr)
    }
    // UBM fMRI: grayordinate layout, CIFTI input, cross-modal alignment
    pub fn fslr_install(&mut self, template: &[u8], glasser: &[u8], label_l: &[u8], label_r: &[u8], mid_l: &[u8], mid_r: &[u8]) -> Result<String, JsValue> {
        self.s.fslr_install(template, glasser, label_l, label_r, mid_l, mid_r).map(js).map_err(jerr)
    }
    pub fn fslr_mesh_pos(&self, h: usize) -> Result<Float32Array, JsValue> {
        self.s.fslr_mesh_pos(h).map(|v| Float32Array::from(&v[..])).map_err(jerr)
    }
    pub fn fslr_mesh_tri(&self, h: usize) -> Result<Uint32Array, JsValue> {
        self.s.fslr_mesh_tri(h).map(|v| Uint32Array::from(&v[..])).map_err(jerr)
    }
    pub fn fslr_vertex_patch(&self, h: usize) -> Result<js_sys::Int32Array, JsValue> {
        self.s.fslr_vertex_patch(h).map(|v| js_sys::Int32Array::from(&v[..])).map_err(jerr)
    }
    pub fn fm_load_cifti(&mut self, buf: &[u8], name: &str, tr: f64) -> Result<String, JsValue> {
        self.s.fm_load_cifti(buf, name, tr).map(js).map_err(jerr)
    }
    pub fn fm_cifti_events(&mut self, json: &str) -> Result<String, JsValue> {
        let v: Value = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.fm_cifti_events(&v).map(js).map_err(jerr)
    }
    pub fn fm_align(&self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_fmrifm::AlignRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.fm_align(&r).map(js).map_err(jerr)
    }
    pub fn fm_analyze(&mut self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_fm::FmAnalyzeRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.fm_analyze(&r).map(js).map_err(jerr)
    }
    pub fn fm_annotate(&mut self, json: &str, label: &str) -> Result<String, JsValue> {
        let segs: Vec<[f64; 2]> = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.fm_annotate(&segs, label).map(js).map_err(jerr)
    }
    pub fn sleep_load_hypnogram(&mut self, buf: &[u8], epoch: f64) -> Result<String, JsValue> {
        self.s.sleep_load_hypnogram(buf, epoch).map(js).map_err(jerr)
    }
    pub fn sleep_analyze(&mut self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_sleep::SleepRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.sleep_analyze(&r).map(js).map_err(jerr)
    }
    pub fn fmri_load(&mut self, buf: &[u8], name: &str, tr: f64) -> Result<String, JsValue> {
        self.s.fmri_load(buf, name, tr).map(js).map_err(jerr)
    }
    pub fn fmri_set_events(&mut self, json: &str) -> Result<String, JsValue> {
        let v: serde_json::Value = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.fmri_set_events(&v).map(js).map_err(jerr)
    }
    pub fn fmri_preprocess(&mut self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_fmri::FmriPreRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.fmri_preprocess(&r).map(js).map_err(jerr)
    }
    pub fn fmri_qc(&self) -> Result<String, JsValue> {
        self.s.fmri_qc_json().map(js).map_err(jerr)
    }
    pub fn fmri_volume(&self, kind: &str) -> Result<Float32Array, JsValue> {
        self.s.fmri_volume(kind).map(|v| Float32Array::from(&v[..])).map_err(jerr)
    }
    pub fn fmri_carpet(&self, rows: usize) -> Result<String, JsValue> {
        self.s.fmri_carpet(rows).map(js).map_err(jerr)
    }
    pub fn fmri_coreg(&mut self) -> Result<String, JsValue> {
        self.s.fmri_coreg().map(js).map_err(jerr)
    }
    pub fn fmri_glm(&mut self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_fmri::FmriGlmRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.fmri_glm(&r).map(js).map_err(jerr)
    }
    pub fn fmri_voxel(&self, i: usize, j: usize, k: usize) -> Result<String, JsValue> {
        self.s.fmri_voxel([i, j, k]).map(js).map_err(jerr)
    }
    pub fn fmri_rest(&mut self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_fmri::FmriRestRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.fmri_rest(&r).map(js).map_err(jerr)
    }
    pub fn mm_prior(&mut self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_multimodal::PriorRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.mm_prior(&r).map(js).map_err(jerr)
    }
    pub fn mm_prior_apply(&mut self, on: bool) -> Result<String, JsValue> {
        self.s.mm_prior_apply(on).map(js).map_err(jerr)
    }
    pub fn mm_compare(&mut self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_multimodal::CompareRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.mm_compare(&r).map(js).map_err(jerr)
    }
    pub fn mm_networks(&self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_multimodal::NetRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.mm_networks(&r).map(js).map_err(jerr)
    }
    pub fn tfr(&self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_analysis::TfrRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.tfr(&r).map(js).map_err(jerr)
    }
    pub fn cluster_test(&self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_analysis::ClusterRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.cluster_test(&r).map(js).map_err(jerr)
    }
    pub fn decode(&mut self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_analysis::DecodeRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.decode(&r).map(js).map_err(jerr)
    }
    pub fn group_add(&mut self, name: &str) -> Result<String, JsValue> {
        self.s.group_add(name).map(js).map_err(jerr)
    }
    pub fn group_list(&self) -> String {
        self.s.group_list().to_string()
    }
    pub fn group_remove(&mut self, i: usize) -> String {
        self.s.group_remove(i).to_string()
    }
    pub fn group_analyze(&self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_analysis::GroupRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.group_analyze(&r).map(js).map_err(jerr)
    }
    pub fn erp_measures(&self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_eeg::ErpRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.erp_measures(&r).map(js).map_err(jerr)
    }
    pub fn evoked_difference(&mut self, a: usize, b: usize) -> Result<String, JsValue> {
        self.s.evoked_difference(a, b).map(js).map_err(jerr)
    }
    pub fn montage_list(&self) -> String {
        fxcore::session::Session::montage_list().to_string()
    }
    /// name: standard montage, or "custom" with custom_json {names, pos, nasion, lpa, rpa}
    pub fn set_montage(&mut self, name: &str, custom_json: Option<String>) -> Result<String, JsValue> {
        let c: Option<serde_json::Value> = match custom_json { Some(s) => Some(serde_json::from_str(&s).map_err(|e| jerr(e.to_string()))?), None => None };
        self.s.set_montage(name, c.as_ref()).map(js).map_err(jerr)
    }
    pub fn set_reference(&mut self, kind: &str, chans_json: &str) -> Result<String, JsValue> {
        let ch: Vec<String> = serde_json::from_str(chans_json).unwrap_or_default();
        self.s.set_reference(kind, &ch).map(js).map_err(jerr)
    }
    pub fn set_modality(&mut self, m: &str) -> Result<String, JsValue> {
        self.s.set_modality(m).map(js).map_err(jerr)
    }
    pub fn set_bads(&mut self, bads_json: &str) -> Result<(), JsValue> {
        let b: Vec<String> = serde_json::from_str(bads_json).map_err(|e| jerr(e.to_string()))?;
        self.s.set_bads(b).map_err(jerr)
    }
    pub fn channels(&self) -> String {
        serde_json::to_string(&self.s.channels()).unwrap()
    }
    pub fn raw_window(&self, picks: &[u32], start: f64, dur: f64, n_out: usize) -> Float32Array {
        let p: Vec<usize> = picks.iter().map(|&x| x as usize).collect();
        Float32Array::from(&self.s.raw_window(&p, start, dur, n_out)[..])
    }
    pub fn find_events(&mut self, stim: &str) -> String {
        js(self.s.find_events(if stim.is_empty() { None } else { Some(stim) }))
    }
    pub fn set_events(&mut self, json: &str) -> Result<String, JsValue> {
        let ev: Vec<(i64, i64)> = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        Ok(js(self.s.set_events(ev)))
    }
    pub fn filter(&mut self, json: &str) -> Result<String, JsValue> {
        let p: FilterParams = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.filter(&p).map(js).map_err(jerr)
    }
    pub fn psd(&self, fmin: f64, fmax: f64, kind: &str) -> Result<String, JsValue> {
        self.s.psd(fmin, fmax, kind).map(js).map_err(jerr)
    }
    pub fn ica_fit(&mut self, n_comp: usize, seed: u32) -> Result<String, JsValue> {
        self.s.ica_fit(n_comp, seed as u64).map(js).map_err(jerr)
    }
    pub fn ica_sources_window(&self, start: f64, dur: f64, n_out: usize) -> Result<Float32Array, JsValue> {
        self.s.ica_sources_window(start, dur, n_out).map(|v| Float32Array::from(&v[..])).map_err(jerr)
    }
    pub fn ica_apply(&mut self, exclude: &[u32]) -> Result<String, JsValue> {
        let e: Vec<usize> = exclude.iter().map(|&x| x as usize).collect();
        self.s.ica_apply(&e).map(js).map_err(jerr)
    }
    pub fn make_epochs(&mut self, json: &str) -> Result<String, JsValue> {
        let r: EpochRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.make_epochs(&r).map(js).map_err(jerr)
    }
    pub fn evoked(&self, i: usize) -> Result<Float32Array, JsValue> {
        self.s.evoked(i).map(|(d, _, _)| Float32Array::from(&d[..])).map_err(jerr)
    }
    pub fn evoked_summary(&self, i: usize) -> Result<String, JsValue> {
        self.s.evoked_summary(i).map(js).map_err(jerr)
    }
    pub fn topo_layout(&self) -> String {
        js(self.s.topo_layout())
    }
    /// cond >= 0: evoked index; cond < 0: ICA component (-cond-1)
    pub fn topomap(&self, kind: &str, cond: i32, t_idx: usize) -> Result<Float32Array, JsValue> {
        self.s.topomap(kind, cond as i64, t_idx).map(|v| Float32Array::from(&v[..])).map_err(jerr)
    }

    // ---------------------------------------------------------------- MRI
    // ---------------------------------------------------------------- DBS
    pub fn dbs_install_template(&mut self, buf: &[u8]) -> Result<String, JsValue> {
        self.s.dbs_install_template(buf).map(js).map_err(jerr)
    }
    pub fn dbs_use_session_mri(&mut self) -> Result<String, JsValue> {
        self.s.dbs_use_session_mri().map(js).map_err(jerr)
    }
    pub fn dbs_load_preop(&mut self, buf: &[u8]) -> Result<String, JsValue> {
        self.s.dbs_load_preop(buf).map(js).map_err(jerr)
    }
    pub fn dbs_load_postop(&mut self, buf: &[u8], is_ct: bool) -> Result<String, JsValue> {
        self.s.dbs_load_postop(buf, is_ct).map(js).map_err(jerr)
    }
    pub fn dbs_normalize(&mut self, method: &str, grid: usize) -> Result<String, JsValue> {
        self.s.dbs_normalize(method, grid).map(js).map_err(jerr)
    }
    pub fn dbs_coregister(&mut self, method: &str, grid: usize, brain_shift: bool) -> Result<String, JsValue> {
        self.s.dbs_coregister(method, grid, brain_shift).map(js).map_err(jerr)
    }
    /// points: flat [x0,y0,z0,x1,...] in mm
    pub fn dbs_map_points(&self, pts: &[f64], from: &str, to: &str) -> Result<String, JsValue> {
        let p: Vec<[f64; 3]> = pts.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        self.s.dbs_map_points(&p, from, to).map(js).map_err(jerr)
    }
    pub fn dbs_lead_models(&self) -> String {
        js(self.s.dbs_lead_models())
    }
    pub fn dbs_detect_leads(&mut self, model: &str, threshold: f64) -> Result<String, JsValue> {
        let t = if threshold.is_finite() && threshold != 0.0 { Some(threshold) } else { None };
        self.s.dbs_detect_leads(model, t).map(js).map_err(jerr)
    }
    pub fn dbs_set_lead(&mut self, side: &str, tip: &[f64], entry: &[f64], model: &str) -> Result<String, JsValue> {
        if tip.len() != 3 || entry.len() != 3 {
            return Err(jerr("tip and entry need 3 coordinates".into()));
        }
        self.s.dbs_set_lead(side, [tip[0], tip[1], tip[2]], [entry[0], entry[1], entry[2]], model).map(js).map_err(jerr)
    }
    pub fn dbs_set_rotation(&mut self, side: &str, deg: f64) -> Result<String, JsValue> {
        self.s.dbs_set_rotation(side, deg).map(js).map_err(jerr)
    }
    pub fn dbs_orientation(&mut self, side: &str, method: &str) -> Result<String, JsValue> {
        self.s.dbs_orientation(side, method).map(js).map_err(jerr)
    }
    pub fn dbs_leads(&self) -> Result<String, JsValue> {
        self.s.dbs_leads().map(js).map_err(jerr)
    }
    pub fn dbs_artifact_mni(&self) -> Result<Float32Array, JsValue> {
        self.s.dbs_artifact_mni().map(|v| Float32Array::from(&v[..])).map_err(jerr)
    }
    pub fn dbs_load_preop_brain(&mut self, buf: &[u8]) -> Result<String, JsValue> {
        self.s.dbs_load_preop_brain(buf).map(js).map_err(jerr)
    }
    pub fn dbs_install_atlas(&mut self, name: &str, buf: &[u8]) -> Result<String, JsValue> {
        self.s.dbs_install_atlas(name, buf).map(js).map_err(jerr)
    }
    pub fn dbs_atlas_meshes(&self, name: &str, values: &[u32]) -> Result<String, JsValue> {
        self.s.dbs_atlas_meshes(name, values).map(js).map_err(jerr)
    }
    pub fn dbs_install_synthmorph(&mut self, buf: &[u8]) -> Result<String, JsValue> {
        self.s.dbs_install_synthmorph(buf).map(js).map_err(jerr)
    }
    pub fn dbs_install_mesh_atlas(&mut self, slug: &str, meta: &str, bin: &[u8]) -> Result<String, JsValue> {
        self.s.dbs_install_mesh_atlas(slug, meta, bin).map(js).map_err(jerr)
    }
    pub fn dbs_mesh_regions(&self, slug: &str, near_mm: f64, vta_mm: f64) -> Result<String, JsValue> {
        self.s.dbs_mesh_regions(slug, near_mm, vta_mm).map(js).map_err(jerr)
    }
    pub fn dbs_contact_regions(&self, name: &str) -> Result<String, JsValue> {
        self.s.dbs_contact_regions(name).map(js).map_err(jerr)
    }
    pub fn dbs_orientation_marker(&mut self, side: &str, method: &str, marker_mm: f64) -> Result<String, JsValue> {
        self.s.dbs_orientation_marker(side, method, marker_mm).map(js).map_err(jerr)
    }
    pub fn dbs_install_qc_template(&mut self, buf: &[u8]) -> Result<String, JsValue> {
        self.s.dbs_install_qc_template(buf).map(js).map_err(jerr)
    }
    pub fn dbs_install_qc_aseg(&mut self, buf: &[u8]) -> Result<String, JsValue> {
        self.s.dbs_install_qc_aseg(buf).map(js).map_err(jerr)
    }
    /// c, d: MNI mm (3 each); sigma <= 0 removes the refinement
    pub fn dbs_set_refine(&mut self, c: &[f64], d: &[f64], sigma: f64) -> Result<String, JsValue> {
        if c.len() != 3 || d.len() != 3 {
            return Err(jerr("centre and shift need 3 coordinates".into()));
        }
        self.s.dbs_set_refine([c[0], c[1], c[2]], [d[0], d[1], d[2]], sigma).map(js).map_err(jerr)
    }
    pub fn dbs_use_cached(&mut self, domain: &str, method: &str) -> Result<String, JsValue> {
        self.s.dbs_use_cached(domain, method).map(js).map_err(jerr)
    }
    pub fn dbs_qc(&mut self, domain: &str, src: &str, fine: bool) -> Result<String, JsValue> {
        self.s.dbs_qc(domain, src, fine).map(js).map_err(jerr)
    }
    pub fn dbs_qc_volume(&self, name: &str) -> Result<Uint8Array, JsValue> {
        self.s.dbs_qc_volume(name).map(|v| Uint8Array::from(&v[..])).map_err(jerr)
    }
    pub fn dbs_vta(&self, slug: &str, spheres_json: &str) -> Result<String, JsValue> {
        let v: Value = serde_json::from_str(spheres_json).map_err(|e| jerr(e.to_string()))?;
        self.s.dbs_vta(slug, &v).map(js).map_err(jerr)
    }
    /// rotation: NaN keeps none
    pub fn dbs_set_lead_rot(&mut self, side: &str, tip: &[f64], entry: &[f64], model: &str, rotation: f64) -> Result<String, JsValue> {
        if tip.len() != 3 || entry.len() != 3 {
            return Err(jerr("tip and entry need 3 coordinates".into()));
        }
        let r = if rotation.is_finite() { Some(rotation) } else { None };
        self.s.dbs_set_lead_rot(side, [tip[0], tip[1], tip[2]], [entry[0], entry[1], entry[2]], model, r).map(js).map_err(jerr)
    }
    pub fn dbs_load_preop_aseg(&mut self, buf: &[u8]) -> Result<String, JsValue> {
        self.s.dbs_load_preop_aseg(buf).map(js).map_err(jerr)
    }
    pub fn dbs_export_state(&self) -> Result<String, JsValue> {
        self.s.dbs_export_state().map(js).map_err(jerr)
    }
    pub fn dbs_import_state(&mut self, json: &str) -> Result<String, JsValue> {
        let v: Value = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.dbs_import_state(&v).map(js).map_err(jerr)
    }
    pub fn load_mri(&mut self, buf: &[u8]) -> Result<String, JsValue> {
        self.s.load_mri(buf).map(js).map_err(jerr)
    }
    pub fn dicom_begin(&mut self) {
        self.s.dicom_begin()
    }
    pub fn dicom_add(&mut self, name: &str, buf: &[u8]) -> Result<usize, JsValue> {
        self.s.dicom_add(name, buf).map_err(jerr)
    }
    pub fn dicom_series(&self) -> String {
        js(self.s.dicom_series())
    }
    pub fn dicom_finish(&mut self, uid: &str) -> Result<String, JsValue> {
        self.s.dicom_finish(if uid.is_empty() { None } else { Some(uid) }).map(js).map_err(jerr)
    }
    pub fn trans_from_landmarks(&mut self, json: &str) -> Result<String, JsValue> {
        let v: Value = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.trans_from_landmarks(&v).map(js).map_err(jerr)
    }
    pub fn ggseg(&mut self, atlas: usize) -> Result<String, JsValue> {
        self.s.ggseg(atlas).map(js).map_err(jerr)
    }
    pub fn t1(&self) -> Result<Uint8Array, JsValue> {
        self.s.t1().map(Uint8Array::from).map_err(jerr)
    }
    pub fn labels(&self) -> Result<Uint8Array, JsValue> {
        self.s.labels.as_deref().map(Uint8Array::from).ok_or_else(|| jerr("no labels".into()))
    }
    pub fn set_labels(&mut self, lab: Vec<u8>, cleanup: bool) -> Result<(), JsValue> {
        self.s.set_labels(lab, cleanup).map_err(jerr)
    }
    pub fn set_colormap(&mut self, json: &str) {
        if let Ok(v) = serde_json::from_str::<Value>(json) {
            self.s.set_dk_colors(&v);
        }
    }
    pub fn segment_cpu(&mut self, model: &str, bin: &[u8], progress: Function) -> Result<String, JsValue> {
        let pf = SyncFn(progress);
        let cb = move |l: usize, n: usize| pf.call(l as u32, n as u32);
        self.s.segment_cpu(model, bin, &cb).map(js).map_err(jerr)
    }
    /// opts: {"spacing": mm, "vol_spacing": mm (0 = cortex only), "mesh_mm": display mesh resolution, "deep_meshes": bool}
    pub fn build_anatomy(&mut self, opts: &str, progress: Function) -> Result<String, JsValue> {
        let cb = |s: &str, f: f64| {
            let _ = progress.call2(&JsValue::NULL, &JsValue::from_str(s), &JsValue::from(f));
        };
        let o: Value = serde_json::from_str(opts).map_err(|e| jerr(e.to_string()))?;
        self.s.build_anatomy_with(&o, &cb).map(js).map_err(jerr)
    }
    pub fn mni_registration(&mut self) -> Result<String, JsValue> {
        self.s.mni_registration().map(js).map_err(jerr)
    }
    /// Add an MNI-space atlas (gzipped NIfTI bytes + its index.json entry) to the subject.
    pub fn load_mni_atlas(&mut self, buf: &[u8], meta: &str) -> Result<String, JsValue> {
        self.s.load_mni_atlas(buf, meta).map(js).map_err(jerr)
    }
    pub fn combine_atlases(&mut self, a: usize, b: usize) -> Result<String, JsValue> {
        self.s.combine_atlases(a, b).map(js).map_err(jerr)
    }
    /// Subject-space label volume of an atlas (256^3, conformed LIA voxels; 0 = none, k+1 = parcel k).
    pub fn atlas_volume(&self, i: usize) -> Result<js_sys::Uint16Array, JsValue> {
        self.s.atlas_volume(i).map(|v| js_sys::Uint16Array::from(&v[..])).map_err(jerr)
    }
    pub fn vol_sources(&self) -> Result<String, JsValue> {
        self.s.vol_sources().map(js).map_err(jerr)
    }
    pub fn region_psd(&mut self, json: &str) -> Result<String, JsValue> {
        let r: SpectrumRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.region_psd(&r).map(js).map_err(jerr)
    }
    pub fn source_band_power(&mut self, json: &str) -> Result<String, JsValue> {
        let r: SpectrumRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.source_band_power(&r).map(js).map_err(jerr)
    }
    pub fn source_psd(&mut self, src: usize, json: &str) -> Result<String, JsValue> {
        let r: SpectrumRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.source_psd(src, &r).map(js).map_err(jerr)
    }
    pub fn surface_positions(&self, name: &str) -> Result<Float32Array, JsValue> {
        self.s.surface(name).map(|s| Float32Array::from(&s.flat_positions_f32()[..])).map_err(jerr)
    }
    pub fn surface_normals(&self, name: &str) -> Result<Float32Array, JsValue> {
        self.s.surface(name).map(|s| Float32Array::from(&s.flat_normals_f32()[..])).map_err(jerr)
    }
    pub fn surface_indices(&self, name: &str) -> Result<Uint32Array, JsValue> {
        self.s.surface(name).map(|s| Uint32Array::from(&s.flat_tris_u32()[..])).map_err(jerr)
    }
    pub fn sources(&self) -> Result<Float32Array, JsValue> {
        let an = self.s.anat.as_ref().ok_or_else(|| jerr("no anatomy".into()))?;
        let v: Vec<f32> = an.src.rr.iter().flat_map(|p| p.iter().map(|x| (*x * 1e3) as f32)).collect();
        Ok(Float32Array::from(&v[..]))
    }
    pub fn atlas(&self, i: usize) -> Result<String, JsValue> {
        self.s.atlas_json(i).map(js).map_err(jerr)
    }
    pub fn atlas_vertex_parcels(&self, i: usize, h: usize) -> Result<Uint32Array, JsValue> {
        self.s.atlas_vertex_parcels(i, h).map(|v| Uint32Array::from(&v[..])).map_err(jerr)
    }
    pub fn pial_to_src(&self, h: usize) -> Result<Uint32Array, JsValue> {
        self.s.pial_to_src(h).map(|v| Uint32Array::from(&v[..])).map_err(jerr)
    }

    // ------------------------------------- FreeSurfer files (neuroformats-rs)
    pub fn fs_load(&mut self, name: &str, buf: &[u8]) -> Result<String, JsValue> {
        self.s.fs_load(name, buf).map(js).map_err(jerr)
    }
    pub fn fs_list(&self) -> String {
        js(self.s.fs_list())
    }
    pub fn fs_clear(&mut self) {
        self.s.fs_clear()
    }
    pub fn fs_positions(&self, id: usize) -> Result<Float32Array, JsValue> {
        self.s.fs_positions(id).map(|v| Float32Array::from(&v[..])).map_err(jerr)
    }
    pub fn fs_faces(&self, id: usize) -> Result<Uint32Array, JsValue> {
        self.s.fs_faces(id).map(|v| Uint32Array::from(&v[..])).map_err(jerr)
    }
    pub fn fs_values(&self, id: usize) -> Result<Float32Array, JsValue> {
        self.s.fs_values(id).map(|v| Float32Array::from(&v[..])).map_err(jerr)
    }
    pub fn fs_label_vertices(&self, id: usize) -> Result<Uint32Array, JsValue> {
        self.s.fs_label_vertices(id).map(|v| Uint32Array::from(&v[..])).map_err(jerr)
    }
    pub fn fs_colors(&self, id: usize, lo: f64, hi: f64) -> Result<Uint8Array, JsValue> {
        self.s.fs_colors(id, lo, hi).map(|v| Uint8Array::from(&v[..])).map_err(jerr)
    }
    /// Mesh export (glTF / PLY / OBJ text) through neuroformats' BrainMesh.
    pub fn export_mesh(&self, fmt: &str, pos: &[f32], faces: &[u32], colors: Option<Vec<u8>>) -> Result<String, JsValue> {
        fxcore::fsurf::export_mesh(fmt, pos, faces, colors.as_deref()).map_err(jerr)
    }
    /// Noise covariance from an empty-room FIF recording.
    pub fn load_empty_room(&mut self, buf: &[u8]) -> Result<String, JsValue> {
        self.s.load_empty_room(buf).map(js).map_err(jerr)
    }

    // ------------------------------------------------------ coreg / source
    pub fn coregister(&mut self) -> Result<String, JsValue> {
        self.s.coregister().map(js).map_err(jerr)
    }
    pub fn set_trans(&mut self, json: &str) -> Result<String, JsValue> {
        let m: [[f64; 4]; 4] = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.set_trans(m).map(js).map_err(jerr)
    }
    pub fn load_trans(&mut self, buf: &[u8]) -> Result<String, JsValue> {
        self.s.load_trans(buf).map(js).map_err(jerr)
    }
    pub fn sensors_and_dig(&self) -> Result<String, JsValue> {
        self.s.sensors_and_dig().map(js).map_err(jerr)
    }
    pub fn sensor_layout(&self) -> Result<String, JsValue> {
        self.s.sensor_layout().map(js).map_err(jerr)
    }
    pub fn forward(&mut self) -> Result<String, JsValue> {
        self.s.forward().map(js).map_err(jerr)
    }
    pub fn inverse(&mut self, json: &str) -> Result<String, JsValue> {
        let r: InverseRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.inverse(&r).map(js).map_err(jerr)
    }
    pub fn stc(&self) -> Result<Float32Array, JsValue> {
        self.s.stc_data().map(Float32Array::from).map_err(jerr)
    }
    pub fn stc_parcels(&self, atlas: usize) -> Result<Float32Array, JsValue> {
        self.s.stc_parcels(atlas).map(|v| Float32Array::from(&v[..])).map_err(jerr)
    }
    pub fn connectivity(&mut self, json: &str) -> Result<String, JsValue> {
        let r: ConnRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.connectivity(&r).map(js).map_err(jerr)
    }
    // ---------------------------------------------------------------- HMM
    pub fn hmm_prepare(&mut self, json: &str) -> Result<String, JsValue> {
        let r: fxcore::session_hmm::HmmRequest = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        self.s.hmm_prepare(&r).map(js).map_err(jerr)
    }
    pub fn hmm_fit(&mut self, json: &str, progress: Function) -> Result<String, JsValue> {
        let o: fxcore::hmm::FitOptions = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        let cb = |s: &str, f: f64| {
            let _ = progress.call2(&JsValue::NULL, &JsValue::from_str(s), &JsValue::from(f));
        };
        self.s.hmm_fit(&o, &cb).map(js).map_err(jerr)
    }
    /// model input for the WebGPU fitter: [t, d, ...row-major data]
    pub fn hmm_series(&self) -> Result<js_sys::Float64Array, JsValue> {
        let (x, t, d) = self.s.hmm_series().map_err(jerr)?;
        let mut v = Vec::with_capacity(x.len() + 2);
        v.push(t as f64);
        v.push(d as f64);
        v.extend_from_slice(x);
        Ok(js_sys::Float64Array::from(&v[..]))
    }
    pub fn hmm_install(&mut self, json: &str) -> Result<String, JsValue> {
        let v: Value = serde_json::from_str(json).map_err(|e| jerr(e.to_string()))?;
        let p: fxcore::hmm::HmmParams = serde_json::from_value(v["params"].clone()).map_err(|e| jerr(e.to_string()))?;
        let f = |k: &str| -> Vec<f64> { v[k].as_array().map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default() };
        self.s
            .hmm_install(p, f("history"), f("init_logliks"), v["n_iter"].as_u64().unwrap_or(0) as usize, v["device"].as_str().unwrap_or("WebGPU"), v["ms"].as_f64().unwrap_or(0.0))
            .map(js)
            .map_err(jerr)
    }
    pub fn hmm_gamma(&self) -> Result<Float32Array, JsValue> {
        self.s.hmm_gamma().map(|v| Float32Array::from(&v[..])).map_err(jerr)
    }
    pub fn hmm_topo(&self, k: usize) -> Result<Float32Array, JsValue> {
        self.s.hmm_topo(k).map(|v| Float32Array::from(&v[..])).map_err(jerr)
    }
}

/// Fit an HMM with the WebGPU backend. `series` = [t, d, ...data] from
/// Engine.hmm_series; returns {params, history, init_logliks, n_iter, device}.
#[wasm_bindgen]
pub async fn hmm_fit_gpu(series: Vec<f64>, opts: String, progress: Function) -> Result<String, JsValue> {
    let (t, d) = (series[0] as usize, series[1] as usize);
    let s = fxcore::hmm::Series { x: series[2..].to_vec(), t, d };
    let o: fxcore::hmm::FitOptions = serde_json::from_str(&opts).map_err(|e| jerr(e.to_string()))?;
    let ctx = fxgpu::GpuContext::new().await.map_err(jerr)?;
    let dev = format!("WebGPU · {}", ctx.info.adapter);
    let cb = |m: &str, f: f64| {
        let _ = progress.call2(&JsValue::NULL, &JsValue::from_str(m), &JsValue::from(f));
    };
    let r = fxgpu::hmm::fit_gpu(&ctx, &s, &o, &cb).await.map_err(jerr)?;
    Ok(serde_json::json!({"params": r.params, "history": r.history, "init_logliks": r.init_logliks, "n_iter": r.n_iter, "device": dev}).to_string())
}

/// Brainchop inference on WebGPU. Returns raw labels (256^3) or rejects if no
/// adapter is available (the caller then falls back to the CPU path).
#[wasm_bindgen]
pub async fn segment_gpu(model: String, bin: Vec<u8>, conformed: Vec<u8>, progress: Function) -> Result<Uint8Array, JsValue> {
    let spec = fxcore::meshnet::model_spec(&model).ok_or_else(|| jerr("unknown model".into()))?;
    let net = fxcore::meshnet::MeshNet::load(spec, &bin).map_err(jerr)?;
    let mut ctx = fxgpu::GpuContext::new().await.map_err(jerr)?;
    let info = format!("{} ({})", ctx.info.adapter, ctx.info.backend);
    let _ = progress.call2(&JsValue::NULL, &JsValue::from_str(&info), &JsValue::from(-1));
    let cb = |l: usize, n: usize| {
        let _ = progress.call2(&JsValue::NULL, &JsValue::from(l as u32), &JsValue::from(n as u32));
    };
    let lab = fxgpu::infer_gpu(&mut ctx, &net, &conformed, &cb).await.map_err(jerr)?;
    Ok(Uint8Array::from(&lab[..]))
}

// ---------------------------------------------------------------------------
// MedSigLIP (Google Health AI Developer Foundations): the model is kept here,
// outside the session, so the async WebGPU path can use it; the session holds
// the rendered slices, their embeddings and the analyses.

mod msl {
    use fxcore::fm::siglip::{Builder, Config, Precision, Siglip, Tokenizer};
    use std::cell::RefCell;
    use std::rc::Rc;

    pub struct State {
        pub builder: Option<Builder>,
        pub tokenizer: Option<Tokenizer>,
        pub model: Option<Rc<Siglip>>,
        pub gpu: Option<Rc<(fxgpu::GpuContext, fxgpu::vit::VitGpu)>>,
        /// BiomedCLIP (Microsoft, MIT, ungated)
        pub bmc: Option<Rc<fxcore::fm::biomedclip::BiomedClip>>,
        /// model used by msl_embed_cpu / msl_analyze: "biomedclip" or "medsiglip"
        pub active: &'static str,
    }
    thread_local! {
        pub static ST: RefCell<State> = const { RefCell::new(State { builder: None, tokenizer: None, model: None, gpu: None, bmc: None, active: "biomedclip" }) };
    }
    pub fn begin(cfg: &str, tok: &str) -> Result<(), String> {
        let c = Config::from_json(cfg)?;
        let t = if tok.is_empty() { None } else { Some(Tokenizer::from_json(tok)?) };
        ST.with(|s| {
            let mut s = s.borrow_mut();
            s.builder = Some(Builder::new(c, Precision::F16));
            s.tokenizer = t;
            s.model = None;
            s.gpu = None;
        });
        Ok(())
    }
}

#[wasm_bindgen]
impl Engine {
    /// Start a MedSigLIP install: config.json and (for the text encoder)
    /// tokenizer.json; tensors follow with msl_put, then msl_finish.
    pub fn msl_begin(&mut self, config: &str, tokenizer: &str) -> Result<(), JsValue> {
        msl::begin(config, tokenizer).map_err(jerr)
    }
    /// One checkpoint tensor (raw little-endian bytes of `dtype`).
    pub fn msl_put(&mut self, name: &str, dtype: &str, shape: &str, bytes: &[u8]) -> Result<(), JsValue> {
        let shape: Vec<usize> = serde_json::from_str(shape).map_err(|e| jerr(e.to_string()))?;
        msl::ST.with(|s| {
            let mut s = s.borrow_mut();
            let b = s.builder.as_mut().ok_or("call msl_begin first")?;
            b.put(name, dtype, &shape, bytes)
        })
        .map_err(jerr)
    }
    /// Build the towers whose tensors arrived. Returns {vision, text, params}.
    pub fn msl_finish(&mut self) -> Result<String, JsValue> {
        msl::ST.with(|s| -> Result<String, String> {
            let mut s = s.borrow_mut();
            let mut b = s.builder.take().ok_or("call msl_begin first")?;
            let (logit_scale, logit_bias) = b.logit();
            let vision = if b.has_vision() { Some(b.build_vision()?) } else { None };
            let text = if b.has_text() { Some(b.build_text()?) } else { None };
            let cfg = b.cfg.clone();
            let has_tok = s.tokenizer.is_some();
            let m = fxcore::fm::siglip::Siglip { cfg: cfg.clone(), vision, text, logit_scale, logit_bias, tokenizer: s.tokenizer.take() };
            let out = serde_json::json!({"vision": m.vision.is_some(), "text": m.text.is_some() && has_tok, "params": b.n_params, "config": cfg});
            s.model = Some(std::rc::Rc::new(m));
            s.gpu = None;
            s.active = "medsiglip";
            Ok(out.to_string())
        })
        .map_err(jerr)
    }
    /// Install BiomedCLIP from open_clip_pytorch_model.bin and tokenizer.json.
    pub fn bmc_install(&mut self, bin: Vec<u8>, tokenizer: &str) -> Result<String, JsValue> {
        let ws = fxcore::fm::st::Weights::from_torch(&bin).map_err(jerr)?;
        drop(bin);
        let n = ws.n_params();
        let m = fxcore::fm::biomedclip::BiomedClip::from_weights(&ws, tokenizer).map_err(jerr)?;
        drop(ws);
        msl::ST.with(|s| {
            let mut s = s.borrow_mut();
            s.bmc = Some(std::rc::Rc::new(m));
            s.active = "biomedclip";
        });
        Ok(serde_json::json!({"vision": true, "text": true, "params": n, "model": "biomedclip"}).to_string())
    }
    /// Choose the model for the next slice run ("biomedclip" or "medsiglip").
    pub fn msl_use(&mut self, kind: &str) -> Result<(), JsValue> {
        msl::ST.with(|s| {
            let mut s = s.borrow_mut();
            match kind {
                "biomedclip" if s.bmc.is_some() => s.active = "biomedclip",
                "medsiglip" if s.model.is_some() => s.active = "medsiglip",
                _ => return Err(format!("{kind} is not loaded")),
            }
            Ok(())
        })
        .map_err(jerr)
    }
    pub fn msl_status(&self) -> String {
        msl::ST.with(|s| {
            let s = s.borrow();
            let m = s.model.as_ref();
            serde_json::json!({
                "vision": m.map(|m| m.vision.is_some()).unwrap_or(false),
                "text": m.map(|m| m.text.is_some() && m.tokenizer.is_some()).unwrap_or(false),
                "gpu": s.gpu.as_ref().map(|g| g.0.info.adapter.clone()),
                "slices": self.s.msl.slices.len(),
                "embedded": self.s.msl.emb.is_some(),
            })
            .to_string()
        })
    }
    /// Render T1 slices (JSON SliceRequest): normalised pixels for msl_embed_*.
    pub fn msl_slices(&mut self, req: &str) -> Result<Float32Array, JsValue> {
        let r: fxcore::session_medsiglip::SliceRequest = serde_json::from_str(req).map_err(|e| jerr(e.to_string()))?;
        let (pix, _) = self.s.msl_slices(&r).map_err(jerr)?;
        Ok(Float32Array::from(&pix[..]))
    }
    pub fn msl_n_images(&self) -> usize {
        self.s.msl.n_img
    }
    pub fn msl_thumbs(&self) -> Uint8Array {
        Uint8Array::from(&self.s.msl_thumbs()[..])
    }
    /// Image embeddings on the CPU threads (active model).
    pub fn msl_embed_cpu(&mut self, pix: &[f32], progress: Function) -> Result<String, JsValue> {
        let n = self.s.msl.n_img;
        let (active, bmc, m) = msl::ST.with(|s| {
            let s = s.borrow();
            (s.active, s.bmc.clone(), s.model.clone())
        });
        let say = |i: usize, f: f64, dev: &str| {
            let _ = progress.call2(&JsValue::NULL, &JsValue::from_str(&format!("{dev} on CPU threads: image {} of {n}", i + 1)), &JsValue::from(f));
        };
        let mut emb = Vec::new();
        if active == "biomedclip" {
            let b = bmc.ok_or_else(|| jerr("load BiomedCLIP first".into()))?;
            let per = 3 * fxcore::fm::biomedclip::IMAGE * fxcore::fm::biomedclip::IMAGE;
            if pix.len() != n * per {
                return Err(jerr("slices were rendered for another model".into()));
            }
            let bs = 8;
            let mut i0 = 0;
            while i0 < n {
                let nb = bs.min(n - i0);
                say(i0, i0 as f64 / n as f64, "BiomedCLIP");
                emb.extend(b.embed_images(&pix[i0 * per..(i0 + nb) * per], nb));
                i0 += nb;
            }
            return self.s.msl_set_embeddings(emb).map(js).map_err(jerr);
        }
        let m = m.ok_or_else(|| jerr("load MedSigLIP first".into()))?;
        let nl = m.cfg.vision.layers;
        let per = 3 * m.cfg.image_size * m.cfg.image_size;
        if pix.len() != n * per {
            return Err(jerr("slices were rendered for another model".into()));
        }
        // a few images per pass keeps memory bounded
        let bs = 2;
        let mut i0 = 0;
        while i0 < n {
            let nb = bs.min(n - i0);
            let e = m.embed_images(&pix[i0 * per..(i0 + nb) * per], nb, &mut |l| say(i0, (i0 * nl + l * nb) as f64 / (n * nl) as f64, "MedSigLIP")).map_err(jerr)?;
            emb.extend(e);
            i0 += nb;
        }
        self.s.msl_set_embeddings(emb).map(js).map_err(jerr)
    }
    pub fn msl_set_embeddings(&mut self, emb: Vec<f32>) -> Result<String, JsValue> {
        self.s.msl_set_embeddings(emb).map(js).map_err(jerr)
    }
    /// Analyse the embedded slices (JSON AnalyzeRequest); embeds the prompts
    /// and query with the text encoder when it is loaded.
    pub fn msl_analyze(&mut self, req: &str) -> Result<String, JsValue> {
        let mut r: fxcore::session_medsiglip::AnalyzeRequest = serde_json::from_str(req).map_err(|e| jerr(e.to_string()))?;
        let (active, bmc, m) = msl::ST.with(|s| {
            let s = s.borrow();
            (s.active, s.bmc.clone(), s.model.clone())
        });
        let mut texts = r.prompts.clone();
        if !r.query.trim().is_empty() {
            texts.push(r.query.clone());
        }
        let (te, scale, bias, has_text) = if active == "biomedclip" {
            let b = bmc.ok_or_else(|| jerr("load BiomedCLIP first".into()))?;
            (if texts.is_empty() { vec![] } else { b.embed_texts(&texts) }, b.logit_scale, None, true)
        } else {
            let m = m.ok_or_else(|| jerr("load MedSigLIP first".into()))?;
            let has_text = m.text.is_some() && m.tokenizer.is_some();
            if !has_text {
                r.prompts.clear();
                r.query.clear();
                texts.clear();
            }
            (if texts.is_empty() { vec![] } else { m.embed_texts(&texts).map_err(jerr)? }, m.logit_scale, Some(m.logit_bias), has_text)
        };
        let mut v = fxcore::session_medsiglip::analyze(&self.s.msl, &r, &te, scale, bias).map_err(jerr)?;
        v["text_encoder"] = serde_json::json!(has_text);
        v["model"] = serde_json::json!(active);
        self.s.msl.last = Some(v.clone());
        Ok(v.to_string())
    }
}

/// MedSigLIP image embeddings on WebGPU (weights uploaded on first use and
/// kept). Returns the normalised embeddings, n x d.
#[wasm_bindgen]
pub async fn msl_embed_gpu(pix: Vec<f32>, n: usize, progress: Function) -> Result<Float32Array, JsValue> {
    let m = msl::ST.with(|s| s.borrow().model.clone()).ok_or_else(|| jerr("load MedSigLIP first".into()))?;
    let v = m.vision.as_ref().ok_or_else(|| jerr("the MedSigLIP image encoder is not loaded".into()))?;
    let mut g = msl::ST.with(|s| s.borrow().gpu.clone());
    if g.is_none() {
        let _ = progress.call2(&JsValue::NULL, &JsValue::from_str("uploading MedSigLIP to the GPU"), &JsValue::from(0.0));
        let ctx = fxgpu::GpuContext::new().await.map_err(jerr)?;
        let vg = fxgpu::vit::VitGpu::new(&ctx, v, &m.cfg, 4).map_err(jerr)?;
        let rc = std::rc::Rc::new((ctx, vg));
        msl::ST.with(|s| s.borrow_mut().gpu = Some(rc.clone()));
        g = Some(rc);
    }
    let g = g.unwrap();
    let adapter = g.0.info.adapter.clone();
    let e = g
        .1
        .embed(&g.0, v, &pix, n, &mut |a, b| {
            let _ = progress.call2(&JsValue::NULL, &JsValue::from_str(&format!("MedSigLIP on WebGPU ({adapter})")), &JsValue::from(a as f64 / b.max(1) as f64));
        })
        .await
        .map_err(jerr)?;
    Ok(Float32Array::from(&e[..]))
}
