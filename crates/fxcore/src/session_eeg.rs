//! EEG support in the session: modality choice (MEG or EEG source imaging),
//! electrode montages, re-referencing, the average-reference projector, and
//! the 3-layer BEM EEG forward model.

use crate::fif::{self, DigPoint, Projector};
use crate::forward::BemModel;
use crate::geom::*;
use crate::session::{Res, Session};
use serde_json::{json, Value};

static MONTAGES: &str = include_str!("../data/montages.json");

/// MNE FIFFV_PROJ_ITEM_EEG_AVREF
const PROJ_EEG_AVREF: i32 = 10;

/// Head coordinate frame (Neuromag convention) from the three fiducials:
/// x through LPA→RPA, origin at the foot of the nasion on that line, y towards
/// the nasion, z up. Returns (origin, [ex, ey, ez]).
pub fn head_frame(nas: V3, lpa: V3, rpa: V3) -> (V3, [V3; 3]) {
    let ex0 = sub(rpa, lpa);
    let alpha = dot(sub(nas, lpa), ex0) / dot(ex0, ex0);
    let ex = normalize(ex0);
    let o = add(scale(lpa, 1.0 - alpha), scale(rpa, alpha));
    let ey = normalize(sub(nas, o));
    let ez = cross(ex, ey);
    (o, [ex, ey, ez])
}

fn to_head(p: V3, f: &(V3, [V3; 3])) -> V3 {
    let d = sub(p, f.0);
    [dot(d, f.1[0]), dot(d, f.1[1]), dot(d, f.1[2])]
}

/// Canonical electrode name for matching: upper case, without "EEG" prefixes,
/// reference suffixes and spaces; old 10-20 names mapped to 10-10 names.
pub fn canon_name(n: &str) -> String {
    let mut s = n.trim().to_ascii_uppercase();
    for p in ["EEG ", "EEG-", "EEG"] {
        if s.starts_with(p) && s.len() > p.len() {
            s = s[p.len()..].to_string();
            break;
        }
    }
    for suf in ["-REF", "-AVG", "-LE", "-RE", "-AR", "-M1", "-M2", "-A1", "-A2", "-CZ"] {
        if s.ends_with(suf) && s.len() > suf.len() {
            s.truncate(s.len() - suf.len());
            break;
        }
    }
    s.retain(|c| c != ' ');
    match s.as_str() {
        "T3" => "T7".into(),
        "T4" => "T8".into(),
        "T5" => "P7".into(),
        "T6" => "P8".into(),
        _ => s,
    }
}

/// Electrode positions of a bundled standard montage in its head frame
/// (metres), keyed by canonical name (first occurrence wins).
pub fn montage_head_positions(name: &str) -> Vec<(String, V3)> {
    let all: Value = serde_json::from_str(MONTAGES).unwrap_or(json!({}));
    let m = &all[name];
    let (Some(names), Some(pos)) = (m["names"].as_array(), m["pos"].as_array()) else { return vec![] };
    let frame = match (v3(&m["nasion"]), v3(&m["lpa"]), v3(&m["rpa"])) {
        (Some(n), Some(l), Some(r)) => head_frame(n, l, r),
        _ => ([0.0; 3], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    };
    let mut out: Vec<(String, V3)> = vec![];
    for (n, p) in names.iter().zip(pos) {
        if let (Some(n), Some(p)) = (n.as_str(), v3(p)) {
            let c = canon_name(n);
            if !out.iter().any(|(k, _)| *k == c) {
                out.push((c, to_head(p, &frame)));
            }
        }
    }
    out
}

fn v3(v: &Value) -> Option<V3> {
    let a = v.as_array()?;
    Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?])
}

impl Session {
    pub fn montage_list() -> Value {
        let m: Value = serde_json::from_str(MONTAGES).unwrap_or(json!({}));
        json!(m.as_object().map(|o| o.iter().map(|(k, v)| json!({"name": k, "n": v["names"].as_array().map_or(0, |a| a.len())})).collect::<Vec<_>>()).unwrap_or_default())
    }

    /// Set electrode positions from a standard montage (`name`) or a custom one
    /// (`custom`: {names, pos (m), nasion, lpa, rpa}; positions in any frame
    /// defined by the fiducials). Positions are stored in the head frame and
    /// the digitization is replaced by the fiducials and electrodes, so the
    /// usual coregistration (ICP of the electrodes to the scalp) works.
    pub fn set_montage(&mut self, name: &str, custom: Option<&Value>) -> Res<Value> {
        let all: Value;
        let m = match custom {
            Some(c) => c,
            None => {
                all = serde_json::from_str(MONTAGES).map_err(|e| e.to_string())?;
                all.get(name).ok_or(format!("unknown montage {name}"))?
            }
        };
        let names: Vec<String> = m["names"].as_array().ok_or("montage has no names")?.iter().filter_map(|s| s.as_str().map(String::from)).collect();
        let pos: Vec<V3> = m["pos"].as_array().ok_or("montage has no positions")?.iter().filter_map(v3).collect();
        if names.len() != pos.len() || names.is_empty() {
            return Err("montage names and positions differ in length".into());
        }
        let (nas, lpa, rpa) = (v3(&m["nasion"]), v3(&m["lpa"]), v3(&m["rpa"]));
        let frame = match (nas, lpa, rpa) {
            (Some(n), Some(l), Some(r)) => head_frame(n, l, r),
            _ => ([0.0; 3], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        };
        let lookup: std::collections::HashMap<String, usize> = names.iter().enumerate().map(|(i, n)| (canon_name(n), i)).collect();
        let info = self.info.as_mut().ok_or("load a recording first")?;
        let mut matched = vec![];
        let mut unmatched = vec![];
        let mut dig = vec![];
        for (k, (p, ident)) in [(lpa, 1), (nas, 2), (rpa, 3)].into_iter().enumerate() {
            let _ = k;
            if let Some(p) = p {
                dig.push(DigPoint { kind: fif::FIFFV_POINT_CARDINAL, ident, r: to_head(p, &frame), coord_frame: 4 });
            }
        }
        for c in info.chs.iter_mut() {
            let t = c.type_str();
            if !(t == "eeg" || t == "misc") {
                continue;
            }
            match lookup.get(&canon_name(&c.name)) {
                Some(&i) => {
                    let r = to_head(pos[i], &frame);
                    c.loc = [0.0; 12];
                    for j in 0..3 {
                        c.loc[j] = r[j] as f32;
                    }
                    if t == "misc" {
                        c.kind = fif::FIFFV_EEG_CH;
                        c.unit = fif::FIFF_UNIT_V;
                        c.coil_type = 1;
                    }
                    dig.push(DigPoint { kind: 3, ident: matched.len() as i32 + 1, r, coord_frame: 4 });
                    matched.push(c.name.clone());
                }
                None if t == "eeg" => unmatched.push(c.name.clone()),
                None => {}
            }
        }
        if matched.is_empty() {
            return Err(format!("no channel names match the {} montage", if custom.is_some() { "custom" } else { name }));
        }
        info.dig = dig;
        self.head_mri = None;
        self.coreg = None;
        self.after_channel_change();
        Ok(json!({"montage": if custom.is_some() { "custom" } else { name }, "matched": matched.len(), "unmatched": unmatched, "n_dig": self.info.as_ref().unwrap().dig.len()}))
    }

    /// Re-reference the EEG channels: "average" (mean of the good EEG channels)
    /// or to the mean of `chans`. Source imaging always adds the average
    /// reference projector, which makes it independent of the reference.
    pub fn set_reference(&mut self, kind: &str, chans: &[String]) -> Res<Value> {
        let info = self.info.as_ref().ok_or("load a recording first")?;
        let eeg: Vec<usize> = info.pick_str("eeg");
        if eeg.is_empty() {
            return Err("the recording has no EEG channels".into());
        }
        let refs: Vec<usize> = if kind == "average" {
            eeg.iter().cloned().filter(|&c| !info.bads.contains(&info.chs[c].name)).collect()
        } else {
            chans.iter().map(|n| info.chs.iter().position(|c| &c.name == n).ok_or(format!("no channel {n}"))).collect::<Res<Vec<_>>>()?
        };
        if refs.is_empty() {
            return Err("no reference channels".into());
        }
        let nt = self.n_times;
        let mut r = vec![0.0f64; nt];
        for &c in &refs {
            for t in 0..nt {
                r[t] += self.data[c * nt + t] as f64;
            }
        }
        let w = 1.0 / refs.len() as f64;
        for &c in &eeg {
            for t in 0..nt {
                self.data[c * nt + t] = (self.data[c * nt + t] as f64 - w * r[t]) as f32;
            }
        }
        let desc = if kind == "average" { "average".to_string() } else { chans.join("+") };
        self.eeg_ref = desc.clone();
        self.noise_cov = None;
        self.inv = None;
        self.epochs.clear();
        self.evokeds.clear();
        Ok(json!({"reference": desc, "n_eeg": eeg.len()}))
    }

    /// Average-reference projector over the good EEG channels in the picks.
    pub(crate) fn ensure_avg_ref_proj(&mut self) {
        let info = match self.info.as_mut() {
            Some(i) => i,
            None => return,
        };
        let names: Vec<String> = info.chs.iter().filter(|c| c.type_str() == "eeg" && !info.bads.contains(&c.name)).map(|c| c.name.clone()).collect();
        info.projs.retain(|p| p.kind != PROJ_EEG_AVREF);
        if names.is_empty() {
            return;
        }
        let n = names.len();
        info.projs.push(Projector { desc: "Average EEG reference".into(), kind: PROJ_EEG_AVREF, active: true, ch_names: names, nvec: 1, data: vec![1.0 / (n as f64).sqrt(); n] });
    }

    /// Choose MEG or EEG for source imaging ("auto": MEG when present).
    pub fn set_modality(&mut self, m: &str) -> Res<Value> {
        if !matches!(m, "auto" | "meg" | "eeg") {
            return Err(format!("unknown modality {m}"));
        }
        self.modality = m.to_string();
        self.after_channel_change();
        Ok(json!({"modality": self.active_modality(), "n_picks": self.meg_picks.len()}))
    }

    pub fn active_modality(&self) -> &'static str {
        let info = match &self.info {
            Some(i) => i,
            None => return "meg",
        };
        match self.modality.as_str() {
            "eeg" => "eeg",
            "meg" => "meg",
            _ => {
                if info.chs.iter().any(|c| c.is_meg()) {
                    "meg"
                } else {
                    "eeg"
                }
            }
        }
    }

    /// Recompute the picks used for source imaging and invalidate what depends on them.
    pub(crate) fn compute_picks(&mut self) {
        let eeg = self.active_modality() == "eeg";
        if let Some(info) = &self.info {
            self.meg_picks = info
                .chs
                .iter()
                .enumerate()
                .filter(|(_, c)| if eeg { c.type_str() == "eeg" } else { c.is_meg() })
                .filter(|(_, c)| !info.bads.contains(&c.name))
                .map(|(i, _)| i)
                .collect();
        }
    }

    pub(crate) fn after_channel_change(&mut self) {
        self.compute_picks();
        self.gain = None;
        self.inv = None;
        self.noise_cov = None;
        self.build_topos();
    }

    /// 3-layer BEM EEG forward (scalp, outer skull, inner skull; conductivities
    /// 0.3, 0.006, 0.3 S/m, isolated-problem approach), electrodes projected
    /// onto the scalp.
    pub(crate) fn eeg_forward(&mut self) -> Res<Value> {
        let t0 = crate::clock::now_ms();
        let info = self.info.as_ref().ok_or("no recording")?;
        let an = self.anat.as_ref().ok_or("no anatomy")?;
        let t = self.head_mri.ok_or("no coregistration")?;
        let missing: Vec<String> = self.meg_picks.iter().map(|&c| &info.chs[c]).filter(|c| c.loc[0] == 0.0 && c.loc[1] == 0.0 && c.loc[2] == 0.0).map(|c| c.name.clone()).collect();
        if !missing.is_empty() {
            return Err(format!("{} EEG channels have no position (set a montage or mark them bad): {}", missing.len(), missing.iter().take(8).cloned().collect::<Vec<_>>().join(", ")));
        }
        let grade = if self.eeg_bem_grade == 0 { 3 } else { self.eeg_bem_grade.clamp(2, 4) };
        let mut surfs = vec![];
        for s in [&an.scalp, &an.outer_skull, &an.inner_skull] {
            let mut s = crate::mri::ico_subset(s, grade);
            s.scale(1e-3);
            surfs.push(s);
        }
        let t1 = crate::clock::now_ms();
        let bem = BemModel::new(surfs.clone(), &[0.3, 0.006, 0.3]);
        let t2 = crate::clock::now_ms();
        let els: Vec<V3> = self
            .meg_picks
            .iter()
            .map(|&c| {
                let l = info.chs[c].loc;
                let p = t.apply([l[0] as f64, l[1] as f64, l[2] as f64]);
                let (tri, w) = crate::forward::nearest_on_surface(&surfs[0], p);
                let tr = surfs[0].tris[tri];
                let mut q = [0.0; 3];
                for k in 0..3 {
                    q = add(q, scale(surfs[0].rr[tr[k]], w[k]));
                }
                q
            })
            .collect();
        let sol = bem.specify_els(&els);
        let g = bem.eeg_pot(&an.src.rr, &sol);
        let t3 = crate::clock::now_ms();
        let nv = surfs[0].rr.len();
        self.gain = Some(g);
        self.inv = None;
        Ok(json!({"ms": t3 - t0, "bem_ms": t2 - t1, "field_ms": t3 - t2, "n_src": an.src.rr.len(), "n_chan": self.meg_picks.len(), "bem_vertices": 3 * nv, "modality": "eeg", "layers": 3}))
    }
}

// ------------------------------------------------------------------ ERP tools

#[derive(serde::Deserialize)]
#[serde(default)]
pub struct ErpRequest {
    pub condition: usize,
    /// channel type: "eeg", "mag", "grad"
    pub kind: String,
    pub tmin: f64,
    pub tmax: f64,
    /// "peak_pos", "peak_neg", "peak_abs", "mean", "area50" (fractional area latency)
    pub measure: String,
}
impl Default for ErpRequest {
    fn default() -> Self {
        ErpRequest { condition: 0, kind: "eeg".into(), tmin: 0.08, tmax: 0.12, measure: "peak_neg".into() }
    }
}

impl Session {
    /// ERP/ERF measures per channel in a time window: peak amplitude and latency
    /// (MNE `get_peak` semantics: positive, negative or absolute), mean amplitude,
    /// or 50 % fractional area latency (Luck 2014; area of the rectified signal).
    pub fn erp_measures(&self, req: &ErpRequest) -> Res<Value> {
        let info = self.info.as_ref().ok_or("no recording")?;
        let ev = self.evokeds.get(req.condition).ok_or("make epochs first")?;
        let dt = 1.0 / self.sfreq;
        let t = |i: usize| ev.tmin + i as f64 * dt;
        let i0 = (0..ev.nt).find(|&i| t(i) >= req.tmin - 1e-9).ok_or("window outside the epoch")?;
        let i1 = (0..ev.nt).rev().find(|&i| t(i) <= req.tmax + 1e-9).ok_or("window outside the epoch")?;
        if i1 < i0 {
            return Err("empty time window".into());
        }
        let picks: Vec<usize> = info.pick_str(&req.kind).into_iter().filter(|&c| !info.bads.contains(&info.chs[c].name)).collect();
        if picks.is_empty() {
            return Err(format!("no good {} channels", req.kind));
        }
        let mut rows = vec![];
        for &c in &picks {
            let x = &ev.data[c * ev.nt..(c + 1) * ev.nt];
            let (val, lat) = match req.measure.as_str() {
                "mean" => ((i0..=i1).map(|i| x[i] as f64).sum::<f64>() / (i1 - i0 + 1) as f64, f64::NAN),
                "area50" => {
                    let tot: f64 = (i0..=i1).map(|i| (x[i] as f64).abs()).sum();
                    let mut acc = 0.0;
                    let mut k = i1;
                    for i in i0..=i1 {
                        acc += (x[i] as f64).abs();
                        if acc >= 0.5 * tot {
                            k = i;
                            break;
                        }
                    }
                    (tot * dt, t(k))
                }
                m => {
                    let score = |v: f64| match m {
                        "peak_pos" => v,
                        "peak_neg" => -v,
                        _ => v.abs(),
                    };
                    let k = (i0..=i1).max_by(|&a, &b| score(x[a] as f64).partial_cmp(&score(x[b] as f64)).unwrap()).unwrap();
                    (x[k] as f64, t(k))
                }
            };
            rows.push(json!({"name": info.chs[c].name, "value": val, "latency": if lat.is_nan() { Value::Null } else { json!(lat) }}));
        }
        Ok(json!({"condition": ev.name, "measure": req.measure, "kind": req.kind, "tmin": t(i0), "tmax": t(i1), "unit": if req.kind == "eeg" { "V" } else if req.kind == "grad" { "T/m" } else { "T" }, "channels": rows}))
    }

    /// Difference wave a − b, added as a new condition (nave combined as in MNE
    /// `combine_evoked(weights=[1, -1])`: 1 / (1/na + 1/nb)).
    pub fn evoked_difference(&mut self, a: usize, b: usize) -> Res<Value> {
        let ea = self.evokeds.get(a).ok_or("no such condition")?;
        let eb = self.evokeds.get(b).ok_or("no such condition")?;
        if ea.nt != eb.nt || (ea.tmin - eb.tmin).abs() > 1e-9 {
            return Err("conditions have different time axes".into());
        }
        let data: Vec<f32> = ea.data.iter().zip(&eb.data).map(|(x, y)| x - y).collect();
        let nave = (1.0 / (1.0 / ea.nave as f64 + 1.0 / eb.nave as f64)).round().max(1.0) as usize;
        let name = format!("{} − {}", ea.name, eb.name);
        let (nt, tmin) = (ea.nt, ea.tmin);
        self.evokeds.push(crate::session::Evoked { name: name.clone(), data, nave, n_rejected: 0, nt, tmin });
        Ok(json!({"index": self.evokeds.len() - 1, "name": name, "nave": nave, "n_times": nt, "tmin": tmin}))
    }
}
