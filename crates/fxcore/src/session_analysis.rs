//! Sensor-level analyses through the session: Morlet time-frequency power and
//! inter-trial coherence, spatio-temporal cluster permutation tests, time-resolved
//! decoding, DICS source power, and a multi-subject group store with group
//! cluster statistics, grand averages and group decoding.

use crate::session::{Res, Session};
use crate::stats;
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize, Clone)]
#[serde(default)]
pub struct TfrRequest {
    pub condition: usize,
    /// "grad" | "mag" | "eeg" | "all" | a channel name
    pub kind: String,
    pub fmin: f64,
    pub fmax: f64,
    pub n_freqs: usize,
    /// cycles per wavelet; <= 0 means freqs / 2 (MNE tutorials)
    pub n_cycles: f64,
    pub baseline: Option<(f64, f64)>,
    /// "logratio" | "ratio" | "percent" | "zscore" | "mean" | "none" (MNE `rescale`)
    pub mode: String,
    pub decim: usize,
}
impl Default for TfrRequest {
    fn default() -> Self {
        TfrRequest { condition: 0, kind: "all".into(), fmin: 4.0, fmax: 40.0, n_freqs: 25, n_cycles: 0.0, baseline: Some((f64::NEG_INFINITY, 0.0)), mode: "logratio".into(), decim: 0 }
    }
}

#[derive(Deserialize, Clone)]
#[serde(default)]
pub struct ClusterRequest {
    pub cond_a: usize,
    /// second condition (independent F test across trials); None: condition A against zero (sign flips)
    pub cond_b: Option<usize>,
    pub kind: String,
    pub tmin: f64,
    pub tmax: f64,
    pub n_perm: usize,
    pub threshold: Option<f64>,
    pub tail: i32,
    pub decim: usize,
    pub seed: u64,
}
impl Default for ClusterRequest {
    fn default() -> Self {
        ClusterRequest { cond_a: 0, cond_b: Some(1), kind: "".into(), tmin: 0.0, tmax: f64::INFINITY, n_perm: 1000, threshold: None, tail: 0, decim: 0, seed: 42 }
    }
}

#[derive(Deserialize, Clone)]
#[serde(default)]
pub struct DecodeRequest {
    pub cond_a: usize,
    pub cond_b: usize,
    /// "all" (every source-imaging channel) | "grad" | "mag" | "eeg"
    pub kind: String,
    pub tmin: f64,
    pub tmax: f64,
    pub decim: usize,
    pub n_splits: usize,
}
impl Default for DecodeRequest {
    fn default() -> Self {
        DecodeRequest { cond_a: 0, cond_b: 1, kind: "all".into(), tmin: f64::NEG_INFINITY, tmax: f64::INFINITY, decim: 0, n_splits: 5 }
    }
}

#[derive(Deserialize, Clone)]
#[serde(default)]
pub struct GroupRequest {
    pub cond_a: String,
    /// empty: condition A against zero
    pub cond_b: String,
    pub kind: String,
    pub tmin: f64,
    pub tmax: f64,
    pub n_perm: usize,
    pub threshold: Option<f64>,
    pub decim: usize,
}
impl Default for GroupRequest {
    fn default() -> Self {
        GroupRequest { cond_a: "".into(), cond_b: "".into(), kind: "".into(), tmin: 0.0, tmax: f64::INFINITY, n_perm: 1024, threshold: None, decim: 0 }
    }
}

/// One subject in the group store: evoked responses of the source-imaging channels.
pub struct GroupSubject {
    pub name: String,
    pub ch_names: Vec<String>,
    pub ch_kinds: Vec<String>,
    pub ch_pos: Vec<[f64; 2]>,
    pub sfreq: f64,
    pub tmin: f64,
    pub nt: usize,
    /// (condition, nave, n_ch x nt)
    pub conds: Vec<(String, usize, Vec<f32>)>,
    /// time-resolved decoding of this subject: (label, tmin, tstep, AUC)
    pub auc: Option<(String, f64, f64, Vec<f64>)>,
}

/// MNE `rescale` of a (n_freq x n_times) power map in place.
fn rescale(p: &mut [f64], nf: usize, nt: usize, b0: usize, b1: usize, mode: &str) {
    if mode == "none" || b1 <= b0 {
        return;
    }
    for f in 0..nf {
        let row = &mut p[f * nt..(f + 1) * nt];
        let base = &row[b0..b1];
        let m = base.iter().sum::<f64>() / base.len() as f64;
        let sd = (base.iter().map(|v| (v - m).powi(2)).sum::<f64>() / base.len() as f64).sqrt();
        for v in row.iter_mut() {
            *v = match mode {
                "mean" => *v - m,
                "ratio" => *v / m,
                "logratio" => (*v / m).log10(),
                "percent" => (*v - m) / m,
                "zscore" => (*v - m) / sd,
                _ => *v,
            };
        }
    }
}

fn auto_decim(n: usize, target: usize, req: usize) -> usize {
    if req > 0 {
        req
    } else {
        ((n as f64 / target as f64).ceil() as usize).max(1)
    }
}

/// Channel adjacency for cluster tests: Delaunay neighbours of the 2D sensor
/// positions; channels sharing a position (planar gradiometer pairs) are
/// neighbours of each other and of the neighbours of that position.
pub fn sensor_adjacency(pos: &[[f64; 2]]) -> Vec<Vec<usize>> {
    let n = pos.len();
    let mut uniq: Vec<[f64; 2]> = vec![];
    let mut site = vec![0usize; n];
    for (i, p) in pos.iter().enumerate() {
        match uniq.iter().position(|q| (q[0] - p[0]).abs() < 1e-9 && (q[1] - p[1]).abs() < 1e-9) {
            Some(k) => site[i] = k,
            None => {
                site[i] = uniq.len();
                uniq.push(*p);
            }
        }
    }
    let sadj = if uniq.len() >= 3 { stats::delaunay_adjacency(&uniq) } else { (0..uniq.len()).map(|i| (0..uniq.len()).filter(|&j| j != i).collect()).collect() };
    (0..n)
        .map(|i| {
            (0..n)
                .filter(|&j| j != i && (site[j] == site[i] || sadj[site[i]].contains(&site[j])))
                .collect()
        })
        .collect()
}

impl Session {
    /// Channels (indices into info.chs) of a kind among the source-imaging picks,
    /// with their 2D topomap positions.
    fn analysis_channels(&self, kind: &str) -> Res<(Vec<usize>, Vec<[f64; 2]>)> {
        let info = self.info()?;
        let kind = if kind.is_empty() { self.default_stat_kind() } else { kind.to_string() };
        if kind != "all" && !["grad", "mag", "eeg"].contains(&kind.as_str()) {
            let c = info.chs.iter().position(|c| c.name == kind).ok_or(format!("no channel {kind}"))?;
            return Ok((vec![c], vec![[0.0, 0.0]]));
        }
        let mut chans = vec![];
        let mut pos = vec![];
        for (k, t) in &self.topos {
            if kind != "all" && *k != kind {
                continue;
            }
            for (g, p) in t.groups.iter().zip(&t.pos) {
                for &c in g {
                    if self.meg_picks.contains(&c) {
                        chans.push(c);
                        pos.push(*p);
                    }
                }
            }
        }
        if chans.is_empty() {
            // no sensor positions: use the picks of that type without a layout
            chans = self.meg_picks.iter().cloned().filter(|&c| kind == "all" || info.chs[c].type_str() == kind).collect();
            pos = (0..chans.len()).map(|i| [i as f64, 0.0]).collect();
        }
        if chans.is_empty() {
            return Err(format!("no {kind} channels"));
        }
        Ok((chans, pos))
    }

    fn default_stat_kind(&self) -> String {
        let info = match self.info() {
            Ok(i) => i,
            Err(_) => return "all".into(),
        };
        for k in ["grad", "mag", "eeg"] {
            if self.meg_picks.iter().any(|&c| info.chs[c].type_str() == k) {
                return k.into();
            }
        }
        "all".into()
    }

    fn epoch_slice(&self, cond: usize, chans: &[usize], tmin: f64, tmax: f64, decim: usize) -> Res<(Vec<Vec<f32>>, usize, f64)> {
        let (_, ep) = self.epochs.get(cond).ok_or("make epochs first")?;
        let i0 = (((tmin - ep.tmin) * ep.sfreq).round().max(0.0)) as usize;
        let i1 = ((((tmax - ep.tmin) * ep.sfreq).round() as i64 + 1).clamp(0, ep.n_times as i64)) as usize;
        if i1 <= i0 {
            return Err("empty time window".into());
        }
        let idx: Vec<usize> = (i0..i1).step_by(decim.max(1)).collect();
        let nt = idx.len();
        let rows = ep
            .data
            .iter()
            .map(|e| {
                let mut r = Vec::with_capacity(chans.len() * nt);
                for &c in chans {
                    for &t in &idx {
                        r.push(e[c * ep.n_times + t]);
                    }
                }
                r
            })
            .collect();
        Ok((rows, nt, ep.tmin + i0 as f64 / ep.sfreq))
    }

    /// Morlet time-frequency power (baseline-rescaled, averaged over the selected
    /// channels) and inter-trial coherence of one condition.
    pub fn tfr(&self, req: &TfrRequest) -> Res<Value> {
        let t0 = crate::clock::now_ms();
        let (chans, _) = self.analysis_channels(&req.kind)?;
        let (_, ep) = self.epochs.get(req.condition).ok_or("make epochs first")?;
        let nf = req.n_freqs.max(1);
        let freqs: Vec<f64> = if nf == 1 { vec![req.fmin] } else { (0..nf).map(|i| req.fmin * (req.fmax / req.fmin).powf(i as f64 / (nf - 1) as f64)).collect() };
        let ncyc: Vec<f64> = if req.n_cycles > 0.0 { vec![req.n_cycles] } else { freqs.iter().map(|f| f / 2.0).collect() };
        let nt = ep.n_times;
        let sub: Vec<Vec<f32>> = ep.data.iter().map(|e| chans.iter().flat_map(|&c| e[c * nt..(c + 1) * nt].iter().cloned()).collect()).collect();
        let refs: Vec<&[f32]> = sub.iter().map(|v| v.as_slice()).collect();
        let r = crate::tfr::tfr_morlet(&refs, chans.len(), nt, ep.sfreq, &freqs, &ncyc, true, true)?;
        let decim = auto_decim(nt, 300, req.decim);
        let tidx: Vec<usize> = (0..nt).step_by(decim).collect();
        let ntd = tidx.len();
        let times: Vec<f64> = tidx.iter().map(|&t| ep.tmin + t as f64 / ep.sfreq).collect();
        let (b0, b1) = match req.baseline {
            Some((a, b)) => {
                let s0 = times.iter().position(|&t| t >= a - 1e-9).unwrap_or(0);
                let s1 = times.iter().rposition(|&t| t <= b + 1e-9).map(|i| i + 1).unwrap_or(0);
                (s0, s1)
            }
            None => (0, 0),
        };
        let nc = chans.len();
        let mut power = vec![0.0; nf * ntd];
        let mut itc = vec![0.0; nf * ntd];
        let mut chan_band = vec![0.0; nc];
        for c in 0..nc {
            let mut p = vec![0.0; nf * ntd];
            for f in 0..nf {
                for (j, &t) in tidx.iter().enumerate() {
                    p[f * ntd + j] = r.power[(c * nf + f) * nt + t];
                    itc[f * ntd + j] += r.itc[(c * nf + f) * nt + t] / nc as f64;
                }
            }
            rescale(&mut p, nf, ntd, b0, b1, &req.mode);
            for i in 0..nf * ntd {
                power[i] += p[i] / nc as f64;
            }
            chan_band[c] = p.iter().filter(|v| v.is_finite()).sum::<f64>() / (nf * ntd) as f64;
        }
        let info = self.info()?;
        Ok(json!({"ms": crate::clock::now_ms() - t0, "freqs": freqs, "times": times, "power": power, "itc": itc, "n_chan": nc,
            "channels": chans.iter().map(|&c| info.chs[c].name.clone()).collect::<Vec<_>>(), "mode": req.mode, "baseline": [b0, b1],
            "condition": self.epochs[req.condition].0, "n_epochs": ep.data.len()}))
    }

    /// Spatio-temporal cluster permutation test on single trials.
    pub fn cluster_test(&self, req: &ClusterRequest) -> Res<Value> {
        let t0 = crate::clock::now_ms();
        let (chans, pos) = self.analysis_channels(&req.kind)?;
        let adj = sensor_adjacency(&pos);
        let (_, ep) = self.epochs.get(req.cond_a).ok_or("make epochs first")?;
        let tmax = req.tmax.min(ep.tmin + (ep.n_times - 1) as f64 / ep.sfreq);
        let n_full = ((tmax - req.tmin) * ep.sfreq).round().max(1.0) as usize;
        let decim = auto_decim(n_full, 120, req.decim);
        let to_tc = |rows: Vec<Vec<f32>>, nt: usize| -> Vec<Vec<f64>> {
            // channel-major -> time-major (n_times x n_chan)
            let nc = chans.len();
            rows.iter().map(|r| { let mut o = vec![0.0; nt * nc]; for c in 0..nc { for t in 0..nt { o[t * nc + c] = r[c * nt + t] as f64; } } o }).collect()
        };
        let (ra, nt, t_first) = self.epoch_slice(req.cond_a, &chans, req.tmin, tmax, decim)?;
        let xa = to_tc(ra, nt);
        let nc = chans.len();
        let (res, test) = match req.cond_b {
            Some(b) => {
                let (rb, ntb, _) = self.epoch_slice(b, &chans, req.tmin, tmax, decim)?;
                if ntb != nt {
                    return Err("conditions have different epoch lengths".into());
                }
                let xb = to_tc(rb, nt);
                if xa.len() < 2 || xb.len() < 2 {
                    return Err("each condition needs at least 2 epochs".into());
                }
                (stats::cluster_2group(&xa, &xb, nt, nc, &adj, req.threshold, req.n_perm, req.seed), "F (independent, trials)")
            }
            None => {
                if xa.len() < 3 {
                    return Err("need at least 3 epochs".into());
                }
                (stats::cluster_1samp(&xa, nt, nc, &adj, req.threshold, req.tail, req.n_perm, req.seed), "t (one-sample vs 0, trials)")
            }
        };
        self.cluster_json(res, &chans, nt, t_first, decim as f64 / ep.sfreq, test, t0)
    }

    fn cluster_json(&self, res: stats::ClusterResult, chans: &[usize], nt: usize, t_first: f64, tstep: f64, test: &str, t0: f64) -> Res<Value> {
        let info = self.info()?;
        let nc = chans.len();
        let mut order: Vec<usize> = (0..res.clusters.len()).collect();
        order.sort_by(|&a, &b| res.p_values.get(a).unwrap_or(&1.0).partial_cmp(res.p_values.get(b).unwrap_or(&1.0)).unwrap());
        let mut mask = vec![0i32; nt * nc];
        let clusters: Vec<Value> = order
            .iter()
            .enumerate()
            .map(|(rank, &k)| {
                let (idx, sum) = &res.clusters[k];
                let p = res.p_values.get(k).cloned().unwrap_or(1.0);
                let ts: Vec<usize> = idx.iter().map(|i| i / nc).collect();
                let mut cs: Vec<usize> = idx.iter().map(|i| i % nc).collect();
                cs.sort_unstable();
                cs.dedup();
                for &i in idx {
                    if p < 0.05 {
                        mask[i] = rank as i32 + 1;
                    } else if mask[i] == 0 {
                        mask[i] = -(rank as i32 + 1);
                    }
                }
                json!({"p": p, "sum": sum, "size": idx.len(), "t0": t_first + *ts.iter().min().unwrap() as f64 * tstep, "t1": t_first + *ts.iter().max().unwrap() as f64 * tstep,
                       "channels": cs.iter().map(|&c| info.chs[chans[c]].name.clone()).collect::<Vec<_>>()})
            })
            .collect();
        // topography of the statistic summed over the most significant cluster's time span
        let mut topo = vec![0.0f64; self.n_ch];
        if let Some(&k) = order.first() {
            let ts: Vec<usize> = res.clusters[k].0.iter().map(|i| i / nc).collect();
            let (a, b) = (*ts.iter().min().unwrap(), *ts.iter().max().unwrap());
            for c in 0..nc {
                topo[chans[c]] = (a..=b).map(|t| res.stat[t * nc + c]).sum::<f64>() / (b - a + 1) as f64;
            }
        } else if let Some((imax, _)) = res.stat.iter().enumerate().max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap()) {
            let t = imax / nc;
            for c in 0..nc {
                topo[chans[c]] = res.stat[t * nc + c];
            }
        }
        let kind = info.chs[chans[0]].type_str().to_string();
        let topo_img = self.topos.iter().find(|(k, _)| *k == kind).map(|(_, t)| t.render(&topo));
        Ok(json!({"ms": crate::clock::now_ms() - t0, "test": test, "stat": res.stat, "mask": mask, "threshold": res.threshold, "exact": res.exact,
            "n_perm": res.h0.len(), "clusters": clusters, "n_times": nt, "n_chan": nc, "tmin": t_first, "tstep": tstep,
            "channels": chans.iter().map(|&c| info.chs[c].name.clone()).collect::<Vec<_>>(), "kind": kind, "topo": topo_img}))
    }

    /// Time-resolved decoding of two conditions (shrinkage LDA, stratified k-fold, ROC AUC).
    pub fn decode(&mut self, req: &DecodeRequest) -> Res<Value> {
        let t0 = crate::clock::now_ms();
        let chans: Vec<usize> = if req.kind == "all" || req.kind.is_empty() { self.meg_picks.clone() } else { self.analysis_channels(&req.kind)?.0 };
        let (_, ea) = self.epochs.get(req.cond_a).ok_or("make epochs first")?;
        let tmin = req.tmin.max(ea.tmin);
        let tmax = req.tmax.min(ea.tmin + (ea.n_times - 1) as f64 / ea.sfreq);
        let n_full = ((tmax - tmin) * ea.sfreq).round().max(1.0) as usize;
        let decim = auto_decim(n_full, 150, req.decim);
        let (ra, nt, t_first) = self.epoch_slice(req.cond_a, &chans, tmin, tmax, decim)?;
        let (rb, ntb, _) = self.epoch_slice(req.cond_b, &chans, tmin, tmax, decim)?;
        if nt != ntb {
            return Err("conditions have different epoch lengths".into());
        }
        let k = req.n_splits.max(2);
        if ra.len() < k || rb.len() < k {
            return Err(format!("each condition needs at least {k} epochs for {k}-fold cross-validation"));
        }
        let y: Vec<bool> = std::iter::repeat(false).take(ra.len()).chain(std::iter::repeat(true).take(rb.len())).collect();
        let x: Vec<Vec<f32>> = ra.into_iter().chain(rb).collect();
        let (auc, folds) = crate::decode::sliding_auc(&x, &y, chans.len(), nt, k);
        let sd: Vec<f64> = folds.iter().map(|f| { let m = f.iter().sum::<f64>() / f.len() as f64; (f.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (f.len() - 1) as f64).sqrt() }).collect();
        let tstep = decim as f64 / ea.sfreq;
        let label = format!("{} vs {}", self.epochs[req.cond_a].0, self.epochs[req.cond_b].0);
        let (imax, amax) = auc.iter().enumerate().fold((0, 0.0), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
        self.last_decode = Some((label.clone(), t_first, tstep, auc.clone()));
        Ok(json!({"ms": crate::clock::now_ms() - t0, "auc": auc, "sd": sd, "tmin": t_first, "tstep": tstep, "n_chan": chans.len(),
            "n_a": self.epochs[req.cond_a].1.data.len(), "n_b": self.epochs[req.cond_b].1.data.len(), "label": label,
            "peak": {"t": t_first + imax as f64 * tstep, "auc": amax}, "n_splits": k}))
    }

    /// DICS source power: filters from the cross-spectral density (Morlet) of the
    /// active and baseline windows together, whitened with the noise covariance;
    /// returns per-source power in both windows.
    pub(crate) fn dics_power(&self, cond: usize, fmin: f64, fmax: f64, active: (f64, f64), baseline: (f64, f64), reg: f64) -> Res<(Vec<f64>, Vec<f64>)> {
        let (_, ep) = self.epochs.get(cond).ok_or("make epochs first")?;
        let picks = &self.meg_picks;
        let n = picks.len();
        let nt = ep.n_times;
        let sub: Vec<Vec<f32>> = ep.data.iter().map(|e| picks.iter().flat_map(|&c| e[c * nt..(c + 1) * nt].iter().cloned()).collect()).collect();
        let refs: Vec<&[f32]> = sub.iter().map(|v| v.as_slice()).collect();
        let nf = (((fmax - fmin) / 1.0).round() as usize + 1).clamp(1, 12);
        let freqs: Vec<f64> = if nf == 1 { vec![fmin] } else { (0..nf).map(|i| fmin + (fmax - fmin) * i as f64 / (nf - 1) as f64).collect() };
        // cycles limited so the wavelets fit in each window
        let wlen = (active.1 - active.0).min(baseline.1 - baseline.0).max(1.0 / ep.sfreq);
        let ncyc: Vec<f64> = freqs.iter().map(|&f| (f / 2.0).min(wlen * f * std::f64::consts::PI / 5.0).max(1.0)).collect();
        let mean = |v: Vec<crate::linalg::Mat>| {
            let mut m = crate::linalg::Mat::zeros(n, n);
            for c in &v {
                for i in 0..n * n {
                    m.data[i] += c.data[i] / v.len() as f64;
                }
            }
            m
        };
        let ca = mean(crate::tfr::csd_morlet_real(&refs, n, nt, ep.sfreq, ep.tmin, active.0, active.1, &freqs, &ncyc)?);
        let cb = mean(crate::tfr::csd_morlet_real(&refs, n, nt, ep.sfreq, ep.tmin, baseline.0, baseline.1, &freqs, &ncyc)?);
        let mut common = ca.clone();
        for i in 0..n * n {
            common.data[i] = 0.5 * (ca.data[i] + cb.data[i]);
        }
        let w = self.beamformer_filters(&common, reg)?;
        Ok((crate::inverse::beam_power(&w, &ca), crate::inverse::beam_power(&w, &cb)))
    }

    // ------------------------------------------------------------- group

    /// Add the current recording's evoked responses (and its last decoding result) to the group.
    pub fn group_add(&mut self, name: &str) -> Res<Value> {
        let info = self.info()?;
        if self.evokeds.is_empty() {
            return Err("make epochs first".into());
        }
        let picks = self.meg_picks.clone();
        let mut pos = vec![[f64::NAN, f64::NAN]; picks.len()];
        for (_, t) in &self.topos {
            for (g, p) in t.groups.iter().zip(&t.pos) {
                for &c in g {
                    if let Some(j) = picks.iter().position(|&x| x == c) {
                        pos[j] = *p;
                    }
                }
            }
        }
        let e0 = &self.evokeds[0];
        let conds = self.evokeds.iter().map(|e| (e.name.clone(), e.nave, picks.iter().flat_map(|&c| e.data[c * e.nt..(c + 1) * e.nt].iter().cloned()).collect())).collect();
        let s = crate::session_analysis::GroupSubject {
            name: name.to_string(),
            ch_names: picks.iter().map(|&c| info.chs[c].name.clone()).collect(),
            ch_kinds: picks.iter().map(|&c| info.chs[c].type_str().to_string()).collect(),
            ch_pos: pos,
            sfreq: self.sfreq,
            tmin: e0.tmin,
            nt: e0.nt,
            conds,
            auc: self.last_decode.clone(),
        };
        if let Some(i) = self.group.iter().position(|g| g.name == s.name) {
            self.group[i] = s;
        } else {
            self.group.push(s);
        }
        Ok(self.group_list())
    }

    pub fn group_list(&self) -> Value {
        json!(self.group.iter().map(|g| json!({"name": g.name, "n_chan": g.ch_names.len(), "sfreq": g.sfreq, "tmin": g.tmin, "nt": g.nt,
            "conditions": g.conds.iter().map(|c| json!({"name": c.0, "nave": c.1})).collect::<Vec<_>>(), "decoding": g.auc.as_ref().map(|a| a.0.clone())})).collect::<Vec<_>>())
    }

    pub fn group_remove(&mut self, i: usize) -> Value {
        if i < self.group.len() {
            self.group.remove(i);
        }
        self.group_list()
    }

    /// Group statistics: grand averages, paired spatio-temporal cluster test of
    /// A − B (or A against 0) across subjects, and group decoding.
    pub fn group_analyze(&self, req: &GroupRequest) -> Res<Value> {
        let t0 = crate::clock::now_ms();
        let g = &self.group;
        if g.len() < 2 {
            return Err("add at least 2 subjects to the group".into());
        }
        let (sf, tmin, nt) = (g[0].sfreq, g[0].tmin, g[0].nt);
        if g.iter().any(|s| (s.sfreq - sf).abs() > 1e-6 || (s.tmin - tmin).abs() > 0.5 / sf || s.nt != nt) {
            return Err("subjects differ in sampling rate or epoch window: use the same filter/epoch settings".into());
        }
        let kind = if req.kind.is_empty() { ["grad", "mag", "eeg"].iter().find(|k| g[0].ch_kinds.iter().any(|x| x == *k)).map(|s| s.to_string()).unwrap_or("all".into()) } else { req.kind.clone() };
        // channels present in every subject
        let names: Vec<String> = g[0].ch_names.iter().zip(&g[0].ch_kinds).filter(|(n, k)| (kind == "all" || **k == kind) && g.iter().all(|s| s.ch_names.contains(n))).map(|(n, _)| n.clone()).collect();
        if names.is_empty() {
            return Err("no channels common to all subjects".into());
        }
        let pos: Vec<[f64; 2]> = names.iter().map(|n| g[0].ch_pos[g[0].ch_names.iter().position(|x| x == n).unwrap()]).collect();
        let pos: Vec<[f64; 2]> = if pos.iter().any(|p| !p[0].is_finite()) { (0..names.len()).map(|i| [i as f64, 0.0]).collect() } else { pos };
        let adj = sensor_adjacency(&pos);
        let cond_of = |s: &GroupSubject, c: &str| -> Res<Vec<f32>> {
            let (_, _, d) = s.conds.iter().find(|x| x.0 == c).ok_or(format!("subject {} has no condition \"{c}\"", s.name))?;
            Ok(names.iter().flat_map(|n| { let j = s.ch_names.iter().position(|x| x == n).unwrap(); d[j * nt..(j + 1) * nt].to_vec() }).collect())
        };
        let ca = if req.cond_a.is_empty() { g[0].conds[0].0.clone() } else { req.cond_a.clone() };
        let a: Vec<Vec<f32>> = g.iter().map(|s| cond_of(s, &ca)).collect::<Res<_>>()?;
        let b: Option<Vec<Vec<f32>>> = if req.cond_b.is_empty() { None } else { Some(g.iter().map(|s| cond_of(s, &req.cond_b)).collect::<Res<_>>()?) };
        let nc = names.len();
        let gfp = |rows: &[Vec<f32>]| -> (Vec<f64>, Vec<f64>) {
            // grand average and its GFP; per-subject GFP SEM
            let ns = rows.len() as f64;
            let mut ga = vec![0.0; nc * nt];
            for r in rows {
                for i in 0..nc * nt {
                    ga[i] += r[i] as f64 / ns;
                }
            }
            let gf: Vec<f64> = (0..nt).map(|t| ((0..nc).map(|c| ga[c * nt + t].powi(2)).sum::<f64>() / nc as f64).sqrt()).collect();
            (ga, gf)
        };
        let (_, gfp_a) = gfp(&a);
        let gfp_b = b.as_ref().map(|b| gfp(b).1);
        // statistics window
        let tmax = req.tmax.min(tmin + (nt - 1) as f64 / sf);
        let i0 = (((req.tmin - tmin) * sf).round().max(0.0)) as usize;
        let i1 = ((((tmax - tmin) * sf).round() as i64 + 1).clamp(0, nt as i64)) as usize;
        if i1 <= i0 {
            return Err("empty time window".into());
        }
        let decim = auto_decim(i1 - i0, 120, req.decim);
        let tidx: Vec<usize> = (i0..i1).step_by(decim).collect();
        let ntw = tidx.len();
        let x: Vec<Vec<f64>> = (0..g.len())
            .map(|s| {
                let mut o = vec![0.0; ntw * nc];
                for c in 0..nc {
                    for (j, &t) in tidx.iter().enumerate() {
                        let v = a[s][c * nt + t] as f64 - b.as_ref().map_or(0.0, |b| b[s][c * nt + t] as f64);
                        o[j * nc + c] = v;
                    }
                }
                o
            })
            .collect();
        let res = stats::cluster_1samp(&x, ntw, nc, &adj, req.threshold, 0, req.n_perm, 7);
        let mut order: Vec<usize> = (0..res.clusters.len()).collect();
        order.sort_by(|&p, &q| res.p_values.get(p).unwrap_or(&1.0).partial_cmp(res.p_values.get(q).unwrap_or(&1.0)).unwrap());
        let tstep = decim as f64 / sf;
        let t_first = tmin + i0 as f64 / sf;
        let mut mask = vec![0i32; ntw * nc];
        let clusters: Vec<Value> = order
            .iter()
            .enumerate()
            .map(|(rank, &k)| {
                let (idx, sum) = &res.clusters[k];
                let p = res.p_values.get(k).cloned().unwrap_or(1.0);
                let ts: Vec<usize> = idx.iter().map(|i| i / nc).collect();
                let mut cs: Vec<usize> = idx.iter().map(|i| i % nc).collect();
                cs.sort_unstable();
                cs.dedup();
                for &i in idx {
                    mask[i] = if p < 0.05 { rank as i32 + 1 } else { -(rank as i32 + 1) };
                }
                json!({"p": p, "sum": sum, "size": idx.len(), "t0": t_first + *ts.iter().min().unwrap() as f64 * tstep, "t1": t_first + *ts.iter().max().unwrap() as f64 * tstep,
                       "channels": cs.iter().map(|&c| names[c].clone()).collect::<Vec<_>>()})
            })
            .collect();
        // group decoding: subjects with a decoding curve of the same length
        let dec = {
            let curves: Vec<&(String, f64, f64, Vec<f64>)> = g.iter().filter_map(|s| s.auc.as_ref()).collect();
            if curves.len() >= 2 && curves.iter().all(|c| c.3.len() == curves[0].3.len()) {
                let n = curves[0].3.len();
                let ns = curves.len() as f64;
                let mean: Vec<f64> = (0..n).map(|t| curves.iter().map(|c| c.3[t]).sum::<f64>() / ns).collect();
                let sem: Vec<f64> = (0..n).map(|t| (curves.iter().map(|c| (c.3[t] - mean[t]).powi(2)).sum::<f64>() / (ns - 1.0)).sqrt() / ns.sqrt()).collect();
                let xx: Vec<Vec<f64>> = curves.iter().map(|c| c.3.iter().map(|v| v - 0.5).collect()).collect();
                let r = stats::cluster_1samp(&xx, n, 1, &[vec![]], None, 1, req.n_perm, 11);
                let sig: Vec<Value> = r.clusters.iter().zip(&r.p_values).map(|((idx, s), p)| json!({"t0": curves[0].1 + *idx.iter().min().unwrap() as f64 * curves[0].2, "t1": curves[0].1 + *idx.iter().max().unwrap() as f64 * curves[0].2, "p": p, "sum": s})).collect();
                json!({"label": curves[0].0, "n": curves.len(), "tmin": curves[0].1, "tstep": curves[0].2, "mean": mean, "sem": sem, "clusters": sig,
                       "subjects": curves.iter().map(|c| c.3.clone()).collect::<Vec<_>>()})
            } else {
                Value::Null
            }
        };
        Ok(json!({"ms": crate::clock::now_ms() - t0, "n_subjects": g.len(), "kind": kind, "channels": names, "cond_a": ca, "cond_b": req.cond_b,
            "gfp_a": gfp_a, "gfp_b": gfp_b, "tmin": tmin, "sfreq": sf, "nt": nt,
            "stat": res.stat, "mask": mask, "threshold": res.threshold, "exact": res.exact, "n_perm": res.h0.len(), "clusters": clusters,
            "stat_tmin": t_first, "tstep": tstep, "n_times": ntw, "decoding": dec}))
    }
}
