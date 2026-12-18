//! EEG foundation models in the session (LaBraM, CBraMod, EEGPT, BIOT; see
//! fm/eegfm.rs): channel mapping to each model's 10-20 vocabulary, the
//! model's preprocessing, window embeddings for the Foundation-page
//! analyses, and CBraMod masked-patch reconstruction for bad-channel and
//! bad-segment detection.

use crate::clock::now_ms;
use crate::fm::eegfm::{self, EegFm, Kind, Spec};
use crate::fm::st::Weights;
use crate::fm::ubm::{design_notch_mne, resample_mne, Device};
use crate::geom::V3;
use crate::session::{Res, Session};
use crate::session_bo::{recon_scores, BoReconRequest, BoTraceRequest, ReconInput};
use crate::session_eeg::{canon_name, montage_head_positions};
use crate::session_fm::{FmEmbedRequest, FmItem, FmResult};
use crate::signal;
use rayon::prelude::*;
use serde_json::{json, Value};

/// Largest angle (degrees, seen from the fitted head-sphere centre) between
/// an electrode and a standard position for the two to be matched.
const MAX_ANGLE: f64 = 15.0;

/// Preprocessed model input, cached per data state and model kind.
pub struct EegPre {
    pub key: String,
    /// model vocabulary names of the rows (bipolar names for BIOT)
    pub names: Vec<String>,
    /// recording channel(s) behind each row
    pub src: Vec<String>,
    /// how each row was matched: "name" or "position (x°)"
    pub how: Vec<String>,
    /// vocabulary index of each row
    pub ids: Vec<usize>,
    /// rows marked bad in the recording
    pub bad: Vec<bool>,
    /// (rows x nt) at the model rate, volts
    pub x: Vec<f32>,
    pub nt: usize,
    /// recording EEG channels that found no place in the vocabulary
    pub unmapped: Vec<String>,
}

/// One recording channel matched to a vocabulary entry.
struct Match {
    vocab: usize,
    chan: usize,
    how: String,
}

/// Least-squares sphere through points: |p|^2 = 2 c.p + k. Returns the centre.
fn sphere_centre(pts: &[V3]) -> V3 {
    let mut a = [[0f64; 5]; 4];
    for p in pts {
        let row = [2.0 * p[0], 2.0 * p[1], 2.0 * p[2], 1.0];
        let rhs = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        for i in 0..4 {
            for j in 0..4 {
                a[i][j] += row[i] * row[j];
            }
            a[i][4] += row[i] * rhs;
        }
    }
    for i in 0..4 {
        let piv = (i..4).max_by(|&x, &y| a[x][i].abs().partial_cmp(&a[y][i].abs()).unwrap()).unwrap();
        a.swap(i, piv);
        if a[i][i].abs() < 1e-18 {
            return [0.0, 0.0, 0.04];
        }
        for r in 0..4 {
            if r != i {
                let f = a[r][i] / a[i][i];
                for c in i..5 {
                    a[r][c] -= f * a[i][c];
                }
            }
        }
    }
    [a[0][4] / a[0][0], a[1][4] / a[1][1], a[2][4] / a[2][2]]
}

fn unit_from(p: V3, c: V3) -> V3 {
    let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-12);
    [d[0] / n, d[1] / n, d[2] / n]
}

/// Match recording EEG channels (`chans`: name and head-frame position, if
/// any) to a vocabulary: by name first (10-20 names, old T3/T4/T5/T6 names
/// included), then the rest by position against the standard 10-05 montage
/// (directions from each set's fitted sphere centre, greedy nearest pairs
/// within [`MAX_ANGLE`]).
fn match_channels(chans: &[(String, Option<V3>)], vocab: &[&str]) -> Vec<Match> {
    let canon_vocab: Vec<String> = vocab.iter().map(|v| canon_name(v)).collect();
    let mut out: Vec<Match> = vec![];
    let mut used_v = vec![false; vocab.len()];
    let mut used_c = vec![false; chans.len()];
    for (ci, (name, _)) in chans.iter().enumerate() {
        let cn = canon_name(name);
        if let Some(vi) = canon_vocab.iter().position(|v| *v == cn) {
            if !used_v[vi] {
                used_v[vi] = true;
                used_c[ci] = true;
                out.push(Match { vocab: vi, chan: ci, how: "name".into() });
            }
        }
    }
    let with_pos: Vec<V3> = chans.iter().filter_map(|c| c.1).collect();
    if with_pos.len() >= 8 {
        let std_pos = montage_head_positions("standard_1005");
        let cs = sphere_centre(&with_pos);
        let all_std: Vec<V3> = std_pos.iter().map(|p| p.1).filter(|p| p[2] > -0.01).collect();
        let cstd = sphere_centre(&all_std);
        let mut pairs: Vec<(f64, usize, usize)> = vec![];
        for (vi, cv) in canon_vocab.iter().enumerate() {
            if used_v[vi] {
                continue;
            }
            let Some(sp) = std_pos.iter().find(|p| p.0 == *cv).map(|p| p.1) else { continue };
            let u = unit_from(sp, cstd);
            for (ci, c) in chans.iter().enumerate() {
                if used_c[ci] {
                    continue;
                }
                if let Some(p) = c.1 {
                    let w = unit_from(p, cs);
                    let ang = (u[0] * w[0] + u[1] * w[1] + u[2] * w[2]).clamp(-1.0, 1.0).acos().to_degrees();
                    if ang <= MAX_ANGLE {
                        pairs.push((ang, vi, ci));
                    }
                }
            }
        }
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        for (ang, vi, ci) in pairs {
            if !used_v[vi] && !used_c[ci] {
                used_v[vi] = true;
                used_c[ci] = true;
                out.push(Match { vocab: vi, chan: ci, how: format!("position ({ang:.0}°)") });
            }
        }
    }
    out.sort_by_key(|m| m.vocab);
    out
}

/// Notch at 50 and 60 Hz, resampling to the model rate, then the model's
/// band-pass (MNE FIR designs, as in the BrainOmni and UBM pipelines).
pub fn preprocess(rows: Vec<Vec<f64>>, sfreq: f64, spec: &Spec) -> (Vec<f32>, usize) {
    let mut rows = rows;
    let nyq = sfreq / 2.0;
    let fr: Vec<f64> = [50.0, 60.0].into_iter().filter(|f| f * 1.0025 + 0.5 < nyq).collect();
    if let Some(nf) = design_notch_mne(sfreq, &fr) {
        rows.par_iter_mut().for_each(|r| signal::fir_zero_phase_f64(r, &nf));
    }
    resample_mne(&mut rows, sfreq, spec.sfreq);
    let (l, h) = spec.band;
    if l.is_some() || h.is_some() {
        if let Some(bf) = signal::design_filter(spec.sfreq, l, h) {
            rows.par_iter_mut().for_each(|r| signal::fir_zero_phase_f64(r, &bf));
        }
    }
    let nt = rows.first().map_or(0, |r| r.len());
    let mut out = vec![0f32; rows.len() * nt];
    if nt > 0 {
        out.par_chunks_mut(nt).zip(rows.par_iter()).for_each(|(o, r)| o.iter_mut().zip(r).for_each(|(a, b)| *a = *b as f32));
    }
    (out, nt)
}

/// Window length in samples for a requested length in seconds.
fn window_samples(spec: &Spec, req_s: f64) -> usize {
    let s = req_s.clamp(spec.win_min, spec.win_max);
    let n = ((s * spec.sfreq) / spec.patch as f64).round().max(1.0) as usize * spec.patch;
    n.max((spec.win_min * spec.sfreq).round() as usize)
}

impl Session {
    /// Install an EEG foundation model from its safetensors weights.
    pub fn eeg_install(&mut self, model_id: &str, kind: &str, weights: &[u8]) -> Res<Value> {
        let t0 = now_ms();
        let kind = Kind::parse(kind)?;
        let ws = Weights::from_safetensors(weights, &[])?;
        let m = EegFm::new(kind, &ws)?;
        let spec = kind.spec();
        let o = json!({"model": model_id, "kind": kind.name(), "dim": m.dim, "layers": m.layers, "params": m.n_params, "sfreq": spec.sfreq, "window_s": spec.win_default, "vocab": kind.vocab().len(), "ms": now_ms() - t0});
        self.fm.eeg = Some(m);
        self.fm.eeg_id = model_id.to_string();
        self.fm.eeg_pre = None;
        self.fm.active = "eegfm".into();
        Ok(o)
    }

    /// How the recording's EEG channels map onto the loaded model's channels.
    pub fn eeg_channel_map(&mut self) -> Res<Value> {
        self.eeg_prepare()?;
        let p = self.fm.eeg_pre.as_ref().unwrap();
        let kind = self.fm.eeg.as_ref().unwrap().kind;
        Ok(json!({"model": kind.name(), "rows": p.names.iter().enumerate().map(|(i, n)| json!({"model": n, "recording": p.src[i], "how": p.how[i], "bad": p.bad[i]})).collect::<Vec<_>>(),
            "unmapped": p.unmapped, "vocab": kind.vocab().len()}))
    }

    fn eeg_prepare(&mut self) -> Res<()> {
        let kind = self.fm.eeg.as_ref().ok_or("load an EEG foundation model first")?.kind;
        let info = self.info()?;
        let key = format!("{}|{}|{}|{}|{}|{}|{:?}|{}", kind.name(), self.n_times, self.filter_desc, self.ica_applied.len(), self.eeg_ref, self.sfreq, info.bads, self.data.len());
        if self.fm.eeg_pre.as_ref().is_some_and(|p| p.key == key) {
            return Ok(());
        }
        let eeg: Vec<usize> = info.chs.iter().enumerate().filter(|(_, c)| c.type_str() == "eeg").map(|(i, _)| i).collect();
        if eeg.is_empty() {
            return Err("this model reads EEG, and the recording has no EEG channels".into());
        }
        let chans: Vec<(String, Option<V3>)> = eeg
            .iter()
            .map(|&i| {
                let c = &info.chs[i];
                let p = [c.loc[0] as f64, c.loc[1] as f64, c.loc[2] as f64];
                let has = p.iter().any(|v| v.abs() > 1e-6) && p.iter().all(|v| v.is_finite());
                (c.name.clone(), if has { Some(p) } else { None })
            })
            .collect();
        let is_bad = |n: &str| info.bads.iter().any(|b| b == n);
        let nt = self.n_times;
        let row = |ci: usize| -> Vec<f64> { self.data[eeg[ci] * nt..(eeg[ci] + 1) * nt].iter().map(|&v| v as f64).collect() };
        let spec = kind.spec();
        let (mut names, mut src, mut how, mut ids, mut bad, mut rows) = (vec![], vec![], vec![], vec![], vec![], vec![]);
        let matched: Vec<usize>;
        if kind == Kind::Biot {
            let m = match_channels(&chans, &eegfm::BIOT_ELECTRODES);
            let get = |e: &str| m.iter().find(|x| eegfm::BIOT_ELECTRODES[x.vocab] == e);
            for (bi, (bn, a, b)) in eegfm::BIOT_CHANNELS.iter().enumerate() {
                if let (Some(ma), Some(mb)) = (get(a), get(b)) {
                    let (ra, rb) = (row(ma.chan), row(mb.chan));
                    rows.push(ra.iter().zip(&rb).map(|(x, y)| x - y).collect());
                    names.push(bn.to_string());
                    src.push(format!("{} − {}", chans[ma.chan].0, chans[mb.chan].0));
                    how.push(if ma.how == "name" && mb.how == "name" { "name".to_string() } else { "position".to_string() });
                    ids.push(bi);
                    bad.push(is_bad(&chans[ma.chan].0) || is_bad(&chans[mb.chan].0));
                }
            }
            matched = m.iter().map(|x| x.chan).collect();
        } else if kind == Kind::Cbramod {
            // CBraMod has no channel embedding: its convolutional positional
            // encoding reads neighbouring rows, so it takes any montage when
            // the rows follow the 10-20 layout (front to back in bands, left
            // to right within a band), as its 19 pretraining channels do.
            // All EEG channels are used; 10-20 names label the matched ones.
            let vocab = kind.vocab();
            let m = match_channels(&chans, &vocab);
            let mut order: Vec<usize> = (0..chans.len()).collect();
            let n_pos = chans.iter().filter(|c| c.1.is_some()).count();
            if n_pos == chans.len() {
                let key = |c: usize| { let p = chans[c].1.unwrap(); ((-p[1] / 0.025).round() as i64, (p[0] * 1e4).round() as i64) };
                order.sort_by_key(|&c| key(c));
            } else {
                // without positions: matched channels in the pretraining order, then the rest
                let mut mm: Vec<&Match> = m.iter().collect();
                mm.sort_by_key(|x| x.vocab);
                let mut o: Vec<usize> = mm.iter().map(|x| x.chan).collect();
                let rest: Vec<usize> = (0..chans.len()).filter(|c| !o.contains(c)).collect();
                o.extend(rest);
                order = o;
            }
            for &c in &order {
                let mt = m.iter().find(|x| x.chan == c);
                rows.push(row(c));
                names.push(mt.map_or(chans[c].0.clone(), |x| vocab[x.vocab].to_string()));
                src.push(chans[c].0.clone());
                how.push(mt.map_or("row order".to_string(), |x| x.how.clone()));
                ids.push(mt.map_or(0, |x| x.vocab));
                bad.push(is_bad(&chans[c].0));
            }
            matched = (0..chans.len()).collect();
        } else {
            let vocab = kind.vocab();
            let m = match_channels(&chans, &vocab);
            // EEGPT: global average reference over the good EEG channels
            let avg: Option<Vec<f64>> = if spec.avg_ref {
                let good: Vec<usize> = (0..eeg.len()).filter(|&c| !is_bad(&chans[c].0)).collect();
                let mut a = vec![0f64; nt];
                for &c in &good {
                    for (t, v) in self.data[eeg[c] * nt..(eeg[c] + 1) * nt].iter().enumerate() {
                        a[t] += *v as f64;
                    }
                }
                a.iter_mut().for_each(|v| *v /= good.len().max(1) as f64);
                Some(a)
            } else {
                None
            };
            for x in &m {
                let mut r = row(x.chan);
                if let Some(a) = &avg {
                    r.iter_mut().zip(a).for_each(|(v, m)| *v -= m);
                }
                rows.push(r);
                names.push(vocab[x.vocab].to_string());
                src.push(chans[x.chan].0.clone());
                how.push(x.how.clone());
                ids.push(x.vocab);
                bad.push(is_bad(&chans[x.chan].0));
            }
            matched = m.iter().map(|x| x.chan).collect();
        }
        if rows.is_empty() {
            return Err(format!(
                "none of the EEG channels match {}'s channels by name or position: give the channels 10-20 names or set a montage on the EEG step",
                kind.name()
            ));
        }
        let unmapped: Vec<String> = (0..chans.len()).filter(|c| !matched.contains(c)).map(|c| chans[c].0.clone()).collect();
        let (x, nt2) = preprocess(rows, self.sfreq, &spec);
        self.fm.eeg_pre = Some(EegPre { key, names, src, how, ids, bad, x, nt: nt2, unmapped });
        Ok(())
    }

    /// Embed sliding windows of the recording or the epochs with the loaded
    /// EEG foundation model.
    pub fn eeg_embed(&mut self, req: &FmEmbedRequest, progress: &dyn Fn(&str, f64)) -> Res<Value> {
        let t0 = now_ms();
        let kind = self.fm.eeg.as_ref().ok_or("load an EEG foundation model first")?.kind;
        let spec = kind.spec();
        progress(&format!("preprocessing ({} pipeline: channel mapping, notch, {} Hz)", kind.name(), spec.sfreq), 0.0);
        self.eeg_prepare()?;
        let pre = self.fm.eeg_pre.as_ref().unwrap();
        let sf = spec.sfreq;
        let mut wins: Vec<(usize, Option<usize>)> = vec![];
        let mut conds = vec![];
        let (mode, ns) = if req.mode == "epochs" {
            if self.epochs.is_empty() {
                return Err("make epochs first (Evoked step), or use continuous windows".into());
            }
            let ns = window_samples(&spec, req.duration);
            for (ci, (name, ep)) in self.epochs.iter().enumerate() {
                conds.push(name.clone());
                let ids = self.epoch_conds.iter().find(|(n, _)| n == name).map(|(_, i)| i.clone());
                let ev: Vec<i64> = match ids {
                    Some(ids) => self.events.iter().filter(|e| ids.contains(&e[2])).map(|e| e[0]).collect(),
                    None => vec![],
                };
                for &k in &ep.kept_events {
                    if let Some(&s) = ev.get(k) {
                        let t = (s - self.first_samp) as f64 / self.sfreq + req.offset;
                        let a = (t * sf).round();
                        if a >= 0.0 && (a as usize) + ns <= pre.nt {
                            wins.push((a as usize, Some(ci)));
                        }
                    }
                }
            }
            ("epochs", ns)
        } else {
            let ns = window_samples(&spec, req.win);
            let step = (req.step.max(0.25) * sf).round() as usize;
            let mut a = 0;
            while a + ns <= pre.nt {
                wins.push((a, None));
                a += step;
            }
            ("continuous", ns)
        };
        let win_s = ns as f64 / sf;
        if wins.is_empty() {
            return Err(if mode == "epochs" { format!("no {win_s} s epoch window fits inside the recording") } else { format!("the recording is shorter than one {win_s} s window") });
        }
        let m = self.fm.eeg.as_ref().unwrap();
        let good: Vec<usize> = (0..pre.names.len()).filter(|&c| !pre.bad[c]).collect();
        if good.is_empty() {
            return Err("every mapped channel is marked bad".into());
        }
        let ids: Vec<usize> = good.iter().map(|&c| pre.ids[c]).collect();
        let ng = good.len();
        let d = m.dim;
        let mut items = Vec::with_capacity(wins.len());
        let (mut n_t, mut rows) = (0, 0);
        for (wi, &(a, cond)) in wins.iter().enumerate() {
            let mut x = vec![0f32; ng * ns];
            for (j, &c) in good.iter().enumerate() {
                x[j * ns..(j + 1) * ns].copy_from_slice(&pre.x[c * pre.nt + a..c * pre.nt + a + ns]);
            }
            eegfm::scale_window(&mut x, ns, spec.scale);
            let o = m.encode(&x, ng, ns, &ids);
            n_t = o.n_patch;
            rows = o.rows;
            let mut ch = vec![0f32; o.rows * d];
            for r in 0..o.rows {
                for p in 0..o.n_patch {
                    let t = &o.tokens[(r * o.n_patch + p) * d..(r * o.n_patch + p + 1) * d];
                    for j in 0..d {
                        ch[r * d + j] += t[j] / o.n_patch as f32;
                    }
                }
            }
            let ep = mode == "epochs";
            items.push(FmItem { t0: a as f64 / sf, cond, pooled: o.pooled, flat: if ep { Some(ch.clone()) } else { None }, ch, sig: if ep { Some(x) } else { None } });
            progress(&format!("encoding window {}/{}", wi + 1, wins.len()), (wi + 1) as f64 / wins.len() as f64);
        }
        let n_items = items.len();
        let ch_names: Vec<String> = if kind == Kind::Eegpt { (0..rows).map(|i| format!("summary {}", i + 1)).collect() } else { good.iter().map(|&c| pre.names[c].clone()).collect() };
        let res = FmResult { kind: kind.name().into(), mode: mode.into(), dev: Device::Eeg, win: win_s, items, conds: conds.clone(), n_ch: rows, n_t, dim: d, ch_names };
        let ms = now_ms() - t0;
        let n_pos = pre.how.iter().filter(|h| h.starts_with("position")).count();
        let (n_dropped, n_unmapped) = (pre.names.len() - ng, pre.unmapped.len());
        self.fm_set_result(res);
        Ok(json!({"model": kind.name(), "mode": mode, "device": "eeg", "n_windows": n_items, "window_s": win_s, "n_channels": ng, "n_dropped": n_dropped,
            "n_by_position": n_pos, "unmapped": n_unmapped, "rows": rows, "tokens_per_window": rows * n_t, "dim": d, "conditions": conds, "ms": ms, "ms_per_window": ms / n_items as f64}))
    }

    /// CBraMod masked-patch reconstruction of every EEG channel, in two
    /// schemes of `folds` passes each. Channels: random channel groups are
    /// hidden whole, so each channel is predicted from the others only (a
    /// broken channel cannot be predicted). Segments: 1 s patches are hidden
    /// interleaved (patch (c, p) in pass (rank(c) + p) mod folds), CBraMod's
    /// pretraining task, so each patch is rebuilt from its neighbours in
    /// space and time. Bad channels are hidden in every pass. Scores as for
    /// BrainOmni: per channel the median correlation over 2 s windows and a
    /// robust z; per window the 10th-percentile drop below each channel's
    /// typical score.
    pub fn eeg_recon(&mut self, req: &BoReconRequest, progress: &dyn Fn(&str, f64)) -> Res<Value> {
        let t0 = now_ms();
        let kind = self.fm.eeg.as_ref().ok_or("load CBraMod first")?.kind;
        if kind != Kind::Cbramod {
            return Err("masked-patch reconstruction needs CBraMod (its pretraining head rebuilds hidden patches)".into());
        }
        progress("preprocessing (CBraMod pipeline: channel mapping, notch, 200 Hz, 0.3–75 Hz)", 0.0);
        self.eeg_prepare()?;
        let pre = self.fm.eeg_pre.as_ref().unwrap();
        let m = self.fm.eeg.as_ref().unwrap().cbramod().unwrap();
        let spec = kind.spec();
        let sf = spec.sfreq;
        const P: usize = 200;
        const WINP: usize = 2; // scoring window: 2 patches = 2 s
        let nc = pre.names.len();
        if nc < 4 {
            return Err(format!("reconstruction needs at least 4 EEG channels, the recording has {nc}"));
        }
        let a0 = ((req.tmin.max(0.0)) * sf).round() as usize;
        let a1 = req.tmax.map_or(pre.nt, |t| ((t * sf).round() as usize).min(pre.nt));
        if a1 <= a0 + WINP * P {
            return Err("the analysis range is shorter than one 2 s window".into());
        }
        let folds = req.folds.clamp(2, 10);
        let rank = {
            let mut v: Vec<usize> = (0..nc).collect();
            let mut s = (req.seed + 11).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            for i in (1..nc).rev() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                v.swap(i, (s % (i as u64 + 1)) as usize);
            }
            v
        };
        let seg_len = 10 * P;
        let mut segs = vec![];
        let mut a = a0;
        while a + WINP * P <= a1 {
            let len = ((a1 - a).min(seg_len) / (WINP * P)) * WINP * P;
            segs.push((a, len));
            a += len;
        }
        let n_win: usize = segs.iter().map(|s| s.1 / (WINP * P)).sum();
        let mut corr = vec![0f32; nc * n_win];
        let mut corr_seg = vec![0f32; nc * n_win];
        let mut wt = vec![];
        let mut w_off = 0;
        for (si, &(a, len)) in segs.iter().enumerate() {
            let np = len / P;
            let nw = np / WINP;
            let mut x = vec![0f32; nc * len];
            for c in 0..nc {
                x[c * len..(c + 1) * len].copy_from_slice(&pre.x[c * pre.nt + a..c * pre.nt + a + len]);
            }
            eegfm::scale_window(&mut x, len, spec.scale);
            // two masking schemes per pass g: whole channel groups (spatial
            // leave-out, scores channels) and interleaved patches (CBraMod's
            // pretraining task, temporal + spatial context, scores segments)
            for (whole, dst) in [(true, &mut corr), (false, &mut corr_seg)] {
                let hide = |c: usize, p: usize, g: usize| if whole { rank[c] % folds == g } else { (rank[c] + p) % folds == g };
                let mut rec = vec![0f32; nc * len];
                for g in 0..folds {
                    let mask: Vec<bool> = (0..nc * np).map(|r| { let (c, p) = (r / np, r % np); pre.bad[c] || hide(c, p, g) }).collect();
                    let y = m.reconstruct(&x, nc, len, &mask);
                    for c in 0..nc {
                        for p in 0..np {
                            if hide(c, p, g) {
                                rec[c * len + p * P..c * len + (p + 1) * P].copy_from_slice(&y[c * len + p * P..c * len + (p + 1) * P]);
                            }
                        }
                    }
                }
                for c in 0..nc {
                    for w in 0..nw {
                        let s = c * len + w * WINP * P;
                        dst[c * n_win + w_off + w] = crate::fm::brainomni::corr(&x[s..s + WINP * P], &rec[s..s + WINP * P]) as f32;
                    }
                }
            }
            for w in 0..nw {
                wt.push((a + w * WINP * P) as f64 / sf);
            }
            w_off += nw;
            progress(&format!("reconstructing segment {}/{}", si + 1, segs.len()), (si + 1) as f64 / segs.len() as f64);
        }
        let types = vec![crate::fm::brainomni::SENSOR_EEG; nc];
        let good: Vec<bool> = pre.bad.iter().map(|b| !b).collect();
        let mut out = recon_scores(ReconInput { corr, corr_seg: Some(corr_seg), nc, n_win, names: &pre.src, types: &types, bad: &pre.bad, good: &good, wt, wlen: (WINP * P) as f64 / sf, folds, seconds: (a1 - a0) as f64 / sf, z_chan: req.z_chan, z_seg: req.z_seg, t0 });
        out["model"] = json!("cbramod");
        out["unmapped"] = json!(pre.unmapped);
        Ok(out)
    }

    /// Signal and CBraMod reconstruction of one channel: imputed (the channel
    /// hidden throughout, rebuilt from the others) and denoised (each patch
    /// hidden in turn), in the model unit (100 µV) at 200 Hz.
    pub fn eeg_trace(&mut self, req: &BoTraceRequest) -> Res<Value> {
        let t0 = now_ms();
        let kind = self.fm.eeg.as_ref().ok_or("load CBraMod first")?.kind;
        if kind != Kind::Cbramod {
            return Err("reconstruction needs CBraMod".into());
        }
        self.eeg_prepare()?;
        let pre = self.fm.eeg_pre.as_ref().unwrap();
        let m = self.fm.eeg.as_ref().unwrap().cbramod().unwrap();
        let spec = kind.spec();
        let sf = spec.sfreq;
        const P: usize = 200;
        let ci = pre.src.iter().position(|n| *n == req.channel).ok_or_else(|| format!("{} is not an EEG channel", req.channel))?;
        let nc = pre.names.len();
        let a = ((req.t0.max(0.0) * sf).round() as usize).min(pre.nt.saturating_sub(2 * P));
        let len = ((((req.dur.clamp(2.0, 30.0)) * sf) as usize).min(pre.nt - a) / P) * P;
        if len < 2 * P {
            return Err("the range is shorter than 2 s".into());
        }
        let np = len / P;
        let mut x = vec![0f32; nc * len];
        for c in 0..nc {
            x[c * len..(c + 1) * len].copy_from_slice(&pre.x[c * pre.nt + a..c * pre.nt + a + len]);
        }
        eegfm::scale_window(&mut x, len, spec.scale);
        let mask: Vec<bool> = (0..nc * np).map(|r| r / np == ci || pre.bad[r / np]).collect();
        let imp = m.reconstruct(&x, nc, len, &mask);
        let mut den = vec![0f32; len];
        for g in 0..2 {
            let mask: Vec<bool> = (0..nc * np).map(|r| pre.bad[r / np] || (r / np == ci && (r % np) % 2 == g)).collect();
            let y = m.reconstruct(&x, nc, len, &mask);
            for p in (g..np).step_by(2) {
                den[p * P..(p + 1) * P].copy_from_slice(&y[ci * len + p * P..ci * len + (p + 1) * P]);
            }
        }
        let sig = x[ci * len..(ci + 1) * len].to_vec();
        let imputed = imp[ci * len..(ci + 1) * len].to_vec();
        let nw = np / 2;
        let cw = |r: &[f32]| -> Vec<f64> { (0..nw.max(1)).map(|w| crate::fm::brainomni::corr(&sig[w * 2 * P..((w + 1) * 2 * P).min(len)], &r[w * 2 * P..((w + 1) * 2 * P).min(len)])).collect() };
        Ok(json!({"channel": req.channel, "model_channel": pre.names[ci], "type": "eeg", "bad": pre.bad[ci], "t0": a as f64 / sf, "sfreq": sf, "signal": sig, "imputed": imputed, "denoised": den,
            "r_imputed": cw(&imputed), "r_denoised": cw(&den), "unit": "100 µV", "ms": now_ms() - t0}))
    }
}
