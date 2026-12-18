//! BrainOmni in the session: embeddings for the Foundation page analyses,
//! and BrainTokenizer reconstruction for bad-channel and bad-segment
//! detection, imputation (leave-out reconstruction) and denoising
//! (reconstruction through the codebook).

use crate::clock::now_ms;
use crate::fm::brainomni::{self as bo, BrainOmni, Sensor, Tokenizer, WIN};
use crate::fm::st::Weights;
use crate::fm::ubm::Device;
use crate::session::{Res, Session};
use crate::session_fm::{FmEmbedRequest, FmItem, FmResult};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};

/// MEG and EEG channels at 256 Hz after BrainOmni's preprocessing.
pub struct BoPre {
    pub key: String,
    pub picks: Vec<usize>,
    pub names: Vec<String>,
    pub types: Vec<usize>,
    pub bad: Vec<bool>,
    pub pos: Vec<f32>,
    pub x: Vec<f32>,
    pub nt: usize,
}

#[derive(Deserialize, Clone)]
pub struct BoReconRequest {
    /// analysis range (s from the first sample)
    #[serde(default)]
    pub tmin: f64,
    #[serde(default)]
    pub tmax: Option<f64>,
    /// channel groups left out in turn
    #[serde(default = "d4")]
    pub folds: usize,
    /// robust z below which a channel is flagged (its score is low)
    #[serde(default = "d3")]
    pub z_chan: f64,
    /// robust z below which a 2 s window is flagged
    #[serde(default = "d3")]
    pub z_seg: f64,
    #[serde(default)]
    pub seed: u64,
}
fn d4() -> usize {
    4
}
fn d3() -> f64 {
    3.0
}

#[derive(Deserialize, Clone)]
pub struct BoTraceRequest {
    pub channel: String,
    #[serde(default)]
    pub t0: f64,
    #[serde(default = "d10")]
    pub dur: f64,
}
fn d10() -> f64 {
    10.0
}

fn type_name(t: usize) -> &'static str {
    match t {
        bo::SENSOR_EEG => "eeg",
        bo::SENSOR_MAG => "mag",
        _ => "grad",
    }
}

/// Seeded shuffle (xorshift) of 0..n.
fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).collect();
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for i in (1..n).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.swap(i, (s % (i as u64 + 1)) as usize);
    }
    v
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Robust z: (x - median) / (1.4826 MAD) over the entries where `use_` is true.
fn robust_z(x: &[f64], use_: &[bool]) -> Vec<f64> {
    let mut s: Vec<f64> = x.iter().zip(use_).filter(|(v, u)| **u && v.is_finite()).map(|(v, _)| *v).collect();
    let m = median(&mut s);
    let mut d: Vec<f64> = s.iter().map(|v| (v - m).abs()).collect();
    let mad = (median(&mut d) * 1.4826).max(1e-9);
    x.iter().map(|v| (v - m) / mad).collect()
}

impl Session {
    /// Install BrainOmni (`role` "omni") or BrainTokenizer ("tokenizer")
    /// from the release `model_cfg.json` and the `.pt` checkpoint.
    pub fn bo_install(&mut self, model_id: &str, role: &str, config: &str, weights: &[u8]) -> Res<Value> {
        let t0 = now_ms();
        let cfg: Value = serde_json::from_str(config).map_err(|e| format!("model config: {e}"))?;
        let ws = Weights::from_torch(weights)?;
        let out = if role == "tokenizer" {
            let t = Tokenizer::new(&cfg, &ws, true)?;
            let o = json!({"model": model_id, "role": role, "dim": t.dim, "sources": t.n_neuro, "params": t.n_params, "ms": now_ms() - t0});
            self.fm.tok = Some(t);
            o
        } else {
            let m = BrainOmni::new(&cfg, &ws)?;
            let o = json!({"model": model_id, "role": role, "dim": m.dim, "sources": m.tok.n_neuro, "layers": cfg["lm_depth"].as_u64().unwrap_or(12) - 1, "heads": cfg["lm_head"], "params": m.n_params, "ms": now_ms() - t0});
            self.fm.omni = Some(m);
            self.fm.omni_id = model_id.to_string();
            self.fm.active = "brainomni".into();
            o
        };
        Ok(out)
    }

    fn bo_prepare(&mut self) -> Res<()> {
        let info = self.info()?;
        let key = format!("{}|{}|{}|{}|{}|{}|{:?}", self.n_times, self.filter_desc, self.ica_applied.len(), self.eeg_ref, self.data.len(), self.sfreq, info.bads);
        if self.fm.bo_pre.as_ref().is_some_and(|p| p.key == key) {
            return Ok(());
        }
        let picks: Vec<usize> = info.chs.iter().enumerate().filter(|(_, c)| c.is_meg() || c.type_str() == "eeg").map(|(i, _)| i).collect();
        if picks.is_empty() {
            return Err("the recording has neither MEG nor EEG channels".into());
        }
        let nt = self.n_times;
        let mut sel = Vec::with_capacity(picks.len() * nt);
        for &c in &picks {
            sel.extend_from_slice(&self.data[c * nt..(c + 1) * nt]);
        }
        let (x, n2) = bo::preprocess(&sel, picks.len(), nt, self.sfreq);
        let sens: Vec<Sensor> = picks
            .iter()
            .map(|&c| {
                let ch = &info.chs[c];
                let mut loc = [0f64; 12];
                for i in 0..12 {
                    loc[i] = ch.loc[i] as f64;
                }
                let kind = if ch.type_str() == "eeg" { bo::SENSOR_EEG } else if ch.is_grad() { bo::SENSOR_GRAD } else { bo::SENSOR_MAG };
                Sensor { loc, kind }
            })
            .collect();
        let pos = bo::sensor_features(&sens);
        let names: Vec<String> = picks.iter().map(|&c| info.chs[c].name.clone()).collect();
        let bad = names.iter().map(|n| info.bads.contains(n)).collect();
        self.fm.bo_pre = Some(BoPre { key, picks, names, types: sens.iter().map(|s| s.kind).collect(), bad, pos, x, nt: n2 });
        Ok(())
    }

    /// Embeddings with BrainOmni (windows or epochs), feeding the same
    /// analyses as the Universal Brain Model. Bad channels are left out.
    pub fn bo_embed(&mut self, req: &FmEmbedRequest, progress: &dyn Fn(&str, f64)) -> Res<Value> {
        let t0 = now_ms();
        if self.fm.omni.is_none() {
            return Err("load BrainOmni first".into());
        }
        progress("preprocessing (BrainOmni pipeline: notch, 256 Hz, 0.1–96 Hz)", 0.0);
        self.bo_prepare()?;
        let sf = bo::SFREQ;
        let pre = self.fm.bo_pre.as_ref().unwrap();
        let mut wins: Vec<(usize, Option<usize>)> = vec![];
        let mut conds = vec![];
        let (mode, win_s) = if req.mode == "epochs" {
            if self.epochs.is_empty() {
                return Err("make epochs first (Evoked step), or use continuous windows".into());
            }
            let dur = req.duration.max(0.5);
            let ns = (dur * sf).round() as usize;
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
            ("epochs", dur)
        } else {
            let w = req.win.clamp(2.0, 30.0);
            let ns = (w * sf).round() as usize;
            let step = (req.step.max(0.5) * sf).round() as usize;
            let mut a = 0;
            while a + ns <= pre.nt {
                wins.push((a, None));
                a += step;
            }
            ("continuous", w)
        };
        if wins.is_empty() {
            return Err(if mode == "epochs" { "no epoch fits inside the recording".into() } else { format!("the recording is shorter than one {win_s} s window") });
        }
        let ns = (win_s * sf).round() as usize;
        let good: Vec<usize> = (0..pre.names.len()).filter(|&c| !pre.bad[c]).collect();
        let types: Vec<usize> = good.iter().map(|&c| pre.types[c]).collect();
        let pos: Vec<f32> = good.iter().flat_map(|&c| pre.pos[c * 6..(c + 1) * 6].to_vec()).collect();
        let m = self.fm.omni.as_ref().unwrap();
        let semb = m.tok.sensor_embed(&pos, &types);
        let ng = good.len();
        let (nn, d) = (m.tok.n_neuro, m.dim);
        let mut items = Vec::with_capacity(wins.len());
        let mut n_t = 0;
        for (wi, &(a, cond)) in wins.iter().enumerate() {
            let mut x = vec![0f32; ng * ns];
            for (j, &c) in good.iter().enumerate() {
                x[j * ns..(j + 1) * ns].copy_from_slice(&pre.x[c * pre.nt + a..c * pre.nt + a + ns]);
            }
            bo::normalize_segment(&mut x, ns, &types);
            let (h, w) = m.encode(&x, ng, ns, &semb);
            n_t = w;
            // per source: mean over time (the downstream feature); pooled: mean of those
            let mut ch = vec![0f32; nn * d];
            let mut pooled = vec![0f32; d];
            for c in 0..nn {
                for s in 0..w {
                    let r = &h[(c * w + s) * d..(c * w + s + 1) * d];
                    for j in 0..d {
                        ch[c * d + j] += r[j] / w as f32;
                        pooled[j] += r[j] / (w * nn) as f32;
                    }
                }
            }
            let ep = mode == "epochs";
            items.push(FmItem { t0: a as f64 / sf, cond, pooled, flat: if ep { Some(ch.clone()) } else { None }, ch, sig: if ep { Some(x) } else { None } });
            progress(&format!("encoding window {}/{}", wi + 1, wins.len()), (wi + 1) as f64 / wins.len() as f64);
        }
        let n_items = items.len();
        let dev = if types.iter().any(|&t| t != bo::SENSOR_EEG) { Device::Meg } else { Device::Eeg };
        let ch_names: Vec<String> = (0..nn).map(|i| format!("source {}", i + 1)).collect();
        let res = FmResult { kind: "brainomni".into(), mode: mode.into(), dev, win: win_s, items, conds: conds.clone(), n_ch: nn, n_t, dim: d, ch_names };
        let ms = now_ms() - t0;
        let n_meg = types.iter().filter(|&&t| t != bo::SENSOR_EEG).count();
        let n_dropped = pre.names.len() - ng;
        self.fm_set_result(res);
        Ok(json!({"model": "brainomni", "mode": mode, "device": if n_meg > 0 && n_meg < ng { "meg+eeg" } else { dev.name() }, "n_windows": n_items, "window_s": win_s,
            "n_channels": ng, "n_dropped": n_dropped, "sources": nn, "tokens_per_window": nn * n_t, "dim": d, "conditions": conds, "ms": ms, "ms_per_window": ms / n_items as f64}))
    }

    /// Leave-out reconstruction of every channel with BrainTokenizer.
    /// Channels are split into `folds` random groups; each group is hidden
    /// from the encoder in turn and rebuilt by the decoder from the others.
    /// The correlation of each channel with its reconstruction, per 2 s
    /// window, scores how well the rest of the array predicts it: a broken
    /// or noisy channel scores low (bad-channel detection), and a window
    /// where many channels score low is an artifact (bad-segment detection).
    pub fn bo_recon(&mut self, req: &BoReconRequest, progress: &dyn Fn(&str, f64)) -> Res<Value> {
        let t0 = now_ms();
        if self.fm.tok.is_none() {
            return Err("load the BrainOmni tokenizer first".into());
        }
        progress("preprocessing (BrainOmni pipeline: notch, 256 Hz, 0.1–96 Hz)", 0.0);
        self.bo_prepare()?;
        let pre = self.fm.bo_pre.as_ref().unwrap();
        let tk = self.fm.tok.as_ref().unwrap();
        let sf = bo::SFREQ;
        let nc = pre.names.len();
        let a0 = ((req.tmin.max(0.0)) * sf).round() as usize;
        let a1 = req.tmax.map_or(pre.nt, |t| ((t * sf).round() as usize).min(pre.nt));
        if a1 <= a0 + WIN {
            return Err("the analysis range is shorter than one 2 s window".into());
        }
        let semb = tk.sensor_embed(&pre.pos, &pre.types);
        let good: Vec<bool> = pre.bad.iter().map(|b| !b).collect();
        let folds = req.folds.clamp(2, 10);
        let order = shuffled(nc, req.seed + 11);
        let groups: Vec<Vec<usize>> = (0..folds).map(|g| order.iter().enumerate().filter(|(i, _)| i % folds == g).map(|(_, &c)| c).collect()).collect();
        let seg = (bo::SEGMENT_S * sf) as usize;
        let mut segs = vec![];
        let mut a = a0;
        while a + WIN <= a1 {
            let len = ((a1 - a).min(seg) / WIN) * WIN;
            segs.push((a, len));
            a += len;
        }
        let n_win: usize = segs.iter().map(|s| s.1 / WIN).sum();
        let mut corr = vec![0f32; nc * n_win];
        let mut w_off = 0;
        for (si, &(a, len)) in segs.iter().enumerate() {
            let nw = len / WIN;
            let mut x = vec![0f32; nc * len];
            for c in 0..nc {
                x[c * len..(c + 1) * len].copy_from_slice(&pre.x[c * pre.nt + a..c * pre.nt + a + len]);
            }
            bo::normalize_segment_masked(&mut x, len, &pre.types, Some(&good));
            let (mut xu, _) = bo::unfold(&x, nc, len, 0.0);
            let f = tk.conv_features(&xu, nc * nw);
            bo::norm_target(&mut xu);
            for g in &groups {
                let keep: Vec<usize> = (0..nc).filter(|c| good[*c] && !g.contains(c)).collect();
                let t = tk.encode_conv(&f, nw, &keep, &keep, &semb);
                let sg: Vec<f32> = g.iter().flat_map(|&c| semb[c * tk.dim..(c + 1) * tk.dim].to_vec()).collect();
                let rec = tk.decode(&t.feat, t.n_tok, &sg, g.len());
                let cs: Vec<(usize, Vec<f32>)> = g
                    .par_iter()
                    .enumerate()
                    .map(|(j, &c)| (c, (0..nw).map(|w| bo::corr(&xu[(c * nw + w) * WIN..(c * nw + w + 1) * WIN], &rec[(j * nw + w) * WIN..(j * nw + w + 1) * WIN]) as f32).collect()))
                    .collect();
                for (c, v) in cs {
                    corr[c * n_win + w_off..c * n_win + w_off + nw].copy_from_slice(&v);
                }
            }
            w_off += nw;
            progress(&format!("reconstructing segment {}/{}", si + 1, segs.len()), (si + 1) as f64 / segs.len() as f64);
        }
        let mut wt = vec![];
        for &(a, len) in &segs {
            for w in 0..len / WIN {
                wt.push((a + w * WIN) as f64 / sf);
            }
        }
        let good_v = good.clone();
        Ok(recon_scores(ReconInput { corr, corr_seg: None, nc, n_win, names: &pre.names, types: &pre.types, bad: &pre.bad, good: &good_v, wt, wlen: WIN as f64 / sf, folds, seconds: (a1 - a0) as f64 / sf, z_chan: req.z_chan, z_seg: req.z_seg, t0 }))
    }

    /// Signal, leave-out reconstruction (imputation: the channel predicted
    /// from all the others) and full reconstruction (denoised: the channel
    /// passed through the codebook) of one channel over a short range, in
    /// per-window z units at 256 Hz.
    pub fn bo_trace(&mut self, req: &BoTraceRequest) -> Res<Value> {
        let t0 = now_ms();
        if self.fm.tok.is_none() {
            return Err("load the BrainOmni tokenizer first".into());
        }
        self.bo_prepare()?;
        let pre = self.fm.bo_pre.as_ref().unwrap();
        let tk = self.fm.tok.as_ref().unwrap();
        let ci = pre.names.iter().position(|n| *n == req.channel).ok_or_else(|| format!("channel {} is not MEG/EEG", req.channel))?;
        let sf = bo::SFREQ;
        let nc = pre.names.len();
        let a = ((req.t0.max(0.0) * sf).round() as usize).min(pre.nt.saturating_sub(WIN));
        let len = ((((req.dur.clamp(2.0, 20.0)) * sf) as usize).min(pre.nt - a) / WIN) * WIN;
        if len < WIN {
            return Err("the range is shorter than one 2 s window".into());
        }
        let nw = len / WIN;
        let good: Vec<bool> = pre.bad.iter().map(|b| !b).collect();
        let mut x = vec![0f32; nc * len];
        for c in 0..nc {
            x[c * len..(c + 1) * len].copy_from_slice(&pre.x[c * pre.nt + a..c * pre.nt + a + len]);
        }
        bo::normalize_segment_masked(&mut x, len, &pre.types, Some(&good));
        let semb = tk.sensor_embed(&pre.pos, &pre.types);
        let (mut xu, _) = bo::unfold(&x, nc, len, 0.0);
        let f = tk.conv_features(&xu, nc * nw);
        bo::norm_target(&mut xu);
        let se = semb[ci * tk.dim..(ci + 1) * tk.dim].to_vec();
        let loo_keep: Vec<usize> = (0..nc).filter(|&c| good[c] && c != ci).collect();
        let t = tk.encode_conv(&f, nw, &loo_keep, &loo_keep, &semb);
        let loo = tk.decode(&t.feat, t.n_tok, &se, 1);
        let all_keep: Vec<usize> = (0..nc).filter(|&c| good[c] || c == ci).collect();
        let t = tk.encode_conv(&f, nw, &all_keep, &all_keep, &semb);
        let full = tk.decode(&t.feat, t.n_tok, &se, 1);
        let sig = xu[ci * nw * WIN..(ci + 1) * nw * WIN].to_vec();
        let cw = |r: &[f32]| -> Vec<f64> { (0..nw).map(|w| bo::corr(&sig[w * WIN..(w + 1) * WIN], &r[w * WIN..(w + 1) * WIN])).collect() };
        Ok(json!({"channel": req.channel, "type": type_name(pre.types[ci]), "bad": pre.bad[ci], "t0": a as f64 / sf, "sfreq": sf, "signal": sig, "imputed": loo, "denoised": full,
            "r_imputed": cw(&loo), "r_denoised": cw(&full), "ms": now_ms() - t0}))
    }
}

/// Inputs of the reconstruction scoring shared by BrainOmni and CBraMod.
pub(crate) struct ReconInput<'a> {
    /// per channel and window, correlation of signal and reconstruction (n_ch x n_win)
    pub corr: Vec<f32>,
    /// correlations used for the window scores instead of `corr`, when given
    pub corr_seg: Option<Vec<f32>>,
    pub nc: usize,
    pub n_win: usize,
    pub names: &'a [String],
    pub types: &'a [usize],
    pub bad: &'a [bool],
    pub good: &'a [bool],
    /// window start times (s) and length (s)
    pub wt: Vec<f64>,
    pub wlen: f64,
    pub folds: usize,
    pub seconds: f64,
    pub z_chan: f64,
    pub z_seg: f64,
    pub t0: f64,
}

/// Channel and segment scores from per-window reconstruction correlations.
pub(crate) fn recon_scores(r: ReconInput) -> Value {
    let ReconInput { corr, corr_seg, nc, n_win, names, types, bad, good, wt, wlen, folds, seconds, z_chan, z_seg, t0 } = r;
    // channel scores: median correlation; robust z within each sensor type over good channels
    let score: Vec<f64> = (0..nc).map(|c| median(&mut corr[c * n_win..(c + 1) * n_win].iter().map(|&v| v as f64).collect::<Vec<_>>())).collect();
    let mut z = vec![0f64; nc];
    for ty in [bo::SENSOR_EEG, bo::SENSOR_MAG, bo::SENSOR_GRAD] {
        let idx: Vec<usize> = (0..nc).filter(|&c| types[c] == ty).collect();
        if idx.len() < 4 {
            continue;
        }
        let v: Vec<f64> = idx.iter().map(|&c| score[c]).collect();
        let u: Vec<bool> = idx.iter().map(|&c| good[c]).collect();
        for (k, zz) in robust_z(&v, &u).into_iter().enumerate() {
            z[idx[k]] = zz;
        }
    }
    let flagged: Vec<usize> = (0..nc).filter(|&c| z[c] < -z_chan).collect();
    // window scores: each channel's drop below its own typical score; the
    // window's score is the 10th percentile of those drops over good,
    // unflagged channels, so an artifact in a tenth of the array shows
    let use_c: Vec<bool> = (0..nc).map(|c| good[c] && !flagged.contains(&c)).collect();
    let cs: &[f32] = corr_seg.as_deref().unwrap_or(&corr);
    let score_s: Vec<f64> = match &corr_seg {
        Some(m) => (0..nc).map(|c| median(&mut m[c * n_win..(c + 1) * n_win].iter().map(|&v| v as f64).collect::<Vec<_>>())).collect(),
        None => score.clone(),
    };
    let wscore: Vec<f64> = (0..n_win)
        .map(|w| {
            let mut v: Vec<f64> = (0..nc).filter(|&c| use_c[c] && score[c].is_finite()).map(|c| cs[c * n_win + w] as f64 - score_s[c]).collect();
            if v.is_empty() {
                return f64::NAN;
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let p = 0.1 * (v.len() - 1) as f64;
            let (i, fr) = (p.floor() as usize, p - p.floor());
            v[i] + fr * (v[(i + 1).min(v.len() - 1)] - v[i])
        })
        .collect();
    let wz = robust_z(&wscore, &vec![true; n_win]);
    let mut segments: Vec<[f64; 2]> = vec![];
    for w in 0..n_win {
        if wz[w] < -z_seg {
            let (s, e) = (wt[w], wt[w] + wlen);
            match segments.last_mut() {
                Some(l) if (l[1] - s).abs() < 1e-9 => l[1] = e,
                _ => segments.push([s, e]),
            }
        }
    }
    let nf = |v: f64| if v.is_finite() { json!(v) } else { Value::Null };
    let chans: Vec<Value> = (0..nc).map(|c| json!({"name": names[c], "type": type_name(types[c]), "bad": bad[c], "score": nf(score[c]), "z": nf(z[c]), "flag": flagged.contains(&c)})).collect();
    let by_type: Value = [bo::SENSOR_EEG, bo::SENSOR_MAG, bo::SENSOR_GRAD]
        .iter()
        .filter(|&&ty| types.contains(&ty))
        .map(|&ty| {
            let mut v: Vec<f64> = (0..nc).filter(|&c| use_c[c] && types[c] == ty).map(|c| score[c]).collect();
            (type_name(ty).to_string(), json!(median(&mut v)))
        })
        .collect::<serde_json::Map<_, _>>()
        .into();
    json!({"channels": chans, "flagged": flagged.iter().map(|&c| names[c].clone()).collect::<Vec<_>>(), "median_score": by_type,
        "windows": {"t0": wt, "len": wlen, "score": wscore.iter().map(|&v| nf(v)).collect::<Vec<_>>(), "z": wz.iter().map(|&v| nf(v)).collect::<Vec<_>>()},
        "segments": segments, "matrix": corr, "matrix_seg": corr_seg, "n_ch": nc, "n_win": n_win, "folds": folds, "seconds": seconds, "ms": now_ms() - t0})
}
