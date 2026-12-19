use fxcore::*;
use serde_json::Value;
use std::io::Write;

fn write_f64(path: &str, data: &[f64]) {
    let mut f = std::fs::File::create(path).unwrap();
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    f.write_all(&bytes).unwrap();
}
fn ses_embed(ss: &mut session::Session, req: &fxcore::session_fm::FmEmbedRequest) -> Value {
    let mut v = ss.fm_embed(req, &|_s: &str, _f: f64| {}).unwrap();
    if let Some(o) = v.as_object_mut() { o.remove("conditions"); }
    v
}

fn read_f32(path: &str) -> Vec<f32> {
    std::fs::read(path).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn write_f32(path: &str, data: &[f32]) {
    let mut f = std::fs::File::create(path).unwrap();
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    f.write_all(&bytes).unwrap();
}
fn v3s(v: &Value) -> Vec<geom::V3> {
    v.as_array().unwrap().iter().map(|p| {
        let a = p.as_array().unwrap();
        [a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap()]
    }).collect()
}
fn mat4(v: &Value) -> [[f64; 4]; 4] {
    let mut m = [[0.0; 4]; 4];
    for (i, r) in v.as_array().unwrap().iter().enumerate() {
        for (j, x) in r.as_array().unwrap().iter().enumerate() {
            m[i][j] = x.as_f64().unwrap();
        }
    }
    m
}
fn fmat(v: &Value) -> linalg::Mat {
    let rows: Vec<Vec<f64>> = v.as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()).collect();
    let nr = rows.len();
    let nc = rows[0].len();
    linalg::Mat::from_vec(nr, nc, rows.concat())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args[1].as_str() {
        "hmm" => {
            // args: spec.json out.json — numerical checks of fxcore::hmm against Python references
            let spec: Value = serde_json::from_str(&std::fs::read_to_string(&args[2]).unwrap()).unwrap();
            let rd = |k: &str| -> Vec<f64> {
                std::fs::read(spec[k].as_str().unwrap()).unwrap().chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
            };
            let fv = |v: &Value| -> Vec<f64> { v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect() };
            let us = |k: &str| spec[k].as_u64().unwrap() as usize;
            let out = match spec["op"].as_str().unwrap() {
                "em" => {
                    let (t, d, k) = (us("t"), us("d"), us("k"));
                    let s = hmm::Series { x: rd("x"), t, d };
                    let mut p = hmm::HmmParams { k, d, pi: fv(&spec["pi"]), trans: fv(&spec["trans"]), means: fv(&spec["means"]), covs: fv(&spec["covs"]), learn_means: spec["learn_means"].as_bool().unwrap() };
                    let eps = spec["eps"].as_f64().unwrap();
                    let mut lls = vec![];
                    for _ in 0..us("n_iter") {
                        lls.push(hmm::em_step(&s, &mut p, eps).loglik);
                    }
                    let ll = hmm::log_likelihoods(&s, &p);
                    let e = hmm::forward_backward(&ll, t, k, &p.pi, &p.trans);
                    let vit = hmm::viterbi(&ll, t, k, &p.pi, &p.trans);
                    serde_json::json!({"logliks": lls, "final_loglik": e.loglik, "pi": p.pi, "trans": p.trans, "means": p.means, "covs": p.covs, "gamma": e.gamma, "viterbi": vit})
                }
                "tde_pca" => {
                    let (t, d) = (us("t"), us("d"));
                    let s = hmm::Series { x: rd("x"), t, d };
                    let te = hmm::time_embed(&s, us("n_emb"));
                    let (mut pc, comp, ev) = hmm::pca(&te, us("n_pca"));
                    pc.standardize();
                    serde_json::json!({"te_first_row": te.row(0), "te_t": te.t, "pc": pc.x, "pc_t": pc.t, "components": comp.data, "explained": ev})
                }
                "stats" => {
                    let st: Vec<usize> = spec["states"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
                    serde_json::to_value(hmm::summary_stats(&st, us("k"), spec["fs"].as_f64().unwrap())).unwrap()
                }
                "dpss" => serde_json::json!({"tapers": hmm::dpss(us("n"), spec["nw"].as_f64().unwrap(), us("k"))}),
                "spectra" => {
                    let (t, d, k) = (us("t"), us("d"), us("k"));
                    let s = hmm::Series { x: rd("x"), t, d };
                    let a = rd("alpha");
                    let r = hmm::state_spectra(&s, &a, k, spec["fs"].as_f64().unwrap(), us("win"), spec["nw"].as_f64().unwrap(), us("n_tapers"), spec["fmin"].as_f64().unwrap(), spec["fmax"].as_f64().unwrap());
                    serde_json::json!({"freqs": r.freqs, "psd": r.psd, "coh": r.coh})
                }
                "orth" => {
                    let (n, nt) = (us("n"), us("nt"));
                    let mut x: Vec<f32> = rd("x").iter().map(|v| *v as f32).collect();
                    hmm::symmetric_orthogonalise(&mut x, n, nt);
                    serde_json::json!({"x": x})
                }
                o => panic!("unknown op {o}"),
            };
            std::fs::write(&args[3], out.to_string()).unwrap();
        }
        "fm" => {
            // fm <file.fif> <model.safetensors> <config.json> <continuous|epochs> [out.json] [dump_prefix]
            let mut ses = session::Session::new();
            ses.load_fif(&std::fs::read(&args[2]).unwrap()).unwrap();
            let dev = ses.fm_device().unwrap();
            let r = ses.fm_install("ubm", &std::fs::read_to_string(&args[4]).unwrap(), &std::fs::read(&args[3]).unwrap(), dev.name()).unwrap();
            eprintln!("install {r}");
            if args[5] == "epochs" {
                let req = session::EpochRequest { conditions: vec![("auditory/left".into(), vec![1]), ("auditory/right".into(), vec![2]), ("visual/left".into(), vec![3]), ("visual/right".into(), vec![4])], reject_grad: None, reject_mag: None, ..Default::default() };
                let e = ses.make_epochs(&req).unwrap();
                eprintln!("epochs {}", e["conditions"]);
            }
            let ereq: session_fm::FmEmbedRequest = serde_json::from_value(serde_json::json!({"mode": args[5], "win": 8.0, "step": 1.0, "duration": 1.0})).unwrap();
            let e = ses.fm_embed(&ereq, &|_s: &str, _f: f64| {}).unwrap();
            eprintln!("embed {e}");
            let a = ses.fm_analyze(&session_fm::FmAnalyzeRequest { perplexity: 30.0, folds: 5, states: 3, z_thresh: 3.5, ..Default::default() }).unwrap();
            if args.len() > 6 { std::fs::write(&args[6], a.to_string()).unwrap(); }
            if args.len() > 7 {
                let res = ses.fm.res.as_ref().unwrap();
                let pooled: Vec<f32> = res.items.iter().flat_map(|i| i.pooled.clone()).collect();
                write_f32(&format!("{}_pooled.f32", args[7]), &pooled);
                if res.mode == "epochs" {
                    let tok: Vec<f32> = res.items.iter().flat_map(|i| i.flat.clone().unwrap()).collect();
                    let sig: Vec<f32> = res.items.iter().flat_map(|i| i.sig.clone().unwrap()).collect();
                    write_f32(&format!("{}_tok.f32", args[7]), &tok);
                    write_f32(&format!("{}_sig.f32", args[7]), &sig);
                    let lab: Vec<f32> = res.items.iter().map(|i| i.cond.unwrap() as f32).collect();
                    write_f32(&format!("{}_lab.f32", args[7]), &lab);
                    let t0: Vec<f64> = res.items.iter().map(|i| i.t0).collect();
                    write_f64(&format!("{}_t0.f64", args[7]), &t0);
                }
            }
            let mut brief = a.clone();
            for k in ["similarity", "channels", "tsne", "pca", "times", "labels"] { if let Some(o) = brief.as_object_mut() { o.remove(k); } }
            println!("{}", brief);
        }
        "fslr" => {
            // fslr <91282_Greyordinates.dscalar.nii> <mmp_1.0.npz> <label L> <label R> <midthickness L> <midthickness R> <out_prefix>
            use fxcore::fm::fslr;
            let rd = |i: usize| std::fs::read(&args[i]).unwrap();
            let t = std::time::Instant::now();
            let l = fslr::build_layout(&rd(2), &rd(3), [&rd(4), &rd(5)], [&rd(6), &rd(7)]).unwrap();
            eprintln!("layout: {} patches x {} in {:?}", l.n_patches, l.width, t.elapsed());
            let o = &args[8];
            std::fs::write(format!("{o}idx.u32"), l.idx.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            std::fs::write(format!("{o}cent.f32"), l.centroids.iter().flatten().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            std::fs::write(format!("{o}names.json"), serde_json::to_string(&l.names).unwrap()).unwrap();
        }
        "cifti" => {
            // cifti <dense.nii> <template.dscalar.nii> <out.f32>: standard-order (time x 91282) matrix
            use fxcore::fm::fslr;
            let c = fslr::read_cifti(&std::fs::read(&args[2]).unwrap(), true).unwrap();
            let t = fslr::read_cifti(&std::fs::read(&args[3]).unwrap(), false).unwrap();
            eprintln!("{} x {} step {} models {}", c.n_rows, c.n_cols, c.step, c.models.len());
            let m = fslr::to_standard_order(&c, &t).unwrap();
            std::fs::write(&args[4], m.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
        "ubmfmri" => {
            // ubmfmri <model.safetensors> <config.json> <6 layout files> <x.f32 (win x gray x samp)> <n_win> <n_samp> <out.f32>
            use fxcore::fm::{fslr, st::Weights, ubm};
            let rd = |i: usize| std::fs::read(&args[i]).unwrap();
            let l = fslr::build_layout(&rd(4), &rd(5), [&rd(6), &rd(7)], [&rd(8), &rd(9)]).unwrap();
            let cfg: Value = serde_json::from_slice(&rd(3)).unwrap();
            let pre: Vec<String> = ubm::tensor_prefixes(ubm::Device::Fmri);
            let pre: Vec<&str> = pre.iter().map(|s| s.as_str()).collect();
            let mut ws = Weights::from_safetensors(&rd(2), &pre).unwrap();
            let m = ubm::Ubm::new(&cfg, &mut ws, ubm::Device::Fmri).unwrap();
            drop(ws);
            let x: Vec<f32> = rd(10).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let (nw, ns): (usize, usize) = (args[11].parse().unwrap(), args[12].parse().unwrap());
            let per = x.len() / nw;
            let mut out = vec![];
            for w in 0..nw {
                let t = std::time::Instant::now();
                let o = m.encode_fmri(&x[w * per..(w + 1) * per], ns, &l.idx, l.width, &l.centroids, l.n_cortex);
                eprintln!("window {w}: {} x {} tokens in {:?}", o.n_ch, o.n_t, t.elapsed());
                out.extend(o.tokens);
            }
            std::fs::write(&args[13], out.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
        "ubmenc" => {
            // ubmenc <model.safetensors> <config.json> <meg|eeg> <x.f32> <pos.f32> <n_win> <n_ch> <out_prefix>
            use fxcore::fm::{st::Weights, ubm};
            let dev = ubm::Device::parse(&args[4]).unwrap();
            let cfg: Value = serde_json::from_slice(&std::fs::read(&args[3]).unwrap()).unwrap();
            let pre: Vec<String> = ubm::tensor_prefixes(dev);
            let pre: Vec<&str> = pre.iter().map(|s| s.as_str()).collect();
            let mut ws = Weights::from_safetensors(&std::fs::read(&args[2]).unwrap(), &pre).unwrap();
            let m = ubm::Ubm::new(&cfg, &mut ws, dev).unwrap();
            let rd = |p: &str| -> Vec<f32> { std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
            let (x, pos) = (rd(&args[5]), rd(&args[6]));
            let (nw, nc): (usize, usize) = (args[7].parse().unwrap(), args[8].parse().unwrap());
            let ns = x.len() / (nw * nc);
            let nf = pos.len() / (nw * nc);
            let (mut tok, mut reg) = (Vec::new(), Vec::new());
            let t0 = std::time::Instant::now();
            for w in 0..nw {
                let feats: Vec<Option<Vec<f32>>> = (0..nc).map(|c| Some(pos[(w * nc + c) * nf..(w * nc + c + 1) * nf].to_vec())).collect();
                let o = m.encode(&x[w * nc * ns..(w + 1) * nc * ns], ns, &feats);
                tok.extend(o.tokens);
                reg.extend(o.registers);
            }
            eprintln!("encoded {nw} windows in {:.2} s ({} params)", t0.elapsed().as_secs_f64(), m.n_params);
            write_f32(&format!("{}_tok.f32", args[9]), &tok);
            write_f32(&format!("{}_reg.f32", args[9]), &reg);
        }
        "bo" => {
            // bo <tok|omni> <model.pt> <cfg.json> <x.f32> <pos.f32> <types.f32> <n_ch> <len> <out_prefix> [keep.f32]
            use fxcore::fm::{brainomni as bo, st::Weights};
            let cfg: Value = serde_json::from_slice(&std::fs::read(&args[4]).unwrap()).unwrap();
            let t0 = std::time::Instant::now();
            let ws = Weights::from_torch(&std::fs::read(&args[3]).unwrap()).unwrap();
            eprintln!("loaded {} tensors in {:.2} s", ws.t.len(), t0.elapsed().as_secs_f64());
            let rd = |p: &str| -> Vec<f32> { std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
            let (x, pos) = (rd(&args[5]), rd(&args[6]));
            let types: Vec<usize> = rd(&args[7]).iter().map(|&v| v as usize).collect();
            let (nc, len): (usize, usize) = (args[8].parse().unwrap(), args[9].parse().unwrap());
            let out = &args[10];
            let t0 = std::time::Instant::now();
            if args[2] == "tok" {
                let tk = bo::Tokenizer::new(&cfg, &ws, true).unwrap();
                let semb = tk.sensor_embed(&pos, &types);
                let (xu, nw) = bo::unfold(&x, nc, len, 0.0);
                let keep: Vec<usize> = if args.len() > 11 { rd(&args[11]).iter().map(|&v| v as usize).collect() } else { (0..nc).collect() };
                let t = tk.encode(&xu, nc, nw, &semb, &keep);
                let rec = tk.decode(&t.feat, t.n_tok, &semb, nc);
                eprintln!("tokenizer: {nc} ch x {nw} windows encoded+decoded in {:.2} s", t0.elapsed().as_secs_f64());
                write_f32(&format!("{out}_semb.f32"), &semb);
                write_f32(&format!("{out}_feat.f32"), &t.feat);
                write_f32(&format!("{out}_idx.f32"), &t.idx.iter().map(|&v| v as f32).collect::<Vec<_>>());
                write_f32(&format!("{out}_rec.f32"), &rec);
            } else {
                let m = bo::BrainOmni::new(&cfg, &ws).unwrap();
                let semb = m.tok.sensor_embed(&pos, &types);
                let (h, w) = m.encode(&x, nc, len, &semb);
                eprintln!("brainomni: {nc} ch, {w} tokens x {} sources in {:.2} s ({} params)", m.tok.n_neuro, t0.elapsed().as_secs_f64(), m.n_params);
                write_f32(&format!("{out}_enc.f32"), &h);
            }
        }
        "siglip" => {
            // siglip <config.json> <model.safetensors> <tokenizer.json> <pix.f32> <n_images> <texts.json> <out_prefix> [f16]
            // Writes <out>_img.f32, <out>_txt.f32 (normalised embeddings) and <out>_ids.json.
            use fxcore::fm::siglip::{Precision, Siglip, Tokenizer};
            let prec = if args.get(9).map(|s| s == "f16").unwrap_or(false) { Precision::F16 } else { Precision::F32 };
            let cfg = std::fs::read_to_string(&args[2]).unwrap();
            let buf = std::fs::read(&args[3]).unwrap();
            let t0 = std::time::Instant::now();
            let mut m = Siglip::from_safetensors(&cfg, &buf, prec, true, true).unwrap();
            drop(buf);
            eprintln!("loaded in {:.1} s ({prec:?})", t0.elapsed().as_secs_f64());
            m.tokenizer = Some(Tokenizer::from_json(&std::fs::read_to_string(&args[4]).unwrap()).unwrap());
            let pix = read_f32(&args[5]);
            let b: usize = args[6].parse().unwrap();
            let texts: Vec<String> = serde_json::from_str(&std::fs::read_to_string(&args[7]).unwrap()).unwrap();
            let out = &args[8];
            let tk = m.tokenizer.as_ref().unwrap();
            let ids: Vec<Vec<u32>> = texts.iter().map(|s| tk.encode_padded(s, m.cfg.max_pos)).collect();
            std::fs::write(format!("{out}_ids.json"), serde_json::to_string(&ids).unwrap()).unwrap();
            let t0 = std::time::Instant::now();
            let img = m.embed_images(&pix, b, &mut |_| {}).unwrap();
            eprintln!("{b} images in {:.2} s", t0.elapsed().as_secs_f64());
            let t0 = std::time::Instant::now();
            let txt = m.embed_texts(&texts).unwrap();
            eprintln!("{} texts in {:.2} s", texts.len(), t0.elapsed().as_secs_f64());
            write_f32(&format!("{out}_img.f32"), &img);
            write_f32(&format!("{out}_txt.f32"), &txt);
            eprintln!("logit scale {} bias {}", m.logit_scale, m.logit_bias);
        }
        "biomedclip" => {
            // biomedclip <open_clip_pytorch_model.bin> <tokenizer.json> <pix.f32> <n_images> <texts.json> <out_prefix>
            let m = fxcore::fm::biomedclip::BiomedClip::from_torch(&std::fs::read(&args[2]).unwrap(), &std::fs::read_to_string(&args[3]).unwrap()).unwrap();
            let pix = read_f32(&args[4]);
            let b: usize = args[5].parse().unwrap();
            let texts: Vec<String> = serde_json::from_str(&std::fs::read_to_string(&args[6]).unwrap()).unwrap();
            let out = &args[7];
            let ids: Vec<Vec<u32>> = texts.iter().map(|s| m.tokenizer.encode(s, 256)).collect();
            std::fs::write(format!("{out}_ids.json"), serde_json::to_string(&ids).unwrap()).unwrap();
            let t0 = std::time::Instant::now();
            let img = m.embed_images(&pix, b);
            eprintln!("{b} images in {:.2} s", t0.elapsed().as_secs_f64());
            let t0 = std::time::Instant::now();
            let txt = m.embed_texts(&texts);
            eprintln!("{} texts in {:.2} s", texts.len(), t0.elapsed().as_secs_f64());
            write_f32(&format!("{out}_img.f32"), &img);
            write_f32(&format!("{out}_txt.f32"), &txt);
        }
        "siglipgpu" => {
            // siglipgpu <config.json> <model.safetensors> <pix.f32> <n_images> [batch]: WebGPU vs CPU image embeddings
            use fxcore::fm::siglip::{Precision, Siglip};
            let cfg = std::fs::read_to_string(&args[2]).unwrap();
            let buf = std::fs::read(&args[3]).unwrap();
            let m = Siglip::from_safetensors(&cfg, &buf, Precision::F16, true, false).unwrap();
            drop(buf);
            let pix = read_f32(&args[4]);
            let b: usize = args[5].parse().unwrap();
            let batch: usize = args.get(6).map(|s| s.parse().unwrap()).unwrap_or(4);
            let v = m.vision.as_ref().unwrap();
            let t0 = std::time::Instant::now();
            let cpu = m.embed_images(&pix, b, &mut |_| {}).unwrap();
            eprintln!("CPU (f16 weights): {b} images in {:.2} s", t0.elapsed().as_secs_f64());
            let ctx = pollster::block_on(fxgpu::GpuContext::new()).unwrap();
            eprintln!("adapter {} ({})", ctx.info.adapter, ctx.info.backend);
            let t0 = std::time::Instant::now();
            let g = fxgpu::vit::VitGpu::new(&ctx, v, &m.cfg, batch).unwrap();
            eprintln!("upload {:.0} MB in {:.2} s, batch {}", g.weight_bytes as f64 / 1e6, t0.elapsed().as_secs_f64(), g.batch);
            let t0 = std::time::Instant::now();
            let gpu = pollster::block_on(g.embed(&ctx, v, &pix, b, &mut |_, _| {})).unwrap();
            eprintln!("GPU: {b} images in {:.2} s", t0.elapsed().as_secs_f64());
            let d = m.cfg.vision.hidden;
            let mut worst = 1.0f32;
            let mut maxabs = 0.0f32;
            for i in 0..b {
                let c: f32 = (0..d).map(|j| cpu[i * d + j] * gpu[i * d + j]).sum();
                worst = worst.min(c);
                for j in 0..d {
                    maxabs = maxabs.max((cpu[i * d + j] - gpu[i * d + j]).abs());
                }
            }
            println!("{{\"cos_min\": {worst}, \"maxabs\": {maxabs}}}");
        }
        "sleepfm" => {
            // sleepfm <stager.safetensors> <psg.edf> <out_prefix> [assign.json] [hypnogram.txt]
            let mut ses = fxcore::session::Session::default();
            ses.load_edf(&std::fs::read(&args[3]).unwrap()).unwrap();
            ses.sleepfm_install(&std::fs::read(&args[2]).unwrap()).unwrap();
            let out = &args[4];
            let mut req = fxcore::session_sleepfm::SleepFmRequest { ablation: true, ..Default::default() };
            if args.len() > 5 && args[5] != "-" {
                req.assign = serde_json::from_str(&std::fs::read_to_string(&args[5]).unwrap()).unwrap();
            }
            if args.len() > 6 {
                ses.sleep_load_hypnogram(&std::fs::read(&args[6]).unwrap(), 30.0).unwrap();
            }
            let t0 = std::time::Instant::now();
            let r = ses.sleepfm_stage(&req, &mut |m, f| eprintln!("  {m} {:.0}%", 100.0 * f)).unwrap();
            eprintln!("staged {} patches in {:.1} s", r["n_patches"], t0.elapsed().as_secs_f64());
            let p: Vec<f32> = r["probs5"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            write_f32(&format!("{out}_probs5.f32"), &p);
            let (_, emb, _, _) = ses.sleepfm.emb.as_ref().unwrap();
            write_f32(&format!("{out}_emb.f32"), emb);
            let mut j = r.clone();
            j["probs5"] = serde_json::Value::Null;
            std::fs::write(format!("{out}.json"), serde_json::to_string(&j).unwrap()).unwrap();
            eprintln!("agreement {}", r["agreement"]);
        }
        "icalabelval" => {
            // icalabelval <ref_dir> <ICLabelNet.onnx> <megnet.onnx>: features and
            // probabilities from the arrays written by validation/val_icalabel.py
            use fxcore::fm::onnx::Model;
            use fxcore::icalabel as il;
            let d = &args[2];
            let rd = |n: &str| -> Vec<f64> { std::fs::read(format!("{d}/{n}")).unwrap().chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect() };
            let meta: Value = serde_json::from_str(&std::fs::read_to_string(format!("{d}/meta.json")).unwrap()).unwrap();
            let e = &meta["eeg"];
            let (nch, nt, nc) = (e["n_ch"].as_u64().unwrap() as usize, e["n_times"].as_u64().unwrap() as usize, e["n_comp"].as_u64().unwrap() as usize);
            let data: Vec<f32> = rd("eeg_data.f64").iter().map(|&v| v as f32).collect();
            let pos: Vec<[f64; 3]> = rd("eeg_pos.f64").chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
            let t0 = std::time::Instant::now();
            let f = il::iclabel_features(&data, nch, nt, e["sfreq"].as_f64().unwrap(), &rd("eeg_weights.f64"), nc, &pos);
            let t1 = t0.elapsed().as_secs_f64();
            let icl = Model::parse(&std::fs::read(&args[3]).unwrap()).unwrap();
            let p = il::iclabel_run(&icl, &f).unwrap();
            eprintln!("ICLabel: {nc} components, features {:.2} s, network {:.2} s", t1, t0.elapsed().as_secs_f64() - t1);
            write_f32(&format!("{d}/rs_eeg_topo.f32"), &f.topo);
            write_f32(&format!("{d}/rs_eeg_psd.f32"), &f.psd);
            write_f32(&format!("{d}/rs_eeg_ac.f32"), &f.ac);
            write_f32(&format!("{d}/rs_eeg_probs.f32"), &p);
            // MEGnet
            let m = &meta["meg"];
            let (nm, ncm, ntm) = (m["n_mag"].as_u64().unwrap() as usize, m["n_comp"].as_u64().unwrap() as usize, m["n_times"].as_u64().unwrap() as usize);
            let loc: Vec<[f64; 3]> = rd("meg_loc.f64").chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
            let comps = rd("meg_comps.f64");
            let ts: Vec<f32> = rd("meg_ts.f64").iter().map(|&v| v as f32).collect();
            let refimg: Vec<f32> = std::fs::read(format!("{d}/meg_img.u8")).unwrap().iter().map(|&v| v as f32).collect();
            let t0 = std::time::Instant::now();
            let lay = il::MegnetLayout::new(&loc).unwrap();
            let mg = Model::parse(&std::fs::read(&args[4]).unwrap()).unwrap();
            let (mut imgs, mut probs, mut probs_ref, mut pos) = (vec![], vec![], vec![], vec![]);
            for p in &lay.pos { pos.extend_from_slice(&[p[0], p[1]]); }
            for c in 0..ncm {
                let v: Vec<f64> = (0..nm).map(|i| comps[i * ncm + c]).collect();
                let img = lay.image(&v);
                let tsc = &ts[c * ntm..(c + 1) * ntm];
                probs.extend(il::megnet_run(&mg, &img, tsc).unwrap());
                probs_ref.extend(il::megnet_run(&mg, &refimg[c * 43200..(c + 1) * 43200], tsc).unwrap());
                imgs.extend(img);
            }
            eprintln!("MEGnet: {ncm} components in {:.2} s (layout distance {:.5})", t0.elapsed().as_secs_f64(), lay.distance);
            write_f32(&format!("{d}/rs_meg_img.f32"), &imgs);
            write_f32(&format!("{d}/rs_meg_probs.f32"), &probs);
            write_f32(&format!("{d}/rs_meg_probs_refimg.f32"), &probs_ref);
            write_f64(&format!("{d}/rs_meg_pos.f64"), &pos);
            write_f64(&format!("{d}/rs_meg_field0.f64"), &lay.field(&(0..nm).map(|i| comps[i * ncm]).collect::<Vec<_>>()));
        }
        "icalabele2e" => {
            // icalabele2e <raw.fif> <ICLabelNet.onnx> <megnet.onnx>: session ICA + labels for EEG and MEG
            use fxcore::session::*;
            let mut ss = Session::new();
            ss.load_fif(&std::fs::read(&args[2]).unwrap()).unwrap();
            ss.icalabel_install("iclabel", &std::fs::read(&args[3]).unwrap()).unwrap();
            ss.icalabel_install("megnet", &std::fs::read(&args[4]).unwrap()).unwrap();
            for (m, n, kind) in [("eeg", 15usize, "iclabel"), ("meg", 20, "megnet")] {
                ss.set_modality(m).unwrap();
                if m == "eeg" { ss.set_reference("average", &[]).unwrap(); }
                ss.filter(&FilterParams { l_freq: Some(1.0), h_freq: Some(100.0), notch: vec![] }).unwrap();
                let r = ss.ica_fit(n, 0).unwrap();
                eprintln!("{m}: ICA {} comps, {} it, auto-flag {}", r["n_comp"], r["iterations"], r["scores"]["exclude"]);
                eprintln!("  status {}", ss.icalabel_status().unwrap());
                let t0 = std::time::Instant::now();
                let o = ss.icalabel_run(kind).unwrap();
                eprintln!("  {} in {:.2} s, notes {}", o["model"], t0.elapsed().as_secs_f64(), o["notes"]);
                for (c, (l, p)) in o["labels"].as_array().unwrap().iter().zip(o["probs"].as_array().unwrap()).enumerate() {
                    let pm = p.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).fold(0.0, f64::max);
                    eprintln!("  IC{c:02} {} {:.2}  eog r={:.2} ecg r={:.2}", l.as_str().unwrap(), pm, r["scores"]["eog"][c].as_f64().unwrap_or(0.0), r["scores"]["ecg"][c].as_f64().unwrap_or(0.0));
                }
            }
        }
        "onnxrun" => {
            // onnxrun <model.onnx> <out_prefix> <wanted,comma> name=file.f32:d0,d1,... ...
            use fxcore::fm::onnx::{Model, T};
            let m = Model::parse(&std::fs::read(&args[2]).unwrap()).unwrap();
            let mut feeds = std::collections::HashMap::new();
            for a in &args[5..] {
                let (name, rest) = a.split_once('=').unwrap();
                let (file, dims) = rest.split_once(':').unwrap();
                let shape: Vec<usize> = dims.split(',').map(|v| v.parse().unwrap()).collect();
                let f: Vec<f32> = std::fs::read(file).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                feeds.insert(name.to_string(), T::new(shape, f));
            }
            let wanted: Vec<&str> = args[4].split(',').collect();
            let t0 = std::time::Instant::now();
            let outs = m.run(feeds, &wanted).unwrap();
            eprintln!("{} nodes run in {:.3} s", wanted.len(), t0.elapsed().as_secs_f64());
            for (k, o) in outs.iter().enumerate() {
                eprintln!("out {k}: {:?}", o.shape);
                write_f32(&format!("{}_{k}.f32", args[3]), &o.f);
            }
        }
        "eegfm" => {
            // eegfm <labram|cbramod|eegpt|biot> <model.safetensors> <x.f32> <n_ch> <len> <ids,comma> <out_prefix> [mask.f32]
            use fxcore::fm::{eegfm, st::Weights};
            let kind = eegfm::Kind::parse(&args[2]).unwrap();
            let ws = Weights::from_safetensors(&std::fs::read(&args[3]).unwrap(), &[]).unwrap();
            let m = eegfm::EegFm::new(kind, &ws).unwrap();
            let rd = |p: &str| -> Vec<f32> { std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
            let x = rd(&args[4]);
            let (nc, len): (usize, usize) = (args[5].parse().unwrap(), args[6].parse().unwrap());
            let ids: Vec<usize> = args[7].split(',').map(|v| v.parse().unwrap()).collect();
            let out = &args[8];
            let t0 = std::time::Instant::now();
            let o = m.encode(&x, nc, len, &ids);
            eprintln!("{}: {nc} ch x {len} -> {} x {} x {} in {:.2} s ({} params)", kind.name(), o.rows, o.n_patch, m.dim, t0.elapsed().as_secs_f64(), m.n_params);
            write_f32(&format!("{out}_tok.f32"), &o.tokens);
            write_f32(&format!("{out}_pool.f32"), &o.pooled);
            if args.len() > 9 {
                let mask: Vec<bool> = rd(&args[9]).iter().map(|&v| v != 0.0).collect();
                let r = m.cbramod().expect("reconstruction needs CBraMod").reconstruct(&x, nc, len, &mask);
                write_f32(&format!("{out}_rec.f32"), &r);
            }
        }
        "bopre" => {
            // bopre <file.fif> <out_prefix>: BrainOmni preprocessing (MEG+EEG, bads kept) + sensor features
            use fxcore::fm::brainomni as bo;
            let buf = std::fs::read(&args[2]).unwrap();
            let raw = fif::RawFif::open(&buf).unwrap();
            let data = raw.read_all(0, raw.n_times);
            let info = &raw.info;
            let picks: Vec<usize> = info.chs.iter().enumerate().filter(|(_, c)| c.is_meg() || c.type_str() == "eeg").map(|(i, _)| i).collect();
            let nt = raw.n_times;
            let mut sel = Vec::with_capacity(picks.len() * nt);
            for &c in &picks { sel.extend_from_slice(&data[c * nt..(c + 1) * nt]); }
            let t0 = std::time::Instant::now();
            let (x, n2) = bo::preprocess(&sel, picks.len(), nt, info.sfreq);
            eprintln!("preprocessed {} ch -> {} samples in {:.2} s", picks.len(), n2, t0.elapsed().as_secs_f64());
            let sens: Vec<bo::Sensor> = picks.iter().map(|&c| { let ch = &info.chs[c]; let mut loc = [0f64; 12]; for i in 0..12 { loc[i] = ch.loc[i] as f64; } bo::Sensor { loc, kind: if ch.type_str() == "eeg" { bo::SENSOR_EEG } else if ch.is_grad() { bo::SENSOR_GRAD } else { bo::SENSOR_MAG } } }).collect();
            let pos = bo::sensor_features(&sens);
            write_f32(&format!("{}_x.f32", args[3]), &x);
            write_f32(&format!("{}_pos.f32", args[3]), &pos);
            write_f32(&format!("{}_types.f32", args[3]), &sens.iter().map(|s| s.kind as f32).collect::<Vec<_>>());
            println!("{}", serde_json::json!({"n_ch": picks.len(), "n_times": n2}));
        }
        "borec" => {
            // borec <file.fif> <tokenizer.pt> <cfg.json> [keep_bads 0|1] [out.json]: leave-out reconstruction scores
            let mut ses = session::Session::new();
            ses.load_fif(&std::fs::read(&args[2]).unwrap()).unwrap();
            if args.get(5).map(|s| s.as_str()) != Some("1") { ses.set_bads(vec![]).unwrap(); }
            let r = ses.bo_install("brainomni-tokenizer", "tokenizer", &std::fs::read_to_string(&args[4]).unwrap(), &std::fs::read(&args[3]).unwrap()).unwrap();
            eprintln!("install {r}");
            let req: fxcore::session_bo::BoReconRequest = serde_json::from_value(serde_json::json!({})).unwrap();
            let t0 = std::time::Instant::now();
            let o = ses.bo_recon(&req, &|_s: &str, _f: f64| {}).unwrap();
            eprintln!("recon {:.1} s for {} s of data", t0.elapsed().as_secs_f64(), o["seconds"]);
            let mut ch: Vec<&Value> = o["channels"].as_array().unwrap().iter().collect();
            ch.sort_by(|a, b| a["z"].as_f64().unwrap_or(0.0).partial_cmp(&b["z"].as_f64().unwrap_or(0.0)).unwrap());
            for c in ch.iter().take(8) { eprintln!("{} {} score {:.3} z {:.2}", c["name"], c["type"], c["score"].as_f64().unwrap_or(f64::NAN), c["z"].as_f64().unwrap_or(f64::NAN)); }
            eprintln!("flagged {} median {} segments {}", o["flagged"], o["median_score"], o["segments"]);
            let tr = ses.bo_trace(&serde_json::from_value(serde_json::json!({"channel": "MEG 2443", "t0": 20.0, "dur": 10.0})).unwrap()).unwrap();
            eprintln!("trace MEG 2443: r_imputed {} r_denoised {} ({} ms)", tr["r_imputed"], tr["r_denoised"], tr["ms"]);
            let tr = ses.bo_trace(&serde_json::from_value(serde_json::json!({"channel": "MEG 0113", "t0": 20.0, "dur": 10.0})).unwrap()).unwrap();
            eprintln!("trace MEG 0113: r_imputed {} r_denoised {}", tr["r_imputed"], tr["r_denoised"]);
            if let Some(p) = args.get(6) { std::fs::write(p, o.to_string()).unwrap(); }
        }
        "eegfmrun" => {
            // eegfmrun <file.fif|edf> <labram|cbramod|eegpt|biot> <model.safetensors> [keep_bads 0|1] [out.json]: channel map, embeddings, (CBraMod) reconstruction
            let mut ses = session::Session::new();
            let buf = std::fs::read(&args[2]).unwrap();
            if args[2].ends_with(".fif") { ses.load_fif(&buf).unwrap(); } else { ses.load_edf(&buf).unwrap(); }
            if args.get(5).map(|s| s.as_str()) != Some("1") { ses.set_bads(vec![]).unwrap(); }
            let r = ses.eeg_install(&args[3], &args[3], &std::fs::read(&args[4]).unwrap()).unwrap();
            eprintln!("install {r}");
            let map = ses.eeg_channel_map().unwrap();
            for row in map["rows"].as_array().unwrap() { eprintln!("  {} <- {} ({})", row["model"], row["recording"], row["how"]); }
            eprintln!("unmapped: {}", map["unmapped"].as_array().unwrap().len());
            let t0 = std::time::Instant::now();
            let req: fxcore::session_fm::FmEmbedRequest = serde_json::from_value(serde_json::json!({"mode": "continuous", "win": 4.0, "step": 4.0})).unwrap();
            let e = ses.fm_embed(&req, &|_s: &str, _f: f64| {}).unwrap();
            eprintln!("embed {e} ({:.1} s)", t0.elapsed().as_secs_f64());
            let a = ses.fm_analyze(&serde_json::from_value(serde_json::json!({})).unwrap()).unwrap();
            eprintln!("analyze: outliers {}", a["outliers"]["segments"]);
            if args[3] == "cbramod" {
                let t0 = std::time::Instant::now();
                let req: fxcore::session_bo::BoReconRequest = serde_json::from_value(serde_json::json!({})).unwrap();
                let o = ses.eeg_recon(&req, &|_s: &str, _f: f64| {}).unwrap();
                eprintln!("recon {:.1} s for {} s of data", t0.elapsed().as_secs_f64(), o["seconds"]);
                let mut ch: Vec<&Value> = o["channels"].as_array().unwrap().iter().collect();
                ch.sort_by(|a, b| a["z"].as_f64().unwrap_or(0.0).partial_cmp(&b["z"].as_f64().unwrap_or(0.0)).unwrap());
                for c in ch.iter().take(6) { eprintln!("{} score {:.3} z {:.2}", c["name"], c["score"].as_f64().unwrap_or(f64::NAN), c["z"].as_f64().unwrap_or(f64::NAN)); }
                eprintln!("flagged {} median {} segments {}", o["flagged"], o["median_score"], o["segments"]);
                let name = ch[0]["name"].as_str().unwrap().to_string();
                let tr = ses.eeg_trace(&serde_json::from_value(serde_json::json!({"channel": name, "t0": 20.0, "dur": 10.0})).unwrap()).unwrap();
                eprintln!("trace {name}: r_imputed {} r_denoised {} ({} ms)", tr["r_imputed"], tr["r_denoised"], tr["ms"]);
                if let Some(p) = args.get(6) { std::fs::write(p, o.to_string()).unwrap(); }
            }
        }
        "eegfmpre" => {
            // eegfmpre <file.fif> <labram|cbramod|eegpt|biot> <model.safetensors> <out_prefix>: channel map + model preprocessing (bads kept as in the file)
            let mut ses = session::Session::new();
            ses.load_fif(&std::fs::read(&args[2]).unwrap()).unwrap();
            ses.eeg_install(&args[3], &args[3], &std::fs::read(&args[4]).unwrap()).unwrap();
            let map = ses.eeg_channel_map().unwrap();
            let p = ses.fm.eeg_pre.as_ref().unwrap();
            write_f32(&format!("{}_x.f32", args[5]), &p.x);
            std::fs::write(format!("{}_map.json", args[5]), serde_json::json!({"map": map, "nt": p.nt}).to_string()).unwrap();
        }
        "ubmpre" => {
            // ubmpre <file.fif> <meg|eeg> <out_prefix>: reference preprocessing + channel features
            use fxcore::fm::ubm;
            let dev = ubm::Device::parse(&args[3]).unwrap();
            let buf = std::fs::read(&args[2]).unwrap();
            let raw = fif::RawFif::open(&buf).unwrap();
            let data = raw.read_all(0, raw.n_times);
            let info = &raw.info;
            let picks: Vec<usize> = info.chs.iter().enumerate().filter(|(_, c)| match dev { ubm::Device::Meg => c.is_meg(), ubm::Device::Eeg => c.type_str() == "eeg", ubm::Device::Fmri => false }).map(|(i, _)| i).collect();
            let nt = raw.n_times;
            let mut sel = Vec::with_capacity(picks.len() * nt);
            for &c in &picks { sel.extend_from_slice(&data[c * nt..(c + 1) * nt]); }
            let t0 = std::time::Instant::now();
            let (x, n2, _) = ubm::preprocess(&sel, picks.len(), nt, info.sfreq);
            eprintln!("preprocessed {} ch x {} -> {} samples in {:.2} s", picks.len(), nt, n2, t0.elapsed().as_secs_f64());
            let chans: Vec<ubm::ChanDesc> = picks.iter().map(|&c| { let ch = &info.chs[c]; let mut loc = [0f64; 12]; for i in 0..12 { loc[i] = ch.loc[i] as f64; } ubm::ChanDesc { loc, is_grad: ch.is_grad() } }).collect();
            let feats = ubm::channel_features(dev, &chans, info.dev_head_t.as_ref().map(|t| &t.m));
            let pos: Vec<f32> = feats.iter().flat_map(|f| f.clone().unwrap_or_default()).collect();
            write_f32(&format!("{}_x.f32", args[4]), &x);
            write_f32(&format!("{}_pos.f32", args[4]), &pos);
            println!("{}", serde_json::json!({"n_ch": picks.len(), "n_times": n2, "first_samp": raw.first_samp, "sfreq": info.sfreq}));
        }
        "hmmgpu" => {
            // args: T D K — compare one-iteration GPU and CPU EM and time full fits
            let (t, d, k): (usize, usize, usize) = (args[2].parse().unwrap(), args[3].parse().unwrap(), args[4].parse().unwrap());
            let mut rng = hmm::Rng::new(5);
            let mut covs = vec![];
            for j in 0..k {
                let a: Vec<f64> = (0..d * d).map(|_| rng.normal()).collect();
                for r in 0..d {
                    for c in 0..d {
                        let mut s = 0.0;
                        for q in 0..d { s += a[r * d + q] * a[c * d + q]; }
                        covs.push(s / d as f64 + if r == c { 0.5 + j as f64 * 0.1 } else { 0.0 });
                    }
                }
            }
            let trans: Vec<f64> = (0..k * k).map(|i| if i / k == i % k { 0.97 } else { 0.03 / (k - 1) as f64 }).collect();
            let p = hmm::HmmParams { k, d, pi: vec![1.0 / k as f64; k], trans, means: vec![0.0; k * d], covs, learn_means: false };
            let (s, _) = hmm::simulate(&p, t, 9);
            let ctx = pollster::block_on(fxgpu::GpuContext::new()).unwrap();
            eprintln!("adapter {} {}", ctx.info.adapter, ctx.info.backend);
            let o = hmm::FitOptions { k, n_init: 1, n_init_iter: 2, max_iter: 10, tol: 0.0, ..Default::default() };
            let t0 = std::time::Instant::now();
            let rc = hmm::fit(&s, &o, &|_, _| {});
            let tc = t0.elapsed();
            let t0 = std::time::Instant::now();
            let rg = pollster::block_on(fxgpu::hmm::fit_gpu(&ctx, &s, &o, &|_, _| {})).unwrap();
            let tg = t0.elapsed();
            let dl = rc.history.iter().zip(&rg.history).map(|(a, b)| ((a - b) / a).abs()).fold(0.0, f64::max);
            let dg = rc.gamma.iter().zip(&rg.gamma).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            let dc = rc.params.covs.iter().zip(&rg.params.covs).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            println!("{}", serde_json::json!({"T": t, "D": d, "K": k, "iters": rc.n_iter + 2, "cpu_s": tc.as_secs_f64(), "gpu_s": tg.as_secs_f64(), "adapter": ctx.info.adapter,
                "max_rel_loglik_diff": dl, "max_abs_gamma_diff": dg, "max_abs_cov_diff": dc}));
        }
        "hmme2e" => {
            // args: raw.fif request.json — sensor/parcel HMM on a recording (parcel mode needs anatomy, use the app)
            let mut ses = session::Session::new();
            ses.load_fif(&std::fs::read(&args[2]).unwrap()).unwrap();
            let req: session_hmm::HmmRequest = serde_json::from_str(&std::fs::read_to_string(&args[3]).unwrap()).unwrap();
            let t0 = std::time::Instant::now();
            let meta = ses.hmm_prepare(&req).unwrap();
            eprintln!("prepare {:?} {}", t0.elapsed(), meta);
            let o: hmm::FitOptions = serde_json::from_str(&std::fs::read_to_string(&args[3]).unwrap()).unwrap();
            let r = ses.hmm_fit(&o, &|m, _| eprintln!("{m}")).unwrap();
            eprintln!("total {:?}", t0.elapsed());
            println!("{}", serde_json::json!({"stats": r["stats"]["fractional_occupancy"], "lt": r["stats"]["mean_lifetime"], "n_iter": r["n_iter"], "ms": r["ms"], "freqs": r["freqs"].as_array().unwrap().len()}));
        }
        "eegread" => {
            // args: kind file [file2 [file3]] out.bin — read an EEG file, dump data (f32, ch x t) and print header JSON
            let mut ses = session::Session::new();
            let rd = |i: usize| std::fs::read(&args[i]).unwrap();
            let r = match args[2].as_str() {
                "edf" => ses.load_edf(&rd(3)).unwrap(),
                "vhdr" => ses.load_brainvision(&String::from_utf8_lossy(&rd(3)), &rd(4), Some(&String::from_utf8_lossy(&rd(5)))).unwrap(),
                "set" => { let f = if args.len() > 5 { Some(rd(4)) } else { None }; ses.load_set(&rd(3), f.as_deref()).unwrap() }
                k => panic!("{k}"),
            };
            write_f32(args.last().unwrap(), &ses.data);
            let ev: Vec<[i64; 3]> = ses.events.clone();
            println!("{}", serde_json::json!({"sfreq": ses.sfreq, "n_times": ses.n_times, "names": ses.info.as_ref().unwrap().ch_names(),
                "kinds": ses.info.as_ref().unwrap().chs.iter().map(|c| c.type_str()).collect::<Vec<_>>(), "events": ev, "notes": r["notes"]}));
        }
        "eegfwd" => {
            // args: spec.json out.bin — 3-layer BEM EEG forward (validation vs MNE)
            let spec: Value = serde_json::from_str(&std::fs::read_to_string(&args[2]).unwrap()).unwrap();
            let surfs: Vec<mesh::Surface> = spec["surfs"].as_array().unwrap().iter().map(|sv| {
                let tris: Vec<[usize; 3]> = sv["tris"].as_array().unwrap().iter().map(|t| {
                    let a = t.as_array().unwrap();
                    [a[0].as_u64().unwrap() as usize, a[1].as_u64().unwrap() as usize, a[2].as_u64().unwrap() as usize]
                }).collect();
                mesh::Surface::new(v3s(&sv["rr"]), tris)
            }).collect();
            let sig: Vec<f64> = spec["sigma"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            let t0 = std::time::Instant::now();
            let bem = forward::BemModel::new(surfs, &sig);
            let t1 = t0.elapsed();
            let els = v3s(&spec["els"]);
            let sol = bem.specify_els(&els);
            let g = bem.eeg_pot(&v3s(&spec["src"]), &sol);
            eprintln!("bem {:?} total {:?}", t1, t0.elapsed());
            write_f64(&args[3], &g.data);
        }
        "filter" => {
            let buf = std::fs::read(&args[2]).unwrap();
            let t0 = std::time::Instant::now();
            let raw = fif::RawFif::open(&buf).unwrap();
            let mut d = raw.read_all(0, raw.n_times);
            let t1 = t0.elapsed();
            let l: f64 = args[3].parse().unwrap();
            let h: f64 = args[4].parse().unwrap();
            let filt = signal::design_filter(raw.info.sfreq, Some(l), Some(h)).unwrap();
            signal::apply_fir_zero_phase(&mut d, raw.n_times, &filt);
            eprintln!("read {:?} filter {:?} nchan {} ntimes {} taps {}", t1, t0.elapsed() - t1, raw.info.chs.len(), raw.n_times, filt.h.len());
            write_f32(&args[5], &d);
        }
        "fwd" => {
            // args: spec.json raw.fif outprefix
            let spec: Value = serde_json::from_str(&std::fs::read_to_string(&args[2]).unwrap()).unwrap();
            let buf = std::fs::read(&args[3]).unwrap();
            let raw = fif::RawFif::open(&buf).unwrap();
            let head_mri = geom::Transform { from: 4, to: 5, m: mat4(&spec["head_mri_t"]) };
            let dev_head = raw.info.dev_head_t.unwrap();
            let dev_mri = head_mri.compose(&dev_head);
            let names: Vec<String> = spec["ch_names"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect();
            let chs: Vec<&fif::ChannelInfo> = names.iter().map(|n| raw.info.chs.iter().find(|c| &c.name == n).unwrap()).collect();
            let coils = coils::pack(&coils::create_meg_coils(&chs, 2, &dev_mri).unwrap());
            let rr = v3s(&spec["src_rr"]);
            let t0 = std::time::Instant::now();
            let r0 = head_mri.apply([0.0, 0.0, 0.04]);
            let gs = forward::sphere_field(&rr, &coils, r0);
            eprintln!("sphere fwd {:?} ({} src)", t0.elapsed(), rr.len());
            write_f64(&format!("{}_sphere.bin", args[4]), &gs.data);
            let srr = v3s(&spec["bem_rr"]);
            let tris: Vec<[usize; 3]> = spec["bem_tris"].as_array().unwrap().iter().map(|t| {
                let a = t.as_array().unwrap();
                [a[0].as_u64().unwrap() as usize, a[1].as_u64().unwrap() as usize, a[2].as_u64().unwrap() as usize]
            }).collect();
            let t0 = std::time::Instant::now();
            let bem = forward::BemModel::new(vec![mesh::Surface::new(srr, tris)], &[0.3]);
            let t1 = t0.elapsed();
            let sol = bem.specify_coils(&coils);
            let t2 = t0.elapsed();
            let gb = bem.meg_field(&rr, &coils, &sol);
            eprintln!("bem solve {:?} coils {:?} field {:?}", t1, t2 - t1, t0.elapsed() - t2);
            write_f64(&format!("{}_bem.bin", args[4]), &gb.data);
        }
        "inv" => {
            // args: spec.json outprefix ; spec has gain, nn, cov, ch types, projs(as matrix P), data
            let spec: Value = serde_json::from_str(&std::fs::read_to_string(&args[2]).unwrap()).unwrap();
            let gain = fmat(&spec["gain"]);
            let nn = v3s(&spec["nn"]);
            let cov = fmat(&spec["cov"]);
            let proj = fmat(&spec["proj"]);
            let data = fmat(&spec["data"]);
            let nave = spec["nave"].as_f64().unwrap();
            let rank = spec["rank"].as_u64().unwrap() as usize;
            let grads: Vec<usize> = spec["grad_idx"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
            let n = cov.rows;
            let blocks = vec![(0..n).collect::<Vec<_>>()];
            let t0 = std::time::Instant::now();
            let pc = cov::prepare_noise_cov(&cov, &proj, &blocks, &[rank]);
            // mixed source space: the first n_surf sources are surface sources, the rest volume
            let n_surf = spec["n_surf"].as_u64().map(|v| v as usize).unwrap_or(nn.len()).min(nn.len());
            let weights = spec.get("fmri_w").and_then(|v| v.as_array()).map(|a| a.iter().map(|x| x.as_f64().unwrap()).collect::<Vec<f64>>());
            let inv = inverse::make_inverse_operator(&gain, Some(&nn[..n_surf]), &pc, &proj, &grads, &inverse::InverseParams { weights, ..Default::default() });
            eprintln!("make inverse {:?}", t0.elapsed());
            write_f64("/tmp/fx_depth.bin", &inv.depth_prior);
            eprintln!("rank {} sing {:?}", pc.rank, &inv.sing[..5]);
            eprintln!("depth {:?} srccov {:?}", &inv.depth_prior[..6], &inv.source_cov[..6]);
            let ne: Vec<f64> = pc.eig.iter().cloned().filter(|&e| e > 0.0).collect();
            eprintln!("eig n {} min {:e} max {:e}", ne.len(), ne.iter().cloned().fold(1e300, f64::min), ne.iter().cloned().fold(0.0, f64::max));
            let d32: Vec<f32> = data.data.iter().map(|&v| v as f32).collect();
            for m in ["MNE", "dSPM", "sLORETA", "eLORETA"] {
                let t0 = std::time::Instant::now();
                let k = inv.kernel_nave(1.0 / 9.0, inverse::Method::parse(m), inverse::PickOri::Norm, nave);
                let s = k.apply(&d32, data.cols);
                eprintln!("{} {:?}", m, t0.elapsed());
                write_f32(&format!("{}_{}.bin", args[3], m), &s);
                let k = inv.kernel_nave(1.0 / 9.0, inverse::Method::parse(m), inverse::PickOri::Normal, nave);
                let s = k.apply(&d32, data.cols);
                write_f32(&format!("{}_{}_normal.bin", args[3], m), &s);
            }
            if spec.get("data_cov").is_some() {
                let dc = fmat(&spec["data_cov"]);
                let w = cov::whitener(&pc).matmul(&proj);
                let lrank = spec["lcmv_rank"].as_u64().unwrap() as usize;
                let t0 = std::time::Instant::now();
                let f = inverse::lcmv(&gain, &dc, &w, Some(&nn), 0.05, Some(lrank));
                eprintln!("lcmv {:?}", t0.elapsed());
                write_f64(&format!("{}_lcmv_w.bin", args[3]), &f.data);
            }
            if let Some(eb) = spec.get("epochs_bin").and_then(|v| v.as_str()) {
                // DICS: CSD (Morlet) of the active and baseline windows, noise CSD whitening
                let (ne, nt) = (spec["n_epochs"].as_u64().unwrap() as usize, spec["n_times"].as_u64().unwrap() as usize);
                let x: Vec<f32> = read_f64(eb).iter().map(|&v| v as f32).collect();
                let eps: Vec<&[f32]> = x.chunks(n * nt).collect();
                assert_eq!(eps.len(), ne);
                let fq: Vec<f64> = spec["freqs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
                let ncy: Vec<f64> = spec["n_cycles"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
                let (sf, t0) = (spec["sfreq"].as_f64().unwrap(), spec["t0"].as_f64().unwrap());
                let win = |k: &str| (spec[k][0].as_f64().unwrap(), spec[k][1].as_f64().unwrap());
                let mean = |v: Vec<linalg::Mat>| { let mut m = linalg::Mat::zeros(n, n); for c in &v { for i in 0..n * n { m.data[i] += c.data[i] / v.len() as f64; } } m };
                let tm = std::time::Instant::now();
                let (a0, a1) = win("active");
                let (b0, b1) = win("baseline");
                let ca = mean(fxcore::tfr::csd_morlet_real(&eps, n, nt, sf, t0, a0, a1, &fq, &ncy).unwrap());
                let cb = mean(fxcore::tfr::csd_morlet_real(&eps, n, nt, sf, t0, b0, b1, &fq, &ncy).unwrap());
                eprintln!("csd {:?}", tm.elapsed());
                write_f64(&format!("{}_csd_active.bin", args[3]), &ca.data);
                let drank = spec["dics_rank"].as_u64().unwrap() as usize;
                let pcn = cov::prepare_noise_cov(&cb, &proj, &blocks, &[drank]);
                let w = cov::whitener(&pcn).matmul(&proj);
                let f = inverse::lcmv(&gain, &ca, &w, Some(&nn), 0.05, Some(drank));
                let pw = inverse::beam_power(&f, &ca);
                eprintln!("dics total {:?}", tm.elapsed());
                write_f64(&format!("{}_dics_power.bin", args[3]), &pw);
            }
        }
        "dbsnorm" => {
            // fxcli dbsnorm MRI MNI METHOD GRID POINTS.json  -> JSON: MNI points mapped to native mm
            use fxcore::dbs::api;
            let mri = api::from_nifti(&nifti::read_volume(&std::fs::read(&args[2]).unwrap()).unwrap());
            let mni = api::from_nifti(&nifti::read_volume(&std::fs::read(&args[3]).unwrap()).unwrap());
            let n: usize = args[5].parse().unwrap();
            let pts = v3s(&serde_json::from_slice::<Value>(&std::fs::read(&args[6]).unwrap()).unwrap());
            let t0 = std::time::Instant::now();
            let t = if args[4] == "synthmorph" {
                // model path in FX_SYNTHMORPH (default web/dbs/models/synthmorph_fp16.onnx)
                let p = std::env::var("FX_SYNTHMORPH").unwrap_or("web/dbs/models/synthmorph_fp16.onnx".into());
                let sm = fxcore::dbs::synthmorph::SynthMorph::from_onnx(&std::fs::read(p).unwrap()).unwrap();
                api::normalize_synthmorph(&mri, &mni, &sm, n)
            } else {
                api::normalize(&mri, &mni, api::Method::parse(&args[4]).expect("method"), n)
            };
            let secs = t0.elapsed().as_secs_f64();
            let mapped: Vec<[f64; 3]> = pts.iter().map(|p| t.map_point(*p)).collect();
            println!("{}", serde_json::json!({"secs": secs, "matrix": t.matrix.to_vec(), "before": t.metric_before, "after": t.metric_after, "max_disp": t.max_disp_mm, "mapped": mapped}));
        }
        "synthmorph" => {
            // fxcli synthmorph MODEL.onnx IN.f32 N OUT.f32 : raw network forward pass (2,N,N,N) -> (3,N,N,N)
            let sm = fxcore::dbs::synthmorph::SynthMorph::from_onnx(&std::fs::read(&args[2]).unwrap()).unwrap();
            let x: Vec<f32> = std::fs::read(&args[3]).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let n: usize = args[4].parse().unwrap();
            let t0 = std::time::Instant::now();
            let y = sm.forward(&x, n);
            eprintln!("forward {:.1} s", t0.elapsed().as_secs_f64());
            write_f32(&args[5], &y);
        }
        "dbsleads" => {
            // fxcli dbsleads PRE_T1,PRE_BRAIN TEMPLATE POST IS_CT MODEL [ORIENT_METHOD] -> JSON leads (pre-op mm) + orientation
            let mut ss = session::Session::new();
            let pre: Vec<&str> = args[2].split(',').collect();
            ss.dbs_load_preop(&std::fs::read(pre[0]).unwrap()).unwrap();
            if pre.len() > 1 { ss.dbs_load_preop_brain(&std::fs::read(pre[1]).unwrap()).unwrap(); }
            ss.dbs_install_template(&std::fs::read(&args[3]).unwrap()).unwrap();
            ss.dbs_load_postop(&std::fs::read(&args[4]).unwrap(), args[5] == "1").unwrap();
            let t0 = std::time::Instant::now();
            ss.dbs_normalize("ants_syn", 48).unwrap();
            ss.dbs_coregister("rigid", 40, false).unwrap();
            let det = ss.dbs_detect_leads(&args[6], None).unwrap();
            let mut orient = serde_json::Map::new();
            if args.len() > 7 {
                for l in det["leads"].as_array().unwrap() {
                    let side = l["side"].as_str().unwrap().to_string();
                    let mut o = ss.dbs_orientation(&side, &args[7]).unwrap();
                    o.as_object_mut().unwrap().remove("slice");
                    o.as_object_mut().unwrap().remove("polar");
                    orient.insert(side, o);
                }
            }
            if let Ok(f) = std::env::var("FX_DBS_CLOUD") {
                write_f32(&f, &ss.dbs.cloud.iter().flat_map(|p| p.to_vec()).collect::<Vec<f32>>());
            }
            println!("{}", serde_json::json!({"secs": t0.elapsed().as_secs_f64(), "detect": det, "orient": orient, "leads": ss.dbs_leads().unwrap()}));
        }
        "dbsqc" => {
            // fxcli dbsqc PRE_T1,PRE_BRAIN[,ASEG] TEMPLATE_2MM QC_TPL QC_ASEG POST IS_CT NORM_METHOD [norm|coreg:tx,ty,tz ...]
            // -> JSON QC of co-registration and normalisation; FX_QC_DUMP=dir writes the 1 mm grids (u8) for cross-checks
            let mut ss = session::Session::new();
            let pre: Vec<&str> = args[2].split(',').collect();
            ss.dbs_load_preop(&std::fs::read(pre[0]).unwrap()).unwrap();
            if pre.len() > 1 { ss.dbs_load_preop_brain(&std::fs::read(pre[1]).unwrap()).unwrap(); }
            if pre.len() > 2 { ss.dbs_load_preop_aseg(&std::fs::read(pre[2]).unwrap()).unwrap(); }
            ss.dbs_install_template(&std::fs::read(&args[3]).unwrap()).unwrap();
            ss.dbs_install_qc_template(&std::fs::read(&args[4]).unwrap()).unwrap();
            ss.dbs_install_qc_aseg(&std::fs::read(&args[5]).unwrap()).unwrap();
            ss.dbs_load_postop(&std::fs::read(&args[6]).unwrap(), args[7] == "1").unwrap();
            let t0 = std::time::Instant::now();
            ss.dbs_normalize(&args[8], 48).unwrap();
            ss.dbs_coregister("rigid", 40, false).unwrap();
            let reg_secs = t0.elapsed().as_secs_f64();
            for p in &args[9..] {
                let (d, v) = p.split_once(':').unwrap();
                let t: Vec<f64> = v.split(',').map(|x| x.parse().unwrap()).collect();
                ss.dbs_perturb(d, [t[0], t[1], t[2]]).unwrap();
            }
            let t1 = std::time::Instant::now();
            let c = ss.dbs_qc("coreg", "", true).unwrap();
            let dump = std::env::var("FX_QC_DUMP").ok();
            if let Some(d) = &dump { for k in ["ref", "mov"] { std::fs::write(format!("{d}/coreg_{k}.u8"), ss.dbs_qc_volume(k).unwrap()).unwrap(); } }
            let n = ss.dbs_qc("norm", "mri", true).unwrap();
            if let Some(d) = &dump { for k in ["ref", "mov", "warp", "ref_lab", "mov_lab"] { if let Ok(v) = ss.dbs_qc_volume(k) { std::fs::write(format!("{d}/norm_{k}.u8"), v).unwrap(); } } }
            let qc_secs = t1.elapsed().as_secs_f64();
            let mut strip = |mut v: Value| { for k in ["residual", "residual_subcortex"] { if let Some(o) = v.get_mut(k).and_then(|x| x.as_object_mut()) { o.remove("profiles"); } } v };
            println!("{}", serde_json::json!({"reg_secs": reg_secs, "qc_secs": qc_secs, "coreg": strip(c), "norm": strip(n)}));
        }
        "dbscoreg" => {
            // fxcli dbscoreg POST PRE IS_CT METHOD GRID POINTS.json -> JSON: pre-op points mapped to post-op mm
            use fxcore::dbs::api;
            let post = api::from_nifti(&nifti::read_volume(&std::fs::read(&args[2]).unwrap()).unwrap());
            let pre = api::from_nifti(&nifti::read_volume(&std::fs::read(&args[3]).unwrap()).unwrap());
            let is_ct = args[4] == "1";
            let m = api::Method::parse(&args[5]).expect("method");
            let n: usize = args[6].parse().unwrap();
            let pts = v3s(&serde_json::from_slice::<Value>(&std::fs::read(&args[7]).unwrap()).unwrap());
            let t0 = std::time::Instant::now();
            let t = api::coregister(&post, &pre, is_ct, false, m, n);
            let secs = t0.elapsed().as_secs_f64();
            let mapped: Vec<[f64; 3]> = pts.iter().map(|p| t.map_point(*p)).collect();
            println!("{}", serde_json::json!({"secs": secs, "matrix": t.matrix.to_vec(), "before": t.metric_before, "after": t.metric_after, "mapped": mapped}));
        }
        "info" => {
            let buf = std::fs::read(&args[2]).unwrap();
            let raw = fif::RawFif::open(&buf).unwrap();
            println!("{:?}", raw.info.dev_head_t);
            let c = raw.info.chs.iter().find(|c| c.name == "MEG 0113").unwrap();
            println!("{:?}", c);
            println!("nproj {} bads {:?} ndig {}", raw.info.projs.len(), raw.info.bads, raw.info.dig.len());
        }
        "seg" => {
            // args: input.nii(.gz) model model.bin out.nii [cleanup]
            let buf = std::fs::read(&args[2]).unwrap();
            let t0 = std::time::Instant::now();
            let vol = nifti::read_volume(&buf).unwrap();
            let conf = conform::conform(&vol);
            let t1 = t0.elapsed();
            let spec = meshnet::model_spec(&args[3]).unwrap();
            let net = meshnet::MeshNet::load(spec, &std::fs::read(&args[4]).unwrap()).unwrap();
            let prog = |l: usize, n: usize| eprint!("\rlayer {}/{} {:?}   ", l, n, t0.elapsed());
            let mut labels = meshnet::infer(&net, &conf.data, &prog);
            let t2 = t0.elapsed();
            if args.len() > 6 && args[6] == "cleanup" {
                cleanup::class_cleanup(&mut labels);
            }
            eprintln!("\nread+conform {:?} infer {:?} cleanup {:?}", t1, t2 - t1, t0.elapsed() - t2);
            std::fs::write(&args[5], nifti::write_nifti_u8([256, 256, 256], &conf.affine, &labels)).unwrap();
        }
        "seggpu" => {
            let buf = std::fs::read(&args[2]).unwrap();
            let t0 = std::time::Instant::now();
            let vol = nifti::read_volume(&buf).unwrap();
            let conf = conform::conform(&vol);
            let spec = meshnet::model_spec(&args[3]).unwrap();
            let net = meshnet::MeshNet::load(spec, &std::fs::read(&args[4]).unwrap()).unwrap();
            let mut ctx = pollster::block_on(fxgpu::GpuContext::new()).unwrap();
            eprintln!("adapter {} {} max binding {}", ctx.info.adapter, ctx.info.backend, ctx.info.max_binding);
            let prog = |l: usize, n: usize| eprint!("\rlayer {}/{} {:?}   ", l, n, t0.elapsed());
            let mut labels = pollster::block_on(fxgpu::infer_gpu(&mut ctx, &net, &conf.data, &prog)).unwrap();
            cleanup::class_cleanup(&mut labels);
            eprintln!("\nchunks {} total {:?}", ctx.info.chunks, t0.elapsed());
            std::fs::write(&args[5], nifti::write_nifti_u8([256, 256, 256], &conf.affine, &labels)).unwrap();
        }
        "serve" => {
            // args: dir [port]  — static server with cross-origin isolation headers
            let dir = std::path::PathBuf::from(&args[2]);
            let port = args.get(3).cloned().unwrap_or("8080".into());
            let l = std::net::TcpListener::bind(format!("0.0.0.0:{}", port)).unwrap();
            eprintln!("fixelMEG at http://localhost:{}/", port);
            for stream in l.incoming() {
                let dir = dir.clone();
                std::thread::spawn(move || {
                    use std::io::{BufRead, BufReader, Write};
                    let mut s = match stream { Ok(s) => s, Err(_) => return };
                    let mut r = BufReader::new(s.try_clone().unwrap());
                    let mut line = String::new();
                    if r.read_line(&mut line).is_err() { return; }
                    loop { let mut h = String::new(); if r.read_line(&mut h).is_err() || h == "\r\n" || h.is_empty() { break; } }
                    let path = line.split_whitespace().nth(1).unwrap_or("/").split('?').next().unwrap().to_string();
                    let rel = if path == "/" { "index.html".to_string() } else { path.trim_start_matches('/').replace("..", "") };
                    let fp = dir.join(&rel);
                    let (status, body) = match std::fs::read(&fp) { Ok(b) => ("200 OK", b), Err(_) => ("404 Not Found", b"not found".to_vec()) };
                    let ct = match fp.extension().and_then(|e| e.to_str()).unwrap_or("") {
                        "html" => "text/html; charset=utf-8", "js" | "mjs" => "text/javascript", "wasm" => "application/wasm",
                        "css" => "text/css", "json" => "application/json", "svg" => "image/svg+xml", "png" => "image/png", _ => "application/octet-stream" };
                    let hdr = format!("HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCross-Origin-Opener-Policy: same-origin\r\nCross-Origin-Embedder-Policy: require-corp\r\nCross-Origin-Resource-Policy: same-origin\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n", status, ct, body.len());
                    let _ = s.write_all(hdr.as_bytes());
                    let _ = s.write_all(&body);
                });
            }
        }
        "eege2e" => {
            // args: raw.fif t1 labels.nii — EEG source imaging through the session
            use fxcore::session::*;
            let mut ss = Session::new();
            let r = ss.load_fif(&std::fs::read(&args[2]).unwrap()).unwrap();
            eprintln!("loaded: modality {} n_eeg {} with positions {}", r["modality"], r["n_eeg"], r["n_eeg_pos"]);
            ss.filter(&FilterParams { l_freq: Some(1.0), h_freq: Some(40.0), notch: vec![] }).unwrap();
            ss.make_epochs(&EpochRequest { conditions: vec![("aud".into(), vec![1, 2])], tmin: -0.2, tmax: 0.5, ..Default::default() }).unwrap();
            ss.load_mri(&std::fs::read(&args[3]).unwrap()).unwrap();
            let lab = nifti::read_volume(&std::fs::read(&args[4]).unwrap()).unwrap();
            ss.set_labels(lab.data.iter().map(|&v| v as u8).collect(), false).unwrap();
            ss.build_anatomy(5.0, &|_s: &str, _f: f64| {}).unwrap();
            if let Ok(t) = std::env::var("FX_TRANS") {
                eprintln!("trans {}", ss.load_trans(&std::fs::read(t).unwrap()).unwrap());
            } else {
                eprintln!("coreg {}", ss.coregister().unwrap());
            }
            {
                let an = ss.anat.as_ref().unwrap();
                let rad = |s: &fxcore::mesh::Surface| { let c = s.rr.iter().fold([0.0; 3], |a, p| geom::add(a, *p)); let c = geom::scale(c, 1.0 / s.rr.len() as f64); s.rr.iter().map(|p| geom::norm(geom::sub(*p, c))).sum::<f64>() / s.rr.len() as f64 };
                eprintln!("BEM mean radii mm: inner {:.1} outer {:.1} scalp {:.1}", rad(&an.inner_skull), rad(&an.outer_skull), rad(&an.scalp));
                let mut out = serde_json::json!({});
                for (k, s) in [("inner", &an.inner_skull), ("outer", &an.outer_skull), ("scalp", &an.scalp)] {
                    let s = fxcore::mri::ico_subset(s, 3);
                    out[k] = serde_json::json!({"rr": s.rr, "tris": s.tris});
                }
                out["src"] = serde_json::json!(an.src.rr);
                out["n_surf"] = serde_json::json!(an.src.n_surf);
                out["trans"] = serde_json::json!(ss.head_mri.unwrap().m);
                std::fs::write("/tmp/work/eeg_anat.json", out.to_string()).unwrap();
            }
            for m in ["meg", "eeg"] {
                eprintln!("modality {}", ss.set_modality(m).unwrap());
                eprintln!("forward {}", ss.forward().unwrap());
                let g = ss.gain.as_ref().unwrap();
                write_f64(&format!("/tmp/work/gain_{m}.bin"), &g.data);
                let r = ss.inverse(&InverseRequest { method: "dSPM".into(), ..Default::default() }).unwrap();
                eprintln!("inverse {} {}", m, r);
                let stc = ss.stc_data().unwrap();
                write_f32(&format!("/tmp/work/stc_{m}.bin"), stc);
            }
            let names: Vec<String> = ss.info.as_ref().unwrap().chs.iter().filter(|c| c.type_str() == "eeg").map(|c| c.name.clone()).collect();
            std::fs::write("/tmp/work/eeg_names.json", serde_json::json!(names).to_string()).unwrap();
            eprintln!("reference {}", ss.set_reference("average", &[]).unwrap());
        }
        "mmval" => {
            // args: spec.json out.json ; spec: {a, b (n x n row-major), n, n_perm}
            let spec: Value = serde_json::from_str(&std::fs::read_to_string(&args[2]).unwrap()).unwrap();
            let f = |k: &str| spec[k].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect::<Vec<f64>>();
            let (a, b) = (f("a"), f("b"));
            let n = spec["n"].as_u64().unwrap() as usize;
            let np = spec["n_perm"].as_u64().unwrap() as usize;
            let mut ea = vec![];
            let mut eb = vec![];
            for i in 0..n {
                for j in i + 1..n {
                    ea.push(a[i * n + j]);
                    eb.push(b[i * n + j]);
                }
            }
            let rho = fxcore::session_multimodal::spearman(&ea, &eb);
            let (r, p, _) = fxcore::session_multimodal::mantel(&a, &b, n, np, 7);
            std::fs::write(&args[3], serde_json::to_string(&serde_json::json!({"pearson": r, "spearman": rho, "mantel_p": p})).unwrap()).unwrap();
        }
        "fmrival" => {
            // args: dir — nilearn validation of fMRI numerics
            use fxcore::fmri::*;
            let d = &args[2];
            let m: Value = serde_json::from_str(&std::fs::read_to_string(format!("{d}/meta.json")).unwrap()).unwrap();
            let u = |k: &str| m[k].as_u64().unwrap() as usize;
            let f = |k: &str| m[k].as_f64().unwrap();
            let (t, n, mc) = (u("t"), u("n"), u("m"));
            let tr = f("tr");
            let sig = read_f64(&format!("{d}/sig.bin"));
            let conf = read_f64(&format!("{d}/conf.bin"));
            for (name, hp, lp) in [("band", Some(0.01), Some(0.1)), ("hp", Some(0.01), None), ("lp", None, Some(0.08))] {
                let mut x = sig.clone();
                clean(&mut x, t, n, Some((&conf, mc)), &CleanOptions { detrend: true, standardize: true, high_pass: hp, low_pass: lp, t_r: tr }).unwrap();
                write_f64(&format!("{d}/out_clean_{name}.bin"), &x);
            }
            let nh = u("hv_n");
            let hv = read_f64(&format!("{d}/hv.bin"));
            write_f64(&format!("{d}/out_hv.bin"), &high_variance_confounds(&hv, t, nh, 5, 2.0, true));
            // design
            let ev: Vec<Event> = m["events"].as_array().unwrap().iter().map(|e| Event { onset: e[0].as_f64().unwrap(), duration: e[1].as_f64().unwrap(), trial_type: e[2].as_str().unwrap().into(), modulation: 1.0 }).collect();
            let ft: Vec<f64> = (0..t).map(|i| i as f64 * tr).collect();
            let (names, x) = design_matrix(&ft, &ev, &[], 0.01);
            write_f64(&format!("{d}/out_design.bin"), &x);
            let p = names.len();
            let ny = u("glm_n");
            let y = read_f64(&format!("{d}/glm_y.bin"));
            let c: Vec<f64> = m["contrast"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            let mut out = serde_json::Map::new();
            out.insert("names".into(), serde_json::json!(names));
            for (lbl, ar) in [("ols", false), ("ar1", true)] {
                let t0 = std::time::Instant::now();
                let g = run_glm(&y, t, ny, &x, p, ar);
                let (eff, var, tt, z) = t_contrast(&g, &c);
                eprintln!("glm {lbl} {:?}", t0.elapsed());
                write_f64(&format!("{d}/out_{lbl}_eff.bin"), &eff);
                write_f64(&format!("{d}/out_{lbl}_var.bin"), &var);
                write_f64(&format!("{d}/out_{lbl}_t.bin"), &tt);
                write_f64(&format!("{d}/out_{lbl}_z.bin"), &z);
            }
            write_f64(&format!("{d}/out_corr.bin"), &connectivity(&sig, t, n, "correlation"));
            write_f64(&format!("{d}/out_pcorr.bin"), &connectivity(&sig, t, n, "partial correlation"));
            // smoothing
            let dims = [u("vx"), u("vy"), u("vz")];
            let mut vol: Vec<f32> = read_f64(&format!("{d}/vol.bin")).iter().map(|&v| v as f32).collect();
            smooth_volume(&mut vol, dims, [3.0, 3.0, 4.0], 6.0);
            write_f64(&format!("{d}/out_smooth.bin"), &vol.iter().map(|&v| v as f64).collect::<Vec<_>>());
            std::fs::write(format!("{d}/out.json"), serde_json::to_string(&Value::Object(out)).unwrap()).unwrap();
        }
        "mcval" => {
            // args: dir — motion-correction accuracy on frames with known rigid motion
            let d = &args[2];
            let m: Value = serde_json::from_str(&std::fs::read_to_string(format!("{d}/mc.json")).unwrap()).unwrap();
            let dims = [m["nx"].as_u64().unwrap() as usize, m["ny"].as_u64().unwrap() as usize, m["nz"].as_u64().unwrap() as usize];
            let vox = [m["vox"].as_f64().unwrap(); 3];
            let nt = m["nt"].as_u64().unwrap() as usize;
            let all: Vec<f32> = read_f64(&format!("{d}/mc.bin")).iter().map(|&v| v as f32).collect();
            let nv = dims[0] * dims[1] * dims[2];
            let refv = &all[..nv];
            let t0 = std::time::Instant::now();
            let mut out = vec![];
            let mut prev = [0.0; 6];
            for t in 0..nt {
                let q = fxcore::fmri::register_rigid(refv, &all[t * nv..(t + 1) * nv], dims, vox, prev);
                prev = q;
                out.extend_from_slice(&q);
            }
            eprintln!("motion correction {} frames {:?}", nt, t0.elapsed());
            write_f64(&format!("{d}/out_mc.bin"), &out);
        }
        "coregval" => {
            // args: dir — EPI -> T1 NMI registration on synthetic data
            let d = &args[2];
            let m: Value = serde_json::from_str(&std::fs::read_to_string(format!("{d}/co.json")).unwrap()).unwrap();
            let gv = |k: &str| -> Vec<f32> { read_f64(&format!("{d}/{k}.bin")).iter().map(|&v| v as f32).collect() };
            let dims = |k: &str| -> [usize; 3] { let a = m[k].as_array().unwrap(); [a[0].as_u64().unwrap() as usize, a[1].as_u64().unwrap() as usize, a[2].as_u64().unwrap() as usize] };
            let aff = |k: &str| -> [[f64; 4]; 4] { let a: Vec<Vec<f64>> = serde_json::from_value(m[k].clone()).unwrap(); let mut o = [[0.0; 4]; 4]; for i in 0..4 { for j in 0..4 { o[i][j] = a[i][j]; } } o };
            let (e, t) = (gv("epi"), gv("t1"));
            let t0 = std::time::Instant::now();
            let (mm, score) = fxcore::fmri::register_epi_to_t1(&fxcore::fmri::VolRef { data: &e, dims: dims("edims"), affine: aff("eaff") }, &fxcore::fmri::VolRef { data: &t, dims: dims("tdims"), affine: aff("taff") }, 0.2);
            eprintln!("coreg {:?} nmi {score}", t0.elapsed());
            std::fs::write(format!("{d}/out_co.json"), serde_json::to_string(&mm).unwrap()).unwrap();
        }
        "fmrifm" => {
            // fmrifm <model.safetensors> <config.json> <6 layout files> <series: .dtseries.nii | 4D .nii.gz> <events.tsv|-> <out_prefix> [mni|subject] [fif with epochs for alignment]
            let rd = |i: usize| std::fs::read(&args[i]).unwrap();
            let mut ss = session::Session::new();
            let t0 = std::time::Instant::now();
            eprintln!("layout {}", { let mut v = ss.fslr_install(&rd(4), &rd(5), &rd(6), &rd(7), &rd(8), &rd(9)).unwrap(); v["names"] = Value::Null; v });
            eprintln!("install {} ({:?})", ss.fm_install("ubm-tiny", &std::fs::read_to_string(&args[3]).unwrap(), &rd(2), "fmri").unwrap(), t0.elapsed());
            let cifti = args[10].ends_with(".dtseries.nii");
            let ev: Option<Value> = (args[11] != "-").then(|| {
                let tsv = std::fs::read_to_string(&args[11]).unwrap();
                Value::Array(tsv.lines().skip(1).filter(|l| !l.trim().is_empty()).map(|l| { let c: Vec<&str> = l.split('\t').collect(); serde_json::json!({"onset": c[0].parse::<f64>().unwrap(), "duration": c[1].parse::<f64>().unwrap(), "trial_type": c[2]}) }).collect())
            });
            if cifti {
                eprintln!("cifti {}", ss.fm_load_cifti(&rd(10), "series", 0.0).unwrap());
                if let Some(e) = &ev { eprintln!("events {}", ss.fm_cifti_events(e).unwrap()); }
            } else {
                eprintln!("volume {}", ss.fmri_load(&rd(10), "bold", 0.0).unwrap());
                if let Some(e) = &ev { eprintln!("events {}", ss.fmri_set_events(e).unwrap()); }
            }
            let space = args.get(13).cloned().unwrap_or("auto".into());
            let o = &args[12];
            let t0 = std::time::Instant::now();
            let req: fxcore::session_fm::FmEmbedRequest = serde_json::from_value(serde_json::json!({"mode": "continuous", "win": 16.0, "step": 16.0, "space": space})).unwrap();
            let e = ses_embed(&mut ss, &req);
            eprintln!("continuous {e} ({:?})", t0.elapsed());
            let p = ss.fm.fmri_pre.as_ref().unwrap();
            write_f32(&format!("{o}y.f32"), &p.y);
            std::fs::write(format!("{o}y.json"), serde_json::json!({"n_s": p.n_s, "coverage": p.coverage}).to_string()).unwrap();
            let res = ss.fm.res.as_ref().unwrap();
            write_f32(&format!("{o}pooled.f32"), &res.items.iter().flat_map(|i| i.pooled.clone()).collect::<Vec<f32>>());
            let a = ss.fm_analyze(&serde_json::from_value(serde_json::json!({})).unwrap()).unwrap();
            eprintln!("analyze: states {} channels rho {} rho_dist {} outliers {}", a["states"]["occupancy"], a["channels"]["rho"], a["channels"]["rho_distance"], a["outliers"]["segments"]);
            if ev.is_some() {
                let t0 = std::time::Instant::now();
                let req: fxcore::session_fm::FmEmbedRequest = serde_json::from_value(serde_json::json!({"mode": "epochs", "duration": 16.0, "offset": 0.0, "space": space})).unwrap();
                eprintln!("epochs {} ({:?})", ses_embed(&mut ss, &req), t0.elapsed());
                let a = ss.fm_analyze(&serde_json::from_value(serde_json::json!({})).unwrap()).unwrap();
                eprintln!("decode {} | rsa rho {} | areas top {}", serde_json::json!({"model": a["decode"]["model"]["acc"], "signal": a["decode"]["signal"]["acc"], "chance": a["decode"]["chance"]}), a["rsa"]["rho"], a["areas"]["top"]);
                std::fs::write(format!("{o}analyze.json"), a.to_string()).unwrap();
                if let Some(fif) = args.get(14) {
                    // MEG/EEG epochs with matching names: ids 1-4 of the MNE sample
                    let mut ss2 = ss;
                    ss2.load_fif(&std::fs::read(fif).unwrap()).unwrap();
                    let er: fxcore::session::EpochRequest = serde_json::from_value(serde_json::json!({"conditions": [["auditory/left", [1]], ["auditory/right", [2]], ["visual/left", [3]], ["visual/right", [4]]], "tmin": -0.2, "tmax": 0.5, "baseline": [-0.2, 0.0]})).unwrap();
                    ss2.make_epochs(&er).unwrap();
                    let mcfg = std::fs::read_to_string(&args[3]).unwrap();
                    eprintln!("meg install {}", ss2.fm_install("ubm-tiny", &mcfg, &rd(2), "meg").unwrap());
                    let req: fxcore::session_fm::FmEmbedRequest = serde_json::from_value(serde_json::json!({"mode": "epochs", "duration": 1.0, "offset": 0.0})).unwrap();
                    eprintln!("meg epochs {}", ses_embed(&mut ss2, &req));
                    let al = ss2.fm_align(&Default::default()).unwrap();
                    eprintln!("align whole {} top {} shared {}", al["fusion"]["whole"], al["fusion"]["top"], al["shared"]);
                    std::fs::write(format!("{o}align.json"), al.to_string()).unwrap();
                }
            }
        }
        "fmrie2e" => {
            // args: bold.nii.gz events.tsv [T1] — native fMRI pipeline smoke test
            let mut ss = session::Session::new();
            let t0 = std::time::Instant::now();
            let r = ss.fmri_load(&std::fs::read(&args[2]).unwrap(), "bold", 0.0).unwrap();
            eprintln!("load {:?} {}", t0.elapsed(), r);
            let tsv = std::fs::read_to_string(&args[3]).unwrap();
            let ev: Vec<Value> = tsv.lines().skip(1).filter(|l| !l.trim().is_empty()).map(|l| { let c: Vec<&str> = l.split('\t').collect(); serde_json::json!({"onset": c[0].parse::<f64>().unwrap(), "duration": c[1].parse::<f64>().unwrap(), "trial_type": c[2]}) }).collect();
            eprintln!("events {}", ss.fmri_set_events(&Value::Array(ev)).unwrap());
            let t0 = std::time::Instant::now();
            eprintln!("preprocess {:?} {}", t0.elapsed(), ss.fmri_preprocess(&Default::default()).unwrap());
            let qc = ss.fmri_qc_json().unwrap();
            let mo = qc["motion"].as_array().unwrap();
            eprintln!("motion t=89 {} t=91 {}", mo[89], mo[91]);
            if args.len() > 4 {
                ss.load_mri(&std::fs::read(&args[4]).unwrap()).unwrap();
                let t0 = std::time::Instant::now();
                eprintln!("coreg {:?} {}", t0.elapsed(), ss.fmri_coreg().unwrap());
            }
            let t0 = std::time::Instant::now();
            let req: session_fmri::FmriGlmRequest = serde_json::from_value(serde_json::json!({"contrasts": [{"name": "faces > houses", "expr": "faces - houses"}, {"name": "words", "expr": "words"}]})).unwrap();
            let g = ss.fmri_glm(&req).unwrap();
            eprintln!("glm {:?} contrasts {} rho {}", t0.elapsed(), g["contrasts"], g["mean_ar1"]);
            let pk = &g["contrasts"][0]["peak_ijk"];
            let seed = [pk[0].as_u64().unwrap() as usize, pk[1].as_u64().unwrap() as usize, pk[2].as_u64().unwrap() as usize];
            let t0 = std::time::Instant::now();
            let rr: session_fmri::FmriRestRequest = serde_json::from_value(serde_json::json!({"seed": seed, "confounds": ["motion6"]})).unwrap();
            eprintln!("seed {:?} {}", t0.elapsed(), ss.fmri_rest(&rr).unwrap());
        }
        "anaval" => {
            // args: dir — validation of Morlet TFR, cluster permutation tests and decoding
            let d = &args[2];
            let m: Value = serde_json::from_str(&std::fs::read_to_string(format!("{d}/meta.json")).unwrap()).unwrap();
            let u = |k: &str| m[k].as_u64().unwrap() as usize;
            let fv = |k: &str| -> Vec<f64> { m[k].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect() };
            let mut out = serde_json::Map::new();
            // TFR
            let (ne, nc, nt) = (u("tfr_e"), u("tfr_c"), u("tfr_t"));
            let x: Vec<f32> = read_f64(&format!("{d}/tfr_x.bin")).iter().map(|&v| v as f32).collect();
            let eps: Vec<&[f32]> = x.chunks(nc * nt).collect();
            let t0 = std::time::Instant::now();
            let r = fxcore::tfr::tfr_morlet(&eps, nc, nt, m["sfreq"].as_f64().unwrap(), &fv("freqs"), &fv("n_cycles"), true, true).unwrap();
            eprintln!("tfr {:?}", t0.elapsed());
            let _ = ne;
            write_f64(&format!("{d}/out_tfr_power.bin"), &r.power);
            write_f64(&format!("{d}/out_tfr_itc.bin"), &r.itc);
            // clusters
            let (no, ct, cc) = (u("clu_n"), u("clu_t"), u("clu_c"));
            let adj: Vec<Vec<usize>> = serde_json::from_value(m["adj"].clone()).unwrap();
            let cx = read_f64(&format!("{d}/clu_x.bin"));
            let rows: Vec<Vec<f64>> = cx.chunks(ct * cc).map(|c| c.to_vec()).collect();
            let _ = no;
            let t0 = std::time::Instant::now();
            let r1 = fxcore::stats::cluster_1samp(&rows, ct, cc, &adj, None, 0, 1024, 1);
            eprintln!("clu1 {:?} exact={}", t0.elapsed(), r1.exact);
            out.insert("c1".into(), serde_json::json!({"stat": r1.stat, "thr": r1.threshold, "clusters": r1.clusters, "p": r1.p_values, "h0": r1.h0}));
            let na = u("clu2_na");
            let r2 = fxcore::stats::cluster_2group(&rows[..na], &rows[na..], ct, cc, &adj, None, 2000, 7);
            out.insert("c2".into(), serde_json::json!({"stat": r2.stat, "thr": r2.threshold, "clusters": r2.clusters, "p": r2.p_values}));
            // decoding
            let (de, dc, dt) = (u("dec_e"), u("dec_c"), u("dec_t"));
            let dx: Vec<f32> = read_f64(&format!("{d}/dec_x.bin")).iter().map(|&v| v as f32).collect();
            let dex: Vec<Vec<f32>> = dx.chunks(dc * dt).map(|c| c.to_vec()).collect();
            let y: Vec<bool> = m["dec_y"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() == 1).collect();
            let _ = de;
            let t0 = std::time::Instant::now();
            let (auc, _) = fxcore::decode::sliding_auc(&dex, &y, dc, dt, 5);
            eprintln!("decode {:?}", t0.elapsed());
            out.insert("auc".into(), serde_json::json!(auc));
            std::fs::write(format!("{d}/out.json"), serde_json::to_string(&Value::Object(out)).unwrap()).unwrap();
        }
        "sleepdet" => {
            // args: data.bin(f64 µV) sf out.json — spindles + slow waves (YASA validation)
            let x = read_f64(&args[2]);
            let sf: f64 = args[3].parse().unwrap();
            let t0 = std::time::Instant::now();
            let sp = fxcore::sleep::spindles_detect(&x, sf, None, &Default::default());
            let t1 = t0.elapsed();
            let sw = fxcore::sleep::sw_detect(&x, sf, None, &Default::default());
            eprintln!("spindles {} in {:?}, slow waves {} in {:?}", sp.len(), t1, sw.len(), t0.elapsed() - t1);
            std::fs::write(&args[4], serde_json::json!({"spindles": sp, "sw": sw}).to_string()).unwrap();
        }
        "e2e" => {
            // args: raw.fif t1.nii labels.nii(conformed, optional '-') model.bin
            use fxcore::session::*;
            let t0 = std::time::Instant::now();
            let mut ss = Session::new();
            let fbuf = std::fs::read(&args[2]).unwrap();
            let r = ss.load_fif(&fbuf).unwrap();
            drop(fbuf);
            eprintln!("load_fif {:.0} ms, {} ch, {:.1} s, events {}", r["total_ms"], r["n_channels"], r["duration"], r["events"]["counts"]);
            let r = ss.filter(&FilterParams { l_freq: Some(1.0), h_freq: Some(40.0), notch: vec![] }).unwrap();
            eprintln!("filter {}", r);
            let r = ss.ica_fit(30, 42).unwrap();
            eprintln!("ica fit {:.0} ms iters {} exclude {} eog {:?}", r["fit_ms"], r["iterations"], r["scores"]["exclude"], r["has_eog"]);
            let ex: Vec<usize> = if std::env::var("FX_NOICA").is_ok() { vec![] } else { serde_json::from_value(r["scores"]["exclude"].clone()).unwrap() };
            let r = ss.ica_apply(&ex).unwrap();
            eprintln!("ica apply {}", r);
            let conds: Vec<(String, Vec<i64>)> = serde_json::from_str(&std::env::var("FX_CONDS").unwrap_or("[]".into())).unwrap();
            let r = ss.make_epochs(&EpochRequest { conditions: conds, tmin: -0.2, tmax: 0.6, ..Default::default() }).unwrap();
            eprintln!("epochs {}", r);
            let r = ss.load_mri(&std::fs::read(&args[3]).unwrap()).unwrap();
            eprintln!("mri {}", r);
            let lab = nifti::read_volume(&std::fs::read(&args[4]).unwrap()).unwrap();
            ss.set_labels(lab.data.iter().map(|&v| v as u8).collect(), false).unwrap();
            let r = ss.build_anatomy(5.0, &|_s: &str, _f: f64| {}).unwrap();
            eprintln!("anatomy {}", r);
            let r = ss.coregister().unwrap();
            eprintln!("coreg {}", r);
            let r = ss.forward().unwrap();
            eprintln!("forward {}", r);
            for m in ["dSPM", "sLORETA", "eLORETA", "MNE", "lcmv"] {
                let r = ss.inverse(&InverseRequest { method: m.into(), ..Default::default() }).unwrap();
                eprintln!("inverse {} {}", m, r);
            }
            for atlas in [0usize, 2, 4] {
                for m in ["wpli", "coh", "aec_orth", "plv"] {
                    let r = ss.connectivity(&ConnRequest { atlas, method: m.into(), ..Default::default() }).unwrap();
                    eprintln!("conn atlas {} {} n={} ms {} Q {:.3} GE {:.3}", atlas, m, r["n"], r["ms"], r["graph"]["modularity"].as_f64().unwrap(), r["graph"]["global_efficiency"].as_f64().unwrap());
                }
            }
            let r = ss.connectivity(&ConnRequest { atlas: 1, method: "pdc".into(), fmin: 4.0, fmax: 30.0, ..Default::default() }).unwrap();
            eprintln!("conn pdc lobes ms {}", r["ms"]);
            let r = ss.connectivity(&ConnRequest { atlas: 0, method: "aec_orth".into(), source: "raw".into(), tmin: 10.0, tmax: 130.0, sliding_win: Some(20.0), sliding_step: 10.0, ..Default::default() }).unwrap();
            eprintln!("conn raw aec_orth sliding ms {} n_seg {}", r["ms"], r["n_segments"]);
            let t = ss.topomap("mag", 0, 100).unwrap();
            eprintln!("topomap {} px", t.len());
            if let Ok(web) = std::env::var("FX_ATLASES") {
                // mixed source space, MNI atlases, spectra (web = path to web/atlases)
                ss.set_dk_colors(&serde_json::from_str(&std::fs::read_to_string(format!("{}/../models/mindsnap.colormap.json", web)).unwrap()).unwrap());
                let r = ss.build_anatomy_with(&serde_json::json!({"spacing": 5.0, "vol_spacing": 5.0}), &|_s: &str, _f: f64| {}).unwrap();
                eprintln!("anatomy n_src {} n_surf {} n_vol {} atlases {}", r["n_src"], r["n_surf"], r["n_vol"], r["atlases"]);
                ss.coregister().unwrap();
                let reg = ss.mni_registration().unwrap();
                eprintln!("MNI registration {}", reg);
                let idx: Value = serde_json::from_str(&std::fs::read_to_string(format!("{}/index.json", web)).unwrap()).unwrap();
                let mut ids = std::collections::HashMap::new();
                for m in idx["atlases"].as_array().unwrap() {
                    let t1 = std::time::Instant::now();
                    let buf = std::fs::read(format!("{}/{}", web, m["file"].as_str().unwrap())).unwrap();
                    match ss.load_mni_atlas(&buf, &m.to_string()) {
                        Ok(r) => {
                            let i = r["index"].as_u64().unwrap() as usize;
                            let a = ss.atlas_json(i).unwrap();
                            let cnt: Vec<u64> = a["counts"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
                            eprintln!("atlas {:18} -> #{:2} {:4} of {:4} parcels with sources (min {} max {}) {:?}", m["id"].as_str().unwrap(), i, cnt.len(), m["labels"].as_array().unwrap().len(),
                                cnt.iter().min().unwrap(), cnt.iter().max().unwrap(), t1.elapsed());
                            ids.insert(m["id"].as_str().unwrap().to_string(), i);
                        }
                        Err(e) => eprintln!("atlas {} failed: {}", m["id"], e),
                    }
                }
                let deep = 5usize; // brainchop subcortical + cerebellum
                let comb = ss.combine_atlases(ids["schaefer200_7n"], deep).unwrap();
                let ci = comb["index"].as_u64().unwrap() as usize;
                eprintln!("combined {}", comb);
                for (name, atlas) in [("DK+deep", 6usize), ("schaefer200+deep", ci), ("cereb lobules", ids["cereb_lobules"]), ("HO subcortical", ids["ho_subcortical"])] {
                    let t1 = std::time::Instant::now();
                    let r = ss.connectivity(&ConnRequest { atlas, method: "wpli".into(), ..Default::default() }).unwrap();
                    let m: Vec<f64> = serde_json::from_value(r["matrix"].clone()).unwrap();
                    eprintln!("conn wpli {:18} n={} finite={} mean={:.4} {:?}", name, r["n"], m.iter().all(|v| v.is_finite()), m.iter().sum::<f64>() / m.len() as f64, t1.elapsed());
                }
                let req = SpectrumRequest { atlas: ci, source: "raw".into(), tmin: 0.0, tmax: 60.0, ..Default::default() };
                let t1 = std::time::Instant::now();
                let r = ss.region_psd(&req).unwrap();
                eprintln!("region psd n={} nf={} segs={} mixed={} {:?} peak alpha (first 5) {:?}", r["n"], r["nf"], r["n_segments"], r["mixed"], t1.elapsed(), &r["peak_alpha"].as_array().unwrap()[..5]);
                // consistency: source band power (CSD) == integral of the source PSD (Welch)
                for mixed in [false, true] {
                    let req = SpectrumRequest { mixed, source: "raw".into(), tmin: 0.0, tmax: 60.0, band: (8.0, 13.0), ..Default::default() };
                    let t1 = std::time::Instant::now();
                    let bp = ss.source_band_power(&req).unwrap();
                    let dt = t1.elapsed();
                    let p: Vec<f64> = serde_json::from_value(bp["power"].clone()).unwrap();
                    let n = p.len();
                    let mut worst: f64 = 0.0;
                    for s in [0usize, n / 3, n / 2, n - 1] {
                        let sp = ss.source_psd(s, &SpectrumRequest { fmin: 8.0, fmax: 13.0, ..req.clone() }).unwrap();
                        let f: Vec<f64> = serde_json::from_value(sp["freqs"].clone()).unwrap();
                        let ps: Vec<f64> = serde_json::from_value(sp["psd"].clone()).unwrap();
                        let df = f[1] - f[0];
                        let integ: f64 = ps.iter().sum::<f64>() * df;
                        worst = worst.max(((integ - p[s]) / p[s]).abs());
                    }
                    eprintln!("source band power mixed={} n_src={} {:?}; max rel diff vs integrated source PSD {:.2e}", mixed, n, dt, worst);
                }
            }
            eprintln!("TOTAL {:?}", t0.elapsed());
        }
        "conn" => {
            // args: data.f32 n_epochs n_labels n_times sfreq method fmin fmax out.f64 [p]
            let raw: Vec<f32> = std::fs::read(&args[2]).unwrap().chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let ne: usize = args[3].parse().unwrap();
            let nl: usize = args[4].parse().unwrap();
            let nt: usize = args[5].parse().unwrap();
            let sf: f64 = args[6].parse().unwrap();
            let m = connectivity::ConnMethod::parse(&args[7]).unwrap();
            let fmin: f64 = args[8].parse().unwrap();
            let fmax: f64 = args[9].parse().unwrap();
            let order: usize = args.get(11).map(|s| s.parse().unwrap()).unwrap_or(5);
            let eps: Vec<&[f32]> = (0..ne).map(|e| &raw[e * nl * nt..(e + 1) * nl * nt]).collect();
            let ld = connectivity::LabelData { epochs: eps, n_labels: nl, n_times: nt, sfreq: sf };
            let t0 = std::time::Instant::now();
            let res = match m {
                connectivity::ConnMethod::Pdc => connectivity::pdc_dtf(&ld, order, fmin, fmax, false),
                connectivity::ConnMethod::Dtf => connectivity::pdc_dtf(&ld, order, fmin, fmax, true),
                connectivity::ConnMethod::Granger => connectivity::granger(&ld, order),
                connectivity::ConnMethod::Aec | connectivity::ConnMethod::AecOrth => {
                    // treat epochs concatenated? compute per epoch and average (MNE envelope_correlation default)
                    let mut acc = vec![0.0; nl * nl];
                    for e in &ld.epochs {
                        let an = connectivity::analytic(e, nl, nt, sf, fmin, fmax);
                        let r = connectivity::aec(&an, m == connectivity::ConnMethod::AecOrth, 1);
                        for i in 0..nl * nl { acc[i] += r.data[i] / ne as f64; }
                    }
                    connectivity::ConnMatrix { n: nl, data: acc, directed: false }
                }
                _ => connectivity::spectral(&ld, m, fmin, fmax),
            };
            eprintln!("{:?} {:?}", m, t0.elapsed());
            write_f64(&args[10], &res.data);
            if args.len() > 12 {
                let t1 = std::time::Instant::now();
                let g = connectivity::graph_metrics(&res, 0.2);
                eprintln!("graph {:?} ge {:.4} Q {:.4} ncomm {}", t1.elapsed(), g.global_efficiency, g.modularity, g.communities.iter().max().unwrap() + 1);
                std::fs::write("/tmp/graph.json", serde_json::to_string(&g).unwrap()).unwrap();
            }
        }
        "coreg" => {
            // args: raw.fif skin.surf [trans.fif]
            let fbuf = std::fs::read(&args[2]).unwrap();
            let raw = fif::FifFile::parse(&fbuf).unwrap();
            let info = fif::read_meas_info(&raw).unwrap();
            let mut skin = if args[3].ends_with(".surf") {
                mesh::read_freesurfer_surface(&std::fs::read(&args[3]).unwrap()).unwrap()
            } else {
                let vol = nifti::read_volume(&std::fs::read(&args[3]).unwrap()).unwrap();
                let conf = conform::conform(&vol);
                let t = std::time::Instant::now();
                let s = mri::mask_to_surface(&mri::head_mask(&conf.data), 3.0, 8);
                eprintln!("head surface {} verts {:?}", s.rr.len(), t.elapsed());
                write_f32("/tmp/head_rr.bin", &s.flat_positions_f32());
                write_f32("/tmp/head_tri.bin", &s.flat_tris_u32().iter().map(|&x| x as f32).collect::<Vec<_>>());
                s
            };
            mri::orient_outward(&mut skin);
            let t1 = std::time::Instant::now();
            let co = coreg::coregister(&info.dig, &skin).unwrap();
            eprintln!("coreg {:?}: n {} inl {} median {:.2} mm rms {:.2} mm", t1.elapsed(), co.n_points, co.n_inliers, co.median_mm, co.rms_mm);
            std::fs::write("/tmp/coreg.json", serde_json::to_string(&co).unwrap()).unwrap();
            if args.len() > 4 {
                let tb = std::fs::read(&args[4]).unwrap();
                let tt = fif::read_trans(&tb).unwrap();
                let d = coreg::dig_distances(&info.dig, &skin, &tt);
                let mut sd = d.clone(); sd.sort_by(|a, b| a.partial_cmp(b).unwrap());
                eprintln!("truth median dist {:.2} mm", sd[sd.len() / 2]);
                // compare transforms on points: dig + a grid of brain points
                let mut maxe: f64 = 0.0; let mut sum = 0.0; let mut n = 0.0;
                for x in [-0.06, 0.0, 0.06] { for y in [-0.06, 0.0, 0.06] { for z in [0.0, 0.04, 0.08] {
                    let p = [x, y, z];
                    let e = geom::norm(geom::sub(tt.apply(p), co.head_mri_t.apply(p))) * 1e3;
                    maxe = maxe.max(e); sum += e; n += 1.0;
                }}}
                eprintln!("transform error on brain grid: mean {:.2} mm max {:.2} mm", sum / n, maxe);
            }
        }
        "anat" => {
            // args: t1.nii labels.nii raw.fif outdir
            let t0 = std::time::Instant::now();
            let vol = nifti::read_volume(&std::fs::read(&args[2]).unwrap()).unwrap();
            let conf = conform::conform(&vol);
            let lab = nifti::read_volume(&std::fs::read(&args[3]).unwrap()).unwrap();
            let labels: Vec<u8> = lab.data.iter().map(|&v| v as u8).collect();
            eprintln!("load {:?}", t0.elapsed());
            let prog = |s: &str, f: f64| eprintln!("  {:>5.1}% {} {:?}", f * 100.0, s, t0.elapsed());
            let an = anatomy::build(&conf.data, &labels, &anatomy::AnatomyParams::default(), &prog);
            for (n, t) in &an.timings { eprintln!("  {} {:.0} ms", n, t); }
            eprintln!("head {} v, skull {} v, white {}+{} v, pial {}+{} v, src {}", an.head.rr.len(), an.inner_skull.rr.len(),
                an.white[0].rr.len(), an.white[1].rr.len(), an.pial[0].rr.len(), an.pial[1].rr.len(), an.src.rr.len());
            let mut cnt = vec![0usize; 68];
            for &d in &an.src.dk { if d != u16::MAX { cnt[d as usize] += 1; } }
            eprintln!("dk counts {:?}", cnt);
            let out = &args[5];
            std::fs::create_dir_all(out).unwrap();
            let save = |name: &str, s: &mesh::Surface| {
                write_f32(&format!("{}/{}_rr.bin", out, name), &s.flat_positions_f32());
                let t: Vec<f32> = s.flat_tris_u32().iter().map(|&x| x as f32).collect();
                write_f32(&format!("{}/{}_tri.bin", out, name), &t);
            };
            save("head", &an.head); save("skull", &an.inner_skull);
            save("pial_lh", &an.pial[0]); save("pial_rh", &an.pial[1]);
            save("white_lh", &an.white[0]); save("white_rh", &an.white[1]);
            let srr: Vec<f64> = an.src.rr.iter().flat_map(|p| p.iter().cloned()).collect();
            let snn: Vec<f64> = an.src.nn.iter().flat_map(|p| p.iter().cloned()).collect();
            write_f64(&format!("{}/src_rr.bin", out), &srr);
            write_f64(&format!("{}/src_nn.bin", out), &snn);
            write_f64(&format!("{}/src_dk.bin", out), &an.src.dk.iter().map(|&d| d as f64).collect::<Vec<_>>());
            let fbuf = std::fs::read(&args[4]).unwrap(); let raw = fif::FifFile::parse(&fbuf).unwrap();
            let info = fif::read_meas_info(&raw).unwrap();
            let t1 = std::time::Instant::now();
            let co = coreg::coregister(&info.dig, &an.head).unwrap();
            eprintln!("coreg {:?}: n {} inl {} median {:.2} mm rms {:.2} mm", t1.elapsed(), co.n_points, co.n_inliers, co.median_mm, co.rms_mm);
            eprintln!("trans {:?}", co.head_mri_t.m);
            std::fs::write(format!("{}/coreg.json", out), serde_json::to_string(&co).unwrap()).unwrap();
            for target in [114usize, 219, 448] {
                let t2 = std::time::Instant::now();
                let p = anatomy::subdivided_parcellation(&an.src, target);
                eprintln!("{} -> {} parcels {:?}", target, p.labels.len(), t2.elapsed());
            }
            eprintln!("total {:?}", t0.elapsed());
        }
        _ => panic!("unknown command"),
    }
}

fn read_f64(p: &str) -> Vec<f64> {
    std::fs::read(p).unwrap().chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect()
}
