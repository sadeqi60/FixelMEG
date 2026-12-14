use fxcore::*;
use serde_json::Value;
use std::io::Write;

fn write_f64(path: &str, data: &[f64]) {
    let mut f = std::fs::File::create(path).unwrap();
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    f.write_all(&bytes).unwrap();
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
            let inv = inverse::make_inverse_operator(&gain, Some(&nn), &pc, &proj, &grads, &inverse::InverseParams::default());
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
        _ => panic!("unknown command"),
    }
}
