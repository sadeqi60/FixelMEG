//! Time one MEG window through the Universal Brain Model encoder.
//! usage: ubm_bench <model.safetensors> <config.json> <channels> <windows> [tokens_out.f32]
use fxcore::fm::{st::Weights, ubm};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let cfg = serde_json::from_str(&std::fs::read_to_string(&a[2]).unwrap()).unwrap();
    let pre = ubm::tensor_prefixes(ubm::Device::Meg);
    let pre: Vec<&str> = pre.iter().map(|s| s.as_str()).collect();
    let mut ws = Weights::from_safetensors(&std::fs::read(&a[1]).unwrap(), &pre).unwrap();
    let m = ubm::Ubm::new(&cfg, &mut ws, ubm::Device::Meg).unwrap();
    let (nc, nw): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let mut s = 7u64;
    let mut rnd = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    };
    let feats: Vec<Option<Vec<f32>>> = (0..nc).map(|c| Some(vec![0.09 * rnd(), 0.09 * rnd(), 0.09 * rnd(), rnd(), rnd(), rnd(), (c % 3 == 0) as u8 as f32, (c % 3 != 0) as u8 as f32])).collect();
    let mut out = vec![];
    for w in 0..nw {
        let x: Vec<f32> = (0..nc * 1600).map(|_| 2.0 * rnd()).collect();
        let t = Instant::now();
        let o = m.encode(&x, 1600, &feats);
        println!("window {w}: {} tokens, {:.0} ms", o.n_ch * o.n_t, t.elapsed().as_secs_f64() * 1e3);
        out.extend(o.tokens);
    }
    if let Some(p) = a.get(5) {
        std::fs::write(p, out.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
}
