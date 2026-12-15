//! WebGPU backend for HMM fitting (fxcore::hmm): the per-sample Gaussian
//! log-likelihoods and the state-weighted scatter matrices — the two T·K·D²
//! steps of every EM iteration — run as compute shaders in f32; partial sums
//! are folded in f64 on the host, and the forward–backward recursion, means and
//! transition updates stay on the CPU (fxcore::hmm).

use crate::{pipeline, read_buffer, GpuContext};
use fxcore::hmm::{self, EStep, FitOptions, FitResult, HmmParams, Rng, Series};
use wgpu::util::DeviceExt;

const LN_2PI: f64 = 1.8378770664093453;

pub struct HmmGpu<'a> {
    ctx: &'a GpuContext,
    t: usize,
    d: usize,
    k: usize,
    blocks: usize,
    x: wgpu::Buffer,
    w: wgpu::Buffer,
    mu: wgpu::Buffer,
    q: wgpu::Buffer,
    g: wgpu::Buffer,
    part: wgpu::Buffer,
    pl_ll: wgpu::ComputePipeline,
    pl_sc: wgpu::ComputePipeline,
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

impl<'a> HmmGpu<'a> {
    pub fn new(ctx: &'a GpuContext, s: &Series, k: usize) -> Result<Self, String> {
        let (t, d) = (s.t, s.d);
        let xb = (t * d * 4) as u64;
        if xb > ctx.info.max_binding {
            return Err(format!("data ({} MB) exceed the GPU binding limit", xb >> 20));
        }
        let blocks = t.div_ceil(512).clamp(1, 128);
        let dev = &ctx.device;
        let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let xf: Vec<f32> = s.x.iter().map(|v| *v as f32).collect();
        let x = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hmm-x"), contents: &bytes(&xf), usage: st });
        let mk = |n: usize, l: &str| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(l), size: (n.max(1) * 4) as u64, usage: st, mapped_at_creation: false });
        let ll_src = format!(
            r#"
const T: u32 = {t}u; const D: u32 = {d}u; const K: u32 = {k}u;
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> mu: array<f32>;
@group(0) @binding(3) var<storage, read_write> q: array<f32>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let t = gid.x; let k = gid.y;
    if (t >= T) {{ return; }}
    var v: array<f32, {d}>;
    for (var i = 0u; i < D; i++) {{ v[i] = x[t * D + i] - mu[k * D + i]; }}
    var acc = 0.0;
    let wb = k * D * D;
    for (var i = 0u; i < D; i++) {{
        var z = 0.0;
        for (var j = 0u; j <= i; j++) {{ z += w[wb + i * D + j] * v[j]; }}
        acc += z * z;
    }}
    q[t * K + k] = acc;
}}
"#
        );
        let per = t.div_ceil(blocks);
        let sc_src = format!(
            r#"
const T: u32 = {t}u; const D: u32 = {d}u; const K: u32 = {k}u; const PER: u32 = {per}u;
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read_write> part: array<f32>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let ij = gid.x; let k = gid.y; let b = gid.z;
    if (ij >= D * D) {{ return; }}
    let i = ij / D; let j = ij % D;
    if (j > i) {{ return; }}
    let t0 = b * PER; let t1 = min(T, t0 + PER);
    var acc = 0.0;
    for (var t = t0; t < t1; t++) {{
        acc += g[t * K + k] * x[t * D + i] * x[t * D + j];
    }}
    part[(b * K + k) * D * D + ij] = acc;
}}
"#
        );
        Ok(HmmGpu {
            ctx,
            t,
            d,
            k,
            blocks,
            x,
            w: mk(k * d * d, "hmm-w"),
            mu: mk(k * d, "hmm-mu"),
            q: mk(t * k, "hmm-q"),
            g: mk(t * k, "hmm-g"),
            part: mk(blocks * k * d * d, "hmm-part"),
            pl_ll: pipeline(dev, &ll_src, "hmm-loglik"),
            pl_sc: pipeline(dev, &sc_src, "hmm-scatter"),
        })
    }

    fn bind(&self, pl: &wgpu::ComputePipeline, bufs: &[&wgpu::Buffer]) -> wgpu::BindGroup {
        let layout = pl.get_bind_group_layout(0);
        let entries: Vec<wgpu::BindGroupEntry> = bufs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &entries })
    }

    /// log N(x_t | mu_k, Σ_k), T x K.
    pub async fn log_likelihoods(&self, p: &HmmParams) -> Vec<f64> {
        let (d, k) = (self.d, self.k);
        let prec: Vec<hmm::StatePrec> = (0..k).map(|j| hmm::state_prec(&p.covs[j * d * d..(j + 1) * d * d], d)).collect();
        let w: Vec<f32> = prec.iter().flat_map(|s| s.w.iter().map(|v| *v as f32)).collect();
        let mu: Vec<f32> = p.means.iter().map(|v| *v as f32).collect();
        self.ctx.queue.write_buffer(&self.w, 0, &bytes(&w));
        self.ctx.queue.write_buffer(&self.mu, 0, &bytes(&mu));
        let bg = self.bind(&self.pl_ll, &[&self.x, &self.w, &self.mu, &self.q]);
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pl_ll);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(self.t.div_ceil(64) as u32, k as u32, 1);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        let q = floats(&read_buffer(self.ctx, &self.q, (self.t * k * 4) as u64).await);
        let mut out = vec![0.0; self.t * k];
        for t in 0..self.t {
            for j in 0..k {
                out[t * k + j] = -0.5 * (d as f64 * LN_2PI + prec[j].logdet + q[t * k + j] as f64);
            }
        }
        out
    }

    /// Σ_t γ_tk x_t x_t^T for every state (K x D x D, f64).
    pub async fn scatter(&self, gamma: &[f64]) -> Vec<f64> {
        let (d, k) = (self.d, self.k);
        let g: Vec<f32> = gamma.iter().map(|v| *v as f32).collect();
        self.ctx.queue.write_buffer(&self.g, 0, &bytes(&g));
        let bg = self.bind(&self.pl_sc, &[&self.x, &self.g, &self.part]);
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pl_sc);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((d * d).div_ceil(64) as u32, k as u32, self.blocks as u32);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        let part = floats(&read_buffer(self.ctx, &self.part, (self.blocks * k * d * d * 4) as u64).await);
        let mut s = vec![0.0; k * d * d];
        for b in 0..self.blocks {
            for (a, v) in s.iter_mut().zip(&part[b * k * d * d..(b + 1) * k * d * d]) {
                *a += *v as f64;
            }
        }
        for j in 0..k {
            for i in 0..d {
                for l in 0..i {
                    s[j * d * d + l * d + i] = s[j * d * d + i * d + l];
                }
            }
        }
        s
    }

    /// Observation-model M-step from the GPU scatter matrices.
    pub async fn mstep_obs(&self, s: &Series, gamma: &[f64], p: &mut HmmParams, eps: f64) {
        let (d, k) = (self.d, self.k);
        let sc = self.scatter(gamma).await;
        for j in 0..k {
            let n: f64 = (0..s.t).map(|t| gamma[t * k + j]).sum::<f64>().max(1e-12);
            let mut m = vec![0.0; d];
            if p.learn_means {
                for t in 0..s.t {
                    let g = gamma[t * k + j];
                    for (mi, xi) in m.iter_mut().zip(s.row(t)) {
                        *mi += g * xi;
                    }
                }
                m.iter_mut().for_each(|v| *v /= n);
            }
            for a in 0..d {
                for b in 0..d {
                    p.covs[j * d * d + a * d + b] = sc[j * d * d + a * d + b] / n - m[a] * m[b] + if a == b { eps } else { 0.0 };
                }
            }
            p.means[j * d..(j + 1) * d].copy_from_slice(&m);
        }
    }

    pub async fn em_step(&self, s: &Series, p: &mut HmmParams, eps: f64) -> EStep {
        let ll = self.log_likelihoods(p).await;
        let e = hmm::forward_backward(&ll, s.t, p.k, &p.pi, &p.trans);
        hmm::mstep_trans(&e, p.k, p);
        self.mstep_obs(s, &e.gamma, p, eps).await;
        e
    }
}

/// Same algorithm and random initialisation as fxcore::hmm::fit, with the
/// heavy steps on the GPU.
pub async fn fit_gpu(ctx: &GpuContext, s: &Series, o: &FitOptions, progress: &dyn Fn(&str, f64)) -> Result<FitResult, String> {
    let gpu = HmmGpu::new(ctx, s, o.k)?;
    let mut rng = Rng::new(o.seed);
    let mut best: Option<(f64, HmmParams)> = None;
    let mut init_ll = vec![];
    for i in 0..o.n_init.max(1) {
        let mut p = hmm::random_init(s, o, &mut rng);
        let mut ll = f64::NEG_INFINITY;
        for _ in 0..o.n_init_iter.max(1) {
            ll = gpu.em_step(s, &mut p, o.cov_eps).await.loglik;
        }
        progress(&format!("initialisation {}/{}: log-likelihood {:.1}", i + 1, o.n_init, ll), (i + 1) as f64 / (o.n_init + 1) as f64 * 0.3);
        init_ll.push(ll);
        if best.as_ref().map_or(true, |b| ll > b.0) {
            best = Some((ll, p));
        }
    }
    let mut p = best.unwrap().1;
    let mut hist = vec![];
    let mut prev = f64::NEG_INFINITY;
    let mut it = 0;
    while it < o.max_iter {
        let e = gpu.em_step(s, &mut p, o.cov_eps).await;
        hist.push(e.loglik);
        it += 1;
        progress(&format!("EM iteration {it}: log-likelihood {:.2}", e.loglik), 0.3 + 0.7 * (it as f64 / o.max_iter as f64));
        if (e.loglik - prev).abs() / e.loglik.abs().max(1.0) < o.tol {
            break;
        }
        prev = e.loglik;
    }
    let ll = gpu.log_likelihoods(&p).await;
    let e = hmm::forward_backward(&ll, s.t, p.k, &p.pi, &p.trans);
    Ok(FitResult { params: p, gamma: e.gamma, loglik: e.loglik, history: hist, n_iter: it, init_logliks: init_ll })
}
