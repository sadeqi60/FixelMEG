//! Optional inputs: FreeSurfer subject files (through neuroformats-rs) and an
//! empty-room MEG recording for the noise covariance.

use crate::cov::{self, Covariance};
use crate::fif;
use crate::fsurf::{self, FsData};
use crate::session::{Res, Session};
use crate::signal;
use serde_json::{json, Value};

impl Session {
    // ------------------------------------------------------------ FreeSurfer
    /// Parse one FreeSurfer file (surface, curv/sulc/thickness, MGH overlay, annot, label).
    pub fn fs_load(&mut self, name: &str, buf: &[u8]) -> Res<Value> {
        let it = fsurf::parse(name, buf)?;
        // replace an earlier file of the same name
        if let Some(k) = self.fs.iter().position(|x| x.name == it.name) {
            self.fs[k] = it;
            return Ok(self.fs[k].summary(k));
        }
        self.fs.push(it);
        let k = self.fs.len() - 1;
        Ok(self.fs[k].summary(k))
    }
    pub fn fs_list(&self) -> Value {
        json!(self.fs.iter().enumerate().map(|(i, x)| x.summary(i)).collect::<Vec<_>>())
    }
    pub fn fs_clear(&mut self) {
        self.fs.clear();
    }
    fn fs_item(&self, id: usize) -> Res<&fsurf::FsItem> {
        self.fs.get(id).ok_or_else(|| format!("no FreeSurfer item {id}"))
    }
    pub fn fs_positions(&self, id: usize) -> Res<Vec<f32>> {
        match &self.fs_item(id)?.data {
            FsData::Surface { pos, .. } => Ok(pos.clone()),
            _ => Err("not a surface".into()),
        }
    }
    pub fn fs_faces(&self, id: usize) -> Res<Vec<u32>> {
        match &self.fs_item(id)?.data {
            FsData::Surface { faces, .. } => Ok(faces.clone()),
            _ => Err("not a surface".into()),
        }
    }
    /// Per-vertex values (curv / overlay), annotation region index, or label vertex values.
    pub fn fs_values(&self, id: usize) -> Res<Vec<f32>> {
        match &self.fs_item(id)?.data {
            FsData::Values { v } => Ok(v.clone()),
            FsData::Annot { region, .. } => Ok(region.iter().map(|&r| r as f32).collect()),
            FsData::Label { v, .. } => Ok(v.clone()),
            FsData::Surface { .. } => Err("a surface has no values".into()),
        }
    }
    pub fn fs_label_vertices(&self, id: usize) -> Res<Vec<u32>> {
        match &self.fs_item(id)?.data {
            FsData::Label { idx, .. } => Ok(idx.clone()),
            _ => Err("not a label".into()),
        }
    }
    /// RGB colours per vertex from neuroformats' colour maps.
    pub fn fs_colors(&self, id: usize, lo: f64, hi: f64) -> Res<Vec<u8>> {
        let f = |x: f64| if x.is_finite() { Some(x as f32) } else { None };
        Ok(self.fs_item(id)?.colors(f(lo), f(hi)))
    }

    // ------------------------------------------------------------ empty room
    /// Noise covariance from an empty-room FIF recording: matched to the loaded
    /// recording's MEG channels by name, filtered like the data, regularized like
    /// the baseline covariance. It is used for every later inverse in place of the
    /// baseline (or ad-hoc) covariance.
    pub fn load_empty_room(&mut self, buf: &[u8]) -> Res<Value> {
        let t0 = crate::clock::now_ms();
        let info = self.info()?.clone();
        let raw = fif::RawFif::open(buf).map_err(|e| format!("empty-room FIF: {e:?}"))?;
        if (raw.info.sfreq - self.sfreq).abs() > 1e-3 * self.sfreq {
            return Err(format!("the empty-room recording is sampled at {} Hz, the data at {} Hz", raw.info.sfreq, self.sfreq));
        }
        let meg: Vec<usize> = (0..info.chs.len()).filter(|&c| info.chs[c].is_meg()).collect();
        if meg.is_empty() {
            return Err("the loaded recording has no MEG channels".into());
        }
        let er_idx: Vec<Option<usize>> = meg.iter().map(|&c| raw.info.chs.iter().position(|x| x.name == info.chs[c].name)).collect();
        let missing: Vec<String> = meg.iter().zip(&er_idx).filter(|(_, e)| e.is_none()).map(|(&c, _)| info.chs[c].name.clone()).collect();
        if missing.len() == meg.len() {
            return Err("no MEG channel names match the loaded recording".into());
        }
        let nt = raw.n_times;
        let all = raw.read_all(0, nt);
        let keep: Vec<(usize, usize)> = meg.iter().zip(&er_idx).filter_map(|(&c, e)| e.map(|e| (c, e))).collect();
        let mut sub = Vec::with_capacity(keep.len() * nt);
        for &(_, e) in &keep {
            sub.extend_from_slice(&all[e * nt..(e + 1) * nt]);
        }
        drop(all);
        // same band-pass / notch as the data
        let mut fdesc = String::from("unfiltered");
        if let Some(p) = &self.last_filter {
            let rows: Vec<usize> = (0..keep.len()).collect();
            if let Some(f) = signal::design_filter(self.sfreq, p.l_freq, p.h_freq) {
                crate::session::apply_rows(&mut sub, nt, &rows, &f);
            }
            if !p.notch.is_empty() {
                if let Some(f) = signal::design_notch(self.sfreq, &p.notch, None) {
                    crate::session::apply_rows(&mut sub, nt, &rows, &f);
                }
            }
            fdesc = self.filter_desc.clone();
        }
        // 2 s segments, each demeaned, skipping filter edges
        let seg = ((2.0 * self.sfreq) as usize).max(16).min(nt);
        let n = keep.len();
        let skip = if self.last_filter.is_some() { seg / 2 } else { 0 };
        let mut segs: Vec<Vec<f32>> = vec![];
        let mut s0 = skip;
        while s0 + seg <= nt.saturating_sub(skip) {
            let mut x = Vec::with_capacity(n * seg);
            for ch in 0..n {
                x.extend_from_slice(&sub[ch * nt + s0..ch * nt + s0 + seg]);
            }
            segs.push(x);
            s0 += seg;
        }
        if segs.is_empty() {
            return Err("the empty-room recording is too short".into());
        }
        let refs: Vec<(&[f32], usize)> = segs.iter().map(|s| (s.as_slice(), seg)).collect();
        let names: Vec<String> = keep.iter().map(|&(c, _)| info.chs[c].name.clone()).collect();
        let mut c = cov::empirical_cov(&refs, n, names);
        let blocks: Vec<(Vec<usize>, f64)> = ["mag", "grad"].iter().map(|k| ((0..n).filter(|&i| info.chs[keep[i].0].type_str() == *k).collect(), 0.1)).collect();
        cov::regularize(&mut c, &blocks);
        self.er_cov = Some(c);
        self.inv = None;
        self.stc = None;
        Ok(json!({"n_channels": n, "missing": missing, "duration_s": nt as f64 / self.sfreq, "n_segments": segs.len(), "filter": fdesc, "ms": crate::clock::now_ms() - t0}))
    }

    /// The empty-room covariance restricted to the current MEG picks (None if any pick is missing).
    pub fn er_cov_for_picks(&self) -> Option<Covariance> {
        let c = self.er_cov.as_ref()?;
        let info = self.info.as_ref()?;
        let idx: Option<Vec<usize>> = self.meg_picks.iter().map(|&p| c.names.iter().position(|n| *n == info.chs[p].name)).collect();
        let idx = idx?;
        Some(Covariance { names: idx.iter().map(|&i| c.names[i].clone()).collect(), data: c.data.select(&idx, &idx), nfree: c.nfree })
    }
}
