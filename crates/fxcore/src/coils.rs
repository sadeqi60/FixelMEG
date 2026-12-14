//! MEG coil definitions (integration points) from MNE's coil_def.dat and
//! creation of sensor coils for a set of channels.

use crate::fif::{ChannelInfo, FIFFV_MEG_CH};
use crate::geom::{Transform, V3};

static COIL_DEF: &str = include_str!("coil_def.dat");

#[derive(Clone, Debug)]
pub struct CoilDef {
    pub class: i32,
    pub id: i32,
    pub accuracy: i32,
    pub size: f64,
    pub base: f64,
    pub desc: String,
    /// (w, r[3], n[3])
    pub points: Vec<(f64, V3, V3)>,
}

pub fn coil_defs() -> Vec<CoilDef> {
    let mut defs = Vec::new();
    let mut lines = COIL_DEF.lines().filter(|l| !l.trim_start().starts_with('#') && !l.trim().is_empty());
    while let Some(h) = lines.next() {
        let desc_start = h.find('"').unwrap_or(h.len());
        let nums: Vec<f64> = h[..desc_start].split_whitespace().filter_map(|s| s.parse().ok()).collect();
        if nums.len() < 6 {
            continue;
        }
        let np = nums[3] as usize;
        let mut points = Vec::with_capacity(np);
        for _ in 0..np {
            let l = lines.next().unwrap_or("");
            let v: Vec<f64> = l.split_whitespace().filter_map(|s| s.parse().ok()).collect();
            if v.len() >= 7 {
                points.push((v[0], [v[1], v[2], v[3]], [v[4], v[5], v[6]]));
            }
        }
        defs.push(CoilDef {
            class: nums[0] as i32,
            id: nums[1] as i32,
            accuracy: nums[2] as i32,
            size: nums[4],
            base: nums[5],
            desc: h[desc_start..].trim_matches('"').to_string(),
            points,
        });
    }
    defs
}

/// A sensor coil with integration points in some coordinate frame.
#[derive(Clone, Debug)]
pub struct Coil {
    pub ch_name: String,
    pub coil_type: i32,
    pub r0: V3,
    pub ez: V3,
    pub rmag: Vec<V3>,
    pub cosmag: Vec<V3>,
    pub w: Vec<f64>,
}

/// Packed coils for fast evaluation.
#[derive(Clone, Debug, Default)]
pub struct PackedCoils {
    pub rmag: Vec<V3>,
    pub cosmag: Vec<V3>,
    pub w: Vec<f64>,
    pub bins: Vec<usize>,
    pub n_coils: usize,
}

/// Create coils for the given MEG channels (accuracy: 0 point, 1 normal, 2 accurate).
/// Coil positions are transformed with `t` (e.g. device->head or device->MRI).
pub fn create_meg_coils(chs: &[&ChannelInfo], accuracy: i32, t: &Transform) -> Result<Vec<Coil>, String> {
    let defs = coil_defs();
    let mut coils = Vec::with_capacity(chs.len());
    for ch in chs {
        if ch.kind != FIFFV_MEG_CH {
            return Err(format!("{} is not a MEG channel", ch.name));
        }
        let ct = ch.coil_type & 0xFFFF;
        let def = defs
            .iter()
            .find(|d| d.id == ct && d.accuracy == accuracy)
            .or_else(|| defs.iter().find(|d| d.id == ct && d.accuracy == 1))
            .or_else(|| defs.iter().find(|d| d.id == ct))
            .ok_or_else(|| format!("no coil definition for coil type {} ({})", ct, ch.name))?;
        let l = &ch.loc;
        let r0 = [l[0] as f64, l[1] as f64, l[2] as f64];
        let ex = [l[3] as f64, l[4] as f64, l[5] as f64];
        let ey = [l[6] as f64, l[7] as f64, l[8] as f64];
        let ez = [l[9] as f64, l[10] as f64, l[11] as f64];
        let mut rmag = vec![];
        let mut cosmag = vec![];
        let mut w = vec![];
        for (wi, p, n) in &def.points {
            let r = [
                r0[0] + p[0] * ex[0] + p[1] * ey[0] + p[2] * ez[0],
                r0[1] + p[0] * ex[1] + p[1] * ey[1] + p[2] * ez[1],
                r0[2] + p[0] * ex[2] + p[1] * ey[2] + p[2] * ez[2],
            ];
            let c = [
                n[0] * ex[0] + n[1] * ey[0] + n[2] * ez[0],
                n[0] * ex[1] + n[1] * ey[1] + n[2] * ez[1],
                n[0] * ex[2] + n[1] * ey[2] + n[2] * ez[2],
            ];
            rmag.push(t.apply(r));
            cosmag.push(t.apply_dir(c));
            w.push(*wi);
        }
        coils.push(Coil {
            ch_name: ch.name.clone(),
            coil_type: ct,
            r0: t.apply(r0),
            ez: t.apply_dir(ez),
            rmag,
            cosmag,
            w,
        });
    }
    Ok(coils)
}

pub fn pack(coils: &[Coil]) -> PackedCoils {
    let mut p = PackedCoils { n_coils: coils.len(), ..Default::default() };
    for (i, c) in coils.iter().enumerate() {
        for k in 0..c.w.len() {
            p.rmag.push(c.rmag[k]);
            p.cosmag.push(c.cosmag[k]);
            p.w.push(c.w[k]);
            p.bins.push(i);
        }
    }
    p
}
