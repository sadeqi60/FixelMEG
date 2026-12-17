//! FreeSurfer subject files read with neuroformats-rs
//! (https://github.com/dfsp-spirit/neuroformats-rs): surfaces (lh.white, lh.pial,
//! lh.inflated, …), per-vertex morphometry (curv, sulc, thickness, area as curv
//! files or MGH/MGZ overlays), parcellations (.annot with their colour table) and
//! labels (.label). Everything is parsed from in-memory bytes (the browser has no
//! file system) through the crate's reader-based APIs, and colours come from the
//! crate's own colour maps (viridis for values, annotation colour tables for atlases).
//! Meshes of any figure can be written as glTF, PLY or OBJ through `BrainMesh`.

use neuroformats::fs_annot::{FsAnnot, FsAnnotColortable};
use neuroformats::fs_curv::{FsCurv, FsCurvHeader};
use neuroformats::fs_label::FsLabelVertex;
use neuroformats::fs_mgh::{FsMgh, FsMghHeader};
use neuroformats::fs_surface::{BrainMesh, FsSurface, FsSurfaceHeader};
use neuroformats::util::{values_to_colors, vec32minmax};
use serde_json::{json, Value};
use std::io::{BufReader, Cursor, Read};

/// One loaded FreeSurfer item.
pub enum FsData {
    Surface { pos: Vec<f32>, faces: Vec<u32> },
    /// per-vertex values (curv, sulc, thickness, MGH overlay)
    Values { v: Vec<f32> },
    /// parcellation: region index per vertex (-1 = unlabelled) and the colour table
    Annot { region: Vec<i32>, names: Vec<String>, colors: Vec<[u8; 3]>, vcolors: Vec<u8> },
    /// label: vertex indices and values
    Label { idx: Vec<u32>, v: Vec<f32> },
}

pub struct FsItem {
    pub name: String,
    /// 0 = left, 1 = right, 2 = unknown
    pub hemi: u8,
    pub kind: &'static str,
    pub data: FsData,
}

fn gunzip_if(buf: &[u8]) -> Result<Vec<u8>, String> {
    if buf.len() > 2 && buf[0] == 0x1f && buf[1] == 0x8b {
        let mut out = vec![];
        flate2::read::GzDecoder::new(buf).read_to_end(&mut out).map_err(|e| format!("gzip: {e}"))?;
        Ok(out)
    } else {
        Ok(buf.to_vec())
    }
}

fn hemi_of(name: &str) -> u8 {
    let n = name.to_ascii_lowercase();
    let base = n.rsplit(['/', '\\']).next().unwrap_or(&n);
    if base.starts_with("lh.") || base.contains(".lh.") || base.contains("hemi-l") || base.starts_with("lh_") {
        0
    } else if base.starts_with("rh.") || base.contains(".rh.") || base.contains("hemi-r") || base.starts_with("rh_") {
        1
    } else {
        2
    }
}

fn nf(e: neuroformats::error::NeuroformatsError) -> String {
    format!("{e}")
}

/// Parse a FreeSurfer file from bytes; the kind is detected from the magic bytes and the name.
pub fn parse(name: &str, raw: &[u8]) -> Result<FsItem, String> {
    let lname = name.to_ascii_lowercase();
    let hemi = hemi_of(name);
    let buf = gunzip_if(raw)?;
    if buf.len() < 4 {
        return Err(format!("{name}: file too small"));
    }
    if lname.ends_with(".label") {
        return parse_label(name, hemi, &buf);
    }
    if lname.ends_with(".annot") {
        return parse_annot(name, hemi, &buf);
    }
    if lname.ends_with(".mgh") || lname.ends_with(".mgz") {
        return parse_mgh(name, hemi, &buf);
    }
    // FreeSurfer magic numbers: 0xFFFFFE triangle surface, 0xFFFFFF new curv format
    match (buf[0], buf[1], buf[2]) {
        (0xff, 0xff, 0xfe) => parse_surf(name, hemi, &buf),
        (0xff, 0xff, 0xff) => parse_curv(name, hemi, &buf),
        _ => Err(format!("{name}: not a FreeSurfer surface, curv, annot, label or MGH file")),
    }
}

fn parse_surf(name: &str, hemi: u8, buf: &[u8]) -> Result<FsItem, String> {
    let mut rd = BufReader::new(Cursor::new(buf));
    let hdr = FsSurfaceHeader::from_reader(&mut rd).map_err(nf)?;
    let mesh = FsSurface::mesh_from_reader(&mut rd, &hdr).map_err(nf)?;
    let faces: Vec<u32> = mesh.faces.iter().map(|&f| f.max(0) as u32).collect();
    let nv = mesh.vertices.len() / 3;
    if faces.iter().any(|&f| f as usize >= nv) {
        return Err(format!("{name}: face index out of range"));
    }
    Ok(FsItem { name: name.into(), hemi, kind: "surface", data: FsData::Surface { pos: mesh.vertices, faces } })
}

fn parse_curv(name: &str, hemi: u8, buf: &[u8]) -> Result<FsItem, String> {
    let hdr = FsCurvHeader::from_reader(BufReader::new(Cursor::new(buf))).map_err(nf)?;
    let v = FsCurv::curv_data_from_reader(BufReader::new(Cursor::new(buf)), &hdr).map_err(nf)?;
    Ok(FsItem { name: name.into(), hemi, kind: "values", data: FsData::Values { v } })
}

fn parse_mgh(name: &str, hemi: u8, buf: &[u8]) -> Result<FsItem, String> {
    let mut rd = BufReader::new(Cursor::new(buf));
    let hdr = FsMghHeader::from_reader(&mut rd).map_err(nf)?;
    let mut rd = BufReader::new(Cursor::new(buf));
    let data = FsMgh::data_from_reader(&mut rd, &hdr).map_err(nf)?;
    let d = hdr.dim();
    let n = d[0] * d[1] * d[2] * d[3];
    let flat: Vec<f32> = if let Some(a) = data.mri_float {
        a.iter().copied().collect()
    } else if let Some(a) = data.mri_int {
        a.iter().map(|&x| x as f32).collect()
    } else if let Some(a) = data.mri_short {
        a.iter().map(|&x| x as f32).collect()
    } else if let Some(a) = data.mri_uchar {
        a.iter().map(|&x| x as f32).collect()
    } else {
        return Err(format!("{name}: MGH file has no data"));
    };
    if flat.len() != n || d[1] * d[2] * d[3] != 1 && d[0] * d[2] * d[3] != 1 && d[0] * d[1] * d[3] != 1 {
        return Err(format!("{name}: only per-vertex MGH overlays (N×1×1) are supported here; load T1 volumes in the Data step"));
    }
    Ok(FsItem { name: name.into(), hemi, kind: "values", data: FsData::Values { v: flat } })
}

fn parse_annot(name: &str, hemi: u8, buf: &[u8]) -> Result<FsItem, String> {
    // FsAnnot only reads from a path, so read the vertex table here and hand the
    // colour table (format version 2) to neuroformats' reader.
    let be = |o: usize| -> Result<i32, String> {
        buf.get(o..o + 4).map(|b| i32::from_be_bytes([b[0], b[1], b[2], b[3]])).ok_or_else(|| format!("{name}: truncated annotation"))
    };
    let nv = be(0)?;
    if nv < 0 || nv as usize > neuroformats::max_vertices() {
        return Err(format!("{name}: bad vertex count {nv}"));
    }
    let nv = nv as usize;
    let mut idx = Vec::with_capacity(nv);
    let mut lab = Vec::with_capacity(nv);
    for k in 0..nv {
        idx.push(be(4 + 8 * k)?);
        lab.push(be(8 + 8 * k)?);
    }
    let mut o = 4 + 8 * nv;
    if be(o)? != 1 {
        return Err(format!("{name}: annotation has no colour table"));
    }
    o += 4;
    if be(o)? != -2 {
        return Err(format!("{name}: only colour-table format version 2 is supported"));
    }
    o += 8; // version, then the (repeated) entry count
    let mut rd = BufReader::new(Cursor::new(&buf[o..]));
    let colortable = FsAnnotColortable::from_reader(&mut rd).map_err(nf)?;
    let annot = FsAnnot { vertex_indices: idx, vertex_labels: lab, colortable };
    let names = annot.regions();
    let colors: Vec<[u8; 3]> = annot.colortable.regions.iter().map(|r| [r.r as u8, r.g as u8, r.b as u8]).collect();
    let unmatched = names.iter().position(|n| n == "unknown" || n == "Unknown" || n == "Medial_wall").unwrap_or(0);
    let vcolors = annot.vertex_colors(false, unmatched);
    let labels: Vec<i32> = annot.colortable.regions.iter().map(|r| r.label).collect();
    let region: Vec<i32> = annot.vertex_labels.iter().map(|l| labels.iter().position(|x| x == l).map(|p| p as i32).unwrap_or(-1)).collect();
    Ok(FsItem { name: name.into(), hemi, kind: "annot", data: FsData::Annot { region, names, colors, vcolors } })
}

fn parse_label(name: &str, hemi: u8, buf: &[u8]) -> Result<FsItem, String> {
    let txt = String::from_utf8_lossy(buf);
    let mut lines = txt.lines();
    lines.next(); // comment
    let n: usize = lines.next().and_then(|l| l.trim().parse().ok()).ok_or_else(|| format!("{name}: bad label header"))?;
    let mut idx = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    for l in lines.filter(|l| !l.trim().is_empty()) {
        let x: FsLabelVertex = l.parse().map_err(nf)?;
        idx.push(x.index.max(0) as u32);
        v.push(x.value);
    }
    if idx.len() != n {
        return Err(format!("{name}: label lists {} of {n} vertices", idx.len()));
    }
    Ok(FsItem { name: name.into(), hemi, kind: "label", data: FsData::Label { idx, v } })
}

impl FsItem {
    pub fn summary(&self, id: usize) -> Value {
        let hemi = ["lh", "rh", "?"][self.hemi as usize];
        let mut o = json!({"id": id, "name": self.name, "hemi": hemi, "kind": self.kind});
        match &self.data {
            FsData::Surface { pos, faces } => {
                o["n_vertices"] = json!(pos.len() / 3);
                o["n_faces"] = json!(faces.len() / 3);
                let m = BrainMesh { vertices: pos.clone(), faces: vec![] };
                if let Ok((x0, x1, y0, y1, z0, z1)) = m.axes_min_max_coords() {
                    o["bounds_mm"] = json!([x0, x1, y0, y1, z0, z1]);
                }
            }
            FsData::Values { v } => {
                let (lo, hi) = vec32minmax(v.iter().copied(), true);
                o["n_vertices"] = json!(v.len());
                o["range"] = json!([lo, hi]);
                let fin: Vec<f64> = v.iter().filter(|x| x.is_finite()).map(|&x| x as f64).collect();
                if !fin.is_empty() {
                    o["mean"] = json!(fin.iter().sum::<f64>() / fin.len() as f64);
                }
            }
            FsData::Annot { region, names, colors, .. } => {
                o["n_vertices"] = json!(region.len());
                let mut cnt = vec![0usize; names.len()];
                for &r in region {
                    if r >= 0 {
                        cnt[r as usize] += 1;
                    }
                }
                o["regions"] = json!(names.iter().zip(colors).zip(&cnt).map(|((n, c), k)| json!({"name": n, "color": c, "n": k})).collect::<Vec<_>>());
            }
            FsData::Label { idx, v } => {
                o["n_vertices"] = json!(idx.len());
                let (lo, hi) = vec32minmax(v.iter().copied(), true);
                o["range"] = json!([lo, hi]);
            }
        }
        o
    }

    /// Per-vertex RGB colours (neuroformats colour maps): annotation colours, or
    /// viridis between the robust 2nd–98th percentiles of the values.
    pub fn colors(&self, lo: Option<f32>, hi: Option<f32>) -> Vec<u8> {
        match &self.data {
            FsData::Annot { vcolors, .. } => vcolors.clone(),
            FsData::Values { v } => {
                let (a, b) = robust_range(v);
                values_to_colors(v, lo.unwrap_or(a), hi.unwrap_or(b))
            }
            FsData::Label { v, .. } => {
                let (a, b) = vec32minmax(v.iter().copied(), true);
                values_to_colors(v, lo.unwrap_or(a), hi.unwrap_or(if b > a { b } else { a + 1.0 }))
            }
            FsData::Surface { pos, .. } => vec![200; pos.len()],
        }
    }
}

fn robust_range(v: &[f32]) -> (f32, f32) {
    let mut s: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return (0.0, 1.0);
    }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| s[((s.len() - 1) as f64 * p).round() as usize];
    let (a, b) = (q(0.02), q(0.98));
    if b > a {
        (a, b)
    } else {
        (s[0], s[s.len() - 1].max(s[0] + 1e-6))
    }
}

/// Write a triangle mesh (mm) with optional RGB vertex colours as glTF (embedded
/// buffers), PLY or OBJ text through neuroformats' `BrainMesh` exporters.
pub fn export_mesh(fmt: &str, pos: &[f32], faces: &[u32], colors: Option<&[u8]>) -> Result<String, String> {
    let m = BrainMesh { vertices: pos.to_vec(), faces: faces.iter().map(|&f| f as i32).collect() };
    let nv = pos.len() / 3;
    let col = colors.filter(|c| c.len() == nv * 3);
    match fmt {
        "gltf" => Ok(m.to_gltf(col)),
        "ply" => Ok(m.to_ply(col)),
        "obj" => Ok(m.to_obj()),
        _ => Err(format!("unknown mesh format {fmt}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn surf_bytes() -> Vec<u8> {
        // a tetrahedron in FreeSurfer triangle-surface format
        let mut b = vec![0xff, 0xff, 0xfe];
        b.extend_from_slice(b"created by test\n\n");
        b.extend_from_slice(&4i32.to_be_bytes());
        b.extend_from_slice(&4i32.to_be_bytes());
        for p in [[0f32, 0., 0.], [10., 0., 0.], [0., 10., 0.], [0., 0., 10.]] {
            for x in p {
                b.extend_from_slice(&x.to_be_bytes());
            }
        }
        for f in [[0i32, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
            for x in f {
                b.extend_from_slice(&x.to_be_bytes());
            }
        }
        b
    }

    #[test]
    fn surface_curv_annot_label_roundtrip() {
        let s = parse("lh.white", &surf_bytes()).unwrap();
        assert_eq!(s.hemi, 0);
        match &s.data {
            FsData::Surface { pos, faces } => {
                assert_eq!(pos.len(), 12);
                assert_eq!(faces, &vec![0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]);
                assert_eq!(pos[3], 10.0);
            }
            _ => panic!(),
        }
        // curv
        let mut c = vec![0xff, 0xff, 0xff];
        c.extend_from_slice(&4i32.to_be_bytes());
        c.extend_from_slice(&4i32.to_be_bytes());
        c.extend_from_slice(&1i32.to_be_bytes());
        for x in [-0.5f32, 0.0, 0.25, 1.0] {
            c.extend_from_slice(&x.to_be_bytes());
        }
        let cv = parse("rh.curv", &c).unwrap();
        assert_eq!(cv.hemi, 1);
        match &cv.data {
            FsData::Values { v } => assert_eq!(v, &vec![-0.5, 0.0, 0.25, 1.0]),
            _ => panic!(),
        }
        assert_eq!(cv.colors(Some(-0.5), Some(1.0)).len(), 12);
        // annot with two regions
        let mut a = vec![];
        a.extend_from_slice(&4i32.to_be_bytes());
        let lab = |r: i32, g: i32, b: i32| r + g * 256 + b * 65536;
        for (i, l) in [lab(10, 20, 30), lab(10, 20, 30), lab(200, 100, 50), 0].iter().enumerate() {
            a.extend_from_slice(&(i as i32).to_be_bytes());
            a.extend_from_slice(&l.to_be_bytes());
        }
        a.extend_from_slice(&1i32.to_be_bytes());
        a.extend_from_slice(&(-2i32).to_be_bytes());
        a.extend_from_slice(&2i32.to_be_bytes());
        let fname = b"ctab.txt\0";
        a.extend_from_slice(&(fname.len() as i32).to_be_bytes());
        a.extend_from_slice(fname);
        a.extend_from_slice(&2i32.to_be_bytes());
        for (id, nm, c) in [(0, &b"precentral\0"[..], [10, 20, 30]), (1, &b"insula\0"[..], [200, 100, 50])] {
            a.extend_from_slice(&(id as i32).to_be_bytes());
            a.extend_from_slice(&(nm.len() as i32).to_be_bytes());
            a.extend_from_slice(nm);
            for x in c {
                a.extend_from_slice(&(x as i32).to_be_bytes());
            }
            a.extend_from_slice(&0i32.to_be_bytes());
        }
        let an = parse("lh.aparc.annot", &a).unwrap();
        match &an.data {
            FsData::Annot { region, names, colors, vcolors } => {
                assert_eq!(names, &vec!["precentral".to_string(), "insula".to_string()]);
                assert_eq!(region, &vec![0, 0, 1, -1]);
                assert_eq!(colors[1], [200, 100, 50]);
                assert_eq!(&vcolors[6..9], &[200, 100, 50]);
            }
            _ => panic!(),
        }
        // label
        let l = parse("lh.BA1.label", b"#!ascii label\n2\n1 0.0 1.0 2.0 0.5\n3 1.0 1.0 1.0 0.25\n").unwrap();
        match &l.data {
            FsData::Label { idx, v } => {
                assert_eq!(idx, &vec![1, 3]);
                assert_eq!(v, &vec![0.5, 0.25]);
            }
            _ => panic!(),
        }
        // mesh export through neuroformats
        let FsData::Surface { pos, faces } = &s.data else { panic!() };
        assert!(export_mesh("obj", pos, faces, None).unwrap().contains("f 1 3 2"));
        assert!(export_mesh("ply", pos, faces, Some(&[255u8; 12])).unwrap().contains("element vertex 4"));
        assert!(export_mesh("gltf", pos, faces, None).unwrap().contains("\"asset\""));
    }
}

#[cfg(test)]
mod real_files {
    /// FreeSurfer files of the MNE "sample" subject, when present (FX_FS_SUBJECT=<subjects/sample>).
    #[test]
    fn sample_subject() {
        let Ok(dir) = std::env::var("FX_FS_SUBJECT") else { return };
        let rd = |p: &str| std::fs::read(format!("{dir}/{p}")).unwrap();
        let s = super::parse("lh.white", &rd("surf/lh.white")).unwrap();
        let a = super::parse("lh.aparc.annot", &rd("label/lh.aparc.annot")).unwrap();
        let c = super::parse("lh.curv", &rd("surf/lh.curv")).unwrap();
        let l = super::parse("lh.V1.label", &rd("label/lh.V1.label")).unwrap();
        let (ss, sa, sc, sl) = (s.summary(0), a.summary(1), c.summary(2), l.summary(3));
        println!("{ss}\n{}\n{sc}\n{sl}", sa["regions"].as_array().unwrap().len());
        assert_eq!(ss["n_vertices"], sa["n_vertices"]);
        assert_eq!(ss["n_vertices"], sc["n_vertices"]);
        // compare with neuroformats' own path-based readers
        let nf_annot = neuroformats::read_annot(format!("{dir}/label/lh.aparc.annot").as_str()).unwrap();
        let super::FsData::Annot { vcolors, names, .. } = &a.data else { panic!() };
        assert_eq!(vcolors.len(), nf_annot.vertex_labels.len() * 3);
        assert_eq!(names, &nf_annot.regions());
        let nf_surf = neuroformats::read_surf(format!("{dir}/surf/lh.white").as_str()).unwrap();
        let super::FsData::Surface { pos, .. } = &s.data else { panic!() };
        assert_eq!(pos, &nf_surf.mesh.vertices);
        let nf_curv = neuroformats::read_curv(format!("{dir}/surf/lh.curv").as_str()).unwrap();
        let super::FsData::Values { v } = &c.data else { panic!() };
        assert_eq!(v, &nf_curv.data);
    }
}
