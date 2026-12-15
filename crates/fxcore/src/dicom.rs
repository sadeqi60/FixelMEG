//! DICOM MRI reader: parses a set of DICOM files (one slice per file, or
//! enhanced multi-frame objects), groups them by series, sorts slices along
//! the slice normal and assembles a 3-D volume with a voxel -> RAS affine,
//! ready for the same conform/brainchop path as NIfTI input.
//!
//! Supported transfer syntaxes: implicit VR little endian, explicit VR
//! little/big endian, deflated explicit VR little endian, RLE lossless and
//! JPEG lossless (process 14, selection value 1, the common lossless MR
//! syntax). Lossy JPEG / JPEG 2000 / JPEG-LS pixel data is rejected with a
//! message asking for an uncompressed export.

use crate::nifti::Volume;
use flate2::read::DeflateDecoder;
use std::collections::BTreeMap;
use std::io::Read;

type Tag = (u16, u16);

#[derive(Clone, Debug, Default)]
pub struct DataSet {
    pub el: BTreeMap<Tag, Elem>,
}

#[derive(Clone, Debug)]
pub enum Elem {
    Bytes(Vec<u8>),
    Seq(Vec<DataSet>),
    /// encapsulated (compressed) pixel data fragments
    Frags(Vec<Vec<u8>>),
}

const PIXEL: Tag = (0x7fe0, 0x0010);
const ITEM: Tag = (0xfffe, 0xe000);
const ITEM_END: Tag = (0xfffe, 0xe00d);
const SEQ_END: Tag = (0xfffe, 0xe0dd);

/// Tags known to be sequences (needed for implicit VR with defined lengths).
fn is_seq_tag(t: Tag) -> bool {
    matches!(t, (0x5200, 0x9229) | (0x5200, 0x9230) | (0x0020, 0x9113) | (0x0020, 0x9116) | (0x0028, 0x9110) | (0x0028, 0x9145) | (0x0020, 0x9111) | (0x0008, 0x1140) | (0x0008, 0x1115))
}

struct P<'a> {
    b: &'a [u8],
    p: usize,
    explicit: bool,
    le: bool,
}

impl<'a> P<'a> {
    fn u16(&self, p: usize) -> u16 {
        if self.le { u16::from_le_bytes([self.b[p], self.b[p + 1]]) } else { u16::from_be_bytes([self.b[p], self.b[p + 1]]) }
    }
    fn u32(&self, p: usize) -> u32 {
        let a = [self.b[p], self.b[p + 1], self.b[p + 2], self.b[p + 3]];
        if self.le { u32::from_le_bytes(a) } else { u32::from_be_bytes(a) }
    }
    fn ok(&self, n: usize) -> bool {
        self.p + n <= self.b.len()
    }
    /// Read one element header: (tag, vr, length)
    fn header(&mut self) -> Option<(Tag, [u8; 2], u32)> {
        if !self.ok(8) {
            return None;
        }
        let g = self.u16(self.p);
        let e = self.u16(self.p + 2);
        let tag = (g, e);
        if g == 0xfffe {
            let len = self.u32(self.p + 4);
            self.p += 8;
            return Some((tag, *b"  ", len));
        }
        if self.explicit {
            let vr = [self.b[self.p + 4], self.b[self.p + 5]];
            if matches!(&vr, b"OB" | b"OW" | b"OF" | b"SQ" | b"UT" | b"UN" | b"OD" | b"OL" | b"UC" | b"UR" | b"OV" | b"SV" | b"UV") {
                if !self.ok(12) {
                    return None;
                }
                let len = self.u32(self.p + 8);
                self.p += 12;
                Some((tag, vr, len))
            } else {
                let len = self.u16(self.p + 6) as u32;
                self.p += 8;
                Some((tag, vr, len))
            }
        } else {
            let len = self.u32(self.p + 4);
            self.p += 8;
            Some((tag, *b"  ", len))
        }
    }

    fn dataset(&mut self, end: usize, depth: usize) -> Result<DataSet, String> {
        let mut ds = DataSet::default();
        if depth > 12 {
            return Err("DICOM nesting too deep".into());
        }
        while self.p < end {
            let (tag, vr, len) = match self.header() {
                Some(h) => h,
                None => break,
            };
            if tag == ITEM_END || tag == SEQ_END {
                break;
            }
            let undefined = len == 0xffff_ffff;
            if tag == PIXEL && undefined {
                // encapsulated pixel data: offset table item, then fragments
                let mut frags = vec![];
                let mut first = true;
                while let Some((t, _, l)) = self.header() {
                    if t == SEQ_END {
                        break;
                    }
                    let l = l as usize;
                    if !self.ok(l) {
                        return Err("truncated pixel data".into());
                    }
                    if !first {
                        frags.push(self.b[self.p..self.p + l].to_vec());
                    }
                    first = false;
                    self.p += l;
                }
                ds.el.insert(tag, Elem::Frags(frags));
                continue;
            }
            if &vr == b"SQ" || undefined || (!self.explicit && is_seq_tag(tag)) {
                let send = if undefined { self.b.len() } else { (self.p + len as usize).min(self.b.len()) };
                let mut items = vec![];
                while self.p < send {
                    let (t, _, l) = match self.header() {
                        Some(h) => h,
                        None => break,
                    };
                    if t == SEQ_END {
                        break;
                    }
                    if t != ITEM {
                        return Err(format!("bad sequence item in ({:04x},{:04x})", tag.0, tag.1));
                    }
                    let iend = if l == 0xffff_ffff { self.b.len() } else { (self.p + l as usize).min(self.b.len()) };
                    items.push(self.dataset(iend, depth + 1)?);
                    if l != 0xffff_ffff {
                        self.p = iend;
                    }
                }
                if !undefined {
                    self.p = send;
                }
                ds.el.insert(tag, Elem::Seq(items));
                continue;
            }
            let l = len as usize;
            if !self.ok(l) {
                if tag == PIXEL {
                    return Err("truncated pixel data".into());
                }
                break;
            }
            ds.el.insert(tag, Elem::Bytes(self.b[self.p..self.p + l].to_vec()));
            self.p += l;
        }
        Ok(ds)
    }
}

impl DataSet {
    pub fn bytes(&self, t: Tag) -> Option<&[u8]> {
        match self.el.get(&t)? {
            Elem::Bytes(b) => Some(b),
            _ => None,
        }
    }
    pub fn str(&self, t: Tag) -> Option<String> {
        self.bytes(t).map(|b| String::from_utf8_lossy(b).trim_matches(|c: char| c == '\0' || c.is_whitespace()).to_string())
    }
    pub fn nums(&self, t: Tag) -> Option<Vec<f64>> {
        let s = self.str(t)?;
        let v: Vec<f64> = s.split('\\').filter_map(|x| x.trim().parse().ok()).collect();
        if v.is_empty() { None } else { Some(v) }
    }
    pub fn us(&self, t: Tag, le: bool) -> Option<u16> {
        let b = self.bytes(t)?;
        if b.len() < 2 {
            return None;
        }
        Some(if le { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) })
    }
    pub fn seq(&self, t: Tag) -> Option<&Vec<DataSet>> {
        match self.el.get(&t)? {
            Elem::Seq(s) => Some(s),
            _ => None,
        }
    }
}

/// One decoded 2-D frame with its geometry.
#[derive(Clone, Debug)]
pub struct Frame {
    pub series: String,
    pub desc: String,
    pub modality: String,
    pub instance: i64,
    pub rows: usize,
    pub cols: usize,
    pub ipp: [f64; 3],
    pub iop: [f64; 6],
    pub spacing: [f64; 2],
    pub thickness: f64,
    pub pixels: Vec<f32>,
}

/// Parse a DICOM file into frames (several for enhanced multi-frame objects).
pub fn read_frames(buf: &[u8]) -> Result<Vec<Frame>, String> {
    let mut p0 = 0;
    if buf.len() > 132 && &buf[128..132] == b"DICM" {
        p0 = 132;
    }
    // file meta (always explicit VR little endian)
    let mut ts = String::from("1.2.840.10008.1.2.1");
    let mut p = P { b: buf, p: p0, explicit: true, le: true };
    if p0 == 132 {
        while p.ok(8) && p.u16(p.p) == 0x0002 {
            let (tag, _, len) = p.header().ok_or("bad meta header")?;
            let l = len as usize;
            if tag == (0x0002, 0x0010) && p.ok(l) {
                ts = String::from_utf8_lossy(&buf[p.p..p.p + l]).trim_matches(|c: char| c == '\0' || c == ' ').to_string();
            }
            p.p += l;
        }
    } else {
        // raw dataset without preamble: guess explicit VR from the bytes
        let vr = &buf.get(4..6).unwrap_or(b"  ");
        if !(vr[0].is_ascii_uppercase() && vr[1].is_ascii_uppercase()) {
            ts = "1.2.840.10008.1.2".into();
        }
    }
    let start = p.p;
    let inflated;
    let (body, explicit, le) = match ts.as_str() {
        "1.2.840.10008.1.2" => (buf, false, true),
        "1.2.840.10008.1.2.2" => (buf, true, false),
        "1.2.840.10008.1.2.1.99" => {
            let mut d = DeflateDecoder::new(&buf[start..]);
            let mut v = Vec::new();
            d.read_to_end(&mut v).map_err(|e| format!("deflate: {e}"))?;
            inflated = v;
            (&inflated[..], true, true)
        }
        _ => (buf, true, true),
    };
    let mut pp = P { b: body, p: if body.as_ptr() == buf.as_ptr() { start } else { 0 }, explicit, le };
    let ds = pp.dataset(body.len(), 0)?;
    decode(&ds, &ts, le)
}

fn geometry(ds: &DataSet, shared: Option<&DataSet>, frame: Option<&DataSet>) -> ([f64; 3], [f64; 6], [f64; 2], f64) {
    let pick = |seq: Tag, tag: Tag| -> Option<Vec<f64>> {
        frame.and_then(|f| f.seq(seq)).and_then(|s| s.first()).and_then(|i| i.nums(tag)).or_else(|| shared.and_then(|f| f.seq(seq)).and_then(|s| s.first()).and_then(|i| i.nums(tag)))
    };
    let ipp = pick((0x0020, 0x9113), (0x0020, 0x0032)).or_else(|| ds.nums((0x0020, 0x0032))).unwrap_or(vec![0.0; 3]);
    let iop = pick((0x0020, 0x9116), (0x0020, 0x0037)).or_else(|| ds.nums((0x0020, 0x0037))).unwrap_or(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let ps = pick((0x0028, 0x9110), (0x0028, 0x0030)).or_else(|| ds.nums((0x0028, 0x0030))).unwrap_or(vec![1.0, 1.0]);
    let th = pick((0x0028, 0x9110), (0x0018, 0x0050)).or_else(|| ds.nums((0x0018, 0x0050))).map(|v| v[0]).unwrap_or(1.0);
    let g = |v: &Vec<f64>, i: usize, d: f64| v.get(i).copied().unwrap_or(d);
    ([g(&ipp, 0, 0.0), g(&ipp, 1, 0.0), g(&ipp, 2, 0.0)], [g(&iop, 0, 1.0), g(&iop, 1, 0.0), g(&iop, 2, 0.0), g(&iop, 3, 0.0), g(&iop, 4, 1.0), g(&iop, 5, 0.0)], [g(&ps, 0, 1.0), g(&ps, 1, 1.0)], th)
}

fn decode(ds: &DataSet, ts: &str, le: bool) -> Result<Vec<Frame>, String> {
    let rows = ds.us((0x0028, 0x0010), le).ok_or("not an image (no Rows)")? as usize;
    let cols = ds.us((0x0028, 0x0011), le).ok_or("not an image (no Columns)")? as usize;
    let bits = ds.us((0x0028, 0x0100), le).unwrap_or(16) as usize;
    let signed = ds.us((0x0028, 0x0103), le).unwrap_or(0) == 1;
    let spp = ds.us((0x0028, 0x0002), le).unwrap_or(1) as usize;
    if spp != 1 {
        return Err("colour DICOM images are not supported (expected a greyscale MRI)".into());
    }
    let nframes = ds.str((0x0028, 0x0008)).and_then(|s| s.parse::<usize>().ok()).unwrap_or(1).max(1);
    let shared = ds.seq((0x5200, 0x9229)).and_then(|s| s.first());
    let per_frame = ds.seq((0x5200, 0x9230));
    let rescale = |f: Option<&DataSet>| -> (f64, f64) {
        let g = |seq_owner: Option<&DataSet>| seq_owner.and_then(|x| x.seq((0x0028, 0x9145))).and_then(|s| s.first()).map(|i| (i.nums((0x0028, 0x1053)).map(|v| v[0]), i.nums((0x0028, 0x1052)).map(|v| v[0])));
        let (s, i) = g(f).or_else(|| g(shared)).unwrap_or((None, None));
        (s.or_else(|| ds.nums((0x0028, 0x1053)).map(|v| v[0])).unwrap_or(1.0), i.or_else(|| ds.nums((0x0028, 0x1052)).map(|v| v[0])).unwrap_or(0.0))
    };
    let npx = rows * cols;
    let bpp = bits.div_ceil(8);
    let frame_bytes: Vec<Vec<u8>> = match ds.el.get(&PIXEL) {
        Some(Elem::Bytes(b)) => (0..nframes).map(|f| b.get(f * npx * bpp..(f + 1) * npx * bpp).map(|x| x.to_vec()).ok_or("pixel data shorter than expected")).collect::<Result<_, _>>()?,
        Some(Elem::Frags(fr)) => {
            let dec: Box<dyn Fn(&[u8]) -> Result<Vec<u8>, String>> = match ts {
                "1.2.840.10008.1.2.5" => Box::new(|d: &[u8]| rle_decode(d, npx, bpp)),
                "1.2.840.10008.1.2.4.70" | "1.2.840.10008.1.2.4.57" => Box::new(|d: &[u8]| jpeg_lossless(d).map(|(v, _)| v.iter().flat_map(|x| x.to_le_bytes()).take(npx * 2).collect())),
                _ => return Err(format!("compressed DICOM transfer syntax {ts} is not supported; export the series uncompressed (e.g. dcmdjpeg or dcm2niix) or as NIfTI")),
            };
            let bpp_out = if ts.starts_with("1.2.840.10008.1.2.4") { 2 } else { bpp };
            // one fragment per frame is typical; otherwise concatenate fragments
            let chunks: Vec<Vec<u8>> = if fr.len() == nframes { fr.clone() } else if nframes == 1 { vec![fr.concat()] } else { return Err("multi-fragment multi-frame compressed DICOM is not supported".into()) };
            let mut out = vec![];
            for c in chunks {
                let mut v = dec(&c)?;
                if ts.starts_with("1.2.840.10008.1.2.4") && bpp == 1 {
                    v = v.chunks(2).map(|x| x[0]).collect();
                }
                let _ = bpp_out;
                out.push(v);
            }
            out
        }
        _ => return Err("no pixel data".into()),
    };
    let series = ds.str((0x0020, 0x000e)).unwrap_or_default();
    let desc = ds.str((0x0008, 0x103e)).unwrap_or_default();
    let modality = ds.str((0x0008, 0x0060)).unwrap_or_default();
    let inst = ds.str((0x0020, 0x0013)).and_then(|s| s.parse().ok()).unwrap_or(0);
    let mut frames = vec![];
    for (f, b) in frame_bytes.iter().enumerate() {
        let fds = per_frame.and_then(|p| p.get(f));
        let (ipp, iop, spacing, thickness) = geometry(ds, shared, fds);
        let (slope, inter) = rescale(fds);
        let px: Vec<f32> = (0..npx)
            .map(|i| {
                let raw = match bpp {
                    1 => if signed { b[i] as i8 as f64 } else { b[i] as f64 },
                    2 => {
                        let u = if le { u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) } else { u16::from_be_bytes([b[2 * i], b[2 * i + 1]]) };
                        if signed { u as i16 as f64 } else { u as f64 }
                    }
                    _ => {
                        let a = [b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]];
                        let u = if le { u32::from_le_bytes(a) } else { u32::from_be_bytes(a) };
                        if signed { u as i32 as f64 } else { u as f64 }
                    }
                };
                (raw * slope + inter) as f32
            })
            .collect();
        frames.push(Frame { series: series.clone(), desc: desc.clone(), modality: modality.clone(), instance: inst * 10000 + f as i64, rows, cols, ipp, iop, spacing, thickness, pixels: px });
    }
    Ok(frames)
}

/// DICOM RLE lossless (PS3.5 Annex G).
fn rle_decode(d: &[u8], npx: usize, bpp: usize) -> Result<Vec<u8>, String> {
    if d.len() < 64 {
        return Err("bad RLE header".into());
    }
    let u = |p: usize| u32::from_le_bytes([d[p], d[p + 1], d[p + 2], d[p + 3]]) as usize;
    let nseg = u(0);
    if nseg != bpp {
        return Err("unsupported RLE segment layout".into());
    }
    let mut out = vec![0u8; npx * bpp];
    for s in 0..nseg {
        let start = u(4 + 4 * s);
        let end = if s + 1 < nseg { u(8 + 4 * s) } else { d.len() };
        let seg = &d[start.min(d.len())..end.min(d.len())];
        let mut plane = Vec::with_capacity(npx);
        let mut i = 0;
        while i < seg.len() && plane.len() < npx {
            let n = seg[i] as i8;
            i += 1;
            if n >= 0 {
                let k = n as usize + 1;
                plane.extend_from_slice(&seg[i..(i + k).min(seg.len())]);
                i += k;
            } else if n != -128 {
                let k = (1 - n as i32) as usize;
                if i < seg.len() {
                    plane.extend(std::iter::repeat_n(seg[i], k));
                }
                i += 1;
            }
        }
        // segment 0 holds the most significant byte; output little endian
        let byte = bpp - 1 - s;
        for (k, v) in plane.iter().take(npx).enumerate() {
            out[k * bpp + byte] = *v;
        }
    }
    Ok(out)
}

/// Minimal lossless JPEG (ITU T.81 process 14, Huffman, one component) decoder.
/// Returns samples and the precision.
pub fn jpeg_lossless(d: &[u8]) -> Result<(Vec<u16>, u8), String> {
    let mut p = 0;
    let mut tables: [Option<(Vec<u8>, Vec<u8>)>; 4] = Default::default();
    let (mut w, mut h, mut prec) = (0usize, 0usize, 8u8);
    let mut restart = 0usize;
    let be16 = |p: usize| ((d[p] as usize) << 8) | d[p + 1] as usize;
    while p + 4 <= d.len() {
        if d[p] != 0xff {
            p += 1;
            continue;
        }
        let m = d[p + 1];
        p += 2;
        if m == 0xd8 || m == 0x01 || (0xd0..=0xd7).contains(&m) {
            continue;
        }
        let len = be16(p);
        let seg = &d[p + 2..(p + len).min(d.len())];
        match m {
            0xc3 => {
                prec = seg[0];
                h = ((seg[1] as usize) << 8) | seg[2] as usize;
                w = ((seg[3] as usize) << 8) | seg[4] as usize;
                if seg[5] != 1 {
                    return Err("multi-component lossless JPEG is not supported".into());
                }
            }
            0xc4 => {
                let mut q = 0;
                while q < seg.len() {
                    let id = (seg[q] & 0x0f) as usize;
                    let counts = seg[q + 1..q + 17].to_vec();
                    let n: usize = counts.iter().map(|&c| c as usize).sum();
                    let syms = seg[q + 17..q + 17 + n].to_vec();
                    tables[id.min(3)] = Some((counts, syms));
                    q += 17 + n;
                }
            }
            0xdd => restart = ((seg[0] as usize) << 8) | seg[1] as usize,
            0xda => {
                let td = (seg[2] >> 4) as usize;
                let pred = seg[1 + 2 * seg[0] as usize];
                let pt = seg[3 + 2 * seg[0] as usize] & 0x0f;
                let (counts, syms) = tables[td.min(3)].clone().ok_or("missing Huffman table")?;
                // canonical code table: (code, length) -> symbol
                let mut lut: Vec<(u32, u8, u8)> = vec![];
                let mut code = 0u32;
                let mut k = 0;
                for (l, &c) in counts.iter().enumerate() {
                    for _ in 0..c {
                        lut.push((code, l as u8 + 1, syms[k]));
                        code += 1;
                        k += 1;
                    }
                    code <<= 1;
                }
                let mut pos = p + len;
                let mut bitbuf = 0u64;
                let mut nbits = 0u32;
                let mut out = vec![0u16; w * h];
                let next_bit = |pos: &mut usize, bitbuf: &mut u64, nbits: &mut u32| -> u32 {
                    if *nbits == 0 {
                        let mut byte = 0u8;
                        if *pos < d.len() {
                            byte = d[*pos];
                            *pos += 1;
                            if byte == 0xff && *pos < d.len() && d[*pos] == 0 {
                                *pos += 1;
                            }
                        }
                        *bitbuf = byte as u64;
                        *nbits = 8;
                    }
                    *nbits -= 1;
                    ((*bitbuf >> *nbits) & 1) as u32
                };
                let mut since_rst = 0;
                for y in 0..h {
                    for x in 0..w {
                        if restart > 0 && since_rst == restart {
                            // skip to the RST marker
                            nbits = 0;
                            while pos + 1 < d.len() && !(d[pos] == 0xff && (0xd0..=0xd7).contains(&d[pos + 1])) {
                                pos += 1;
                            }
                            pos += 2;
                            since_rst = 0;
                        }
                        let first_of_restart = restart > 0 && since_rst == 0 && (y, x) != (0, 0);
                        since_rst += 1;
                        // decode Huffman symbol
                        let (mut c, mut l) = (0u32, 0u8);
                        let ssss = loop {
                            c = (c << 1) | next_bit(&mut pos, &mut bitbuf, &mut nbits);
                            l += 1;
                            if let Some(e) = lut.iter().find(|e| e.1 == l && e.0 == c) {
                                break e.2;
                            }
                            if l > 16 {
                                return Err("corrupt lossless JPEG".into());
                            }
                        };
                        let diff: i32 = match ssss {
                            0 => 0,
                            16 => 32768,
                            s => {
                                let mut v = 0i32;
                                for _ in 0..s {
                                    v = (v << 1) | next_bit(&mut pos, &mut bitbuf, &mut nbits) as i32;
                                }
                                if v < (1 << (s - 1)) { v - (1 << s) + 1 } else { v }
                            }
                        };
                        let init = 1i32 << (prec - pt - 1);
                        let ra = if x > 0 { out[y * w + x - 1] as i32 } else { 0 };
                        let rb = if y > 0 { out[(y - 1) * w + x] as i32 } else { 0 };
                        let rc = if x > 0 && y > 0 { out[(y - 1) * w + x - 1] as i32 } else { 0 };
                        let px = if (y == 0 && x == 0) || first_of_restart {
                            init
                        } else if y == 0 {
                            ra
                        } else if x == 0 {
                            rb
                        } else {
                            match pred {
                                1 => ra,
                                2 => rb,
                                3 => rc,
                                4 => ra + rb - rc,
                                5 => ra + ((rb - rc) >> 1),
                                6 => rb + ((ra - rc) >> 1),
                                7 => (ra + rb) / 2,
                                _ => ra,
                            }
                        };
                        out[y * w + x] = ((px + diff) & 0xffff) as u16;
                    }
                }
                return Ok((out, prec));
            }
            _ => {}
        }
        p += len;
    }
    Err("no lossless JPEG scan found".into())
}

/// A series summary for the UI.
#[derive(Clone, Debug, serde::Serialize)]
pub struct SeriesInfo {
    pub uid: String,
    pub description: String,
    pub modality: String,
    pub n_slices: usize,
    pub rows: usize,
    pub cols: usize,
}

/// Collects frames from many files and assembles volumes per series.
#[derive(Default)]
pub struct DicomSet {
    pub frames: Vec<Frame>,
    pub errors: Vec<String>,
}

impl DicomSet {
    pub fn add(&mut self, name: &str, buf: &[u8]) {
        match read_frames(buf) {
            Ok(f) => self.frames.extend(f),
            Err(e) => {
                if self.errors.len() < 20 {
                    self.errors.push(format!("{name}: {e}"));
                }
            }
        }
    }
    pub fn series(&self) -> Vec<SeriesInfo> {
        let mut m: BTreeMap<String, SeriesInfo> = BTreeMap::new();
        for f in &self.frames {
            let s = m.entry(f.series.clone()).or_insert(SeriesInfo { uid: f.series.clone(), description: f.desc.clone(), modality: f.modality.clone(), n_slices: 0, rows: f.rows, cols: f.cols });
            s.n_slices += 1;
        }
        let mut v: Vec<SeriesInfo> = m.into_values().collect();
        v.sort_by(|a, b| b.n_slices.cmp(&a.n_slices));
        v
    }
    /// Pick the most likely T1 series: prefer T1/MPRAGE/SPGR descriptions, then the largest.
    pub fn best_series(&self) -> Option<String> {
        let s = self.series();
        let t1 = |d: &str| {
            let d = d.to_ascii_lowercase();
            d.contains("t1") || d.contains("mprage") || d.contains("mp-rage") || d.contains("spgr") || d.contains("bravo") || d.contains("tfl")
        };
        s.iter().filter(|x| x.n_slices >= 20).find(|x| t1(&x.description)).or_else(|| s.first()).map(|x| x.uid.clone())
    }

    pub fn volume(&self, uid: &str) -> Result<Volume, String> {
        let mut fr: Vec<&Frame> = self.frames.iter().filter(|f| f.series == uid).collect();
        if fr.len() < 2 {
            return Err("a DICOM series needs at least 2 slices to form a volume".into());
        }
        let (rows, cols) = (fr[0].rows, fr[0].cols);
        fr.retain(|f| f.rows == rows && f.cols == cols);
        let o = fr[0].iop;
        let rd = [o[0], o[1], o[2]];
        let cd = [o[3], o[4], o[5]];
        let n = crate::geom::normalize(crate::geom::cross(rd, cd));
        let pos = |f: &Frame| crate::geom::dot(f.ipp, n);
        fr.sort_by(|a, b| pos(a).partial_cmp(&pos(b)).unwrap().then(a.instance.cmp(&b.instance)));
        fr.dedup_by(|a, b| (pos(a) - pos(b)).abs() < 1e-4);
        let nz = fr.len();
        if nz < 2 {
            return Err("all slices of the series share one position".into());
        }
        let step = crate::geom::scale(crate::geom::sub(fr[nz - 1].ipp, fr[0].ipp), 1.0 / (nz - 1) as f64);
        let dz = crate::geom::norm(step);
        let (sr, sc) = (fr[0].spacing[0], fr[0].spacing[1]);
        let p0 = fr[0].ipp;
        // LPS affine; i = column index (along row direction), j = row index
        let lps = [
            [rd[0] * sc, cd[0] * sr, step[0], p0[0]],
            [rd[1] * sc, cd[1] * sr, step[1], p0[1]],
            [rd[2] * sc, cd[2] * sr, step[2], p0[2]],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let mut ras = lps;
        for c in 0..4 {
            ras[0][c] = -lps[0][c];
            ras[1][c] = -lps[1][c];
        }
        let mut data = Vec::with_capacity(rows * cols * nz);
        for f in &fr {
            data.extend_from_slice(&f.pixels);
        }
        Ok(Volume { dims: [cols, rows, nz], pixdim: [sc, sr, dz], affine: ras, data })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn el(g: u16, e: u16, vr: &[u8; 2], v: &[u8]) -> Vec<u8> {
        let mut o = vec![];
        o.extend_from_slice(&g.to_le_bytes());
        o.extend_from_slice(&e.to_le_bytes());
        o.extend_from_slice(vr);
        if matches!(vr, b"OB" | b"OW" | b"SQ" | b"UN") {
            o.extend_from_slice(&[0, 0]);
            o.extend_from_slice(&(v.len() as u32).to_le_bytes());
        } else {
            o.extend_from_slice(&(v.len() as u16).to_le_bytes());
        }
        o.extend_from_slice(v);
        o
    }
    fn slice(z: f64, val: u16) -> Vec<u8> {
        let mut f = vec![0u8; 128];
        f.extend_from_slice(b"DICM");
        f.extend(el(0x0002, 0x0010, b"UI", b"1.2.840.10008.1.2.1\0"));
        f.extend(el(0x0008, 0x0060, b"CS", b"MR"));
        f.extend(el(0x0008, 0x103e, b"LO", b"T1 MPRAGE "));
        f.extend(el(0x0020, 0x000e, b"UI", b"1.2.3.4\0"));
        f.extend(el(0x0020, 0x0032, b"DS", format!("-10\\-20\\{z:.1}").as_bytes()));
        f.extend(el(0x0020, 0x0037, b"DS", b"1\\0\\0\\0\\1\\0 "));
        f.extend(el(0x0028, 0x0010, b"US", &4u16.to_le_bytes()));
        f.extend(el(0x0028, 0x0011, b"US", &3u16.to_le_bytes()));
        f.extend(el(0x0028, 0x0030, b"DS", b"2\\1 "));
        f.extend(el(0x0028, 0x0100, b"US", &16u16.to_le_bytes()));
        let px: Vec<u8> = (0..12u16).flat_map(|i| (val + i).to_le_bytes()).collect();
        f.extend(el(0x7fe0, 0x0010, b"OW", &px));
        f
    }
    #[test]
    fn assembles_series() {
        let mut s = DicomSet::default();
        s.add("b", &slice(3.0, 100));
        s.add("a", &slice(1.0, 0));
        s.add("c", &slice(5.0, 200));
        assert_eq!(s.series()[0].n_slices, 3);
        let v = s.volume(&s.best_series().unwrap()).unwrap();
        assert_eq!(v.dims, [3, 4, 3]);
        assert_eq!(v.pixdim, [1.0, 2.0, 2.0]);
        assert_eq!(v.data[12], 100.0); // sorted by z
        // LPS (-10,-20) -> RAS (10, 20)
        assert_eq!(v.affine[0][3], 10.0);
        assert_eq!(v.affine[1][3], 20.0);
        assert_eq!(v.affine[2][2], 2.0);
    }
}
