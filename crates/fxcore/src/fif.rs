//! Reader for the Elekta/Neuromag FIF format (as written by MEGIN systems and MNE).
//!
//! The reader builds the block tree from the tag stream, then extracts the
//! measurement info (channels, sampling rate, digitization, device→head transform,
//! SSP projectors, bad channels) and the raw data buffers.  Data are returned
//! calibrated in SI units (T, T/m, V), exactly as MNE-Python's `raw.get_data()`.

use crate::geom::Transform;
use serde::Serialize;

// ---- tag kinds ---------------------------------------------------------------
pub const FIFF_FILE_ID: i32 = 100;
pub const FIFF_DIR_POINTER: i32 = 101;
pub const FIFF_BLOCK_START: i32 = 104;
pub const FIFF_BLOCK_END: i32 = 105;
pub const FIFF_NCHAN: i32 = 200;
pub const FIFF_SFREQ: i32 = 201;
pub const FIFF_CH_INFO: i32 = 203;
pub const FIFF_MEAS_DATE: i32 = 204;
pub const FIFF_FIRST_SAMPLE: i32 = 208;
pub const FIFF_DIG_POINT: i32 = 213;
pub const FIFF_LOWPASS: i32 = 219;
pub const FIFF_COORD_TRANS: i32 = 222;
pub const FIFF_HIGHPASS: i32 = 223;
pub const FIFF_NAME: i32 = 233;
pub const FIFF_LINE_FREQ: i32 = 235;
pub const FIFF_DATA_BUFFER: i32 = 300;
pub const FIFF_DATA_SKIP: i32 = 301;
pub const FIFF_DATA_SKIP_SAMP: i32 = 303;
pub const FIFF_PROJ_ITEM_KIND: i32 = 3411;
pub const FIFF_PROJ_ITEM_NVEC: i32 = 3414;
pub const FIFF_PROJ_ITEM_VECTORS: i32 = 3415;
pub const FIFF_PROJ_ITEM_CH_NAME_LIST: i32 = 3417;
pub const FIFF_MNE_CH_NAME_LIST: i32 = 3507;
pub const FIFF_MNE_PROJ_ITEM_ACTIVE: i32 = 3560;
pub const FIFF_DESCRIPTION: i32 = 206;
// extended channel info (long names)
pub const FIFF_CH_DACQ_NAME: i32 = 3631;

// ---- block kinds ----------------------------------------------------------------
pub const FIFFB_MEAS: i32 = 100;
pub const FIFFB_MEAS_INFO: i32 = 101;
pub const FIFFB_RAW_DATA: i32 = 102;
pub const FIFFB_ISOTRAK: i32 = 107;
pub const FIFFB_HPI_RESULT: i32 = 109;
pub const FIFFB_CONTINUOUS_DATA: i32 = 112;
pub const FIFFB_CH_INFO: i32 = 113;
pub const FIFFB_PROJ: i32 = 313;
pub const FIFFB_PROJ_ITEM: i32 = 314;
pub const FIFFB_MNE_BAD_CHANNELS: i32 = 359;
pub const FIFFB_MNE_TRANS: i32 = 352; // not used, trans files are top-level tags

// ---- data types ------------------------------------------------------------------
pub const FIFFT_BYTE: i32 = 1;
pub const FIFFT_SHORT: i32 = 2;
pub const FIFFT_INT: i32 = 3;
pub const FIFFT_FLOAT: i32 = 4;
pub const FIFFT_DOUBLE: i32 = 5;
pub const FIFFT_JULIAN: i32 = 6;
pub const FIFFT_USHORT: i32 = 7;
pub const FIFFT_UINT: i32 = 8;
pub const FIFFT_STRING: i32 = 10;
pub const FIFFT_DAU_PACK16: i32 = 16;
pub const FIFFT_COMPLEX_FLOAT: i32 = 20;
pub const FIFFT_COMPLEX_DOUBLE: i32 = 21;
pub const FIFFT_CH_INFO_STRUCT: i32 = 30;
pub const FIFFT_DIG_POINT_STRUCT: i32 = 33;
pub const FIFFT_COORD_TRANS_STRUCT: i32 = 35;
pub const FIFFT_MATRIX: i32 = 0x4000_0000;

// ---- channel kinds -----------------------------------------------------------------
pub const FIFFV_MEG_CH: i32 = 1;
pub const FIFFV_EEG_CH: i32 = 2;
pub const FIFFV_STIM_CH: i32 = 3;
pub const FIFFV_EOG_CH: i32 = 202;
pub const FIFFV_EMG_CH: i32 = 302;
pub const FIFFV_ECG_CH: i32 = 402;
pub const FIFFV_MISC_CH: i32 = 502;
pub const FIFFV_REF_MEG_CH: i32 = 301;

pub const FIFF_UNIT_T: i32 = 112;
pub const FIFF_UNIT_V: i32 = 107;
pub const FIFF_UNIT_T_M: i32 = 201;

pub const FIFFV_COORD_DEVICE: i32 = 1;
pub const FIFFV_COORD_HEAD: i32 = 4;
pub const FIFFV_COORD_MRI: i32 = 5;

pub const FIFFV_POINT_CARDINAL: i32 = 1;
pub const FIFFV_POINT_HPI: i32 = 2;
pub const FIFFV_POINT_EEG: i32 = 3;
pub const FIFFV_POINT_EXTRA: i32 = 4;
pub const FIFFV_POINT_LPA: i32 = 1;
pub const FIFFV_POINT_NASION: i32 = 2;
pub const FIFFV_POINT_RPA: i32 = 3;

#[derive(Debug)]
pub struct FifError(pub String);
impl std::fmt::Display for FifError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FIF error: {}", self.0)
    }
}
impl std::error::Error for FifError {}
pub type Result<T> = std::result::Result<T, FifError>;
fn err<T>(s: impl Into<String>) -> Result<T> {
    Err(FifError(s.into()))
}

#[derive(Clone, Debug)]
pub struct TagHeader {
    pub kind: i32,
    pub ftype: i32,
    pub size: i32,
    pub pos: usize, // offset of data
}

#[derive(Clone, Debug, Default)]
pub struct Node {
    pub block: i32,
    pub tags: Vec<TagHeader>,
    pub children: Vec<Node>,
}

impl Node {
    pub fn find_blocks<'a>(&'a self, kind: i32, out: &mut Vec<&'a Node>) {
        if self.block == kind {
            out.push(self);
        }
        for c in &self.children {
            c.find_blocks(kind, out);
        }
    }
    pub fn blocks(&self, kind: i32) -> Vec<&Node> {
        let mut v = Vec::new();
        self.find_blocks(kind, &mut v);
        v
    }
    pub fn tag(&self, kind: i32) -> Option<&TagHeader> {
        self.tags.iter().find(|t| t.kind == kind)
    }
}

pub struct FifFile<'a> {
    pub buf: &'a [u8],
    pub root: Node,
}

#[inline]
fn be_i32(b: &[u8], p: usize) -> i32 {
    i32::from_be_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]])
}
#[inline]
fn be_f32(b: &[u8], p: usize) -> f32 {
    f32::from_be_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]])
}
#[inline]
fn be_f64(b: &[u8], p: usize) -> f64 {
    f64::from_be_bytes([
        b[p], b[p + 1], b[p + 2], b[p + 3], b[p + 4], b[p + 5], b[p + 6], b[p + 7],
    ])
}

impl<'a> FifFile<'a> {
    /// Parse the tag stream sequentially and build the block tree.
    pub fn parse(buf: &'a [u8]) -> Result<Self> {
        if buf.len() < 16 {
            return err("file too small");
        }
        let first_kind = be_i32(buf, 0);
        if first_kind != FIFF_FILE_ID {
            return err("not a FIF file (missing file id tag)");
        }
        let mut stack: Vec<Node> = vec![Node { block: 999, ..Default::default() }];
        let mut pos = 0usize;
        while pos + 16 <= buf.len() {
            let kind = be_i32(buf, pos);
            let ftype = be_i32(buf, pos + 4);
            let size = be_i32(buf, pos + 8);
            let next = be_i32(buf, pos + 12);
            if size < 0 || pos + 16 + size as usize > buf.len() {
                break; // truncated file: keep what we have
            }
            let th = TagHeader { kind, ftype, size, pos: pos + 16 };
            match kind {
                FIFF_BLOCK_START => {
                    let b = be_i32(buf, pos + 16);
                    stack.push(Node { block: b, ..Default::default() });
                }
                FIFF_BLOCK_END => {
                    if stack.len() > 1 {
                        let n = stack.pop().unwrap();
                        stack.last_mut().unwrap().children.push(n);
                    }
                }
                _ => stack.last_mut().unwrap().tags.push(th),
            }
            pos = if next > 0 { next as usize } else { pos + 16 + size as usize };
            if next == -1 && pos >= buf.len() {
                break;
            }
        }
        while stack.len() > 1 {
            let n = stack.pop().unwrap();
            stack.last_mut().unwrap().children.push(n);
        }
        Ok(FifFile { buf, root: stack.pop().unwrap() })
    }

    pub fn data(&self, t: &TagHeader) -> &'a [u8] {
        &self.buf[t.pos..t.pos + t.size as usize]
    }
    pub fn i32(&self, t: &TagHeader) -> i32 {
        be_i32(self.buf, t.pos)
    }
    pub fn f32(&self, t: &TagHeader) -> f32 {
        be_f32(self.buf, t.pos)
    }
    pub fn f64_or_f32(&self, t: &TagHeader) -> f64 {
        if t.ftype == FIFFT_DOUBLE {
            be_f64(self.buf, t.pos)
        } else {
            be_f32(self.buf, t.pos) as f64
        }
    }
    pub fn string(&self, t: &TagHeader) -> String {
        let d = self.data(t);
        let end = d.iter().position(|&c| c == 0).unwrap_or(d.len());
        String::from_utf8_lossy(&d[..end]).to_string()
    }
    /// Read a dense float matrix (row-major) stored with FIFFT_MATRIX | FIFFT_FLOAT/DOUBLE
    pub fn matrix(&self, t: &TagHeader) -> Result<(usize, usize, Vec<f64>)> {
        if t.ftype & FIFFT_MATRIX == 0 {
            return err("tag is not a matrix");
        }
        let base = t.ftype & 0xff;
        let d = self.data(t);
        let n = d.len();
        let ndim = be_i32(d, n - 4) as usize;
        if ndim != 2 {
            return err(format!("matrix with {} dims not supported", ndim));
        }
        // dims stored in reverse order: [ncol, nrow]
        let ncol = be_i32(d, n - 12) as usize;
        let nrow = be_i32(d, n - 8) as usize;
        let mut out = Vec::with_capacity(nrow * ncol);
        match base {
            FIFFT_FLOAT => {
                for i in 0..nrow * ncol {
                    out.push(be_f32(d, 4 * i) as f64)
                }
            }
            FIFFT_DOUBLE => {
                for i in 0..nrow * ncol {
                    out.push(be_f64(d, 8 * i))
                }
            }
            FIFFT_INT => {
                for i in 0..nrow * ncol {
                    out.push(be_i32(d, 4 * i) as f64)
                }
            }
            _ => return err(format!("unsupported matrix type {}", base)),
        }
        Ok((nrow, ncol, out))
    }
    pub fn coord_trans(&self, t: &TagHeader) -> Transform {
        let d = self.data(t);
        let from = be_i32(d, 0);
        let to = be_i32(d, 4);
        let mut m = [[0.0f64; 4]; 4];
        for r in 0..3 {
            for c in 0..3 {
                m[r][c] = be_f32(d, 8 + 4 * (3 * r + c)) as f64;
            }
            m[r][3] = be_f32(d, 8 + 36 + 4 * r) as f64;
        }
        m[3][3] = 1.0;
        Transform { from, to, m }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ChannelInfo {
    pub name: String,
    pub scan_no: i32,
    pub log_no: i32,
    pub kind: i32,
    pub range: f32,
    pub cal: f32,
    pub coil_type: i32,
    pub loc: [f32; 12],
    pub unit: i32,
    pub unit_mul: i32,
}

impl ChannelInfo {
    pub fn is_meg(&self) -> bool {
        self.kind == FIFFV_MEG_CH
    }
    pub fn is_grad(&self) -> bool {
        self.kind == FIFFV_MEG_CH && self.unit == FIFF_UNIT_T_M
    }
    pub fn is_mag(&self) -> bool {
        self.kind == FIFFV_MEG_CH && self.unit == FIFF_UNIT_T
    }
    /// "mag" | "grad" | "eeg" | "eog" | "ecg" | "stim" | "misc" | "ref_meg" | "emg"
    pub fn type_str(&self) -> &'static str {
        match self.kind {
            FIFFV_MEG_CH => {
                if self.unit == FIFF_UNIT_T_M {
                    "grad"
                } else {
                    "mag"
                }
            }
            FIFFV_EEG_CH => "eeg",
            FIFFV_STIM_CH => "stim",
            FIFFV_EOG_CH => "eog",
            FIFFV_ECG_CH => "ecg",
            FIFFV_EMG_CH => "emg",
            FIFFV_REF_MEG_CH => "ref_meg",
            _ => "misc",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct DigPoint {
    pub kind: i32,
    pub ident: i32,
    pub r: [f64; 3],
    pub coord_frame: i32,
}

#[derive(Clone, Debug, Serialize)]
pub struct Projector {
    pub desc: String,
    pub kind: i32,
    pub active: bool,
    pub ch_names: Vec<String>,
    pub nvec: usize,
    /// nvec x nchan (row major)
    pub data: Vec<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct MeasInfo {
    pub sfreq: f64,
    pub lowpass: f64,
    pub highpass: f64,
    pub line_freq: f64,
    pub chs: Vec<ChannelInfo>,
    pub bads: Vec<String>,
    pub dig: Vec<DigPoint>,
    pub dev_head_t: Option<Transform>,
    pub projs: Vec<Projector>,
    pub description: String,
    pub meas_date: i64,
}

impl MeasInfo {
    pub fn ch_names(&self) -> Vec<String> {
        self.chs.iter().map(|c| c.name.clone()).collect()
    }
    pub fn pick_types(&self, meg: bool, eeg: bool, exclude_bads: bool) -> Vec<usize> {
        self.chs
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                (meg && c.kind == FIFFV_MEG_CH) || (eeg && c.kind == FIFFV_EEG_CH)
            })
            .filter(|(_, c)| !exclude_bads || !self.bads.contains(&c.name))
            .map(|(i, _)| i)
            .collect()
    }
    pub fn pick_str(&self, kind: &str) -> Vec<usize> {
        self.chs
            .iter()
            .enumerate()
            .filter(|(_, c)| c.type_str() == kind)
            .map(|(i, _)| i)
            .collect()
    }
}

/// One contiguous raw data buffer on disk.
#[derive(Clone, Debug)]
pub struct RawBuffer {
    pub first: usize, // first sample (relative to first_samp)
    pub nsamp: usize,
    pub tag: Option<TagHeader>, // None = skip (zeros)
}

pub struct RawFif<'a> {
    pub file: FifFile<'a>,
    pub info: MeasInfo,
    pub first_samp: i64,
    pub n_times: usize,
    pub buffers: Vec<RawBuffer>,
    pub cals: Vec<f64>,
}

fn read_ch_info(f: &FifFile, t: &TagHeader) -> ChannelInfo {
    let d = f.data(t);
    let mut loc = [0f32; 12];
    for (i, l) in loc.iter_mut().enumerate() {
        *l = be_f32(d, 24 + 4 * i);
    }
    let name_bytes = &d[80..96];
    let end = name_bytes.iter().position(|&c| c == 0).unwrap_or(16);
    ChannelInfo {
        scan_no: be_i32(d, 0),
        log_no: be_i32(d, 4),
        kind: be_i32(d, 8),
        range: be_f32(d, 12),
        cal: be_f32(d, 16),
        coil_type: be_i32(d, 20),
        loc,
        unit: be_i32(d, 72),
        unit_mul: be_i32(d, 76),
        name: String::from_utf8_lossy(&name_bytes[..end]).trim().to_string(),
    }
}

fn read_dig_point(f: &FifFile, t: &TagHeader, frame: i32) -> DigPoint {
    let d = f.data(t);
    DigPoint {
        kind: be_i32(d, 0),
        ident: be_i32(d, 4),
        r: [be_f32(d, 8) as f64, be_f32(d, 12) as f64, be_f32(d, 16) as f64],
        coord_frame: frame,
    }
}

pub fn read_meas_info(f: &FifFile) -> Result<MeasInfo> {
    let infos = f.root.blocks(FIFFB_MEAS_INFO);
    let mi = match infos.first() {
        Some(m) => *m,
        None => return err("no measurement info block"),
    };
    let mut info = MeasInfo {
        sfreq: 0.0,
        lowpass: f64::NAN,
        highpass: f64::NAN,
        line_freq: f64::NAN,
        chs: vec![],
        bads: vec![],
        dig: vec![],
        dev_head_t: None,
        projs: vec![],
        description: String::new(),
        meas_date: 0,
    };
    for t in &mi.tags {
        match t.kind {
            FIFF_SFREQ => info.sfreq = f.f32(t) as f64,
            FIFF_LOWPASS => info.lowpass = f.f32(t) as f64,
            FIFF_HIGHPASS => info.highpass = f.f32(t) as f64,
            FIFF_LINE_FREQ => info.line_freq = f.f32(t) as f64,
            FIFF_CH_INFO => info.chs.push(read_ch_info(f, t)),
            FIFF_DESCRIPTION => info.description = f.string(t),
            FIFF_MEAS_DATE => info.meas_date = f.i32(t) as i64,
            FIFF_COORD_TRANS => {
                let tr = f.coord_trans(t);
                if tr.from == FIFFV_COORD_DEVICE && tr.to == FIFFV_COORD_HEAD {
                    info.dev_head_t = Some(tr);
                }
            }
            _ => {}
        }
    }
    // extended channel info blocks hold long names
    let extra = mi.blocks(FIFFB_CH_INFO);
    if extra.len() == info.chs.len() {
        for (ch, b) in info.chs.iter_mut().zip(extra.iter()) {
            if let Some(t) = b.tag(FIFF_NAME) {
                ch.name = f.string(t);
            }
        }
    }
    // device->head transform may also live in an HPI result block
    if info.dev_head_t.is_none() {
        for b in mi.blocks(FIFFB_HPI_RESULT) {
            for t in &b.tags {
                if t.kind == FIFF_COORD_TRANS {
                    let tr = f.coord_trans(t);
                    if tr.from == FIFFV_COORD_DEVICE && tr.to == FIFFV_COORD_HEAD {
                        info.dev_head_t = Some(tr);
                    }
                }
            }
        }
    }
    // digitization
    for b in mi.blocks(FIFFB_ISOTRAK) {
        let mut frame = FIFFV_COORD_HEAD;
        for t in &b.tags {
            if t.kind == 3506 {
                frame = f.i32(t);
            }
        }
        for t in &b.tags {
            if t.kind == FIFF_DIG_POINT {
                info.dig.push(read_dig_point(f, t, frame));
            }
        }
    }
    // bads
    for b in mi.blocks(FIFFB_MNE_BAD_CHANNELS) {
        if let Some(t) = b.tag(FIFF_MNE_CH_NAME_LIST) {
            for s in f.string(t).split(':') {
                if !s.is_empty() {
                    info.bads.push(s.to_string());
                }
            }
        }
    }
    // also bad channel blocks at MEAS level
    if info.bads.is_empty() {
        for b in f.root.blocks(FIFFB_MNE_BAD_CHANNELS) {
            if let Some(t) = b.tag(FIFF_MNE_CH_NAME_LIST) {
                for s in f.string(t).split(':') {
                    if !s.is_empty() {
                        info.bads.push(s.to_string());
                    }
                }
            }
        }
    }
    // projectors
    for pb in mi.blocks(FIFFB_PROJ) {
        for item in pb.blocks(FIFFB_PROJ_ITEM) {
            let desc = item
                .tag(FIFF_NAME)
                .or_else(|| item.tag(FIFF_DESCRIPTION))
                .map(|t| f.string(t))
                .unwrap_or_default();
            let kind = item.tag(FIFF_PROJ_ITEM_KIND).map(|t| f.i32(t)).unwrap_or(0);
            let active = item
                .tag(FIFF_MNE_PROJ_ITEM_ACTIVE)
                .map(|t| f.i32(t) != 0)
                .unwrap_or(false);
            let names: Vec<String> = item
                .tag(FIFF_PROJ_ITEM_CH_NAME_LIST)
                .map(|t| f.string(t).split(':').map(|s| s.to_string()).collect())
                .unwrap_or_default();
            if let Some(t) = item.tag(FIFF_PROJ_ITEM_VECTORS) {
                let (nrow, ncol, data) = f.matrix(t)?;
                if ncol != names.len() {
                    return err("projector size mismatch");
                }
                info.projs.push(Projector { desc, kind, active, ch_names: names, nvec: nrow, data });
            }
        }
    }
    if info.sfreq <= 0.0 {
        return err("missing sampling frequency");
    }
    Ok(info)
}

impl<'a> RawFif<'a> {
    pub fn open(buf: &'a [u8]) -> Result<Self> {
        let file = FifFile::parse(buf)?;
        let info = read_meas_info(&file)?;
        let nchan = info.chs.len();
        let mut raws = file.root.blocks(FIFFB_RAW_DATA);
        if raws.is_empty() {
            raws = file.root.blocks(FIFFB_CONTINUOUS_DATA);
        }
        let raw = match raws.first() {
            Some(r) => *r,
            None => return err("no raw data block (is this an epochs/evoked file?)"),
        };
        let mut first_samp: i64 = 0;
        let mut buffers = vec![];
        let mut cur = 0usize;
        let mut pending_skip = 0usize;
        let mut first_set = false;
        for t in &raw.tags {
            match t.kind {
                FIFF_FIRST_SAMPLE => {
                    first_samp = file.i32(t) as i64;
                    first_set = true;
                }
                FIFF_DATA_SKIP => pending_skip = file.i32(t) as usize,
                FIFF_DATA_SKIP_SAMP => {
                    let n = file.i32(t) as usize;
                    buffers.push(RawBuffer { first: cur, nsamp: n, tag: None });
                    cur += n;
                }
                FIFF_DATA_BUFFER => {
                    let bps = match t.ftype {
                        FIFFT_SHORT | FIFFT_DAU_PACK16 => 2,
                        FIFFT_INT | FIFFT_FLOAT => 4,
                        FIFFT_DOUBLE => 8,
                        _ => return err(format!("unsupported raw data type {}", t.ftype)),
                    };
                    let nsamp = t.size as usize / (bps * nchan);
                    if pending_skip > 0 {
                        let n = pending_skip * nsamp;
                        buffers.push(RawBuffer { first: cur, nsamp: n, tag: None });
                        cur += n;
                        pending_skip = 0;
                    }
                    buffers.push(RawBuffer { first: cur, nsamp, tag: Some(t.clone()) });
                    cur += nsamp;
                }
                _ => {}
            }
        }
        let _ = first_set;
        let cals = info
            .chs
            .iter()
            .map(|c| c.cal as f64 * c.range as f64)
            .collect();
        Ok(RawFif { file, info, first_samp, n_times: cur, buffers, cals })
    }

    /// Read calibrated data for all channels, samples [start, stop). Output is
    /// channel-major: out[ch * n + s].
    pub fn read_all(&self, start: usize, stop: usize) -> Vec<f32> {
        let nchan = self.info.chs.len();
        let stop = stop.min(self.n_times);
        let n = stop.saturating_sub(start);
        let mut out = vec![0f32; nchan * n];
        for b in &self.buffers {
            let b0 = b.first;
            let b1 = b.first + b.nsamp;
            if b1 <= start || b0 >= stop {
                continue;
            }
            let t = match &b.tag {
                Some(t) => t,
                None => continue,
            };
            let d = self.file.data(t);
            let s0 = start.max(b0);
            let s1 = stop.min(b1);
            for s in s0..s1 {
                let row = s - b0;
                for ch in 0..nchan {
                    let idx = row * nchan + ch;
                    let v = match t.ftype {
                        FIFFT_SHORT | FIFFT_DAU_PACK16 => {
                            i16::from_be_bytes([d[2 * idx], d[2 * idx + 1]]) as f64
                        }
                        FIFFT_INT => be_i32(d, 4 * idx) as f64,
                        FIFFT_FLOAT => be_f32(d, 4 * idx) as f64,
                        FIFFT_DOUBLE => be_f64(d, 8 * idx),
                        _ => 0.0,
                    };
                    out[ch * n + (s - start)] = (v * self.cals[ch]) as f32;
                }
            }
        }
        out
    }
}

/// Read a `-trans.fif` file (head<->MRI transform). Returns the head->MRI transform.
pub fn read_trans(buf: &[u8]) -> Result<Transform> {
    let f = FifFile::parse(buf)?;
    fn walk(f: &FifFile, n: &Node) -> Option<Transform> {
        for t in &n.tags {
            if t.kind == FIFF_COORD_TRANS {
                return Some(f.coord_trans(t));
            }
        }
        for c in &n.children {
            if let Some(t) = walk(f, c) {
                return Some(t);
            }
        }
        None
    }
    let t = walk(&f, &f.root).ok_or_else(|| FifError("no transform found".into()))?;
    if t.from == FIFFV_COORD_HEAD && t.to == FIFFV_COORD_MRI {
        Ok(t)
    } else if t.from == FIFFV_COORD_MRI && t.to == FIFFV_COORD_HEAD {
        Ok(t.inverse())
    } else {
        err("transform is not between head and MRI")
    }
}
