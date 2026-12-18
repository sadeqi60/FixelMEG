//! EEG file formats: EDF/EDF+ and BDF/BDF+ (European Data Format, 16/24 bit),
//! BrainVision Core Data Format (.vhdr + .eeg + .vmrk) and EEGLAB .set with a
//! separate .fdt data file. All readers produce a [`MatRecording`] (channel
//! info + data in volts + events) like the MAT importers.

use crate::fif::{self, ChannelInfo, MeasInfo};
use crate::mat::{guess_kind, mk_chan, MatRecording};

fn field(b: &[u8], a: usize, n: usize) -> String {
    String::from_utf8_lossy(&b[a..a + n]).trim().to_string()
}
fn num(b: &[u8], a: usize, n: usize) -> Result<f64, String> {
    let s = field(b, a, n);
    s.parse::<f64>().map_err(|_| format!("EDF header: '{s}' is not a number"))
}

fn unit_mult(u: &str) -> f64 {
    let u = u.trim().replace('μ', "u").replace('µ', "u");
    match u.as_str() {
        "uV" | "uv" | "UV" => 1e-6,
        "mV" | "mv" => 1e-3,
        "nV" | "nv" => 1e-9,
        "V" | "v" => 1.0,
        _ => 1.0,
    }
}

fn base_info(sfreq: f64, chs: Vec<ChannelInfo>) -> MeasInfo {
    MeasInfo { sfreq, lowpass: sfreq / 2.0, highpass: 0.0, line_freq: 50.0, chs, bads: vec![], dig: vec![], dev_head_t: None, projs: vec![], description: String::new(), meas_date: 0 }
}

/// Map annotation / marker descriptions to integer event ids (numeric
/// descriptions keep their number, e.g. "S  1" → 1; others get 1000+).
fn event_ids(descs: &[String]) -> Vec<i64> {
    let mut map: Vec<(String, i64)> = vec![];
    descs
        .iter()
        .map(|d| {
            let digits: String = d.chars().filter(|c| c.is_ascii_digit()).collect();
            let alpha = d.chars().any(|c| c.is_ascii_alphabetic() && c != 'S' && c != 'R');
            if !digits.is_empty() && !alpha && digits.len() <= 6 {
                return digits.parse().unwrap_or(0);
            }
            if let Some((_, id)) = map.iter().find(|(k, _)| k == d) {
                return *id;
            }
            let id = 1000 + map.len() as i64;
            map.push((d.clone(), id));
            id
        })
        .collect()
}

pub struct EdfAnnotation {
    pub onset: f64,
    pub duration: f64,
    pub desc: String,
}

/// EDF(+) / BDF(+). Signals with fewer samples per record than the fastest one
/// are linearly interpolated to the common rate (MNE upsamples them too).
pub fn read_edf(buf: &[u8]) -> Result<(MatRecording, Vec<EdfAnnotation>), String> {
    if buf.len() < 256 {
        return Err("file too short for EDF/BDF".into());
    }
    let bdf = buf[0] == 255 && &buf[1..8] == b"BIOSEMI";
    let bps = if bdf { 3 } else { 2 };
    let hdr_bytes = num(buf, 184, 8)? as usize;
    let mut n_rec = num(buf, 236, 8)? as i64;
    let rec_dur = num(buf, 244, 8)?;
    let ns = num(buf, 252, 4)? as usize;
    if buf.len() < 256 + ns * 256 {
        return Err("truncated EDF header".into());
    }
    let off = |k: usize| 256 + k * ns;
    let labels: Vec<String> = (0..ns).map(|i| field(buf, off(0) + i * 16, 16)).collect();
    let units: Vec<String> = (0..ns).map(|i| field(buf, off(16 + 80) + i * 8, 8)).collect();
    let pmin: Vec<f64> = (0..ns).map(|i| num(buf, off(16 + 80 + 8) + i * 8, 8)).collect::<Result<_, _>>()?;
    let pmax: Vec<f64> = (0..ns).map(|i| num(buf, off(16 + 80 + 16) + i * 8, 8)).collect::<Result<_, _>>()?;
    let dmin: Vec<f64> = (0..ns).map(|i| num(buf, off(16 + 80 + 24) + i * 8, 8)).collect::<Result<_, _>>()?;
    let dmax: Vec<f64> = (0..ns).map(|i| num(buf, off(16 + 80 + 32) + i * 8, 8)).collect::<Result<_, _>>()?;
    let prefilt: Vec<String> = (0..ns).map(|i| field(buf, off(16 + 80 + 40) + i * 80, 80)).collect();
    let nsamp: Vec<usize> = (0..ns).map(|i| num(buf, off(16 + 80 + 40 + 80) + i * 8, 8).map(|v| v as usize)).collect::<Result<_, _>>()?;
    let rec_bytes: usize = nsamp.iter().sum::<usize>() * bps;
    if n_rec < 0 {
        n_rec = ((buf.len() - hdr_bytes) / rec_bytes.max(1)) as i64;
    }
    let n_rec = (n_rec as usize).min((buf.len().saturating_sub(hdr_bytes)) / rec_bytes.max(1));
    let is_annot = |l: &str| l == "EDF Annotations" || l == "BDF Annotations";
    let sig: Vec<usize> = (0..ns).filter(|&i| !is_annot(&labels[i])).collect();
    // an annotation-only file (e.g. a Sleep-EDF hypnogram) has no signals
    let nmax = sig.iter().map(|&i| nsamp[i]).max().unwrap_or(0);
    let sfreq = if nmax > 0 { nmax as f64 / if rec_dur > 0.0 { rec_dur } else { 1.0 } } else { 1.0 };
    let nt = n_rec * nmax;
    let is_stim = |l: &str| l.eq_ignore_ascii_case("Status") || l.eq_ignore_ascii_case("TRIGGER");
    // read every signal at its own rate (stim channels as raw digital codes)
    let mut native: Vec<Vec<f64>> = sig.iter().map(|&i| Vec::with_capacity(n_rec * nsamp[i])).collect();
    let mut annots = vec![];
    let mut starts = vec![0usize; ns];
    for i in 1..ns {
        starts[i] = starts[i - 1] + nsamp[i - 1] * bps;
    }
    let rd = |p: usize| -> f64 {
        if bdf {
            let v = (buf[p] as i32) | ((buf[p + 1] as i32) << 8) | ((buf[p + 2] as i8 as i32) << 16);
            v as f64
        } else {
            i16::from_le_bytes([buf[p], buf[p + 1]]) as f64
        }
    };
    for r in 0..n_rec {
        let rb = hdr_bytes + r * rec_bytes;
        for (si, &i) in sig.iter().enumerate() {
            let stim = is_stim(labels[i].trim_start_matches("EEG "));
            let gain = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i]);
            let m = unit_mult(&units[i]);
            for s in 0..nsamp[i] {
                let d = rd(rb + starts[i] + s * bps);
                native[si].push(if stim { ((d as i64) & 0x1FFFF) as f64 } else { ((d - dmin[i]) * gain + pmin[i]) * m });
            }
        }
        for i in (0..ns).filter(|&i| is_annot(&labels[i])) {
            let raw = &buf[rb + starts[i]..rb + starts[i] + nsamp[i] * bps];
            parse_tal(raw, &mut annots, r == 0);
        }
    }
    let mut data = vec![0f32; sig.len() * nt];
    for (si, &i) in sig.iter().enumerate() {
        let row = &mut data[si * nt..(si + 1) * nt];
        let v = &native[si];
        if nsamp[i] == nmax {
            for (o, x) in row.iter_mut().zip(v) {
                *o = *x as f32;
            }
        } else if is_stim(labels[i].trim_start_matches("EEG ")) {
            // zero-order hold, like MNE for stim channels
            let ni = nsamp[i];
            for s in 0..nt {
                let r = s / nmax;
                let k = (s % nmax) * ni / nmax;
                row[s] = v[r * ni + k] as f32;
            }
        } else if !v.is_empty() {
            // FFT upsampling of the whole channel (MNE: resample(npad=0))
            let x: Vec<f32> = v.iter().map(|x| *x as f32).collect();
            let (y, _) = crate::signal::resample_pad(&x, 1, x.len(), nt as f64, x.len() as f64, 0);
            for (o, q) in row.iter_mut().zip(y) {
                *o = q;
            }
        }
    }
    // channels
    let mut chs = vec![];
    for (si, &i) in sig.iter().enumerate() {
        let name = labels[i].trim_start_matches("EEG ").to_string();
        let mut kind = guess_kind(&name, None);
        if is_stim(&name) {
            kind = (fif::FIFFV_STIM_CH, 0, 0);
        } else if kind.0 == fif::FIFFV_MISC_CH && unit_mult(&units[i]) != 1.0 {
            // voltage channels with unknown names are EEG (MNE's default)
            kind = (fif::FIFFV_EEG_CH, fif::FIFF_UNIT_V, 1);
        }
        chs.push(mk_chan(&name, si, kind));
    }
    let ids = event_ids(&annots.iter().map(|a| a.desc.clone()).collect::<Vec<_>>());
    let events: Vec<[i64; 3]> = annots.iter().zip(&ids).map(|(a, &id)| [(a.onset * sfreq).round() as i64, 0, id]).collect();
    let mut info = base_info(sfreq, chs);
    if let Some(hp) = prefilt.iter().find_map(|p| p.split("HP:").nth(1).and_then(|s| s.trim().trim_end_matches("Hz").split_whitespace().next()?.trim_end_matches("Hz").parse::<f64>().ok())) {
        info.highpass = hp;
    }
    let notes = vec![format!("{} {} channels, {} records of {} s", if bdf { "BDF" } else { "EDF" }, sig.len(), n_rec, rec_dur), format!("{} annotations", annots.len())];
    Ok((MatRecording { info, data, n_times: nt, events, format: if bdf { "BDF".into() } else { "EDF".into() }, notes }, annots))
}

/// EDF+ time-stamped annotation lists: "+onset[\x15duration]\x14text\x14...\x00".
fn parse_tal(raw: &[u8], out: &mut Vec<EdfAnnotation>, _first: bool) {
    for tal in raw.split(|&b| b == 0).filter(|t| !t.is_empty()) {
        let parts: Vec<&[u8]> = tal.split(|&b| b == 20).collect();
        if parts.is_empty() {
            continue;
        }
        let head = String::from_utf8_lossy(parts[0]);
        let mut hs = head.split('\u{15}');
        let onset: f64 = match hs.next().and_then(|s| s.trim_start_matches('+').parse().ok()) {
            Some(v) => v,
            None => continue,
        };
        let duration: f64 = hs.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
        for p in &parts[1..] {
            let t = String::from_utf8_lossy(p).trim().to_string();
            if !t.is_empty() {
                out.push(EdfAnnotation { onset, duration, desc: t });
            }
        }
    }
}

// ------------------------------------------------------------- BrainVision

fn ini_sections(txt: &str) -> Vec<(String, Vec<(String, String)>)> {
    let mut out: Vec<(String, Vec<(String, String)>)> = vec![("".into(), vec![])];
    for line in txt.lines() {
        let l = line.trim();
        if l.starts_with(';') || l.is_empty() {
            continue;
        }
        if l.starts_with('[') && l.ends_with(']') {
            out.push((l[1..l.len() - 1].to_string(), vec![]));
        } else if let Some((k, v)) = l.split_once('=') {
            out.last_mut().unwrap().1.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    out
}
fn sec<'a>(s: &'a [(String, Vec<(String, String)>)], name: &str) -> Option<&'a Vec<(String, String)>> {
    s.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v)
}
fn get<'a>(s: &'a [(String, String)], k: &str) -> Option<&'a str> {
    s.iter().find(|(n, _)| n.eq_ignore_ascii_case(k)).map(|(_, v)| v.as_str())
}

/// BrainVision: header text, binary data, optional marker text.
pub fn read_brainvision(vhdr: &str, eeg: &[u8], vmrk: Option<&str>) -> Result<MatRecording, String> {
    let s = ini_sections(vhdr);
    let common = sec(&s, "Common Infos").ok_or("vhdr: [Common Infos] missing")?;
    let nch: usize = get(common, "NumberOfChannels").and_then(|v| v.parse().ok()).ok_or("vhdr: NumberOfChannels")?;
    let si_us: f64 = get(common, "SamplingInterval").and_then(|v| v.parse().ok()).ok_or("vhdr: SamplingInterval")?;
    let orient = get(common, "DataOrientation").unwrap_or("MULTIPLEXED").to_ascii_uppercase();
    let fmt = get(common, "DataFormat").unwrap_or("BINARY").to_ascii_uppercase();
    if fmt != "BINARY" {
        return Err("only binary BrainVision data are supported".into());
    }
    let bin = sec(&s, "Binary Infos").and_then(|b| get(b, "BinaryFormat")).unwrap_or("INT_16").to_ascii_uppercase();
    let bps = match bin.as_str() {
        "INT_16" => 2,
        "INT_32" | "IEEE_FLOAT_32" => 4,
        "UINT_16" => 2,
        _ => return Err(format!("unsupported BinaryFormat {bin}")),
    };
    let chinfo = sec(&s, "Channel Infos").ok_or("vhdr: [Channel Infos] missing")?;
    let mut names = vec![String::new(); nch];
    let mut scale = vec![1e-6; nch];
    for (k, v) in chinfo {
        let idx: usize = match k.trim_start_matches("Ch").parse::<usize>() {
            Ok(i) if i >= 1 && i <= nch => i - 1,
            _ => continue,
        };
        let f: Vec<&str> = v.split(',').collect();
        names[idx] = f[0].replace("\\1", ",");
        let res: f64 = f.get(2).and_then(|x| x.trim().parse().ok()).unwrap_or(1.0);
        let unit = f.get(3).map(|u| u.trim()).unwrap_or("µV");
        scale[idx] = res * if unit.is_empty() { 1e-6 } else { unit_mult(unit) };
    }
    let nt = eeg.len() / (bps * nch);
    let mut data = vec![0f32; nch * nt];
    let rd = |p: usize| -> f64 {
        match bin.as_str() {
            "INT_16" => i16::from_le_bytes([eeg[p], eeg[p + 1]]) as f64,
            "UINT_16" => u16::from_le_bytes([eeg[p], eeg[p + 1]]) as f64,
            "INT_32" => i32::from_le_bytes(eeg[p..p + 4].try_into().unwrap()) as f64,
            _ => f32::from_le_bytes(eeg[p..p + 4].try_into().unwrap()) as f64,
        }
    };
    for c in 0..nch {
        for t in 0..nt {
            let p = if orient == "VECTORIZED" { (c * nt + t) * bps } else { (t * nch + c) * bps };
            data[c * nt + t] = (rd(p) * scale[c]) as f32;
        }
    }
    let chs: Vec<ChannelInfo> = names.iter().enumerate().map(|(i, n)| {
        let mut k = guess_kind(n, None);
        if k.0 == fif::FIFFV_MISC_CH {
            k = (fif::FIFFV_EEG_CH, fif::FIFF_UNIT_V, 1);
        }
        mk_chan(n, i, k)
    }).collect();
    let mut events = vec![];
    let mut n_mk = 0;
    if let Some(m) = vmrk {
        let ms = ini_sections(m);
        if let Some(mk) = sec(&ms, "Marker Infos") {
            let mut descs = vec![];
            let mut pos = vec![];
            for (k, v) in mk {
                if !k.starts_with("Mk") {
                    continue;
                }
                let f: Vec<&str> = v.split(',').collect();
                if f.len() < 3 || f[0].eq_ignore_ascii_case("New Segment") {
                    continue;
                }
                let p: i64 = f[2].trim().parse().unwrap_or(1);
                descs.push(format!("{}/{}", f[0], f[1]).trim_start_matches("Stimulus/").to_string());
                pos.push(p - 1); // 1-based
            }
            let ids = event_ids(&descs);
            n_mk = descs.len();
            events = pos.iter().zip(&ids).map(|(&p, &id)| [p, 0, id]).collect();
        }
    }
    let sfreq = 1e6 / si_us;
    Ok(MatRecording { info: base_info(sfreq, chs), data, n_times: nt, events, format: "BrainVision".into(), notes: vec![format!("{nch} channels, {bin}, {orient}"), format!("{n_mk} markers")] })
}

/// EEGLAB .fdt companion: float32, channels fastest.
pub fn fdt_data(fdt: &[u8], nch: usize) -> (Vec<f32>, usize) {
    let nt = fdt.len() / 4 / nch.max(1);
    let mut d = vec![0f32; nch * nt];
    for t in 0..nt {
        for c in 0..nch {
            let p = (t * nch + c) * 4;
            d[c * nt + t] = f32::from_le_bytes(fdt[p..p + 4].try_into().unwrap()) * 1e-6;
        }
    }
    (d, nt)
}
