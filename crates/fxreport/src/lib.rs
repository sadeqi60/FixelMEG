//! FixelFellow report engine: a minimal in-memory Typst `World` that compiles a
//! report (main.typ + SVG/PNG figures + data files) to PDF. It is built as a
//! separate, single-threaded WebAssembly module that the app loads lazily the
//! first time a PDF is exported, so the analysis engine stays small.

use std::collections::HashMap;
use std::sync::OnceLock;

use typst::diag::{FileError, FileResult, Severity, SourceDiagnostic};
use typst::foundations::{Bytes, Datetime, Duration};
use typst_layout::PagedDocument;
use typst::syntax::{FileId, RootedPath, Source, VirtualPath, VirtualRoot};
use typst::text::{Font, FontBook};
use typst::utils::LazyHash;
use typst::{Library, LibraryExt, World};
use wasm_bindgen::prelude::*;

/// Fonts registered by the host. The app ships IBM Plex Sans and Mono,
/// the FixelLead display face, Arimo (Arial metrics, for journal figures) and
/// New Computer Modern Math as separate files so this module stays small; typst-assets
/// fonts are used only when built with its `fonts` feature (native tests).
struct FontStore {
    fonts: Vec<Font>,
}

fn base_fonts() -> &'static Vec<Font> {
    static F: OnceLock<Vec<Font>> = OnceLock::new();
    F.get_or_init(|| typst_assets::fonts().flat_map(|d| Font::iter(Bytes::new(d))).collect())
}

/// A report compiler. Files and fonts are added from JavaScript, then
/// `compile_pdf` turns `main.typ` into PDF bytes.
#[wasm_bindgen]
pub struct Report {
    files: HashMap<String, Bytes>,
    extra_fonts: Vec<Font>,
}

struct ReportWorld<'a> {
    library: LazyHash<Library>,
    book: LazyHash<FontBook>,
    fonts: FontStore,
    main: FileId,
    files: &'a HashMap<String, Bytes>,
    today: (i32, u8, u8),
}

fn file_id(path: &str) -> Option<FileId> {
    let vp = VirtualPath::new(path).ok()?;
    Some(FileId::new(RootedPath::new(VirtualRoot::Project, vp)))
}

fn key_of(id: FileId) -> String {
    id.get().vpath().get_without_slash().to_string()
}

impl World for ReportWorld<'_> {
    fn library(&self) -> &LazyHash<Library> {
        &self.library
    }
    fn book(&self) -> &LazyHash<FontBook> {
        &self.book
    }
    fn main(&self) -> FileId {
        self.main
    }
    fn source(&self, id: FileId) -> FileResult<Source> {
        let b = self.file(id)?;
        let text = std::str::from_utf8(&b).map_err(|_| FileError::InvalidUtf8)?;
        Ok(Source::new(id, text.to_string()))
    }
    fn file(&self, id: FileId) -> FileResult<Bytes> {
        let k = key_of(id);
        self.files.get(&k).cloned().ok_or_else(|| FileError::NotFound(k.into()))
    }
    fn font(&self, index: usize) -> Option<Font> {
        self.fonts.fonts.get(index).cloned()
    }
    fn today(&self, _offset: Option<Duration>) -> Option<Datetime> {
        Datetime::from_ymd(self.today.0, self.today.1, self.today.2)
    }
}

fn fmt_diag(world: &ReportWorld, d: &SourceDiagnostic) -> String {
    use typst::WorldExt;
    let mut loc = String::new();
    if let Some(id) = d.span.id() {
        if let (Ok(src), Some(r)) = (world.source(id), world.range(d.span)) {
            let line = src.text()[..r.start].matches('\n').count() + 1;
            loc = format!("{}:{}: ", key_of(id), line);
        }
    }
    let sev = if d.severity == Severity::Error { "error" } else { "warning" };
    let hints: String = d.hints.iter().map(|h| format!(" (hint: {})", h.v)).collect();
    format!("{loc}{sev}: {}{hints}", d.message)
}

#[wasm_bindgen]
impl Report {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Report {
        Report { files: HashMap::new(), extra_fonts: vec![] }
    }

    /// Add (or replace) a virtual file such as `main.typ` or `fig/evoked.svg`.
    pub fn add_file(&mut self, path: &str, data: Vec<u8>) {
        self.files.insert(path.trim_start_matches('/').to_string(), Bytes::new(data));
    }

    pub fn clear(&mut self) {
        self.files.clear();
    }

    /// Register a TrueType/OpenType font. Returns the number of faces added.
    pub fn add_font(&mut self, data: Vec<u8>) -> usize {
        let f: Vec<Font> = Font::iter(Bytes::new(data)).collect();
        let n = f.len();
        self.extra_fonts.extend(f);
        n
    }

    /// Compile `main.typ` to PDF. `today` is "YYYY-MM-DD".
    pub fn compile_pdf(&self, today: &str) -> Result<Vec<u8>, JsValue> {
        self.compile(today).map_err(|e| JsValue::from_str(&e))
    }
}

impl Default for Report {
    fn default() -> Self {
        Self::new()
    }
}

impl Report {
    pub fn compile(&self, today: &str) -> Result<Vec<u8>, String> {
        let mut fonts: Vec<Font> = self.extra_fonts.clone();
        fonts.extend(base_fonts().iter().cloned());
        let book = FontBook::from_fonts(fonts.iter());
        let p: Vec<i32> = today.split('-').filter_map(|x| x.parse().ok()).collect();
        let today = if p.len() == 3 { (p[0], p[1] as u8, p[2] as u8) } else { (2026, 1, 1) };
        let world = ReportWorld {
            library: LazyHash::new(Library::default()),
            book: LazyHash::new(book),
            fonts: FontStore { fonts },
            main: file_id("main.typ").ok_or("bad path")?,
            files: &self.files,
            today,
        };
        let res = typst::compile::<PagedDocument>(&world);
        let doc = res.output.map_err(|errs| errs.iter().map(|d| fmt_diag(&world, d)).collect::<Vec<_>>().join("\n"))?;
        let pdf = typst_pdf::pdf(&doc, &typst_pdf::PdfOptions::default())
            .map_err(|errs| errs.iter().map(|d| fmt_diag(&world, d)).collect::<Vec<_>>().join("\n"))?;
        Ok(pdf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compiles_simple_doc() {
        let mut r = Report::new();
        r.add_file("main.typ", b"#set page(width: 10cm, height: 5cm)\n= Hello\n$ hat(q)(t) = W x(t) $\n#table(columns: 2, [a], [b])".to_vec());
        r.add_file("fig.svg", br#"<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><rect width="10" height="10" fill="red"/></svg>"#.to_vec());
        let pdf = r.compile("2026-12-15").expect("compile");
        assert!(pdf.starts_with(b"%PDF"));
    }
}
