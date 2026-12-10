//! PDF inspection & page rasterization via optional dynamic `libpdfium.so`
//! plus exact page-grid render sizing (`src/media/pdf/pdf.h`).

use std::ffi::{c_double, c_int, c_uint, c_void};

use libloading::Library;
use parking_lot::Mutex;

use crate::error::{MediaError, MediaResult};

/// Maximum aspect ratio allowed before refusing a PDF page render grid.
const MAX_RENDER_ASPECT: f64 = 100.0;

static PDFIUM_LOCK: Mutex<()> = Mutex::new(());

/// Policy controlling how PDF page dimensions snap to vision-model token patch grids.
#[derive(Debug, Clone, Copy)]
pub struct PdfRenderPolicy {
    pub max_pixels: u64,
    pub min_pixels: u64,
    pub edge_multiple: u32,
    pub max_points_scale: f64,
}

/// Target raster dimensions in pixels (`0x0` when unrenderable under policy).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PdfRenderSize {
    pub width: u32,
    pub height: u32,
}

/// Extracted UTF-8 page text and physical page dimensions in PDF points (`1/72"`).
#[derive(Debug, Clone, PartialEq)]
pub struct PdfPageText {
    pub number: u32,
    pub text: String,
    pub width_points: f64,
    pub height_points: f64,
}

/// Rendered PDF page pixels (`[height, width, 3]` RGB over opaque white background).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedPdfPage {
    pub number: u32,
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

/// Computes target raster size matching `src/media/pdf/pdf.h` `render_size`.
pub fn render_size(
    width_points: f64,
    height_points: f64,
    policy: &PdfRenderPolicy,
) -> PdfRenderSize {
    if !width_points.is_finite()
        || !height_points.is_finite()
        || width_points <= 0.0
        || height_points <= 0.0
        || policy.max_pixels == 0
        || policy.edge_multiple == 0
        || policy.min_pixels > policy.max_pixels
        || policy.max_points_scale <= 0.0
    {
        return PdfRenderSize::default();
    }
    let ratio = width_points.max(height_points) / width_points.min(height_points);
    if ratio >= MAX_RENDER_ASPECT {
        return PdfRenderSize::default();
    }

    let m = f64::from(policy.edge_multiple);
    let max_w_pts = (width_points * policy.max_points_scale).floor();
    let max_h_pts = (height_points * policy.max_points_scale).floor();
    let scale_budget = ((policy.max_pixels as f64) / (width_points * height_points)).sqrt();
    let eff_scale = scale_budget.min(policy.max_points_scale);

    let mut w = (((width_points * eff_scale) / m).floor() * m).min((max_w_pts / m).floor() * m);
    let mut h = (((height_points * eff_scale) / m).floor() * m).min((max_h_pts / m).floor() * m);
    w = w.max(0.0);
    h = h.max(0.0);
    let (wu, hu) = (w as u64, h as u64);
    if wu == 0 || hu == 0 {
        return PdfRenderSize::default();
    }
    let px = wu.saturating_mul(hu);
    if px < policy.min_pixels || px > policy.max_pixels {
        return PdfRenderSize::default();
    }
    let final_ratio = (w.max(h)) / (w.min(h));
    if final_ratio >= MAX_RENDER_ASPECT {
        return PdfRenderSize::default();
    }
    PdfRenderSize {
        width: wu as u32,
        height: hu as u32,
    }
}

fn open_pdfium() -> MediaResult<Library> {
    #[cfg(windows)]
    let candidates: &[&str] = &["pdfium.dll"];
    #[cfg(not(windows))]
    let candidates: &[&str] = &["libpdfium.so", "libpdfium.so.1"];

    for candidate in candidates {
        // SAFETY: Opening well-known optional shared library via dynamic loader.
        if let Ok(lib) = unsafe { Library::new(candidate) } {
            return Ok(lib);
        }
    }
    Err(MediaError::PdfUnavailable(
        if cfg!(windows) {
            "pdfium.dll not found in dynamic library search path"
        } else {
            "libpdfium.so not found in dynamic library search path"
        }
        .into(),
    ))
}

/// Returns whether a usable `libpdfium.so` shared library is available on this system.
pub fn available() -> bool {
    open_pdfium().is_ok()
}

/// Extracts UTF-8 page text and point dimensions from every page of `bytes`.
/// Protected by a global mutex matching PDFium's single-threaded library contract.
pub fn read_text(bytes: &[u8], max_pages: u32) -> MediaResult<Vec<PdfPageText>> {
    let _guard = PDFIUM_LOCK.lock();
    let lib = open_pdfium()?;
    unsafe { pdf_read_text_with_lib(&lib, bytes, max_pages) }
}

/// Renders requested 1-based page numbers/dimensions onto white RGB canvases.
pub fn render(
    bytes: &[u8],
    requests: &[(u32, PdfRenderSize)],
) -> MediaResult<Vec<RenderedPdfPage>> {
    let _guard = PDFIUM_LOCK.lock();
    let lib = open_pdfium()?;
    unsafe { pdf_render_with_lib(&lib, bytes, requests) }
}

type FpdfInit = unsafe extern "C" fn();
type FpdfDestroy = unsafe extern "C" fn();
type FpdfLoadMem = unsafe extern "C" fn(*const c_void, c_int, *const u8) -> *mut c_void;
type FpdfCloseDoc = unsafe extern "C" fn(*mut c_void);
type FpdfGetLastError = unsafe extern "C" fn() -> c_uint;
type FpdfGetPageCount = unsafe extern "C" fn(*mut c_void) -> c_int;
type FpdfLoadPage = unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void;
type FpdfClosePage = unsafe extern "C" fn(*mut c_void);
type FpdfGetPageWidth = unsafe extern "C" fn(*mut c_void) -> c_double;
type FpdfGetPageHeight = unsafe extern "C" fn(*mut c_void) -> c_double;
type FpdfTextLoad = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type FpdfTextClose = unsafe extern "C" fn(*mut c_void);
type FpdfTextCountChars = unsafe extern "C" fn(*mut c_void) -> c_int;
type FpdfTextGetText = unsafe extern "C" fn(*mut c_void, c_int, c_int, *mut u16) -> c_int;
type FpdfBitmapCreateEx =
    unsafe extern "C" fn(c_int, c_int, c_int, *mut c_void, c_int) -> *mut c_void;
type FpdfBitmapFillRect = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, c_int, c_uint);
type FpdfBitmapDestroy = unsafe extern "C" fn(*mut c_void);
type FpdfRenderBitmap =
    unsafe extern "C" fn(*mut c_void, *mut c_void, c_int, c_int, c_int, c_int, c_int, c_int);

unsafe fn sym<T: Copy>(lib: &Library, name: &[u8]) -> MediaResult<T> {
    // SAFETY: Caller supplies exact C ABI signature for `name`.
    let s: libloading::Symbol<'_, T> = unsafe { lib.get(name) }.map_err(|e| {
        MediaError::PdfUnavailable(format!(
            "missing PDFium symbol {}: {e}",
            String::from_utf8_lossy(name)
        ))
    })?;
    Ok(*s)
}

struct PdfiumSession {
    destroy: FpdfDestroy,
    doc: Option<(*mut c_void, FpdfCloseDoc)>,
}

impl Drop for PdfiumSession {
    fn drop(&mut self) {
        if let Some((doc, close_doc)) = self.doc.take() {
            unsafe { close_doc(doc) };
        }
        unsafe { (self.destroy)() };
    }
}

unsafe fn open_doc(lib: &Library, bytes: &[u8]) -> MediaResult<PdfiumSession> {
    // SAFETY: Resolve all lifecycle symbols before calling FPDF_InitLibrary so missing symbols never leak init.
    let init: FpdfInit = unsafe { sym(lib, b"FPDF_InitLibrary\0")? };
    let destroy: FpdfDestroy = unsafe { sym(lib, b"FPDF_DestroyLibrary\0")? };
    let load: FpdfLoadMem = unsafe { sym(lib, b"FPDF_LoadMemDocument\0")? };
    let close_doc: FpdfCloseDoc = unsafe { sym(lib, b"FPDF_CloseDocument\0")? };
    let last_err: FpdfGetLastError = unsafe { sym(lib, b"FPDF_GetLastError\0")? };
    let len_i32 = c_int::try_from(bytes.len())
        .map_err(|_| MediaError::BudgetExceeded("PDF exceeds c_int byte limit".into()))?;

    unsafe { init() };
    let mut session = PdfiumSession { destroy, doc: None };
    let doc = unsafe { load(bytes.as_ptr().cast(), len_i32, std::ptr::null()) };
    if doc.is_null() {
        let code = unsafe { last_err() };
        if code == 4 {
            return Err(MediaError::PdfEncrypted(
                "PDF requires password or unsupported encryption".into(),
            ));
        }
        return Err(MediaError::InvalidInput(format!(
            "PDFium load error code {code}"
        )));
    }
    session.doc = Some((doc, close_doc));
    Ok(session)
}

unsafe fn pdf_read_text_with_lib(
    lib: &Library,
    bytes: &[u8],
    max_pages: u32,
) -> MediaResult<Vec<PdfPageText>> {
    let page_cnt_fn: FpdfGetPageCount = unsafe { sym(lib, b"FPDF_GetPageCount\0")? };
    let load_page: FpdfLoadPage = unsafe { sym(lib, b"FPDF_LoadPage\0")? };
    let close_page: FpdfClosePage = unsafe { sym(lib, b"FPDF_ClosePage\0")? };
    let pw_fn: FpdfGetPageWidth = unsafe { sym(lib, b"FPDF_GetPageWidth\0")? };
    let ph_fn: FpdfGetPageHeight = unsafe { sym(lib, b"FPDF_GetPageHeight\0")? };
    let t_load: FpdfTextLoad = unsafe { sym(lib, b"FPDFText_LoadPage\0")? };
    let t_close: FpdfTextClose = unsafe { sym(lib, b"FPDFText_ClosePage\0")? };
    let t_cnt: FpdfTextCountChars = unsafe { sym(lib, b"FPDFText_CountChars\0")? };
    let t_get: FpdfTextGetText = unsafe { sym(lib, b"FPDFText_GetText\0")? };

    let session = unsafe { open_doc(lib, bytes)? };
    let doc = session.doc.expect("open_doc always populates doc").0;

    let total = unsafe { page_cnt_fn(doc) }.max(0) as u32;
    if total > max_pages {
        return Err(MediaError::TooManyPages {
            actual: total,
            limit: max_pages,
        });
    }

    let mut pages = Vec::with_capacity(total as usize);
    for idx in 0..total {
        let p = unsafe { load_page(doc, idx as c_int) };
        if p.is_null() {
            return Err(MediaError::InvalidInput(format!(
                "PDFium failed to load page {}",
                idx + 1
            )));
        }
        let w = unsafe { pw_fn(p) };
        let h = unsafe { ph_fn(p) };
        let tp = unsafe { t_load(p) };
        let mut text = String::new();
        if !tp.is_null() {
            let n = unsafe { t_cnt(tp) }.max(0) as usize;
            if n > 0 {
                let mut utf16 = vec![0u16; n + 1];
                let got = unsafe { t_get(tp, 0, n as c_int, utf16.as_mut_ptr()) }.max(0) as usize;
                let end = got.min(utf16.len()).saturating_sub(1);
                text = String::from_utf16_lossy(&utf16[..end])
                    .replace("\r\n", "\n")
                    .replace('\r', "\n");
            }
            unsafe { t_close(tp) };
        }
        unsafe { close_page(p) };
        pages.push(PdfPageText {
            number: idx + 1,
            text,
            width_points: w,
            height_points: h,
        });
    }

    Ok(pages)
}

unsafe fn pdf_render_with_lib(
    lib: &Library,
    bytes: &[u8],
    requests: &[(u32, PdfRenderSize)],
) -> MediaResult<Vec<RenderedPdfPage>> {
    let page_cnt_fn: FpdfGetPageCount = unsafe { sym(lib, b"FPDF_GetPageCount\0")? };
    let load_page: FpdfLoadPage = unsafe { sym(lib, b"FPDF_LoadPage\0")? };
    let close_page: FpdfClosePage = unsafe { sym(lib, b"FPDF_ClosePage\0")? };
    let bmp_create: FpdfBitmapCreateEx = unsafe { sym(lib, b"FPDFBitmap_CreateEx\0")? };
    let bmp_fill: FpdfBitmapFillRect = unsafe { sym(lib, b"FPDFBitmap_FillRect\0")? };
    let bmp_destroy: FpdfBitmapDestroy = unsafe { sym(lib, b"FPDFBitmap_Destroy\0")? };
    let render_bmp: FpdfRenderBitmap = unsafe { sym(lib, b"FPDF_RenderPageBitmap\0")? };

    let session = unsafe { open_doc(lib, bytes)? };
    let doc = session.doc.expect("open_doc always populates doc").0;

    let total = unsafe { page_cnt_fn(doc) }.max(0) as u32;
    let mut out = Vec::with_capacity(requests.len());
    for &(page_num, size) in requests {
        if page_num == 0 || page_num > total || size.width == 0 || size.height == 0 {
            return Err(MediaError::InvalidInput(format!(
                "invalid PDF render request page={page_num} size={}x{}",
                size.width, size.height
            )));
        }
        let w_i32 = c_int::try_from(size.width)
            .map_err(|_| MediaError::BudgetExceeded("PDF page width overflows c_int".into()))?;
        let h_i32 = c_int::try_from(size.height)
            .map_err(|_| MediaError::BudgetExceeded("PDF page height overflows c_int".into()))?;
        let w = size.width as usize;
        let h = size.height as usize;
        let stride_bytes = w
            .checked_mul(4)
            .and_then(|v| c_int::try_from(v).ok())
            .ok_or_else(|| MediaError::BudgetExceeded("PDF bitmap stride overflow".into()))?;
        let bgra_len = w
            .checked_mul(h)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| MediaError::BudgetExceeded("PDF bitmap buffer overflow".into()))?;
        let rgb_len = w
            .checked_mul(h)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| MediaError::BudgetExceeded("PDF RGB buffer overflow".into()))?;

        let mut bgra = vec![255u8; bgra_len];
        let bmp = unsafe {
            bmp_create(
                w_i32,
                h_i32,
                4, // FPDFBitmap_BGRx
                bgra.as_mut_ptr().cast(),
                stride_bytes,
            )
        };
        if bmp.is_null() {
            return Err(MediaError::InvalidInput(format!(
                "PDFium FPDFBitmap_CreateEx returned null for {}x{}",
                size.width, size.height
            )));
        }
        unsafe { bmp_fill(bmp, 0, 0, w_i32, h_i32, 0xFFFF_FFFF) };
        let page = unsafe { load_page(doc, (page_num - 1) as c_int) };
        if page.is_null() {
            unsafe { bmp_destroy(bmp) };
            return Err(MediaError::InvalidInput(format!(
                "PDFium failed to load page {page_num}"
            )));
        }
        unsafe { render_bmp(bmp, page, 0, 0, w_i32, h_i32, 0, 0x10) };
        unsafe {
            close_page(page);
            bmp_destroy(bmp);
        }
        let mut rgb = Vec::with_capacity(rgb_len);
        for px in bgra.chunks_exact(4) {
            rgb.push(px[2]);
            rgb.push(px[1]);
            rgb.push(px[0]);
        }
        out.push(RenderedPdfPage {
            number: page_num,
            width: size.width,
            height: size.height,
            rgb,
        });
    }

    Ok(out)
}
