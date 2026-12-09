//! Integration tests for image decoding, IFXRGB24 roundtrip, Pillow bicubic resize,
//! VLM smart resize, normalization, PDF sizing/availability, and media acquisition (`crates/infernix-media`).

use std::io::Cursor;

use base64::Engine;
use image::{ImageBuffer, ImageFormat, Rgb, Rgba};
use infernix_media::acquire::{MediaSource, load_media_bytes};
use infernix_media::decode::{Image, MediaPolicy, decode_image, encode_raw_rgb, inspect_image};
use infernix_media::pdf::{
    PdfRenderPolicy, PdfRenderSize, available as pdfium_available, read_text, render_size,
};
use infernix_media::resize::resize_bicubic;
use infernix_media::vision_preprocess::{normalize_rgb_chw, smart_resize};

fn make_png_rgb(w: u32, h: u32) -> Vec<u8> {
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(w, h, |x, y| {
        Rgb([
            ((x * 17) % 256) as u8,
            ((y * 31) % 256) as u8,
            ((x + y) % 256) as u8,
        ])
    });
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png).unwrap();
    buf.into_inner()
}

fn make_png_rgba(w: u32, h: u32) -> Vec<u8> {
    // Semi-transparent red [200, 0, 0, 128] over white [255, 255, 255].
    let img: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::from_pixel(w, h, Rgba([200, 0, 0, 128]));
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png).unwrap();
    buf.into_inner()
}

fn make_jpeg_rgb(w: u32, h: u32) -> Vec<u8> {
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_fn(w, h, |x, y| Rgb([(x * 13) as u8, (y * 19) as u8, 90]));
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Jpeg).unwrap();
    buf.into_inner()
}

#[test]
fn raw_rgb_png_and_jpeg_decode_with_policy_checks() {
    let policy = MediaPolicy::default();
    let rgb = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
    let raw = encode_raw_rgb(2, 2, &rgb).unwrap();

    let info = inspect_image(&raw, &policy).unwrap();
    assert_eq!((info.width, info.height), (2, 2));
    let dec = decode_image(&raw, &policy).unwrap();
    assert_eq!(dec.rgb, rgb);
    assert!(dec.alpha.is_empty());

    let png = make_png_rgb(16, 12);
    let png_info = inspect_image(&png, &policy).unwrap();
    assert_eq!((png_info.width, png_info.height), (16, 12));
    let png_dec = decode_image(&png, &policy).unwrap();
    assert_eq!(png_dec.rgb.len(), 16 * 12 * 3);

    // keep_alpha=true preserves separated alpha channel; keep_alpha=false drops alpha channel.
    let rgba_png = make_png_rgba(4, 4);
    let keep_policy = MediaPolicy {
        keep_alpha: true,
        ..MediaPolicy::default()
    };
    let rgba_kept = decode_image(&rgba_png, &keep_policy).unwrap();
    assert_eq!(&rgba_kept.rgb[0..3], &[200, 0, 0]);
    assert_eq!(rgba_kept.alpha, vec![128; 16]);
    let rgba_drop = decode_image(&rgba_png, &policy).unwrap();
    assert_eq!(&rgba_drop.rgb[0..3], &[200, 0, 0]);
    assert!(rgba_drop.alpha.is_empty());

    let jpeg = make_jpeg_rgb(24, 16);
    let jpg_info = inspect_image(&jpeg, &policy).unwrap();
    assert_eq!((jpg_info.width, jpg_info.height), (24, 16));
    assert_eq!(decode_image(&jpeg, &policy).unwrap().rgb.len(), 24 * 16 * 3);

    // Policy rejection on max_bytes and max_decoded_pixels.
    let tight_bytes = MediaPolicy {
        max_bytes: 8,
        ..MediaPolicy::default()
    };
    assert!(decode_image(&raw, &tight_bytes).is_err());

    let tight_px = MediaPolicy {
        max_decoded_pixels: 3,
        ..MediaPolicy::default()
    };
    assert!(inspect_image(&raw, &tight_px).is_err());
    assert!(decode_image(&png, &tight_px).is_err());
}

#[test]
fn bicubic_resize_identity_downsample_and_upsample() {
    let uniform = Image {
        width: 8,
        height: 8,
        rgb: [42u8, 128, 210].repeat(64),
        alpha: Vec::new(),
    };
    // Exact identity preserves bytes verbatim.
    let id = resize_bicubic(&uniform, 8, 8).unwrap();
    assert_eq!(id.rgb, uniform.rgb);

    // Uniform color field must remain uniform under Keys bicubic (partition of unity).
    let down = resize_bicubic(&uniform, 3, 5).unwrap();
    assert_eq!((down.width, down.height), (3, 5));
    for px in down.rgb.chunks_exact(3) {
        assert!((i16::from(px[0]) - 42).abs() <= 1);
        assert!((i16::from(px[1]) - 128).abs() <= 1);
        assert!((i16::from(px[2]) - 210).abs() <= 1);
    }

    let up = resize_bicubic(&uniform, 19, 13).unwrap();
    assert_eq!((up.width, up.height), (19, 13));
    assert_eq!(up.rgb.len(), 19 * 13 * 3);

    // Contrast gradient tests ringing clamp stays within 0..=255 without NaN/wraparound.
    let mut grad = Vec::with_capacity(6 * 6 * 3);
    for y in 0..6 {
        for x in 0..6 {
            let v = if x < 3 { 0u8 } else { 255u8 };
            grad.extend_from_slice(&[v, 255 - v, ((x + y) * 20) as u8]);
        }
    }
    let img = Image {
        width: 6,
        height: 6,
        rgb: grad,
        alpha: Vec::new(),
    };
    let resized = resize_bicubic(&img, 10, 4).unwrap();
    assert_eq!(resized.rgb.len(), 10 * 4 * 3);
    assert!(resize_bicubic(&img, 0, 4).is_err());
}

#[test]
fn smart_resize_and_chw_normalization() {
    let (rh, rw) = smart_resize(1080, 1920, 28, 56 * 28 * 28, 1280 * 28 * 28).unwrap();
    assert_eq!(rh % 28, 0);
    assert_eq!(rw % 28, 0);
    assert!(rh * rw >= 56 * 28 * 28);
    assert!(rh * rw <= 1280 * 28 * 28);

    let img = Image {
        width: 2,
        height: 1,
        rgb: vec![255, 0, 128, 0, 255, 128],
        alpha: Vec::new(),
    };
    let chw = normalize_rgb_chw(&img, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
    assert_eq!(chw.len(), 6);
    assert!((chw[0] - 1.0).abs() < 1e-5); // pixel0 R = 255 -> +1.0
    assert!((chw[1] - (-1.0)).abs() < 1e-5); // pixel1 R = 0 -> -1.0
    assert!((chw[2] - (-1.0)).abs() < 1e-5); // pixel0 G = 0 -> -1.0
    assert!((chw[3] - 1.0).abs() < 1e-5); // pixel1 G = 255 -> +1.0
}

#[test]
fn pdf_render_size_and_honest_pdfium_status() {
    let policy = PdfRenderPolicy {
        max_pixels: 1280 * 28 * 28,
        min_pixels: 56 * 28 * 28,
        edge_multiple: 28,
        max_points_scale: 4.0,
    };
    let sz = render_size(612.0, 792.0, &policy);
    assert!(sz.width > 0 && sz.height > 0);
    assert_eq!(sz.width % policy.edge_multiple, 0);
    assert_eq!(sz.height % policy.edge_multiple, 0);
    let px = u64::from(sz.width) * u64::from(sz.height);
    assert!(px <= policy.max_pixels);
    assert!(px >= policy.min_pixels);
    assert_eq!(render_size(0.0, 100.0, &policy), PdfRenderSize::default());

    // Without libpdfium.so installed, available() must honestly report false and read_text returns
    // Unavailable rather than faking PDF text.
    if !pdfium_available() {
        assert!(read_text(b"%PDF-1.4\n", 1).is_err());
    }
}

#[test]
fn media_acquire_loads_local_file_and_data_uri() {
    let png = make_png_rgb(6, 4);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    let uri = format!("data:image/png;base64,{b64}");
    let (bytes, hash) = load_media_bytes(&MediaSource::DataUri(uri), 1024 * 1024).unwrap();
    assert_eq!(bytes, png);
    assert_ne!(hash, 0);

    let tmp_path = std::env::temp_dir().join("infernix_media_acquire_test.png");
    std::fs::write(&tmp_path, &png).unwrap();
    let (file_bytes, file_hash) =
        load_media_bytes(&MediaSource::LocalPath(tmp_path.clone()), 1024 * 1024).unwrap();
    let _ = std::fs::remove_file(&tmp_path);
    assert_eq!(file_bytes, png);
    assert_eq!(file_hash, hash);

    assert!(load_media_bytes(&MediaSource::DataUri("data:image/png,abc".into()), 1024).is_err());
}
