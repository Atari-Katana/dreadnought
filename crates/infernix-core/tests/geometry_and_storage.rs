//! Unit tests for tensor geometry (`artifact-container.md §12.3`), KV storage
//! layouts, `PagedKvPool`, `DType` codecs, XXH64 `content_hash`, and direct I/O.

use std::env;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use infernix_core::content_hash::{content_hash, fast_hash64, hash_kv_block};
use infernix_core::direct_io::{
    AlignedBuffer, DIRECT_IO_ALIGNMENT, DirectScratchFile, ReadOnlyFile,
};
use infernix_core::dtype::{
    DType, bf16_bits_to_f32, decode_e2m1_f64, decode_e4m3fn_f64, decode_ue8m0_f64, dtype_size,
    f32_to_bf16_bits, f32_to_fp16_bits, fp16_bits_to_f32,
};
use infernix_core::host_system::{cpu_count, host_memory_snapshot, kernel_release_is_wsl};
use infernix_core::kv_format::{
    D256_KV_CACHE_HEAD_DIM, KvCacheStorage, KvPageGeometry, KvPlaneGeometry, PAGED_KV_PAGE_SIZE,
    PagedKvPlaneOrder, paged_kv_lossless_storage_layout, paged_kv_storage_layout,
};
use infernix_core::paged_kv::PagedKvPool;
use infernix_core::tensor::TensorDesc;
use infernix_core::weight::{QType, QuantLayout, bf16_p12_geometry, weight_geometry};

#[test]
fn weight_geometry_matches_artifact_spec_12_3() {
    let q4 = weight_geometry(QType::Q4G64Fp16, QuantLayout::RowSplit, &[7168, 5120]).unwrap();
    assert_eq!(q4.bytes, 19_496_960);

    let q5 = weight_geometry(QType::Q5G64Fp16, QuantLayout::RowSplit, &[7168, 5120]).unwrap();
    assert_eq!(q5.bytes, 24_084_480);

    let fp8 = weight_geometry(
        QType::Fp8E4M3FnRowBf16,
        QuantLayout::RowScale,
        &[14336, 5120],
    )
    .unwrap();
    assert_eq!(fp8.bytes, 73_428_992);

    let nvfp4 = weight_geometry(
        QType::Nvfp4,
        QuantLayout::BlockScaleK16M128x4,
        &[14336, 5120],
    )
    .unwrap();
    assert_eq!(nvfp4.bytes, 41_287_684);

    let p12 = bf16_p12_geometry(128, 256, 3).unwrap();
    assert_eq!(p12.code_bytes, 128 * 256);
    assert_eq!(p12.escape_bytes, 12);
    assert!(p12.bytes > p12.escape_offset);
}

#[test]
fn kv_storage_layouts_exact_byte_sizes() {
    let cases = [
        ("bf16", KvCacheStorage::BFloat16, 1024usize),
        ("int8", KvCacheStorage::Int8Group64, 528),
        ("fp8", KvCacheStorage::Fp8E4M3Row256, 516),
        ("nvfp4", KvCacheStorage::Nvfp4Group16, 288),
        ("k8v4", KvCacheStorage::Fp8KeyNvfp4Value, 402),
        ("vq2", KvCacheStorage::Vq2, 132),
        ("k4v2", KvCacheStorage::Q4KeyVq2Value, 196),
        ("bf16p", KvCacheStorage::Bf16Packed, 784),
    ];
    for (cli, variant, expected_bytes) in cases {
        assert_eq!(KvCacheStorage::parse_cli_name(cli).unwrap(), variant);
        assert_eq!(variant.cli_name(), cli);
        let layout = paged_kv_storage_layout(variant, D256_KV_CACHE_HEAD_DIM).unwrap();
        assert_eq!(
            layout.physical_bytes_per_token_head(),
            expected_bytes,
            "byte size mismatch for {cli}"
        );
    }

    let lossless = paged_kv_lossless_storage_layout(D256_KV_CACHE_HEAD_DIM).unwrap();
    assert_eq!(lossless.physical_bytes_per_token_head(), 1024);
}

#[test]
fn paged_kv_pool_first_fit_refcount_aba_and_elastic_backing() {
    let page_geom = KvPageGeometry {
        page_tokens: PAGED_KV_PAGE_SIZE,
        order: PagedKvPlaneOrder::PageMajor,
        planes: vec![
            KvPlaneGeometry {
                dtype: DType::BF16,
                leading_extent: 256,
                head_extent: 4,
                alignment: 256,
            },
            KvPlaneGeometry {
                dtype: DType::BF16,
                leading_extent: 256,
                head_extent: 4,
                alignment: 256,
            },
        ],
    };
    assert_eq!(
        page_geom.bytes_per_page_group().unwrap(),
        2 * 256 * 4 * 64 * 2
    );

    let layout = paged_kv_storage_layout(KvCacheStorage::BFloat16, 256).unwrap();
    let mut pool = PagedKvPool::new(layout, page_geom, 8).unwrap();
    assert_eq!(pool.available_pages(), 8);

    let mut res = pool.reserve(3).unwrap();
    assert_eq!(res.pages(), 3);
    assert_eq!(pool.available_pages(), 5);

    let mut handles = Vec::new();
    pool.materialize(&mut res, 3, &mut handles).unwrap();
    assert_eq!(
        handles.iter().map(|h| h.index).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert_eq!(pool.allocated_pages(), 3);
    assert_eq!(pool.reserved_pages(), 0);

    // Prefix sharing refcount
    pool.retain(handles[1]).unwrap();
    assert_eq!(pool.ref_count(handles[1]), Some(2));
    assert!(!pool.release(handles[1], None).unwrap());
    assert_eq!(pool.ref_count(handles[1]), Some(1));

    // Demote page 2 back into reservation, keeping capacity reserved.
    assert!(pool.release(handles[2], Some(&mut res)).unwrap());
    assert_eq!(res.pages(), 1);
    assert_eq!(pool.ref_count(handles[2]), None);
    // Stale generation handle must be rejected.
    assert!(pool.retain(handles[2]).is_err());

    pool.release_reservation(&mut res);
    assert_eq!(pool.available_pages(), 6);

    // Top pages [2..8) are free -> shrink backed_pages down to 2, cannot shrink to 1.
    assert!(pool.can_back(2));
    assert!(!pool.can_back(1));
    pool.set_backed_pages(2).unwrap();
    assert_eq!(pool.available_pages(), 0);
    pool.set_backed_pages(6).unwrap();
    assert_eq!(pool.available_pages(), 4);

    pool.release(handles[0], None).unwrap();
    pool.release(handles[1], None).unwrap();
    assert_eq!(pool.allocated_pages(), 0);
}

#[test]
fn dtype_tensor_content_hash_and_direct_io() {
    assert_eq!(dtype_size(DType::BF16), 2);
    assert_eq!(dtype_size(DType::Fp8E4M3Fn), 1);
    let bf_bits = f32_to_bf16_bits(-3.5);
    assert_eq!(bf16_bits_to_f32(bf_bits), -3.5);
    let fp16_bits = f32_to_fp16_bits(1.25);
    assert_eq!(fp16_bits_to_f32(fp16_bits), 1.25);
    assert_eq!(decode_e2m1_f64(0x07), 6.0);
    assert_eq!(decode_e2m1_f64(0x0f), -6.0);
    assert_eq!(decode_e4m3fn_f64(0x7f), None);
    assert_eq!(decode_e4m3fn_f64(0xff), None);
    assert_eq!(decode_e4m3fn_f64(0x38), Some(1.0));
    assert_eq!(decode_ue8m0_f64(127), Some(1.0));
    assert_eq!(decode_ue8m0_f64(255), None);

    let td = TensorDesc::contiguous(DType::BF16, &[16, 32]).unwrap();
    assert_eq!(td.numel().unwrap(), 512);
    assert_eq!(td.bytes().unwrap(), 1024);
    assert!(td.reshape(&[8, 64]).unwrap().is_contiguous());

    // Reference XXH64 seed=0 vector: empty input == 0xEF46_DB37_51D8_E999
    assert_eq!(content_hash(b""), 0xEF46_DB37_51D8_E999);
    // Multi-lane XXH64 (>= 32 bytes) deterministic & avalanche
    let msg: Vec<u8> = (0..128u8).collect();
    assert_ne!(content_hash(&msg), content_hash(&msg[..127]));
    assert_eq!(
        hash_kv_block(0, &[1, 2, 3], None),
        hash_kv_block(0, &[1, 2, 3], None)
    );
    assert_ne!(fast_hash64(b"hello"), fast_hash64(b"world"));

    assert!(cpu_count() >= 1);
    assert!(kernel_release_is_wsl("6.6.36.3-microsoft-standard-WSL2"));
    assert!(!kernel_release_is_wsl("6.18.0-fedora"));
    let mem = host_memory_snapshot().unwrap();
    assert!(mem.total_physical > 0 && mem.available_physical > 0);

    // DirectScratchFile + ReadOnlyFile 4 KiB roundtrip
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("infernix_core_io_{stamp}"));
    fs::create_dir_all(&dir).unwrap();

    let scratch = DirectScratchFile::create_ephemeral(&dir, 8192).unwrap();
    let mut wbuf = AlignedBuffer::zeroed(DIRECT_IO_ALIGNMENT).unwrap();
    for (i, b) in wbuf.as_mut_slice().iter_mut().enumerate() {
        *b = ((i * 13 + 5) & 0xff) as u8;
    }
    scratch.write_direct(4096, &wbuf).unwrap();
    scratch.flush().unwrap();

    let mut rbuf = AlignedBuffer::zeroed(DIRECT_IO_ALIGNMENT).unwrap();
    let got = scratch.read_direct(4096, &mut rbuf).unwrap();
    assert_eq!(got, DIRECT_IO_ALIGNMENT);
    assert_eq!(rbuf.as_slice(), wbuf.as_slice());

    let p = dir.join("test_ro.bin");
    fs::write(&p, wbuf.as_slice()).unwrap();
    let ro = ReadOnlyFile::open(&p).unwrap();
    assert_eq!(ro.size_bytes(), 4096);
    let mut ro_buf = AlignedBuffer::zeroed(4096).unwrap();
    assert_eq!(ro.read_direct(0, &mut ro_buf).unwrap(), 4096);
    assert_eq!(ro_buf.as_slice(), wbuf.as_slice());
    let _ = fs::remove_dir_all(&dir);

    // Real workspace filesystem (non-tmpfs) test for simultaneous unaligned pread + O_DIRECT
    let disk_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("target")
        .join(format!("tmp_direct_io_test_{stamp}"));
    fs::create_dir_all(&disk_dir).unwrap();
    let disk_file = disk_dir.join("real_disk.bin");
    fs::write(&disk_file, wbuf.as_slice()).unwrap();
    let ro_disk = ReadOnlyFile::open(&disk_file).unwrap();
    let mut unaligned = [0u8; 32];
    assert_eq!(ro_disk.read_exact_at(7, &mut unaligned).unwrap(), 32);
    assert_eq!(&unaligned, &wbuf.as_slice()[7..39]);
    let mut aligned = AlignedBuffer::zeroed(4096).unwrap();
    assert_eq!(ro_disk.read_direct(0, &mut aligned).unwrap(), 4096);
    assert_eq!(aligned.as_slice(), wbuf.as_slice());

    // Non-4 KiB-aligned file (5000 bytes): tail block read stops cleanly at EOF without
    // issuing a second unaligned read past EOF, and reads past EOF return 0.
    let tail_file = disk_dir.join("unaligned_tail.bin");
    let tail_data: Vec<u8> = (0..5000usize).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
    fs::write(&tail_file, &tail_data).unwrap();
    let ro_tail = ReadOnlyFile::open(&tail_file).unwrap();
    assert_eq!(ro_tail.size_bytes(), 5000);
    let mut tail_buf = AlignedBuffer::zeroed(8192).unwrap();
    assert_eq!(ro_tail.read_direct(4096, &mut tail_buf).unwrap(), 904);
    assert_eq!(&tail_buf.as_slice()[..904], &tail_data[4096..5000]);
    assert_eq!(ro_tail.read_direct(8192, &mut tail_buf).unwrap(), 0);
    let _ = fs::remove_dir_all(&disk_dir);
}
