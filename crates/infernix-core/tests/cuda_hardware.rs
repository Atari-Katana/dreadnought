//! Real CUDA driver, memory, NVRTC `sm_120a` execution, CUDA Graph capture/replay,
//! and VMM elastic resize hardware tests running on local GPU.

use std::ffi::c_void;

use infernix_core::arena::DeviceArena;
use infernix_core::cuda::{
    CUdeviceptr, CudaContext, CudaEvent, CudaGraph, CudaModule, CudaStream, DeviceBuffer,
    PinnedHostBuffer, VmmArena, compile_to_ptx, device_count, inspect_device, nvrtc_version,
    vmm_granularity,
};
use infernix_core::host_system::query_vram_budget;

#[test]
fn real_cuda_device_and_transfers() {
    let count = device_count().expect("CUDA driver must be present on test machine");
    assert!(count >= 1, "expected at least 1 CUDA GPU");
    let info = inspect_device(0).expect("inspect GPU 0");
    assert_eq!(
        (info.cc_major, info.cc_minor),
        (12, 0),
        "expected Blackwell sm_120 GPU, got {}.{}",
        info.cc_major,
        info.cc_minor
    );
    assert!(info.total_vram_bytes >= 8 * 1024 * 1024 * 1024);

    let ctx = CudaContext::new(0).expect("create context");
    let budget = query_vram_budget(&ctx).expect("vram budget");
    assert!(budget.device_free > 0 && budget.device_total == info.total_vram_bytes as u64);

    let payload: Vec<u8> = (0..4096usize)
        .map(|i| ((i * 31 + 7) & 0xff) as u8)
        .collect();
    let mut pinned = PinnedHostBuffer::alloc(&ctx, payload.len()).expect("pinned alloc");
    pinned.as_mut_slice().copy_from_slice(&payload);

    let stream = CudaStream::new(&ctx).expect("create stream");
    let mut dev_a = DeviceBuffer::alloc(&ctx, payload.len()).expect("dev_a alloc");
    let mut dev_b = DeviceBuffer::alloc(&ctx, payload.len()).expect("dev_b alloc");
    let mut pinned_out = PinnedHostBuffer::alloc(&ctx, payload.len()).expect("pinned out alloc");

    let ev_start = CudaEvent::new(&ctx, true).expect("start event");
    let ev_end = CudaEvent::new(&ctx, true).expect("end event");

    ev_start.record(&stream).expect("record start");
    // SAFETY: pinned buffers live through stream.synchronize below.
    unsafe {
        dev_a
            .copy_from_host_async(pinned.as_slice(), &stream)
            .expect("H2D async");
        dev_b
            .copy_from_device_async(&dev_a, payload.len(), &stream)
            .expect("D2D async");
        dev_b
            .copy_to_host_async(pinned_out.as_mut_slice(), &stream)
            .expect("D2H async");
    }
    ev_end.record(&stream).expect("record end");
    stream.synchronize().expect("stream sync");

    assert_eq!(pinned_out.as_slice(), payload.as_slice());
    let elapsed_ms = ev_end.elapsed_ms(&ev_start).expect("elapsed");
    assert!(elapsed_ms >= 0.0);
}

#[test]
fn real_nvrtc_sm120a_kernel_and_cuda_graph() {
    let (maj, min) = nvrtc_version().expect("NVRTC available");
    assert!(maj >= 12 && min >= 0);

    let ctx = CudaContext::new(0).expect("ctx");
    let stream = CudaStream::new(&ctx).expect("stream");

    let kernel_src = r#"
extern "C" __global__ void fma_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float alpha,
    float* __restrict__ out,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = alpha * a[idx] + b[idx];
    }
}
"#;

    let ptx = compile_to_ptx(
        kernel_src,
        "fma_kernel.cu",
        &["--gpu-architecture=sm_120a", "--use_fast_math"],
    )
    .expect("compile sm_120a PTX");
    let module = CudaModule::from_image(&ctx, &ptx).expect("load PTX module");
    let func = module.function("fma_kernel").expect("resolve fma_kernel");

    let n: usize = 1024;
    let bytes = n * std::mem::size_of::<f32>();
    let host_a: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 50.0).collect();
    let host_b: Vec<f32> = (0..n).map(|i| ((i * 7) % 19) as f32 * 0.5).collect();
    let mut alpha: f32 = 1.75;
    let mut n_i32: i32 = n as i32;

    let mut arena = DeviceArena::new(&ctx, 1 << 20).expect("arena");
    let slice_a = arena.allocate(bytes, 256).expect("slice a");
    let slice_b = arena.allocate(bytes, 256).expect("slice b");
    let slice_out = arena.allocate(bytes, 256).expect("slice out");

    let mut dev_a = DeviceBuffer::alloc(&ctx, bytes).expect("dev a");
    let mut dev_b = DeviceBuffer::alloc(&ctx, bytes).expect("dev b");
    let dev_out = DeviceBuffer::alloc(&ctx, bytes).expect("dev out");
    assert_eq!(slice_a.offset, 0);
    assert!(slice_b.offset >= bytes && slice_out.offset > slice_b.offset);

    let host_a_bytes: Vec<u8> = host_a.iter().flat_map(|f| f.to_le_bytes()).collect();
    let host_b_bytes: Vec<u8> = host_b.iter().flat_map(|f| f.to_le_bytes()).collect();
    dev_a.copy_from_host(&host_a_bytes).expect("upload a");
    dev_b.copy_from_host(&host_b_bytes).expect("upload b");

    let mut p_a: CUdeviceptr = dev_a.as_device_ptr();
    let mut p_b: CUdeviceptr = dev_b.as_device_ptr();
    let mut p_out: CUdeviceptr = dev_out.as_device_ptr();

    let mut launch_once = |s: &CudaStream| {
        let mut params: [*mut c_void; 5] = [
            (&mut p_a as *mut CUdeviceptr).cast::<c_void>(),
            (&mut p_b as *mut CUdeviceptr).cast::<c_void>(),
            (&mut alpha as *mut f32).cast::<c_void>(),
            (&mut p_out as *mut CUdeviceptr).cast::<c_void>(),
            (&mut n_i32 as *mut i32).cast::<c_void>(),
        ];
        // SAFETY: exact kernel argument types/counts and valid device allocations.
        unsafe { func.launch([4, 1, 1], [256, 1, 1], 0, s, &mut params) }
    };

    // Capture into CudaGraph and execute twice cleanly.
    let graph = CudaGraph::capture(&stream, |s| launch_once(s)).expect("capture CUDA graph");
    let exec = graph.instantiate().expect("instantiate CUDA graph");
    exec.launch(&stream).expect("graph replay 1");
    stream.synchronize().expect("sync replay 1");

    let mut out_raw = vec![0u8; bytes];
    dev_out.copy_to_host(&mut out_raw).expect("download out");
    for i in 0..n {
        let got = f32::from_le_bytes(out_raw[i * 4..i * 4 + 4].try_into().expect("4B"));
        let oracle = (f64::from(alpha) * f64::from(host_a[i]) + f64::from(host_b[i])) as f32;
        assert!(
            (got - oracle).abs() <= 1e-4,
            "mismatch at {i}: got {got}, oracle {oracle}"
        );
    }

    // Re-launch same instantiated graph after zeroing output buffer.
    let zeros = vec![0u8; bytes];
    let mut dev_out_mut = dev_out;
    dev_out_mut.copy_from_host(&zeros).expect("clear out");
    exec.launch(&stream).expect("graph replay 2");
    stream.synchronize().expect("sync replay 2");
    dev_out_mut
        .copy_to_host(&mut out_raw)
        .expect("download replay 2");
    let got_last = f32::from_le_bytes(out_raw[(n - 1) * 4..n * 4].try_into().expect("4B"));
    let oracle_last =
        (f64::from(alpha) * f64::from(host_a[n - 1]) + f64::from(host_b[n - 1])) as f32;
    assert!((got_last - oracle_last).abs() <= 1e-4);
}

#[test]
fn real_vmm_arena_elastic_grow_shrink_preserves_base_va() {
    let ctx = CudaContext::new(0).expect("ctx");
    let gran = vmm_granularity(&ctx).expect("vmm granularity");
    assert!(gran > 0 && gran.is_power_of_two());

    let mut vmm = VmmArena::reserve(&ctx, gran * 4).expect("reserve 4 granules");
    let stable_va = vmm.base_ptr();
    assert_ne!(stable_va, 0);
    assert!(vmm.reserved_bytes() >= gran * 4);
    assert_eq!(vmm.backed_bytes(), 0);

    vmm.grow_to(gran).expect("grow 1 granule");
    assert_eq!(vmm.base_ptr(), stable_va);
    assert_eq!(vmm.backed_bytes(), gran);

    // Run a kernel writing directly to the VMM-mapped VA, then verify via second VMM grow and shrink.
    let src = r#"
extern "C" __global__ void fill_u32(unsigned int* ptr, unsigned int val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ptr[i] = val + (unsigned int)i;
}
"#;
    let ptx = compile_to_ptx(src, "fill_u32.cu", &["--gpu-architecture=sm_120a"]).expect("ptx");
    let module = CudaModule::from_image(&ctx, &ptx).expect("module");
    let func = module.function("fill_u32").expect("func");
    let stream = CudaStream::new(&ctx).expect("stream");

    let mut base_ptr = stable_va;
    let mut seed: u32 = 0x1234_0000;
    let mut count: i32 = 256;
    let mut params: [*mut c_void; 3] = [
        (&mut base_ptr as *mut CUdeviceptr).cast::<c_void>(),
        (&mut seed as *mut u32).cast::<c_void>(),
        (&mut count as *mut i32).cast::<c_void>(),
    ];
    // SAFETY: `vmm` backs `gran` bytes >= 1024 bytes starting at `stable_va`.
    unsafe {
        func.launch([1, 1, 1], [256, 1, 1], 0, &stream, &mut params)
            .expect("launch VMM fill");
    }
    stream.synchronize().expect("sync VMM fill");

    vmm.grow_to(gran * 3).expect("grow to 3 granules");
    assert_eq!(vmm.base_ptr(), stable_va);
    assert_eq!(vmm.backed_bytes(), gran * 3);

    // Shrink by single-granule steps verifying intermediate exact granule state.
    vmm.shrink_to(gran * 2).expect("shrink to 2 granules");
    assert_eq!(vmm.base_ptr(), stable_va);
    assert_eq!(vmm.backed_bytes(), gran * 2);

    vmm.shrink_to(gran).expect("shrink back to 1 granule");
    assert_eq!(vmm.base_ptr(), stable_va);
    assert_eq!(vmm.backed_bytes(), gran);
}
