use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

#[cfg(target_arch = "x86_64")]
mod x86_64 {
    use super::*;
    use std::alloc::{Layout, alloc, dealloc};
    use std::arch::x86_64::{__m128, __m256, __m512};

    const SAMPLE_SIZE: usize = 1000;
    const ASAMPLE_SIZE: usize = 10000;
    const SIZE: usize = 1 << 22;

    macro_rules! store {
        (
            $func_name: ident,
            $feature_name: expr,
            $test: expr,
            $simd_ty: ty,
            $storeu: expr,
            $storea: expr,
        ) => {
            pub fn $func_name(c: &mut Criterion) {
                const FLOATS: usize = std::mem::size_of::<$simd_ty>() / 4;

                #[inline(never)]
                #[expect(unsafe_op_in_unsafe_fn)]
                #[target_feature(enable = $feature_name)]
                unsafe fn storeu(val: $simd_ty, mut ptr: *mut f32, mut len: usize) {
                    while len != 0 {
                        $storeu(ptr, val);
                        len -= FLOATS;
                        ptr = ptr.add(FLOATS);
                    }
                }

                #[inline(never)]
                #[expect(unsafe_op_in_unsafe_fn)]
                #[target_feature(enable = $feature_name)]
                unsafe fn storeus(val: $simd_ty, ptr: *mut f32) {
                    $storeu(ptr, val);
                }

                #[inline(never)]
                #[expect(unsafe_op_in_unsafe_fn)]
                #[target_feature(enable = $feature_name)]
                unsafe fn storea(val: $simd_ty, mut ptr: *mut f32, mut len: usize) {
                    while len != 0 {
                        $storea(ptr, val);
                        len -= FLOATS;
                        ptr = ptr.add(FLOATS);
                    }
                }

                #[inline(never)]
                #[expect(unsafe_op_in_unsafe_fn)]
                #[target_feature(enable = $feature_name)]
                unsafe fn storeas(val: $simd_ty, ptr: *mut f32) {
                    $storea(ptr, val);
                }

                if !($test) {
                    eprintln!("{} is not supported", stringify!($simd_ty));
                    return;
                }

                let mut g = c.benchmark_group(format!("store-seq-{}", stringify!($simd_ty)));
                g.sample_size(SAMPLE_SIZE);
                let get_layout = |size: usize| -> Layout {
                    let layout = Layout::new::<$simd_ty>();
                    let (layout, _) = layout.repeat(size + 1).unwrap();
                    layout
                };
                let get_ptr = |size: usize| -> *mut f32 {
                    let ptr = unsafe { alloc(get_layout(size)) }.cast::<f32>();
                    ptr
                };
                let delete_ptr = |ptr: *mut f32, size: usize| {
                    unsafe { dealloc(ptr.cast(), get_layout(size)) };
                };
                let value: $simd_ty = unsafe { std::mem::transmute([0.0f32; { FLOATS }]) };
                for false_alignment in 0usize..FLOATS {
                    g.bench_function(
                        BenchmarkId::new("unaligned", format!("{:02}", false_alignment)),
                        |b| {
                            let ptr = get_ptr(SIZE);
                            let nptr = unsafe { ptr.add(false_alignment) };
                            b.iter(|| unsafe { storeu(value, nptr, SIZE) });
                            delete_ptr(ptr, SIZE);
                        },
                    );
                }
                g.bench_function("aligned", |b| {
                    let ptr = get_ptr(SIZE);
                    b.iter(|| unsafe { storea(value, ptr, SIZE) });
                    delete_ptr(ptr, SIZE);
                });
                drop(g);
                let mut gs = c.benchmark_group(format!("store-{}", stringify!($simd_ty)));
                gs.sample_size(ASAMPLE_SIZE);
                for false_alignment in 0usize..FLOATS {
                    gs.bench_function(
                        BenchmarkId::new("unaligned", format!("{:02}", false_alignment)),
                        |b| {
                            let ptr = get_ptr(1);
                            let nptr = unsafe { ptr.add(false_alignment) };
                            b.iter(|| unsafe { storeus(value, nptr) });
                            delete_ptr(ptr, 1);
                        },
                    );
                }
                gs.bench_function("aligned", |b| {
                    let ptr = get_ptr(1);
                    b.iter(|| unsafe { storeas(value, ptr) });
                    delete_ptr(ptr, 1);
                });
            }
        };
    }

    store!(
        store512,
        "avx512f",
        is_x86_feature_detected!("avx512f"),
        __m512,
        std::arch::x86_64::_mm512_storeu_ps,
        std::arch::x86_64::_mm512_store_ps,
    );

    store!(
        store256,
        "avx2",
        is_x86_feature_detected!("avx2"),
        __m256,
        std::arch::x86_64::_mm256_storeu_ps,
        std::arch::x86_64::_mm256_store_ps,
    );

    store!(
        store128,
        "avx",
        is_x86_feature_detected!("avx"),
        __m128,
        std::arch::x86_64::_mm_storeu_ps,
        std::arch::x86_64::_mm_store_ps,
    );
}

#[cfg(target_arch = "x86_64")]
criterion_group!(
    store_benches,
    x86_64::store512,
    x86_64::store256,
    x86_64::store128,
);
#[cfg(target_arch = "x86_64")]
criterion_main!(store_benches);
