use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

#[cfg(target_arch = "x86_64")]
mod x86_64 {
    use super::*;

    use std::{
        alloc::{Layout, alloc, dealloc},
        arch::{
            asm,
            x86_64::{__m128, __m256, __m512},
        },
        ops::Range,
    };

    const SAMPLE_SIZE: usize = 1000;
    const ASAMPLE_SIZE: usize = 10000;
    const SIZE: usize = 1 << 22;

    macro_rules! load {
    (
        $func_name: ident,
        $feature_name: expr,
        $test: expr,
        $simd_ty: ty,
        $asmu_str: expr,
        $asma_str: expr,
        { $($asm_reg: tt)* },
    ) => {
        pub fn $func_name(c: &mut Criterion) {
            const FLOATS: usize = std::mem::size_of::<$simd_ty>() / 4;

            #[inline(never)]
            #[expect(unsafe_op_in_unsafe_fn)]
            #[target_feature(enable = $feature_name)]
            unsafe fn loadu(mut ptr: *const f32, mut len: usize) {
                while len != 0 {
                    asm!(
                        $asmu_str,
                        in("rdi") ptr,
                        $($asm_reg)*,
                        options(readonly, nostack),
                    );
                    len-=FLOATS;
                    ptr=ptr.add(FLOATS);
                }
            }

            #[inline(never)]
            #[expect(unsafe_op_in_unsafe_fn)]
            #[target_feature(enable = $feature_name)]
            unsafe fn loadus(ptr: *const f32) {
                asm!(
                    $asmu_str,
                    in("rdi") ptr,
                    $($asm_reg)*,
                    options(readonly, nostack),
                );
            }

            #[inline(never)]
            #[expect(unsafe_op_in_unsafe_fn)]
            #[target_feature(enable = $feature_name)]
            unsafe fn loada(mut ptr: *const f32, mut len: usize) {
                while len != 0 {
                    asm!(
                        $asma_str,
                        in("rdi") ptr,
                        $($asm_reg)*,
                        options(readonly, nostack),
                    );
                    len-=FLOATS;
                    ptr=ptr.add(FLOATS);
                }
            }

            #[inline(never)]
            #[expect(unsafe_op_in_unsafe_fn)]
            #[target_feature(enable = $feature_name)]
            unsafe fn loadas(ptr: *const f32) {
                asm!(
                    $asma_str,
                    in("rdi") ptr,
                    $($asm_reg)*,
                    options(readonly, nostack),
                );
            }

            if !($test) {
                eprintln!("{} is not supported", stringify!($simd_ty));
                return;
            }

            let mut g = c.benchmark_group(format!("load-seq-{}", stringify!($simd_ty)));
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
            for false_alignment in 0usize..FLOATS {
                g.bench_function(
                    BenchmarkId::new("unaligned", format!("{:02}", false_alignment)),
                    |b| {
                        let ptr = get_ptr(SIZE);
                        let nptr = unsafe { ptr.add(false_alignment) };
                        b.iter(|| unsafe { loadu(nptr, SIZE) });
                        delete_ptr(ptr, SIZE);
                    },
                );
            }
            g.bench_function("aligned", |b| {
                let ptr = get_ptr(SIZE);
                b.iter(|| unsafe { loada(ptr, SIZE) });
                delete_ptr(ptr, SIZE);
            });
            drop(g);
            let mut gs = c.benchmark_group(format!("load-{}", stringify!($simd_ty)));
            gs.sample_size(ASAMPLE_SIZE);
            for false_alignment in 0usize..FLOATS {
                gs.bench_function(
                    BenchmarkId::new("unaligned", format!("{:02}", false_alignment)),
                    |b| {
                        let ptr = get_ptr(1);
                        let nptr = unsafe { ptr.add(false_alignment) };
                        b.iter(|| unsafe { loadus(nptr) });
                        delete_ptr(ptr, 1);
                    },
                );
            }
            gs.bench_function("aligned", |b| {
                let ptr = get_ptr(1);
                b.iter(|| unsafe { loadas(ptr) });
                delete_ptr(ptr, 1);
            });
        }
    };
}

    load!(
        load512,
        "avx512f",
        is_x86_feature_detected!("avx512f"),
        __m512,
        "vmovups zmm0, zmmword ptr [rdi]",
        "vmovaps zmm0, zmmword ptr [rdi]",
        { out("zmm0") _ },
    );

    load!(
        load256,
        "avx2",
        is_x86_feature_detected!("avx2"),
        __m256,
        "vmovups ymm0, ymmword ptr [rdi]",
        "vmovaps ymm0, ymmword ptr [rdi]",
        { out("ymm0") _ },
    );

    load!(
        load128,
        "avx",
        is_x86_feature_detected!("avx"),
        __m128,
        "vmovups xmm0, xmmword ptr [rdi]",
        "vmovaps xmm0, xmmword ptr [rdi]",
        { out("xmm0") _ },
    );
}

#[cfg(target_arch = "x86_64")]
criterion_group!(
    load_benches,
    x86_64::load512,
    x86_64::load256,
    x86_64::load128
);
#[cfg(target_arch = "x86_64")]
criterion_main!(load_benches);
