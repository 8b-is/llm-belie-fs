//! Bare-metal AArch64 NEON inline assembly (`core::arch::asm!`) compute kernels
//! for `llm-believes`:
//! - `dot_ternary_i8_neon_asm`: 16-lane widening signed ternary dot product (`smull`/`smull2`/`sadalp`/`addv`)
//! - `rank1_sub_f32_neon_asm`: 4-wide fused multiply-subtract (`fmls v0.4s, v1.4s, v2.4s`) for DWM / Abliteration
//! - `gemm_f32_neon_asm`: 4-wide FMA outer-product microkernel (`fmla v0.4s, v1.4s, v2.4s`)

#![cfg(target_arch = "aarch64")]

use core::arch::asm;

/// Bare-metal ARM64 NEON inline assembly 16-lane ternary/int8 dot product (`i64` accumulator).
///
/// Processes 16 `i8 × i8` lanes per loop iteration directly in NEON vector registers
/// (`ld1` + `smull` + `smull2` + `sadalp` + `addv`) with exact scalar tail.
#[inline]
pub fn dot_ternary_i8_neon_asm(weights: &[i8], activations: &[i8]) -> i64 {
    let n = weights.len().min(activations.len());
    let chunks = n / 16;
    let mut total = 0i64;

    if chunks > 0 {
        let mut w_ptr = weights.as_ptr();
        let mut a_ptr = activations.as_ptr();
        let mut rem = chunks;

        // Process in blocks of up to 4096 chunks (65,536 lanes) to avoid i32 lane overflow
        // (max per lane: 16384 * 128 = 2.09M << i32::MAX).
        while rem > 0 {
            let block = rem.min(4096);
            let cnt = block;
            let block_sum: i32;
            // SAFETY: `w_ptr` and `a_ptr` point to at least `block * 16` valid `i8` bytes;
            // pointers advance in lockstep and all clobbered SIMD registers are declared.
            unsafe {
                asm!(
                    "movi v4.4s, #0",
                    "2:",
                    "ld1 {{v0.16b}}, [{wp}], #16",
                    "ld1 {{v1.16b}}, [{ap}], #16",
                    "smull v2.8h, v0.8b, v1.8b",
                    "smull2 v3.8h, v0.16b, v1.16b",
                    "sadalp v4.4s, v2.8h",
                    "sadalp v4.4s, v3.8h",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "addv s4, v4.4s",
                    "umov {out:w}, v4.s[0]",
                    wp = inout(reg) w_ptr,
                    ap = inout(reg) a_ptr,
                    cnt = inout(reg) cnt => _,
                    out = lateout(reg) block_sum,
                    out("v0") _,
                    out("v1") _,
                    out("v2") _,
                    out("v3") _,
                    out("v4") _,
                    options(nostack, readonly)
                );
            }
            total += i64::from(block_sum);
            rem -= block;
        }
    }

    let tail_start = chunks * 16;
    for i in tail_start..n {
        total += i64::from(weights[i]) * i64::from(activations[i]);
    }
    total
}

/// Bare-metal ARM64 NEON FMLS kernel: `dst[i] -= coeff * src[i]` (`fmls v0.4s, v1.4s, v2.4s`).
///
/// Directly accelerates rank-one directional weight modification (`W' = W - alpha * d (d^T W)`).
#[inline]
pub fn rank1_sub_f32_neon_asm(dst: &mut [f32], src: &[f32], coeff: f32) {
    let n = dst.len().min(src.len());
    let quads = n / 4;

    if quads > 0 {
        let d_ptr = dst.as_mut_ptr();
        let s_ptr = src.as_ptr();
        let cnt = quads;
        let coeff_bits = coeff.to_bits();
        // SAFETY: `d_ptr` and `s_ptr` have at least `quads * 4` valid `f32` elements;
        // `d_ptr` is uniquely borrowed via `&mut [f32]`.
        unsafe {
            asm!(
                "dup v2.4s, {c:w}",
                "2:",
                "ld1 {{v0.4s}}, [{dp}]",
                "ld1 {{v1.4s}}, [{sp}], #16",
                "fmls v0.4s, v1.4s, v2.4s",
                "st1 {{v0.4s}}, [{dp}], #16",
                "subs {cnt}, {cnt}, #1",
                "b.ne 2b",
                dp = inout(reg) d_ptr => _,
                sp = inout(reg) s_ptr => _,
                cnt = inout(reg) cnt => _,
                c = in(reg) coeff_bits,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                options(nostack)
            );
        }
    }

    let tail_start = quads * 4;
    for i in tail_start..n {
        dst[i] -= coeff * src[i];
    }
}

/// Bare-metal ARM64 NEON FMLA outer-product GEMM: `C[m x n] = A[m x k] * B[k x n]`.
///
/// Streams row-major `C[i, :] += A[i, l] * B[l, :]` using 4-wide `fmla v0.4s, v1.4s, v2.4s`
/// so all memory accesses are contiguous (unit stride in L1 cache).
pub fn gemm_f32_neon_asm(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    c[..m * n].fill(0.0);
    let quads = n / 4;
    let tail_start = quads * 4;

    for i in 0..m {
        let c_row = &mut c[i * n..(i + 1) * n];
        let a_row = &a[i * k..(i + 1) * k];
        for (l, &a_il) in a_row.iter().enumerate() {
            if a_il == 0.0 {
                continue;
            }
            let b_row = &b[l * n..(l + 1) * n];
            if quads > 0 {
                let cp = c_row.as_mut_ptr();
                let bp = b_row.as_ptr();
                let cnt = quads;
                let a_bits = a_il.to_bits();
                // SAFETY: `cp` and `bp` cover `quads * 4 <= n` valid `f32` elements.
                unsafe {
                    asm!(
                        "dup v2.4s, {a:w}",
                        "2:",
                        "ld1 {{v0.4s}}, [{cp}]",
                        "ld1 {{v1.4s}}, [{bp}], #16",
                        "fmla v0.4s, v1.4s, v2.4s",
                        "st1 {{v0.4s}}, [{cp}], #16",
                        "subs {cnt}, {cnt}, #1",
                        "b.ne 2b",
                        cp = inout(reg) cp => _,
                        bp = inout(reg) bp => _,
                        cnt = inout(reg) cnt => _,
                        a = in(reg) a_bits,
                        out("v0") _,
                        out("v1") _,
                        out("v2") _,
                        options(nostack)
                    );
                }
            }
            for j in tail_start..n {
                c_row[j] += a_il * b_row[j];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neon_asm_dot_ternary_matches_scalar_exactly() {
        let n = 1031usize;
        let w: Vec<i8> = (0..n).map(|i| (i % 3) as i8 - 1).collect();
        let a: Vec<i8> = (0..n)
            .map(|i| (((i * 13) % 251) as i32 - 125) as i8)
            .collect();
        let expected: i64 = w
            .iter()
            .zip(&a)
            .map(|(&x, &y)| i64::from(x) * i64::from(y))
            .sum();
        assert_eq!(dot_ternary_i8_neon_asm(&w, &a), expected);
    }

    #[test]
    fn neon_asm_rank1_sub_matches_scalar() {
        let mut dst: Vec<f32> = (0..259).map(|i| (i as f32 * 0.17).sin()).collect();
        let mut expected = dst.clone();
        let src: Vec<f32> = (0..259).map(|i| (i as f32 * 0.31).cos()).collect();
        let coeff = 0.65_f32;
        rank1_sub_f32_neon_asm(&mut dst, &src, coeff);
        for (e, &s) in expected.iter_mut().zip(&src) {
            *e -= coeff * s;
        }
        for (a, b) in dst.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn neon_asm_gemm_matches_scalar() {
        let (m, n, k) = (17, 19, 13);
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32 - 5.0) * 0.2).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i % 7) as f32 - 3.0) * 0.3).collect();
        let mut c_asm = vec![0.0f32; m * n];
        let mut c_ref = vec![0.0f32; m * n];
        gemm_f32_neon_asm(&a, &b, &mut c_asm, m, n, k);
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for l in 0..k {
                    s += a[i * k + l] * b[l * n + j];
                }
                c_ref[i * n + j] = s;
            }
        }
        for (x, y) in c_asm.iter().zip(&c_ref) {
            assert!((x - y).abs() < 1e-4, "{x} vs {y}");
        }
    }
}
