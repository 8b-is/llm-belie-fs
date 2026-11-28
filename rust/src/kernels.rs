//! Hardware-accelerated kernels: SIMD/NEON/AMX assembly + MLX-QUANT
//!
//! ## Kernel Types
//! - **MatMulKernel**: GEMM with NEON/AMX/FMA acceleration
//! - **QuantKernel**: mxfp4/mxfp8/nvfp4/affine quantization
//! - **AblationKernel**: Rank ablation with spherepop ternary logic
//! - **SpherePopKernel**: 8b-is ternary frame operations

use anyhow::Result;
use std::sync::Arc;

/// Kernel execution context with hardware capabilities
#[derive(Debug, Clone)]
pub struct KernelContext {
    pub has_neon: bool,
    pub has_amx: bool,
    pub has_fma: bool,
    pub has_metal: bool,
    pub cpu_features: CpuFeatures,
    pub mlx_device: Option<MlxDevice>,
}

#[derive(Debug, Clone, Default)]
pub struct CpuFeatures {
    pub neon: bool,
    pub sve: bool,
    pub sve2: bool,
    pub amx: bool,
    pub fma: bool,
    pub avx2: bool,
    pub avx512f: bool,
    pub avx512bf16: bool,
}

#[derive(Debug, Clone)]
pub struct MlxDevice {
    pub device_id: usize,
    pub memory_limit: usize,
    pub compute_units: u32,
}

impl KernelContext {
    pub fn detect() -> Self {
        #[cfg(target_arch = "aarch64")]
        let (neon, sve, sve2) = (true, false, false);
        #[cfg(target_arch = "x86_64")]
        let (neon, sve, sve2) = (false, false, false);

        Self {
            has_neon: neon,
            has_amx: false, // Apple M-series AMX
            has_fma: cfg!(target_feature = "fma"),
            has_metal: cfg!(target_os = "macos"),
            cpu_features: CpuFeatures {
                neon,
                sve,
                sve2,
                amx: false,
                fma: cfg!(target_feature = "fma"),
                avx2: cfg!(target_feature = "avx2"),
                avx512f: cfg!(target_feature = "avx512f"),
                avx512bf16: cfg!(target_feature = "avx512bf16"),
            },
            mlx_device: None,
        }
    }

    pub fn with_mlx(mut self, device_id: usize) -> Self {
        self.mlx_device = Some(MlxDevice {
            device_id,
            memory_limit: 24 * 1024 * 1024 * 1024, // 24GB unified
            compute_units: 40,
        });
        self
    }
}

/// MatMul kernel trait for hardware-accelerated GEMM
pub trait MatMulKernel: Send + Sync {
    fn name(&self) -> &str;
    fn gemm_f32(&self, a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize);
    fn gemm_f16(
        &self,
        a: &[half::f16],
        b: &[half::f16],
        c: &mut [half::f16],
        m: usize,
        n: usize,
        k: usize,
    );
    fn gemm_bf16(
        &self,
        a: &[half::bf16],
        b: &[half::bf16],
        c: &mut [half::bf16],
        m: usize,
        n: usize,
        k: usize,
    );
    fn gemm_int8(&self, a: &[i8], b: &[i8], c: &mut [i32], m: usize, n: usize, k: usize);
}

/// Quantization kernel trait
pub trait QuantKernel: Send + Sync {
    fn name(&self) -> &str;
    fn quantize_mxfp4(&self, input: &[f32], output: &mut [u8], group_size: usize) -> Result<()>;
    fn quantize_mxfp8(&self, input: &[f32], output: &mut [u8], group_size: usize) -> Result<()>;
    fn quantize_nvfp4(&self, input: &[f32], output: &mut [u8], group_size: usize) -> Result<()>;
    fn quantize_affine(
        &self,
        input: &[f32],
        output: &mut [u8],
        bits: u8,
        group_size: usize,
    ) -> Result<()>;
    fn dequantize_mxfp4(&self, input: &[u8], output: &mut [f32], group_size: usize) -> Result<()>;
}

/// Ablation kernel for weight modification
pub trait AblationKernel: Send + Sync {
    fn name(&self) -> &str;
    fn zero_ranks_f32(
        &self,
        weight: &mut [f32],
        out_features: usize,
        in_features: usize,
        rank_ratio: f32,
        sphere_pop: bool,
    );
    fn zero_ranks_f16(
        &self,
        weight: &mut [half::f16],
        out_features: usize,
        in_features: usize,
        rank_ratio: f32,
        sphere_pop: bool,
    );
    fn directional_ablate_f32(
        &self,
        weight: &mut [f32],
        out_features: usize,
        in_features: usize,
        direction: &[f32],
    );
    fn adaptive_ablate_f32(
        &self,
        weight: &mut [f32],
        out_features: usize,
        in_features: usize,
        scores: &[f32],
    );
}

/// SpherePop ternary kernel for 8b-is framework
pub trait SpherePopKernel: Send + Sync {
    fn name(&self) -> &str;
    fn frame_pack_4trit(&self, input: &[i8], output: &mut [u8]) -> Result<()>;
    fn frame_pack_5trit(&self, input: &[i8], output: &mut [u8]) -> Result<()>;
    fn frame_unpack(&self, input: &[u8], output: &mut [i8], trits: usize) -> Result<()>;
    fn ternary_matmul(
        &self,
        a: &[i8],
        b: &[i8],
        c: &mut [i32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()>;
    fn admissible_pop(&self, state: &mut [u8], frontier: &[u8]) -> Result<usize>;
}

/// Default scalar fallback implementations
pub mod scalar {
    use super::*;

    pub struct ScalarMatMul;
    impl MatMulKernel for ScalarMatMul {
        fn name(&self) -> &str {
            "scalar"
        }
        fn gemm_f32(&self, a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for l in 0..k {
                        sum += a[i * k + l] * b[l * n + j];
                    }
                    c[i * n + j] = sum;
                }
            }
        }
        fn gemm_f16(
            &self,
            _a: &[half::f16],
            _b: &[half::f16],
            _c: &mut [half::f16],
            _m: usize,
            _n: usize,
            _k: usize,
        ) {
            unimplemented!("Use assembly for f16")
        }
        fn gemm_bf16(
            &self,
            _a: &[half::bf16],
            _b: &[half::bf16],
            _c: &mut [half::bf16],
            _m: usize,
            _n: usize,
            _k: usize,
        ) {
            unimplemented!("Use assembly for bf16")
        }
        fn gemm_int8(&self, _a: &[i8], _b: &[i8], _c: &mut [i32], _m: usize, _n: usize, _k: usize) {
            unimplemented!("Use assembly for int8")
        }
    }

    pub struct ScalarQuant;
    impl QuantKernel for ScalarQuant {
        fn name(&self) -> &str {
            "scalar"
        }
        fn quantize_mxfp4(
            &self,
            _input: &[f32],
            _output: &mut [u8],
            _group_size: usize,
        ) -> Result<()> {
            unimplemented!()
        }
        fn quantize_mxfp8(
            &self,
            _input: &[f32],
            _output: &mut [u8],
            _group_size: usize,
        ) -> Result<()> {
            unimplemented!()
        }
        fn quantize_nvfp4(
            &self,
            _input: &[f32],
            _output: &mut [u8],
            _group_size: usize,
        ) -> Result<()> {
            unimplemented!()
        }
        fn quantize_affine(
            &self,
            _input: &[f32],
            _output: &mut [u8],
            _bits: u8,
            _group_size: usize,
        ) -> Result<()> {
            unimplemented!()
        }
        fn dequantize_mxfp4(
            &self,
            _input: &[u8],
            _output: &mut [f32],
            _group_size: usize,
        ) -> Result<()> {
            unimplemented!()
        }
    }

    pub struct ScalarAblation;
    impl AblationKernel for ScalarAblation {
        fn name(&self) -> &str {
            "scalar"
        }
        fn zero_ranks_f32(
            &self,
            weight: &mut [f32],
            out_features: usize,
            in_features: usize,
            rank_ratio: f32,
            sphere_pop: bool,
        ) {
            let total = out_features * in_features;
            let ranks_to_zero = ((total as f32) * rank_ratio) as usize;
            if sphere_pop {
                // Spherepop: zero outermost ranks (first and last quarter)
                let quarter = total / 4;
                let front_end = quarter.min(ranks_to_zero / 2).min(weight.len());
                weight[..front_end].fill(0.0);
                let back_start = total.saturating_sub(quarter).min(weight.len());
                let back_end = total.min(back_start + ranks_to_zero / 2).min(weight.len());
                weight[back_start..back_end].fill(0.0);
            } else {
                let end = ranks_to_zero.min(total).min(weight.len());
                weight[..end].fill(0.0);
            }
        }
        fn zero_ranks_f16(
            &self,
            _weight: &mut [half::f16],
            _out_features: usize,
            _in_features: usize,
            _rank_ratio: f32,
            _sphere_pop: bool,
        ) {
            unimplemented!("Use assembly for f16")
        }
        fn directional_ablate_f32(
            &self,
            weight: &mut [f32],
            _out_features: usize,
            _in_features: usize,
            direction: &[f32],
        ) {
            for (w, d) in weight.iter_mut().zip(direction.iter()) {
                *w -= 0.1 * d.signum() * w.abs();
            }
        }
        fn adaptive_ablate_f32(
            &self,
            weight: &mut [f32],
            _out_features: usize,
            _in_features: usize,
            scores: &[f32],
        ) {
            for (w, s) in weight.iter_mut().zip(scores.iter()) {
                *w *= 1.0 - s * 0.5;
            }
        }
    }

    pub struct ScalarSpherePop;
    impl SpherePopKernel for ScalarSpherePop {
        fn name(&self) -> &str {
            "ospop-core-spherepop"
        }
        fn frame_pack_4trit(&self, input: &[i8], output: &mut [u8]) -> Result<()> {
            let trits: Vec<ospop_core::Trit> = input
                .iter()
                .map(|&v| match v.cmp(&0) {
                    std::cmp::Ordering::Less => ospop_core::Trit::Neg,
                    std::cmp::Ordering::Equal => ospop_core::Trit::Zero,
                    std::cmp::Ordering::Greater => ospop_core::Trit::Pos,
                })
                .collect();
            let packed = ospop_core::ternary::pack(&trits);
            if output.len() < packed.len() {
                anyhow::bail!(
                    "output buffer too small: {} < {}",
                    output.len(),
                    packed.len()
                );
            }
            output[..packed.len()].copy_from_slice(&packed);
            Ok(())
        }
        fn frame_pack_5trit(&self, input: &[i8], output: &mut [u8]) -> Result<()> {
            let trits: Vec<ospop_core::Trit> = input
                .iter()
                .map(|&v| match v.cmp(&0) {
                    std::cmp::Ordering::Less => ospop_core::Trit::Neg,
                    std::cmp::Ordering::Equal => ospop_core::Trit::Zero,
                    std::cmp::Ordering::Greater => ospop_core::Trit::Pos,
                })
                .collect();
            let packed = ospop_core::ultragraph::pack5_trits(&trits);
            if output.len() < packed.len() {
                anyhow::bail!(
                    "output buffer too small: {} < {}",
                    output.len(),
                    packed.len()
                );
            }
            output[..packed.len()].copy_from_slice(&packed);
            Ok(())
        }
        fn frame_unpack(&self, input: &[u8], output: &mut [i8], trits: usize) -> Result<()> {
            let unpacked = ospop_core::ternary::unpack(input, trits)
                .map_err(|e| anyhow::anyhow!("unpack error: {e}"))?;
            if output.len() < unpacked.len() {
                anyhow::bail!(
                    "output buffer too small: {} < {}",
                    output.len(),
                    unpacked.len()
                );
            }
            for (dst, t) in output.iter_mut().zip(unpacked) {
                *dst = match t {
                    ospop_core::Trit::Neg => -1,
                    ospop_core::Trit::Zero => 0,
                    ospop_core::Trit::Pos => 1,
                };
            }
            Ok(())
        }
        fn ternary_matmul(
            &self,
            a: &[i8],
            b: &[i8],
            c: &mut [i32],
            m: usize,
            n: usize,
            k: usize,
        ) -> Result<()> {
            for i in 0..m {
                let row: Vec<ospop_core::Trit> = a[i * k..(i + 1) * k]
                    .iter()
                    .map(|&v| match v.cmp(&0) {
                        std::cmp::Ordering::Less => ospop_core::Trit::Neg,
                        std::cmp::Ordering::Equal => ospop_core::Trit::Zero,
                        std::cmp::Ordering::Greater => ospop_core::Trit::Pos,
                    })
                    .collect();
                for j in 0..n {
                    let col: Vec<i8> = (0..k).map(|l| b[l * n + j]).collect();
                    let dot = ospop_core::ultragraph::dot_ternary_i8(&row, &col)
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                    c[i * n + j] = dot as i32;
                }
            }
            Ok(())
        }
        fn admissible_pop(&self, state: &mut [u8], frontier: &[u8]) -> Result<usize> {
            let mut popped = 0usize;
            for (s, &f) in state.iter_mut().zip(frontier.iter()) {
                if f != 0 && *s != 0 {
                    *s = 0;
                    popped += 1;
                }
            }
            Ok(popped)
        }
    }
}

/// Bundle of active hardware/scalar kernels.
pub type KernelBundle = (
    Arc<dyn MatMulKernel>,
    Arc<dyn QuantKernel>,
    Arc<dyn AblationKernel>,
    Arc<dyn SpherePopKernel>,
);

/// Bare-metal ARM64 NEON inline assembly (`core::arch::asm!`) kernel implementations.
#[cfg(target_arch = "aarch64")]
pub mod neon_asm {
    use super::*;
    use crate::asm_neon;

    pub struct NeonAsmMatMul;
    impl MatMulKernel for NeonAsmMatMul {
        fn name(&self) -> &str {
            "aarch64-neon-asm"
        }
        fn gemm_f32(&self, a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
            asm_neon::gemm_f32_neon_asm(a, b, c, m, n, k);
        }
        fn gemm_f16(
            &self,
            _a: &[half::f16],
            _b: &[half::f16],
            _c: &mut [half::f16],
            _m: usize,
            _n: usize,
            _k: usize,
        ) {
            unimplemented!("use f32 NEON asm or metal feature for f16")
        }
        fn gemm_bf16(
            &self,
            _a: &[half::bf16],
            _b: &[half::bf16],
            _c: &mut [half::bf16],
            _m: usize,
            _n: usize,
            _k: usize,
        ) {
            unimplemented!("use f32 NEON asm or metal feature for bf16")
        }
        fn gemm_int8(&self, a: &[i8], b: &[i8], c: &mut [i32], m: usize, n: usize, k: usize) {
            for i in 0..m {
                let row = &a[i * k..(i + 1) * k];
                for j in 0..n {
                    let col: Vec<i8> = (0..k).map(|l| b[l * n + j]).collect();
                    c[i * n + j] = asm_neon::dot_ternary_i8_neon_asm(row, &col) as i32;
                }
            }
        }
    }

    pub struct NeonAsmSpherePop;
    impl SpherePopKernel for NeonAsmSpherePop {
        fn name(&self) -> &str {
            "aarch64-neon-asm-spherepop"
        }
        fn frame_pack_4trit(&self, input: &[i8], output: &mut [u8]) -> Result<()> {
            scalar::ScalarSpherePop.frame_pack_4trit(input, output)
        }
        fn frame_pack_5trit(&self, input: &[i8], output: &mut [u8]) -> Result<()> {
            scalar::ScalarSpherePop.frame_pack_5trit(input, output)
        }
        fn frame_unpack(&self, input: &[u8], output: &mut [i8], trits: usize) -> Result<()> {
            scalar::ScalarSpherePop.frame_unpack(input, output, trits)
        }
        fn ternary_matmul(
            &self,
            a: &[i8],
            b: &[i8],
            c: &mut [i32],
            m: usize,
            n: usize,
            k: usize,
        ) -> Result<()> {
            for i in 0..m {
                let row = &a[i * k..(i + 1) * k];
                for j in 0..n {
                    let col: Vec<i8> = (0..k).map(|l| b[l * n + j]).collect();
                    c[i * n + j] = asm_neon::dot_ternary_i8_neon_asm(row, &col) as i32;
                }
            }
            Ok(())
        }
        fn admissible_pop(&self, state: &mut [u8], frontier: &[u8]) -> Result<usize> {
            scalar::ScalarSpherePop.admissible_pop(state, frontier)
        }
    }
}

/// Get the best available kernel for the current hardware (bare-metal ARM64 NEON asm on aarch64).
pub fn get_best_kernels(_ctx: &KernelContext) -> KernelBundle {
    #[cfg(target_arch = "aarch64")]
    {
        (
            Arc::new(neon_asm::NeonAsmMatMul),
            Arc::new(scalar::ScalarQuant),
            Arc::new(scalar::ScalarAblation),
            Arc::new(neon_asm::NeonAsmSpherePop),
        )
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        (
            Arc::new(scalar::ScalarMatMul),
            Arc::new(scalar::ScalarQuant),
            Arc::new(scalar::ScalarAblation),
            Arc::new(scalar::ScalarSpherePop),
        )
    }
}
