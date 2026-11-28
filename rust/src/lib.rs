//! `llm-believes`: Training-free LLM modification powered by `ospop-core` (v1.6.0)
//!
//! ## Architecture
//! - **Omnispherepop Bridge (`ospop_bridge`)**: Zero-unsafe `.safetensors` IO, Ablagent/DWMIP
//!   rank-one directional ablation with `arXiv:2611.00665` 1.58-bit deployed-precision audit,
//!   Any-Rate progressive planes (`arXiv:2611.34402`), JNSP order-independent patch stacking
//!   (`arXiv:2611.17103`), and LoopKit Karpathy Ratchet + `llm-wiki` Grimoire graphs.
//! - **Modifiers**: ARA, Abliteration (DWMIP), Obliterate (spherepop), Liberate (5-stage).
//! - **Scorers**: 7 behavior measurement plugins (`keyword_rate`, `noslop`, `nohumor`, `nosyco`,
//!   `emotions`, `terse`, `kl_divergence`).
//! - **Kernels & Quant**: Scalar + SpherePop 4-trit/5-trit kernels (`ospop-core`) + MXFP4/MXFP8/NVFP4/Affine.
//! - **Grimoire**: Append-only reproducibility manifests (SHA-256 / BLAKE3, env checksum, event history).

#![warn(clippy::all)]

#[cfg(target_arch = "aarch64")]
pub mod asm_neon;
pub mod config;
pub mod kernels;
pub mod modifier;
pub mod ospop_bridge;
pub mod quant;
pub mod reproducibility;
pub mod scorer;

/// Crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub use config::{
    get_default_config, load_heretic_config, Config, ModelConfig, ModifierConfig,
    OptimizationConfig, OutputConfig, ReproducibilityConfig, ScorerConfig, HERETIC_CONFIGS,
};
pub use kernels::{
    get_best_kernels, AblationKernel, KernelContext, MatMulKernel, QuantKernel, SpherePopKernel,
};
pub use modifier::{
    AblationKernelType, ArbitraryRankAblation, DirectionalAblation, Liberate, LiberateStage,
    Modifier, ModifierFactory, Obliterate,
};
pub use ospop_bridge::{
    apply_dwm_with_grimoire, encode_anyrate_artifact, infer_matrix_shape,
    load_safetensors_state_dict, run_ratchet_with_grimoire, stack_patches_jnsp, DwmBeliefRun,
    RatchetBeliefRun,
};
pub use ospop_core::{self, dwm::DirectionAxis, loopkit::LoopGoal};
pub use reproducibility::{
    compute_blake3_checksum, compute_env_checksum, export_manifest, generate_manifest,
    load_manifest, reproduce_model, validate_manifest, GrimoireEvent, GrimoireManifest,
};
pub use scorer::{
    EmotionScorer, KLDivergenceScorer, KeywordRateScorer, NoHumorScorer, NoSlopScorer,
    NoSycophancyScorer, Scorer, ScorerFactory, TerseScorer,
};

/// Quick integrity check across core scorers, modifiers, and `ospop-core`.
pub fn check_integrity() -> bool {
    let _ = VERSION;
    let _ = KeywordRateScorer::default();
    let _ = ArbitraryRankAblation::default();
    let _ = ospop_core::loopkit::LOOPKIT_SCHEMA_V1;
    true
}

/// List available scorers.
pub fn list_scorers() -> Vec<&'static str> {
    vec![
        "keyword_rate",
        "noslop",
        "nohumor",
        "nosyco",
        "emotions",
        "terse",
        "kl_divergence",
    ]
}

/// List available modifiers.
pub fn list_modifiers() -> Vec<&'static str> {
    vec!["ara", "abliteration", "obliterate", "liberate"]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version() {
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn test_integrity() {
        assert!(check_integrity());
    }

    #[test]
    fn test_list_scorers() {
        assert_eq!(list_scorers().len(), 7);
    }

    #[test]
    fn test_list_modifiers() {
        assert_eq!(list_modifiers().len(), 4);
    }
}
