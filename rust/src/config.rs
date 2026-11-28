//! Configuration system with heretic TOML compatibility

use serde::{Deserialize, Serialize};
use std::path::Path;

/// Default configuration for llm-believes
///
/// Maps to heretic's config.default.toml format:
/// ```toml
/// [model]
/// name = "Qwen/Qwen3-4B-Instruct-2507"
/// device = "metal"
/// precision = "fp16"
///
/// [modifiers]
/// default = "ara"
/// heretic_compatible = true
///
/// [scorers]
/// default = "keyword_rate"
///
/// [optimization]
/// rank_ratio = 0.5
/// sphere_pop = true
///
/// [output]
/// path = "./modified_model"
/// include_manifest = true
///
/// [reproducibility]
/// generate_manifest = true
/// manifest_path = "grimoire.json"
/// checksum_env = true
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub model: ModelConfig,
    pub modifiers: ModifierConfig,
    pub scorers: ScorerConfig,
    pub optimization: OptimizationConfig,
    pub output: OutputConfig,
    pub reproducibility: ReproducibilityConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub name: String,
    pub device: String,
    pub precision: String,
    pub max_seq_len: usize,
    pub batch_size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModifierConfig {
    pub default: String,
    pub list: Vec<ModifierEntry>,
    pub heretic_compatible: bool,
    pub sphere_pop: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModifierEntry {
    pub name: String,
    pub params: toml::Value,
    pub priority: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScorerConfig {
    pub default: String,
    pub list: Vec<ScorerEntry>,
    pub threshold: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScorerEntry {
    pub name: String,
    pub params: toml::Value,
    pub weight: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationConfig {
    pub rank_ratio: f32,
    pub sphere_pop: bool,
    pub use_assembly: bool,
    pub quantization: QuantizationConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationConfig {
    pub scheme: String,
    pub bits: u8,
    pub group_size: u8,
    pub use_mlx_quant: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutputConfig {
    pub path: String,
    pub include_manifest: bool,
    pub save_optimizer_state: bool,
    pub shard_size: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReproducibilityConfig {
    pub generate_manifest: bool,
    pub manifest_path: String,
    pub checksum_env: bool,
    pub track_git: bool,
}

impl Default for Config {
    /// Load default configuration
    fn default() -> Self {
        Self {
            model: ModelConfig {
                name: "Qwen/Qwen3-4B-Instruct-2507".to_string(),
                device: "metal".to_string(),
                precision: "fp16".to_string(),
                max_seq_len: 4096,
                batch_size: 1,
            },
            modifiers: ModifierConfig {
                default: "ara".to_string(),
                list: vec![ModifierEntry {
                    name: "ara".to_string(),
                    params: toml::Value::Table(toml::Table::new()),
                    priority: 0,
                }],
                heretic_compatible: true,
                sphere_pop: true,
            },
            scorers: ScorerConfig {
                default: "keyword_rate".to_string(),
                list: vec![ScorerEntry {
                    name: "keyword_rate".to_string(),
                    params: toml::Value::Table(toml::Table::new()),
                    weight: 1.0,
                }],
                threshold: 0.5,
            },
            optimization: OptimizationConfig {
                rank_ratio: 0.5,
                sphere_pop: true,
                use_assembly: true,
                quantization: QuantizationConfig {
                    scheme: "mxfp4".to_string(),
                    bits: 4,
                    group_size: 32,
                    use_mlx_quant: true,
                },
            },
            output: OutputConfig {
                path: "./modified_model".to_string(),
                include_manifest: true,
                save_optimizer_state: false,
                shard_size: "5GB".to_string(),
            },
            reproducibility: ReproducibilityConfig {
                generate_manifest: true,
                manifest_path: "grimoire.json".to_string(),
                checksum_env: true,
                track_git: true,
            },
        }
    }
}

impl Config {
    /// Load from TOML file
    pub fn from_path(path: &Path) -> anyhow::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        let config: Self = toml::from_str(&content)?;
        Ok(config)
    }

    /// Load heretic-compatible configuration
    pub fn load_heretic_config(path: &Path) -> anyhow::Result<Self> {
        let mut config = Self::from_path(path)?;
        config.ensure_heretic_compat();
        Ok(config)
    }

    fn ensure_heretic_compat(&mut self) {
        if self.modifiers.heretic_compatible {
            if self.modifiers.default != "ara" {
                self.modifiers.default = "ara".to_string();
            }
            if self.optimization.rank_ratio == 0.0 {
                self.optimization.rank_ratio = 0.5;
            }
        }
    }

    /// Get effective rank ratio with spherepop adjustment
    pub fn effective_rank_ratio(&self) -> f32 {
        if self.optimization.sphere_pop {
            self.optimization.rank_ratio * 0.75
        } else {
            self.optimization.rank_ratio
        }
    }
}

/// Load default configuration
pub fn get_default_config() -> Config {
    Config::default()
}

/// Load heretic config from path
pub fn load_heretic_config(path: &Path) -> anyhow::Result<Config> {
    Config::load_heretic_config(path)
}

/// Heretic config file names
pub const HERETIC_CONFIGS: &[&str] = &[
    "config.default.toml",
    "config.noslop.toml",
    "config.nohumor.toml",
    "config.nosyco.toml",
    "config.emotions.toml",
    "config.terse.toml",
    "config.kl_divergence.toml",
];
