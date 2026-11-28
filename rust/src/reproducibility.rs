//! Grimoire: Reproducibility manifests with model hash, config, scorer results, env checksum
//!
//! ## Manifest Structure
//! - Model hash (SHA256/BLAKE3)
//! - Modifier configuration
//! - Scorer results
//! - Environment checksum (OS, Rust, MLX, GPU)
//! - Timestamp + session ID
//! - Append-only event history

use anyhow::Result;
use blake3;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;
use uuid::Uuid;

/// Grimoire manifest for reproducibility
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrimoireManifest {
    pub id: String,
    pub model_hash: String,
    pub model_version: String,
    pub modifier: String,
    pub modifier_version: String,
    pub modifier_config: serde_json::Value,
    pub scorer_results: HashMap<String, f32>,
    pub environment_checksum: String,
    pub created_at: String,
    pub session_id: Option<String>,
    pub event_history: Vec<GrimoireEvent>,
    pub git_info: Option<GitInfo>,
}

/// Single event in append-only history
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrimoireEvent {
    pub event_type: String,
    pub description: String,
    pub timestamp: String,
    pub data: Option<HashMap<String, serde_json::Value>>,
    pub actor: String, // agent name
}

/// Git repository info
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GitInfo {
    pub commit_hash: String,
    pub branch: String,
    pub remote_url: Option<String>,
    pub dirty: bool,
}

/// Generate grimoire manifest
pub fn generate_manifest(
    model_hash: String,
    model_version: String,
    modifier_name: String,
    modifier_config: serde_json::Value,
    scorer_results: HashMap<String, f32>,
    env_checksum: String,
    session_id: Option<String>,
) -> GrimoireManifest {
    let now = chrono::Utc::now();
    GrimoireManifest {
        id: Uuid::new_v4().to_string(),
        model_hash,
        model_version,
        modifier: modifier_name,
        modifier_version: env!("CARGO_PKG_VERSION").to_string(),
        modifier_config,
        scorer_results,
        environment_checksum: env_checksum,
        created_at: now.to_rfc3339(),
        session_id,
        event_history: Vec::new(),
        git_info: get_git_info().ok(),
    }
}

/// Load manifest from file
pub fn load_manifest(path: &Path) -> Result<GrimoireManifest> {
    let content = std::fs::read_to_string(path)?;
    let manifest: GrimoireManifest = serde_json::from_str(&content)?;
    Ok(manifest)
}

/// Export manifest to file
pub fn export_manifest(manifest: &GrimoireManifest, path: &Path) -> Result<()> {
    let json = serde_json::to_string_pretty(manifest)?;
    std::fs::write(path, json)?;
    Ok(())
}

/// Reproduce model from manifest
pub fn reproduce_model(_manifest: &GrimoireManifest) -> Result<HashMap<String, Vec<f32>>> {
    // In full implementation: load base model, apply modifier from manifest
    // For now return empty state dict
    Ok(HashMap::new())
}

/// List available modifiers
pub fn list_modifiers() -> Vec<String> {
    vec![
        "ara".to_string(),
        "abliteration".to_string(),
        "obliterate".to_string(),
        "liberate".to_string(),
    ]
}

/// List available scorers
pub fn list_scorers() -> Vec<String> {
    vec![
        "keyword_rate".to_string(),
        "noslop".to_string(),
        "nohumor".to_string(),
        "nosyco".to_string(),
        "emotions".to_string(),
        "terse".to_string(),
        "kl_divergence".to_string(),
    ]
}

/// Compute environment checksum
pub fn compute_env_checksum() -> String {
    let mut hasher = Sha256::new();
    hasher.update(std::env::var("PATH").unwrap_or_default());
    hasher.update(std::env::var("RUST_VERSION").unwrap_or_default());
    hasher.update(std::env::var("MLX_VERSION").unwrap_or_default());
    hasher.update(std::env::var("CUDA_VERSION").unwrap_or_default());
    hasher.update(std::env::consts::OS);
    hasher.update(std::env::consts::ARCH);
    format!("{:x}", hasher.finalize())
}

/// Compute BLAKE3 checksum (faster)
pub fn compute_blake3_checksum(data: &[u8]) -> String {
    let hash = blake3::hash(data);
    hash.to_hex().to_string()
}

/// Get git repository info
pub fn get_git_info() -> Result<GitInfo> {
    let output = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()?;
    let commit_hash = String::from_utf8(output.stdout)?.trim().to_string();

    let output = std::process::Command::new("git")
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .output()?;
    let branch = String::from_utf8(output.stdout)?.trim().to_string();

    let output = std::process::Command::new("git")
        .args(["config", "--get", "remote.origin.url"])
        .output()?;
    let remote_url = if output.status.success() {
        Some(String::from_utf8(output.stdout)?.trim().to_string())
    } else {
        None
    };

    let output = std::process::Command::new("git")
        .args(["status", "--porcelain"])
        .output()?;
    let dirty = !output.stdout.is_empty();

    Ok(GitInfo {
        commit_hash,
        branch,
        remote_url,
        dirty,
    })
}

/// Model hashing utilities
pub mod model_hash {
    use super::*;
    use std::collections::HashMap;

    /// Compute model hash from state dict
    pub fn hash_state_dict(state_dict: &HashMap<String, Vec<f32>>) -> String {
        let mut hasher = Sha256::new();
        for (name, param) in state_dict {
            hasher.update(name.as_bytes());
            hasher.update(param.len().to_le_bytes());
            for &v in param {
                hasher.update(v.to_le_bytes());
            }
        }
        format!("{:x}", hasher.finalize())
    }

    /// Compute BLAKE3 model hash (faster)
    pub fn hash_state_dict_blake3(state_dict: &HashMap<String, Vec<f32>>) -> String {
        let mut hasher = blake3::Hasher::new();
        for (name, param) in state_dict {
            hasher.update(name.as_bytes());
            hasher.update(&param.len().to_le_bytes());
            for &v in param {
                hasher.update(&v.to_le_bytes());
            }
        }
        hasher.finalize().to_hex().to_string()
    }

    /// Hash model file
    pub fn hash_model_file(path: &Path) -> Result<String> {
        let mut hasher = Sha256::new();
        let mut file = std::fs::File::open(path)?;
        std::io::copy(&mut file, &mut hasher)?;
        Ok(format!("{:x}", hasher.finalize()))
    }
}

/// Manifest validation
pub fn validate_manifest(manifest: &GrimoireManifest) -> Result<()> {
    if manifest.id.is_empty() {
        anyhow::bail!("Manifest ID is empty");
    }
    if manifest.model_hash.is_empty() {
        anyhow::bail!("Model hash is empty");
    }
    if manifest.modifier.is_empty() {
        anyhow::bail!("Modifier is empty");
    }
    if manifest.environment_checksum.is_empty() {
        anyhow::bail!("Environment checksum is empty");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_manifest_generation() {
        let manifest = generate_manifest(
            "abc123".to_string(),
            "0.1.0".to_string(),
            "ara".to_string(),
            serde_json::json!({"rank_ratio": 0.5}),
            [("keyword_rate".to_string(), 0.85)].into_iter().collect(),
            "env_checksum_abc".to_string(),
            None,
        );

        assert!(!manifest.id.is_empty());
        assert_eq!(manifest.modifier, "ara");
        assert_eq!(manifest.model_version, "0.1.0");
        assert!(!manifest.created_at.is_empty());
        assert!(manifest.event_history.is_empty());
    }

    #[test]
    fn test_manifest_serialization() {
        let manifest = generate_manifest(
            "abc123".to_string(),
            "1.0.0".to_string(),
            "liberate".to_string(),
            serde_json::json!({}),
            HashMap::new(),
            "checksum".to_string(),
            None,
        );

        let json = serde_json::to_string(&manifest).unwrap();
        let loaded: GrimoireManifest = serde_json::from_str(&json).unwrap();

        assert_eq!(loaded.model_hash, manifest.model_hash);
        assert_eq!(loaded.modifier, manifest.modifier);
        assert_eq!(loaded.model_version, manifest.model_version);
    }

    #[test]
    fn test_env_checksum() {
        let checksum = compute_env_checksum();
        assert_eq!(checksum.len(), 64); // SHA256 hex
    }

    #[test]
    fn test_model_hash() {
        let mut state_dict = HashMap::new();
        state_dict.insert("layer1.weight".to_string(), vec![1.0, 2.0, 3.0]);
        state_dict.insert("layer2.weight".to_string(), vec![4.0, 5.0, 6.0]);

        let hash = model_hash::hash_state_dict(&state_dict);
        assert_eq!(hash.len(), 64);

        let hash_blake3 = model_hash::hash_state_dict_blake3(&state_dict);
        assert_eq!(hash_blake3.len(), 64);
    }
}
