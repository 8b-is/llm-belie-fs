//! Bridge to `ospop-core` (v1.7.0): zero-unsafe safetensors IO, Ablagent/DWMIP
//! directional weight modification, 1.58-bit `.ospop.safetensors` delta patches,
//! JNSP order-independent patch stacking, Any-Rate progressive planes, and
//! LoopKit Karpathy Ratchet + `llm-wiki` Grimoire graphs.

use crate::reproducibility::{
    compute_env_checksum, generate_manifest, model_hash, GrimoireEvent, GrimoireManifest,
};
use anyhow::{anyhow, Result};
use ospop_core::{
    anyrate, delta,
    dwm::{self, BoundDirection, DirectionAxis, DwmEvidenceReceipt, DwmGatePolicy},
    loopkit::{self, LoopGoal, LoopRunReport},
    safetensors,
};
use std::collections::HashMap;
use std::path::Path;

/// Outcome of a verified DWM directional intervention with Grimoire receipt and 1.58b patch.
#[derive(Debug, Clone)]
pub struct DwmBeliefRun {
    /// Modified flat weight tensor (`W' = W - alpha * d (d^T W)`).
    pub modified_weights: Vec<f32>,
    /// Evidence-first DWM receipt (attenuation, 1.58b deployed-precision drift, replay check, policy gates).
    pub receipt: DwmEvidenceReceipt,
    /// Portable `.ospop.safetensors` 5-trit (1.6 bpw) patch bytes.
    pub patch_bytes: Vec<u8>,
    /// Reproducibility Grimoire manifest populated with append-only event history.
    pub grimoire: GrimoireManifest,
}

/// Outcome of a LoopKit Karpathy Ratchet + `llm-wiki` search linked to a Grimoire manifest.
#[derive(Debug, Clone)]
pub struct RatchetBeliefRun {
    /// Full LoopKit report (`KEEP`/`REVERT`/`BLOCKED` ledger, lineage, `llm-wiki` Markdown).
    pub report: LoopRunReport,
    /// Reproducibility Grimoire manifest with every ratchet step recorded in `event_history`.
    pub grimoire: GrimoireManifest,
}

/// Load a real `.safetensors` checkpoint (F32, F16, or BF16) into a flat f32 state dict
/// using `ospop-core`'s zero-unsafe reader.
pub fn load_safetensors_state_dict(path: &Path) -> Result<HashMap<String, Vec<f32>>> {
    let raw = std::fs::read(path)?;
    let tensors = safetensors::read(&raw).map_err(|e| anyhow!("safetensors read error: {e}"))?;
    Ok(safetensors::into_map(tensors).into_iter().collect())
}

/// Infer a `[rows, cols]` matrix shape from a flat tensor length (preferring explicit `rows`).
pub fn infer_matrix_shape(len: usize, explicit_rows: Option<usize>) -> Result<[usize; 2]> {
    if len == 0 {
        anyhow::bail!("cannot infer matrix shape for empty tensor");
    }
    if let Some(r) = explicit_rows {
        if r == 0 || !len.is_multiple_of(r) {
            anyhow::bail!("rows {r} does not divide tensor length {len}");
        }
        return Ok([r, len / r]);
    }
    let root = (len as f64).sqrt() as usize;
    for r in (1..=root).rev() {
        if len.is_multiple_of(r) {
            return Ok([r, len / r]);
        }
    }
    Ok([1, len])
}

/// Execute evidence-first Directional Weight Modification (Ablagent / DWMIP + `arXiv:2611.00665`
/// deployed 1.58-bit precision audit), pack a portable `.ospop.safetensors` 5-trit patch, and emit
/// a Grimoire manifest with full append-only provenance.
pub fn apply_dwm_with_grimoire(
    tensor_name: &str,
    weights: &[f32],
    rows: Option<usize>,
    alpha: f32,
    axis: DirectionAxis,
    group_size: usize,
    strict_release_gate: bool,
) -> Result<DwmBeliefRun> {
    let shape = infer_matrix_shape(weights.len(), rows)?;
    let dir = BoundDirection::from_dominant_singular(tensor_name, weights, shape, axis)
        .map_err(|e| anyhow!("{e}"))?;
    let policy = DwmGatePolicy {
        require_external_eval: strict_release_gate,
        ..DwmGatePolicy::default()
    };

    let (modified_weights, receipt) =
        dwm::execute_dwm(weights, &dir, alpha, group_size, policy).map_err(|e| anyhow!("{e}"))?;

    let patch = delta::encode_delta(tensor_name, weights, &modified_weights, group_size, false)
        .map_err(|e| anyhow!("{e}"))?;
    let patch_bytes = delta::write_delta_safetensors(&patch).map_err(|e| anyhow!("{e}"))?;

    let mut state_map = HashMap::new();
    state_map.insert(tensor_name.to_string(), weights.to_vec());
    let base_hash = model_hash::hash_state_dict_blake3(&state_map);

    let mut scores = HashMap::new();
    scores.insert(
        "directional_attenuation".to_string(),
        receipt.directional_attenuation as f32,
    );
    scores.insert(
        "post_158b_attenuation".to_string(),
        receipt.post_158b_attenuation as f32,
    );
    scores.insert(
        "deployed_precision_drift".to_string(),
        receipt.deployed_precision_drift as f32,
    );
    scores.insert(
        "rel_frobenius_delta".to_string(),
        receipt.rel_frobenius_delta as f32,
    );

    let mut grimoire = generate_manifest(
        base_hash,
        env!("CARGO_PKG_VERSION").to_string(),
        format!("ospop_dwm_{}", axis.as_str()),
        serde_json::json!({
            "tensor": tensor_name,
            "shape": shape,
            "alpha": alpha,
            "axis": axis.as_str(),
            "group_size": group_size,
            "strict_release_gate": strict_release_gate,
            "patch_bytes": patch_bytes.len(),
        }),
        scores,
        compute_env_checksum(),
        None,
    );
    grimoire.event_history.push(GrimoireEvent {
        event_type: "ospop.dwm.executed".to_string(),
        description: format!(
            "DWM {} alpha={alpha:.2} on {tensor_name}: gate={} replay_ok={} patch={}B",
            axis.as_str(),
            receipt.decision.status,
            receipt.replay_ok,
            patch_bytes.len()
        ),
        timestamp: chrono::Utc::now().to_rfc3339(),
        data: Some(
            [
                (
                    "direction_digest".to_string(),
                    serde_json::json!(receipt.direction_digest),
                ),
                (
                    "candidate_digest".to_string(),
                    serde_json::json!(receipt.candidate_digest),
                ),
                (
                    "gate_status".to_string(),
                    serde_json::json!(receipt.decision.status),
                ),
            ]
            .into_iter()
            .collect(),
        ),
        actor: "ospop-core/dwm".to_string(),
    });

    Ok(DwmBeliefRun {
        modified_weights,
        receipt,
        patch_bytes,
        grimoire,
    })
}

/// Execute an autonomous Karpathy Ratchet Loop (`ospop-core::loopkit`) over either
/// quantization (`LoopGoal::Quantize`) or DWM (`LoopGoal::Dwm`) hypotheses and capture
/// every `KEEP` / `REVERT` / `BLOCKED` step inside a `GrimoireManifest`.
pub fn run_ratchet_with_grimoire(
    goal: LoopGoal,
    tensor_name: &str,
    weights: &[f32],
    rows: Option<usize>,
    axis: DirectionAxis,
    group_size: usize,
    budget: usize,
) -> Result<RatchetBeliefRun> {
    let report = match goal {
        LoopGoal::Quantize => {
            loopkit::run_quantize_ratchet(tensor_name, weights, group_size, budget)
                .map_err(|e| anyhow!("{e}"))?
        }
        LoopGoal::Dwm => {
            let shape = infer_matrix_shape(weights.len(), rows)?;
            loopkit::run_dwm_ratchet(tensor_name, weights, shape, axis, group_size, budget)
                .map_err(|e| anyhow!("{e}"))?
        }
    };

    let mut state_map = HashMap::new();
    state_map.insert(tensor_name.to_string(), weights.to_vec());
    let base_hash = model_hash::hash_state_dict_blake3(&state_map);

    let mut scores = HashMap::new();
    scores.insert(report.best_metric_name.clone(), report.best_metric as f32);
    scores.insert("kept_count".to_string(), report.kept_count as f32);
    scores.insert("blocked_count".to_string(), report.blocked_count as f32);

    let mut grimoire = generate_manifest(
        base_hash,
        env!("CARGO_PKG_VERSION").to_string(),
        format!("ospop_loopkit_{}", goal.as_str()),
        serde_json::json!({
            "schema_version": report.schema_version,
            "tensor": tensor_name,
            "budget": report.budget,
            "best_node_id": report.best_node_id,
            "best_hypothesis": report.best_hypothesis,
            "lineage": report.lineage,
        }),
        scores,
        compute_env_checksum(),
        None,
    );

    for step in &report.ledger {
        grimoire.event_history.push(GrimoireEvent {
            event_type: format!("loopkit.{}", step.verdict.as_str().to_lowercase()),
            description: format!(
                "step {} [{}] {}: {:.4e} -> {:.4e} ({})",
                step.step,
                step.verdict.as_str(),
                step.hypothesis,
                step.metric_before,
                step.metric_after,
                step.reason
            ),
            timestamp: chrono::Utc::now().to_rfc3339(),
            data: Some(
                [
                    ("node_id".to_string(), serde_json::json!(step.node_id)),
                    ("parent_id".to_string(), serde_json::json!(step.parent_id)),
                    (
                        "artifact_digest".to_string(),
                        serde_json::json!(step.artifact_digest),
                    ),
                    ("frozen".to_string(), serde_json::json!(step.frozen)),
                ]
                .into_iter()
                .collect(),
            ),
            actor: "ospop-core/loopkit".to_string(),
        });
    }

    Ok(RatchetBeliefRun { report, grimoire })
}

/// Encode a tensor into a single progressive Any-Rate `.ospop.safetensors` artifact
/// (`arXiv:2611.34402`, `1..=4` nested 5-trit residual planes: `1.6 -> 4.8 bpw`).
pub fn encode_anyrate_artifact(
    tensor_name: &str,
    weights: &[f32],
    group_size: usize,
    planes: usize,
    use_hadamard: bool,
) -> Result<(Vec<u8>, Vec<anyrate::PlaneQuality>)> {
    let enc = anyrate::encode_anyrate(tensor_name, weights, group_size, planes, use_hadamard)
        .map_err(|e| anyhow!("{e}"))?;
    let curve = anyrate::evaluate_progressive_curve(weights, &enc).map_err(|e| anyhow!("{e}"))?;
    let bytes = anyrate::write_anyrate_safetensors(&enc).map_err(|e| anyhow!("{e}"))?;
    Ok((bytes, curve))
}

/// Stack multiple portable `.ospop.safetensors` 1.58-bit patches onto a base tensor
/// using order-independent Joint Null-Space Projection (`arXiv:2611.17103`).
pub fn stack_patches_jnsp(
    base_weights: &[f32],
    patch_blobs: &[&[u8]],
) -> Result<(Vec<f32>, delta::JnspMergeReport)> {
    let mut patches = Vec::with_capacity(patch_blobs.len());
    for blob in patch_blobs {
        patches.push(delta::read_delta_safetensors(blob).map_err(|e| anyhow!("{e}"))?);
    }
    delta::stack_deltas_jnsp(base_weights, &patches).map_err(|e| anyhow!("{e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_weights() -> Vec<f32> {
        (0..512)
            .map(|i| {
                let h = (i as u32).wrapping_mul(2_654_435_761) ^ ((i as u32) >> 3);
                ((h as i32) as f32 / i32::MAX as f32) * 0.25
            })
            .collect()
    }

    #[test]
    fn dwm_grimoire_emits_verified_patch_and_receipt() {
        let w = sample_weights();
        let run = apply_dwm_with_grimoire(
            "layer.weight",
            &w,
            Some(16),
            0.5,
            DirectionAxis::Output,
            128,
            false,
        )
        .unwrap();
        assert!(run.receipt.replay_ok);
        assert_eq!(run.receipt.decision.status, "eligible");
        assert!(run.patch_bytes.len() < w.len() * 2);
        assert_eq!(run.grimoire.event_history.len(), 1);

        // Strict fail-closed gate blocks without external redline evidence
        let strict = apply_dwm_with_grimoire(
            "layer.weight",
            &w,
            Some(16),
            0.5,
            DirectionAxis::Output,
            128,
            true,
        )
        .unwrap();
        assert_eq!(strict.receipt.decision.status, "blocked");
    }

    #[test]
    fn ratchet_grimoire_records_frozen_nodes_and_wiki() {
        let w = sample_weights();
        let run = run_ratchet_with_grimoire(
            LoopGoal::Dwm,
            "layer.weight",
            &w,
            Some(16),
            DirectionAxis::Output,
            128,
            6,
        )
        .unwrap();
        assert_eq!(run.report.steps_executed, 6);
        assert_eq!(run.grimoire.event_history.len(), 6);
        assert!(run.report.wiki_markdown.contains("[[node-0-baseline]]"));
    }

    #[test]
    fn anyrate_and_jnsp_stack_round_trip() {
        let w = sample_weights();
        let (blob, curve) = encode_anyrate_artifact("layer.weight", &w, 128, 3, true).unwrap();
        assert!(!blob.is_empty());
        assert_eq!(curve.len(), 3);
        assert!(curve[1].mse < curve[0].mse);
        assert!(curve[2].mse < curve[1].mse);

        let r1 = apply_dwm_with_grimoire(
            "layer.weight",
            &w,
            Some(16),
            0.35,
            DirectionAxis::Output,
            128,
            false,
        )
        .unwrap();
        let r2 = apply_dwm_with_grimoire(
            "layer.weight",
            &w,
            Some(16),
            0.35,
            DirectionAxis::Input,
            128,
            false,
        )
        .unwrap();
        let (stacked, rep) =
            stack_patches_jnsp(&w, &[r1.patch_bytes.as_slice(), r2.patch_bytes.as_slice()])
                .unwrap();
        assert_eq!(stacked.len(), w.len());
        assert!(rep.order_invariant);
    }
}
