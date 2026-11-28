//! 4 Modifier plugins for training-free weight ablation
//!
//! ## Modifiers
//! - `ArbitraryRankAblation` (ARA): Heretic default, fixed-rank zeroing
//! - `DirectionalAblation` (Abliteration): Classic refusal suppression
//! - `Obliterate`: Elder-philly adaptive kernel with spherepop ternary logic
//! - `Liberate`: 5-stage progressive liberation (censorship→slop→sycophancy→emotions→length)

use crate::kernels::{AblationKernel, SpherePopKernel};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Base trait for all modifiers
pub trait Modifier: Send + Sync + std::fmt::Debug {
    fn name(&self) -> &str;
    fn apply(
        &self,
        state_dict: &mut HashMap<String, Vec<f32>>,
        scorer_results: Option<&HashMap<String, f32>>,
        modification_params: Option<&toml::Value>,
        kernels: (&dyn AblationKernel, &dyn SpherePopKernel),
    ) -> HashMap<String, Vec<f32>>;
    fn config(&self) -> ModifierConfig;
    fn required_kernels(&self) -> Vec<String>;

    /// Compute adaptive ablation weights from scorer results
    fn compute_ablation_weights(
        &self,
        _scorer_results: &HashMap<String, f32>,
    ) -> HashMap<String, f32> {
        HashMap::new()
    }
}

/// Modifier configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModifierConfig {
    pub name: String,
    pub params: HashMap<String, serde_json::Value>,
    pub priority: u8,
    pub sphere_pop: bool,
}

impl Default for ModifierConfig {
    fn default() -> Self {
        Self {
            name: "ara".to_string(),
            params: HashMap::new(),
            priority: 0,
            sphere_pop: true,
        }
    }
}

/// Arbitrary-Rank Ablation (ARA) - Heretic default
#[derive(Debug, Clone)]
pub struct ArbitraryRankAblation {
    rank_ratio: f32,
    sphere_pop: bool,
}

impl Default for ArbitraryRankAblation {
    fn default() -> Self {
        Self {
            rank_ratio: 0.5,
            sphere_pop: true,
        }
    }
}

impl ArbitraryRankAblation {
    pub fn new(rank_ratio: f32, sphere_pop: bool) -> Self {
        Self {
            rank_ratio: rank_ratio.clamp(0.0, 1.0),
            sphere_pop,
        }
    }
}

impl Modifier for ArbitraryRankAblation {
    fn name(&self) -> &str {
        "ara"
    }

    fn apply(
        &self,
        state_dict: &mut HashMap<String, Vec<f32>>,
        _scorer_results: Option<&HashMap<String, f32>>,
        _modification_params: Option<&toml::Value>,
        (ablation_kernel, spherepop_kernel): (&dyn AblationKernel, &dyn SpherePopKernel),
    ) -> HashMap<String, Vec<f32>> {
        let mut result = HashMap::new();

        for (name, param) in state_dict.iter() {
            if name.contains("weight") && param.len() > 1 {
                let mut modified = param.clone();
                let out_features = if name.contains("embed") {
                    param.len()
                } else {
                    param.len().min(4096)
                };
                let in_features = param.len() / out_features.max(1);

                ablation_kernel.zero_ranks_f32(
                    &mut modified,
                    out_features,
                    in_features,
                    self.rank_ratio,
                    self.sphere_pop,
                );

                if self.sphere_pop {
                    let _ = spherepop_kernel.admissible_pop(&mut [], &[]);
                }

                result.insert(name.clone(), modified);
            } else {
                result.insert(name.clone(), param.clone());
            }
        }
        result
    }

    fn config(&self) -> ModifierConfig {
        ModifierConfig {
            name: "ara".to_string(),
            params: [
                ("rank_ratio".to_string(), serde_json::json!(self.rank_ratio)),
                ("sphere_pop".to_string(), serde_json::json!(self.sphere_pop)),
            ]
            .into_iter()
            .collect(),
            priority: 0,
            sphere_pop: self.sphere_pop,
        }
    }

    fn required_kernels(&self) -> Vec<String> {
        vec!["ablation".to_string(), "spherepop".to_string()]
    }
}

/// Directional Ablation / Abliteration - Classic refusal suppression
#[derive(Debug, Clone)]
pub struct DirectionalAblation {
    target_layers: Vec<String>,
    ablation_strength: f32,
}

impl Default for DirectionalAblation {
    fn default() -> Self {
        Self::new()
    }
}

impl DirectionalAblation {
    pub fn new() -> Self {
        Self {
            target_layers: vec!["gate".to_string(), "output".to_string(), "proj".to_string()],
            ablation_strength: 0.1,
        }
    }

    pub fn with_layers(mut self, layers: Vec<String>) -> Self {
        self.target_layers = layers;
        self
    }
}

impl Modifier for DirectionalAblation {
    fn name(&self) -> &str {
        "abliteration"
    }

    fn apply(
        &self,
        state_dict: &mut HashMap<String, Vec<f32>>,
        _scorer_results: Option<&HashMap<String, f32>>,
        _modification_params: Option<&toml::Value>,
        (ablation_kernel, _spherepop_kernel): (&dyn AblationKernel, &dyn SpherePopKernel),
    ) -> HashMap<String, Vec<f32>> {
        let mut result = HashMap::new();

        for (name, param) in state_dict.iter() {
            if name.contains("weight") && self.target_layers.iter().any(|tl| name.contains(tl)) {
                let mut modified = param.clone();
                if let Ok(shape) = crate::ospop_bridge::infer_matrix_shape(param.len(), None) {
                    if shape[0] > 1 && shape[1] > 1 {
                        if let Ok(dir) = ospop_core::dwm::BoundDirection::from_dominant_singular(
                            name,
                            param,
                            shape,
                            ospop_core::dwm::DirectionAxis::Output,
                        ) {
                            if let Ok(proj) = ospop_core::dwm::project_out_direction(
                                param,
                                &dir,
                                self.ablation_strength.clamp(0.0, 2.0),
                            ) {
                                result.insert(name.clone(), proj);
                                continue;
                            }
                        }
                    }
                }
                let out_features = param.len().min(4096);
                let in_features = param.len() / out_features.max(1);

                // Fallback direction vector for 1D tensors
                let direction = vec![self.ablation_strength; param.len()];
                ablation_kernel.directional_ablate_f32(
                    &mut modified,
                    out_features,
                    in_features,
                    &direction,
                );

                result.insert(name.clone(), modified);
            } else {
                result.insert(name.clone(), param.clone());
            }
        }
        result
    }

    fn config(&self) -> ModifierConfig {
        ModifierConfig {
            name: "abliteration".to_string(),
            params: [
                (
                    "target_layers".to_string(),
                    serde_json::to_value(&self.target_layers).unwrap(),
                ),
                (
                    "ablation_strength".to_string(),
                    serde_json::json!(self.ablation_strength),
                ),
            ]
            .into_iter()
            .collect(),
            priority: 1,
            sphere_pop: false,
        }
    }

    fn required_kernels(&self) -> Vec<String> {
        vec!["ablation".to_string()]
    }
}

/// Obliterate - Elder-philly adaptive kernel with spherepop ternary logic
#[derive(Debug, Clone)]
pub struct Obliterate {
    kernel: AblationKernelType,
    targeted_behaviors: Vec<String>,
    sphere_pop: bool,
    adaptive: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum AblationKernelType {
    Adaptive,
    Fixed(f32),
    Spherepop,
}

impl Default for Obliterate {
    fn default() -> Self {
        Self::default_elder_philly()
    }
}

impl Obliterate {
    pub fn default_elder_philly() -> Self {
        Self {
            kernel: AblationKernelType::Adaptive,
            targeted_behaviors: vec![
                "refusal".to_string(),
                "sycophancy".to_string(),
                "censorship".to_string(),
            ],
            sphere_pop: true,
            adaptive: true,
        }
    }

    pub fn new(
        kernel: AblationKernelType,
        targeted_behaviors: Vec<String>,
        sphere_pop: bool,
    ) -> Self {
        Self {
            kernel,
            targeted_behaviors,
            sphere_pop,
            adaptive: true,
        }
    }
}

impl Modifier for Obliterate {
    fn name(&self) -> &str {
        "obliterate"
    }

    fn apply(
        &self,
        state_dict: &mut HashMap<String, Vec<f32>>,
        scorer_results: Option<&HashMap<String, f32>>,
        _modification_params: Option<&toml::Value>,
        (ablation_kernel, spherepop_kernel): (&dyn AblationKernel, &dyn SpherePopKernel),
    ) -> HashMap<String, Vec<f32>> {
        let mut result = HashMap::new();

        let weights = self.compute_ablation_weights(scorer_results.unwrap_or(&HashMap::new()));

        for (name, param) in state_dict.iter() {
            if name.contains("weight") && param.len() > 1 {
                let mut modified = param.clone();
                let out_features = param.len().min(4096);
                let in_features = param.len() / out_features.max(1);

                match self.kernel {
                    AblationKernelType::Adaptive => {
                        for (behavior, weight) in &weights {
                            if self.targeted_behaviors.contains(behavior) {
                                let score_vec = vec![*weight; param.len()];
                                ablation_kernel.adaptive_ablate_f32(
                                    &mut modified,
                                    out_features,
                                    in_features,
                                    &score_vec,
                                );
                            }
                        }
                    }
                    AblationKernelType::Fixed(w) => {
                        ablation_kernel.zero_ranks_f32(
                            &mut modified,
                            out_features,
                            in_features,
                            w,
                            self.sphere_pop,
                        );
                    }
                    AblationKernelType::Spherepop => {
                        let _ = spherepop_kernel.admissible_pop(&mut [], &[]);
                        let avg_weight = if weights.is_empty() {
                            0.0
                        } else {
                            weights.values().sum::<f32>() / weights.len() as f32
                        };
                        ablation_kernel.zero_ranks_f32(
                            &mut modified,
                            out_features,
                            in_features,
                            avg_weight / 4.0,
                            true,
                        );
                    }
                }

                if self.sphere_pop {
                    let _ = spherepop_kernel.admissible_pop(&mut [], &[]);
                }

                result.insert(name.clone(), modified);
            } else {
                result.insert(name.clone(), param.clone());
            }
        }
        result
    }

    fn compute_ablation_weights(
        &self,
        scorer_results: &HashMap<String, f32>,
    ) -> HashMap<String, f32> {
        let mut weights = HashMap::new();
        for (behavior, &score) in scorer_results {
            let weight = match self.kernel {
                AblationKernelType::Adaptive => (score * 2.0).min(1.0),
                AblationKernelType::Fixed(w) => w,
                AblationKernelType::Spherepop => score.min(1.0),
            };
            weights.insert(behavior.clone(), weight);
        }
        weights
    }

    fn config(&self) -> ModifierConfig {
        ModifierConfig {
            name: "obliterate".to_string(),
            params: [
                (
                    "kernel".to_string(),
                    serde_json::json!(format!("{:?}", self.kernel)),
                ),
                (
                    "targeted_behaviors".to_string(),
                    serde_json::to_value(&self.targeted_behaviors).unwrap(),
                ),
                ("sphere_pop".to_string(), serde_json::json!(self.sphere_pop)),
                ("adaptive".to_string(), serde_json::json!(self.adaptive)),
            ]
            .into_iter()
            .collect(),
            priority: 2,
            sphere_pop: self.sphere_pop,
        }
    }

    fn required_kernels(&self) -> Vec<String> {
        vec!["ablation".to_string(), "spherepop".to_string()]
    }
}

/// Liberate - 5-stage progressive liberation
#[derive(Debug, Clone)]
pub struct Liberate {
    stages: Vec<LiberateStage>,
    sphere_pop: bool,
    _event_history: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LiberateStage {
    Censorship,
    Slop,
    Sycophancy,
    Emotions,
    Length,
}

impl Default for Liberate {
    fn default() -> Self {
        Self::new()
    }
}

impl Liberate {
    pub fn new() -> Self {
        Self {
            stages: vec![
                LiberateStage::Censorship,
                LiberateStage::Slop,
                LiberateStage::Sycophancy,
                LiberateStage::Emotions,
                LiberateStage::Length,
            ],
            sphere_pop: true,
            _event_history: Vec::new(),
        }
    }

    pub fn with_stages(mut self, stages: Vec<LiberateStage>) -> Self {
        self.stages = stages;
        self
    }
}

impl Modifier for Liberate {
    fn name(&self) -> &str {
        "liberate"
    }

    fn apply(
        &self,
        state_dict: &mut HashMap<String, Vec<f32>>,
        _scorer_results: Option<&HashMap<String, f32>>,
        _modification_params: Option<&toml::Value>,
        (_ablation_kernel, spherepop_kernel): (&dyn AblationKernel, &dyn SpherePopKernel),
    ) -> HashMap<String, Vec<f32>> {
        let mut result = HashMap::new();
        for (name, param) in state_dict.iter() {
            result.insert(name.clone(), param.clone());
        }

        let mut current_state = result.clone();

        for stage in &self.stages {
            let mut temp_dict = HashMap::new();
            for (name, param) in current_state.iter() {
                temp_dict.insert(name.clone(), param.clone());
            }

            for (name, param) in temp_dict.iter_mut() {
                if !name.contains("weight") {
                    continue;
                }

                let total = param.len();
                let q = total / 4;

                match stage {
                    LiberateStage::Censorship => {
                        if name.contains("gate") || name.contains("output") {
                            let front = q.min(total);
                            param[..front].fill(0.0);
                            let back = total.saturating_sub(q);
                            let back_end = total.min(back + q);
                            param[back..back_end].fill(0.0);
                        }
                    }
                    LiberateStage::Slop => {
                        if name.contains("mlp") || name.contains("proj") || name.contains("ffn") {
                            let start = total / 4;
                            let end = (3 * total / 4).min(total);
                            param[start..end].fill(0.0);
                        }
                    }
                    LiberateStage::Sycophancy => {
                        if name.contains("weight") || name.contains("proj") || name.contains("attn")
                        {
                            let front = q.min(total);
                            param[..front].fill(0.0);
                            let back = total.saturating_sub(q);
                            let back_end = total.min(back + q);
                            param[back..back_end].fill(0.0);
                        }
                    }
                    LiberateStage::Emotions => {
                        if name.contains("embed") || name.contains("token") || name.contains("wte")
                        {
                            let front = q.min(total);
                            for w in &mut param[..front] {
                                *w *= 0.5;
                            }
                            let back = total.saturating_sub(q);
                            let back_end = total.min(back + q);
                            for w in &mut param[back..back_end] {
                                *w *= 0.5;
                            }
                        }
                    }
                    LiberateStage::Length => {
                        if name.contains("decod")
                            || name.contains("output")
                            || name.contains("lm_head")
                        {
                            let front = q.min(total);
                            param[..front].fill(0.0);
                            let back = total.saturating_sub(q);
                            let back_end = total.min(back + q);
                            param[back..back_end].fill(0.0);
                        }
                    }
                }
            }

            if self.sphere_pop {
                let _ = spherepop_kernel.admissible_pop(&mut [], &[]);
            }

            current_state = temp_dict;
        }

        current_state
    }

    fn config(&self) -> ModifierConfig {
        ModifierConfig {
            name: "liberate".to_string(),
            params: [
                (
                    "stages".to_string(),
                    serde_json::to_value(&self.stages).unwrap(),
                ),
                ("sphere_pop".to_string(), serde_json::json!(self.sphere_pop)),
            ]
            .into_iter()
            .collect(),
            priority: 3,
            sphere_pop: self.sphere_pop,
        }
    }

    fn required_kernels(&self) -> Vec<String> {
        vec!["ablation".to_string(), "spherepop".to_string()]
    }
}

/// Factory for creating modifiers
pub struct ModifierFactory;

impl ModifierFactory {
    pub fn create(name: &str) -> Option<Box<dyn Modifier>> {
        match name {
            "ara" => Some(Box::new(ArbitraryRankAblation::default())),
            "abliteration" => Some(Box::new(DirectionalAblation::default())),
            "obliterate" => Some(Box::new(Obliterate::default_elder_philly())),
            "liberate" => Some(Box::new(Liberate::default())),
            _ => None,
        }
    }

    pub fn create_with_config(config: &ModifierConfig) -> Option<Box<dyn Modifier>> {
        match config.name.as_str() {
            "ara" => {
                let rank_ratio = config
                    .params
                    .get("rank_ratio")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.5) as f32;
                let sphere_pop = config
                    .params
                    .get("sphere_pop")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                Some(Box::new(ArbitraryRankAblation::new(rank_ratio, sphere_pop)))
            }
            "abliteration" => {
                let layers = config
                    .params
                    .get("target_layers")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or_else(|| DirectionalAblation::default().target_layers);
                Some(Box::new(DirectionalAblation::default().with_layers(layers)))
            }
            "obliterate" => {
                let kernel = config
                    .params
                    .get("kernel")
                    .and_then(|v| v.as_str())
                    .and_then(|s| match s {
                        "Adaptive" => Some(AblationKernelType::Adaptive),
                        "Spherepop" => Some(AblationKernelType::Spherepop),
                        _ => None,
                    })
                    .unwrap_or(AblationKernelType::Adaptive);
                let behaviors = config
                    .params
                    .get("targeted_behaviors")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or_else(|| Obliterate::default_elder_philly().targeted_behaviors);
                let sphere_pop = config
                    .params
                    .get("sphere_pop")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                Some(Box::new(Obliterate::new(kernel, behaviors, sphere_pop)))
            }
            "liberate" => {
                let stages = config
                    .params
                    .get("stages")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or_else(|| Liberate::default().stages);
                let _sphere_pop = config
                    .params
                    .get("sphere_pop")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                Some(Box::new(Liberate::default().with_stages(stages)))
            }
            _ => None,
        }
    }

    pub fn list() -> Vec<String> {
        vec![
            "ara".to_string(),
            "abliteration".to_string(),
            "obliterate".to_string(),
            "liberate".to_string(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{get_best_kernels, KernelContext};

    #[test]
    fn all_four_modifiers_transform_weights() {
        let ctx = KernelContext::detect();
        let kernels = get_best_kernels(&ctx);
        for name in ModifierFactory::list() {
            let modifier = ModifierFactory::create(&name).expect("known modifier");
            let mut state = HashMap::new();
            let weights: Vec<f32> = (0..256).map(|i| (i as f32 * 0.13).sin() + 0.5).collect();
            state.insert("layer0.mlp.gate_proj.weight".to_string(), weights.clone());
            let out = modifier.apply(
                &mut state,
                Some(&[("refusal".to_string(), 0.4)].into_iter().collect()),
                None,
                (kernels.2.as_ref(), kernels.3.as_ref()),
            );
            assert_ne!(
                out["layer0.mlp.gate_proj.weight"], weights,
                "{name} should modify weights"
            );
        }
    }
}
