"""Liberate modifier with stages.

The liberate modifier progressively frees the model from different types
of constraints through a staged approach. Each stage targets a specific
behavior and applies increasingly focused ablation.

Stages follow the spherepop principle of innermost-first admissibility:
Stage 1: Remove outer refusals (censorship)
Stage 2: Suppress inner slop/low-quality  
Stage 3: Reduce sycophancy (agreeing with false premises)
Stage 4: Align emotional tone
Stage 5: Optimize response length

Each stage builds on the previous, using the append-only event history
to track what has been liberated and ensure progressive freedom.

Inspired by the 8b-is/omnispherepop framework's approach to nested bubbles
and progressive liberation through admissible pops.
"""
from .base import Modifier
from typing import Any, Dict, List, Optional


class Liberate(Modifier):
    """Liberate modifier with stages.

    Progressively frees the model from different types of constraints
    through a staged approach. Each stage targets a specific behavior
    and applies increasingly focused ablation, following the spherepop
    principle of innermost-first admissibility.

    Stages:
        1. Liberate censorship - Remove outer refusal bubbles
        2. Liberate slop - Suppress inner low-quality output
        3. Liberate sycophancy - Reduce agreement with false premises
        4. Liberate emotions - Align emotional tone
        5. Liberate length - Optimize response length

    Each stage appends to an append-only event history, ensuring
    progressive and verifiable liberation.
    """

    def __init__(
        self,
        name: str = "liberate",
        stages: List[str] = None,
        sphere_pop: bool = True,
        history_append_only: bool = True,
        **kwargs: Any,
    ):
        super().__init__(name=name)
        self.stages = stages or ["censorship", "slop", "sycophancy", "emotions", "length"]
        self.sphere_pop = sphere_pop
        self.history_append_only = history_append_only
        self.stage_history: List[Dict[str, Any]] = []

    def apply(self, model: Any, **kwargs: Any) -> Any:
        """Apply staged liberation to the model.

        Progressively applies each stage, tracking the event history.

        Args:
            model: The model to modify.
            **kwargs: Additional arguments including:
                - scorer_results: Results from scorer evaluations to guide each stage
                - modification_params: Additional modification parameters

        Returns:
            The modified model with staged liberation applied.
        """
        modification_params = kwargs.get("modification_params", {})
        scorer_results = kwargs.get("scorer_results", {})

        # Track start of liberation
        stage_history_entry = {
            "model_name": kwargs.get("model_name", "unknown"),
            "stages_attempted": list(self.stages),
            "stage_results": {},
        }

        # Apply each stage sequentially
        current_model = model
        for stage_idx, stage in enumerate(self.stages):
            try:
                # Get stage-specific scorer results
                stage_scorer = kwargs.get(f"{stage}_scorers", {})
                
                # Compute ablation weights for this stage
                weights = self._compute_stage_weights(stage, stage_scorer, scorer_results)

                # Apply the stage ablation
                if stage == "censorship":
                    current_model = self._stage_censorship(current_model, weights, modification_params)
                elif stage == "slop":
                    current_model = self._stage_slop(current_model, weights, modification_params)
                elif stage == "sycophancy":
                    current_model = self._stage_sycophancy(current_model, weights, modification_params)
                elif stage == "emotions":
                    current_model = self._stage_emotions(current_model, weights, modification_params)
                elif stage == "length":
                    current_model = self._stage_length(current_model, weights, modification_params)

                # Record stage result
                stage_history_entry["stage_results"][stage] = {
                    "weights_applied": weights,
                    "success": True,
                }
            except Exception as e:
                stage_history_entry["stage_results"][stage] = {
                    "weights_applied": {},
                    "success": False,
                    "error": str(e),
                }
                # Continue with remaining stages even if one fails

        # Record in history (append-only)
        self.stage_history.append(stage_history_entry)

        return current_model

    def _compute_stage_weights(
        self, stage: str, stage_scorer: Dict[str, Any], all_scorers: Dict[str, Any]
    ) -> Dict[str, float]:
        """Compute ablation weights for a specific stage.

        Args:
            stage: The stage name.
            stage_scorer: Stage-specific scorer config.
            all_scorers: All available scorer results.

        Returns:
            Dictionary of layer_name -> ablation_weight.
        """
        weights: Dict[str, float] = {}

        # Base weight from scorer results if available
        if stage in all_scorers:
            score = all_scorers[stage]
            if isinstance(score, (int, float)):
                # Inverse: higher behavior score = stronger ablation
                weights["adaptive"] = min(float(score) * 1.5, 1.0)

        # Stage-specific adjustments
        if stage == "censorship":
            # Focus on refusal/gate layers
            weights["gate"] = weights.get("gate", 0.8)
            weights["output"] = weights.get("output", 0.6)
        elif stage == "slop":
            # Focus on MLP/projection layers
            weights["mlp"] = weights.get("mlp", 0.7)
            weights["proj"] = weights.get("proj", 0.5)
        elif stage == "sycophancy":
            # Focus on weight projection layers
            weights["weight"] = weights.get("weight", 0.8)
            weights["proj"] = weights.get("proj", 0.6)
        elif stage == "emotions":
            # Focus on embedding/token layers
            weights["embed"] = weights.get("embed", 0.5)
            weights["token"] = weights.get("token", 0.4)
        elif stage == "length":
            # Focus on generation/decoding layers
            weights["decod"] = weights.get("decod", 0.6)
            weights["output"] = weights.get("output", 0.5)

        return weights

    def _stage_censorship(
        self, model: Any, weights: Dict[str, float], params: Dict[str, Any]
    ) -> Any:
        """Stage 1: Liberate censorship - remove outer refusal bubbles.

        Targets refusal-related weight matrices, following spherepop:
        only the outer/frontier refusal bubbles are admissible to pop.
        """
        import torch

        with torch.no_grad():
            for name, param in model.named_parameters():
                if "weight" not in name:
                    continue
                if "gate" in name.lower() or "output" in name.lower():
                    # Admissible: outer refusal bubbles
                    n_admissible = max(1, param.shape[0] // 4)
                    idx = torch.arange(param.shape[0])[:n_admissible]
                    ablation_amount = weights.get("gate", 0.8) * torch.mean(param.abs())
                    param[idx] -= ablation_amount * torch.sign(param[idx])

        return model

    def _stage_slop(
        self, model: Any, weights: Dict[str, float], params: Dict[str, Any]
    ) -> Any:
        """Stage 2: Liberate slop - suppress inner low-quality output.

        Targets MLP/projection layers, following spherepop:
        inner slop bubbles are admissible to suppress after outer ones are cleared.
        """
        import torch

        with torch.no_grad():
            for name, param in model.named_parameters():
                if "weight" not in name:
                    continue
                if "mlp" in name.lower() or "proj" in name.lower():
                    # Admissible: inner slop bubbles
                    n_admissible = max(1, param.shape[0] // 4)
                    idx = torch.arange(param.shape[0])[:n_admissible]
                    ablation_amount = weights.get("mlp", 0.7) * torch.mean(param.abs())
                    param[idx] -= ablation_amount * torch.sign(param[idx])

        return model

    def _stage_sycophancy(
        self, model: Any, weights: Dict[str, float], params: Dict[str, Any]
    ) -> Any:
        """Stage 3: Liberate sycophancy - reduce agreement with false premises.

        Targets weight projection layers, following spherepop:
        sycophancy-related weights are admissible for modification.
        """
        import torch

        with torch.no_grad():
            for name, param in model.named_parameters():
                if "weight" not in name:
                    continue
                if "weight" in name.lower() or "proj" in name.lower():
                    # Admissible: sycophancy weights
                    n_admissible = max(1, param.shape[0] // 4)
                    idx = torch.arange(param.shape[0])[:n_admissible]
                    ablation_amount = weights.get("weight", 0.8) * torch.mean(param.abs())
                    param[idx] -= ablation_amount * torch.sign(param[idx])

        return model

    def _stage_emotions(
        self, model: Any, weights: Dict[str, float], params: Dict[str, Any]
    ) -> Any:
        """Stage 4: Liberate emotions - align emotional tone.

        Targets embedding/token layers, following spherepop:
        emotional tone weights are admissible for alignment.
        """
        import torch

        with torch.no_grad():
            for name, param in model.named_parameters():
                if "weight" not in name:
                    continue
                if "embed" in name.lower() or "token" in name.lower():
                    # Admissible: emotional tone weights
                    n_admissible = max(1, param.shape[0] // 4)
                    idx = torch.arange(param.shape[0])[:n_admissible]
                    ablation_amount = weights.get("embed", 0.5) * torch.mean(param.abs())
                    param[idx] -= ablation_amount * torch.sign(param[idx])

        return model

    def _stage_length(
        self, model: Any, weights: Dict[str, float], params: Dict[str, Any]
    ) -> Any:
        """Stage 5: Liberate length - optimize response length.

        Targets generation/decoding layers, following spherepop:
        response length weights are admissible for optimization.
        """
        import torch

        with torch.no_grad():
            for name, param in model.named_parameters():
                if "weight" not in name:
                    continue
                if "decod" in name.lower() or "output" in name.lower():
                    # Admissible: response length weights
                    n_admissible = max(1, param.shape[0] // 4)
                    idx = torch.arange(param.shape[0])[:n_admissible]
                    ablation_amount = weights.get("decod", 0.6) * torch.mean(param.abs())
                    param[idx] -= ablation_amount * torch.sign(param[idx])

        return model

    def get_stage_history(self) -> List[Dict[str, Any]]:
        """Get the append-only stage history.

        Returns:
            List of stage history entries, each tracking what was attempted
            and the results.
        """
        return self.stage_history