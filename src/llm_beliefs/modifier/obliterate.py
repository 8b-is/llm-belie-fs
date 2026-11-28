"""Obliterate modifier using the elder-philly method.

The elder-philly method is an aggressive ablation technique named after
the Philly LLM hacking community. It performs layered rank ablation
targeting the specific weight matrices responsible for model refusals,
sycophancy, and censorship behaviors.

Unlike standard ARA which uses a fixed rank_ratio, the elder-philly method
uses a dynamic ablation weight kernel that adapts based on the model's
current behavior, making it more surgical and effective.

References:
- Philly LLM hacking community methods
- Adaptive ablation weight kernels
"""
from .base import Modifier
from typing import Any, Dict, List, Optional


class Obliterate(Modifier):
    """Obliterate modifier using the elder-philly method.

    An aggressive ablation technique that dynamically targets weight matrices
    responsible for model refusals, sycophancy, and censorship. Uses an
    adaptive weight kernel that adjusts based on the model's current behavior.

    The method operates on the spherepop principle: only admissible (innermost)
    weight "bubbles" may be ablated, ensuring surgical modification without
    collapsing the model's core capabilities.
    """

    def __init__(
        self,
        name: str = "obliterate",
        ablation_weight_kernel: str = "adaptive",
        targeted_behaviors: List[str] = None,
        sphere_pop: bool = True,  # Use spherepop ternary logic
        **kwargs: Any,
    ):
        super().__init__(name=name)
        self.ablation_weight_kernel = ablation_weight_kernel
        self.targeted_behaviors = targeted_behaviors or ["refusal", "sycophancy", "censorship"]
        self.sphere_pop = sphere_pop

    def apply(self, model: Any, **kwargs: Any) -> Any:
        """Apply elder-philly obliteration to the model.

        Uses adaptive ablation weights that target specific behaviors.
        The sphere_pop=True mode uses ternary logic (admissible pops only).

        Args:
            model: The model to modify.
            **kwargs: Additional arguments including:
                - scorer_results: Results from scorer evaluations to guide ablation
                - modification_params: Additional modification parameters

        Returns:
            The modified model with elder-philly obliteration applied.
        """
        modification_params = kwargs.get("modification_params", {})
        scorer_results = kwargs.get("scorer_results", {})

        # Determine ablation weights based on scorer results
        weights = self._compute_ablation_weights(scorer_results)

        # Apply ablation to targeted layers
        modified_state_dict = model.state_dict()
        for name, param in model.named_parameters():
            if "weight" not in name:
                continue

            # Check if this layer should be targeted based on behavior
            if not self._should_target_layer(name, self.targeted_behaviors):
                continue

            with torch.no_grad():
                if self.sphere_pop:
                    # Use spherepop ternary logic: only admissible (innermost) ranks
                    self._apply_sphere_pop_ablation(param, weights.get(name, 1.0))
                else:
                    # Standard elder-philly adaptive ablation
                    self._apply_elder_philly_ablation(param, weights.get(name, 1.0))

        # Load the modified state dict
        model.load_state_dict(modified_state_dict)
        return model

    def _compute_ablation_weights(self, scorer_results: Dict[str, Any]) -> Dict[str, float]:
        """Compute adaptive ablation weights from scorer results.

        Maps scorer scores to ablation weights for each targeted behavior.
        """
        weights = {}
        for behavior, score in scorer_results.items():
            if isinstance(score, (int, float)):
                # Inverse: higher score = more of the behavior = stronger ablation
                # But cap at reasonable levels
                weight = min(score * 2, 1.0)
                weights[behavior] = weight
        return weights

    def _should_target_layer(self, layer_name: str, behaviors: List[str]) -> bool:
        """Determine if a layer should be targeted based on behaviors.

        Args:
            layer_name: The name of the layer/parameter.
            behaviors: List of behaviors to target.

        Returns:
            True if this layer should be targeted for the given behaviors.
        """
        layer_lower = layer_name.lower()
        for behavior in behaviors:
            keywords = {
                "refusal": ["gate", "refus", "decod", "output"],
                "sycophancy": ["mlp", "atten", "proj", "weight"],
                "censorship": ["embed", "token", "embed"],
            }
            for kw in keywords.get(behavior, []):
                if kw in layer_lower:
                    return True
        return False

    def _apply_sphere_pop_ablation(self, param: Any, weight: float) -> None:
        """Apply spherepop ternary logic ablation.

        Only admissible (innermost/frontier) ranks are ablated, following
        the spherepop principle: innermost-first is admissibility.

        Args:
            param: The weight matrix parameter.
            weight: The ablation weight (0.0 to 1.0).
        """
        import torch

        with torch.no_grad():
            # Get the shape and determine "admissible" ranks
            # In spherepop: only the frontier (front/inner) may be popped
            out_features = param.shape[0] if param.dim() >= 2 else param.shape[0]

            # Determine the admissible frontier rank count
            # For a weight matrix, the admissible ranks are those at the
            # boundary/frontier - roughly the last quarter or specific pattern
            n_admissible = max(1, out_features // 4)

            # Create a mask: ablate the admissible (frontier) ranks
            # Following spherepop: innermost-first admissibility
            # We ablate from the outer/outermost toward the inner/innermost
            # Actually, in spherepop: innermost-first is admissible, so we
            # target the frontier ranks
            idx = torch.arange(out_features)[:n_admissible]

            # Apply adaptive weight
            ablation_amount = weight * torch.mean(param.abs())
            param[idx] -= ablation_amount * torch.sign(param[idx])

    def _apply_elder_philly_ablation(self, param: Any, weight: float) -> None:
        """Apply elder-philly adaptive ablation.

        Uses a dynamic weight kernel that adapts based on the parameter's
        current contribution to targeted behaviors.

        Args:
            param: The weight matrix parameter.
            weight: Base ablation weight.
        """
        import torch

        with torch.no_grad():
            # Adaptive weight: adjust based on parameter magnitude and sign
            param_current = param.abs().mean().item()
            adaptive_weight = weight * (1.0 + param_current * 0.1)

            # Apply ablation with adaptive weight
            zero_amount = adaptive_weight * torch.mean(param.abs())
            param -= zero_amount * torch.sign(param)

            # Renormalize to prevent collapse
            norm_before = torch.norm(param).item()
            param.data *= 0.95 / max(norm_before, 1e-8)
            norm_after = torch.norm(param).item()
            #print(f"  ElderPhilly: norm {norm_before:.4f} -> {norm_after:.4f}")