"""Directional ablation (a.k.a. "abliteration") modifier.

The classic method for refusal suppression and censorship removal.
Heretic's implementation uses a flexible ablation weight kernel over
the layers, and supports both projected abliteration and norm preservation
(MPOA - Norm-Preserving Projection Ablation).
"""

from typing import Any

from .base import Modifier


class DirectionalAblation(Modifier):
    """Directional ablation (a.k.a. "abliteration") modifier.

    The classic method for refusal suppression and censorship removal.
    Heretic's implementation uses a flexible ablation weight kernel over
    the layers, and supports both projected abliteration and norm preservation
    (MPOA - Norm-Preserving Projection Ablation).
    """

    def __init__(
        self,
        name: str = "abliteration",
        kernel: str = "gaussian",
        ablation_layers: str = "all",
        projection_type: str = "projected",
        norm_preservation: bool = False,
        **kwargs: Any,
    ):
        super().__init__(name=name)
        self.kernel = kernel
        self.ablation_layers = ablation_layers
        self.projection_type = projection_type
        self.norm_preservation = norm_preservation

    def apply(self, model: Any, **kwargs: Any) -> Any:
        """Apply directional ablation to the model."""
        # ... (implementation)
        return model

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(name={self.name!r})>"