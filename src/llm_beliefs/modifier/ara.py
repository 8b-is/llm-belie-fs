"""Arbitrary-Rank Ablation (ARA) modifier.

The default modifier for heretic. ARA modifies model behavior by
ablating (zeroing out) arbitrary ranks in weight matrices.
"""

from typing import Any, List, Optional

from .base import Modifier


class ArbitraryRankAblation(Modifier):
    """Arbitrary-Rank Ablation (ARA) modifier.

    The default modifier for heretic. ARA modifies model behavior by
    ablating (zeroing out) arbitrary ranks in weight matrices. This is
    a training-free technique that can remove censorship, suppress slop,
    reduce sycophancy, and more.
    """

    def __init__(
        self,
        name: str = "ara",
        rank_ratio: float = 0.1,
        layer_filter: str = "all",
        targeted_layers: Optional[List[str]] = None,
        **kwargs: Any,
    ):
        super().__init__(name=name)
        self.rank_ratio = rank_ratio
        self.layer_filter = layer_filter
        self.targeted_layers = targeted_layers or []

    def apply(self, model: Any, **kwargs: Any) -> Any:
        """Apply ARA modification to the model."""
        # ... (implementation)
        return model

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(name={self.name!r})>"