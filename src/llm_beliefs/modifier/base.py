"""Base class for all modifiers.

Modifier provides the foundation for training-free model modification
techniques including Arbitrary-Rank Ablation (ARA) and directional
ablation (abliteration).
"""

from abc import abstractmethod
from typing import Any, Dict, List, Optional, Tuple


class Modifier:
    """Base class for all model modifiers.

    Modifiers apply training-free modifications to language model weights
    to steer behavior. They work by ablating or adjusting specific ranks
    or directions in the model's weight matrices.

    Each modifier is configured through the main configuration file's
    `modifiers` setting.

    Modifiers can be specified as:
      - A fully qualified import path: `fully.qualified.module.MyModifierClass`
      - A file path followed by a class name: `path/to/plugin.py:MyModifierClass`
    """

    def __init__(self, name: str, **kwargs: Any):
        self.name = name
        self.kwargs = kwargs

    @abstractmethod
    def apply(self, model: Any, **kwargs: Any) -> Any:
        """Apply the modifier to the given model.

        Args:
            model: The model to modify.
            **kwargs: Additional keyword arguments including:
                - modification_params: Parameters for the modification
                - scorer_results: Results from scorer evaluations

        Returns:
            The modified model.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__}.apply() must be implemented"
        )

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(name={self.name!r})>"