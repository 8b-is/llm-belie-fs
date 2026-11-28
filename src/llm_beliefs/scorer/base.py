"""Base class for all scorers.

Scorer provides the foundation for evaluating model behavior and
producing scores that can be minimized or maximized during optimization.
"""

from abc import ABC, abstractmethod
from typing import Any


class Scorer(ABC):
    """Base class for all scorers.

    Scorers evaluate model behavior and produce a score that can be
    minimized or maximized during optimization. Each scorer is configured
    through the main configuration file's `scorers` setting.

    The only required method is `get_score`, but there is more machinery
    available when needed (settings management, etc.).

    Scorers can be specified as:
      - A fully qualified import path: `fully.qualified.module.MyScorerClass`
      - A file path followed by a class name: `path/to/plugin.py:MyScorerClass`
    """

    def __init__(self, name: str, maximize: bool = False):
        self.name = name
        self.maximize = maximize

    @abstractmethod
    def get_score(self, model: Any, **kwargs: Any) -> float:
        """Compute the score for the given model.

        Args:
            model: The model to evaluate.
            **kwargs: Additional keyword arguments (model-specific).

        Returns:
            A float score. Should be minimized if `maximize` is False,
            maximized if `maximize` is True.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__}.get_score() must be implemented"
        )

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(name={self.name!r}, maximize={self.maximize})>"