"""Scorer classes for llm-believes."""

from .keyword_rate import KeywordRateScorer
from .noslop import NoSlopScorer
from .nohumor import NoHumorScorer
from .nosyco import NoSycophancyScorer
from .emotions import EmotionScorer
from .terse import TerseScorer

__all__ = [
    "KeywordRateScorer",
    "NoSlopScorer",
    "NoHumorScorer",
    "NoSycophancyScorer",
    "EmotionScorer",
    "TerseScorer",
]
def list_scorers():
    """List available scorer names."""
    return [
        "keyword_rate",
        "noslop",
        "nohumor",
        "nosyco",
        "emotions",
        "terse",
        "kl_divergence",
    ]
