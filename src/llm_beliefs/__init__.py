"""llm-believes: Training-free language model modification.

 simplest complete system for modifying LLM behavior without training.
 fills the gap now that heretic is archived.

Features:
- Remove censorship/refusals
- Suppress slop/low-quality output
- Reduce sycophancy/agreeing with false premises
- Reduce humor in responses
- Emotional alignment control
- Response length optimization
- Heretic config compatibility

Example:
    from llm_believes import ArbitraryRankAblation, KeywordRateScorer
    from llm_believes.config import get_default_config
"""

from .config import load_config, get_default_config, load_heretic_config
from .scorer import *  # noqa: F401, F403
from .modifier import *  # noqa: F401, F403

# Make key classes directly importable
from .scorer.keyword_rate import KeywordRateScorer
from .scorer.noslop import NoSlopScorer
from .scorer.nohumor import NoHumorScorer
from .scorer.nosyco import NoSycophancyScorer
from .scorer.emotions import EmotionScorer
from .scorer.terse import TerseScorer
from .modifier.ara import ArbitraryRankAblation
from .modifier.abliteration import DirectionalAblation
from .modifier.obliterate import Obliterate
from .modifier.liberate import Liberate

__all__ = [
    "load_config",
    "get_default_config",
    "load_heretic_config",
    "KeywordRateScorer",
    "NoSlopScorer",
    "NoHumorScorer",
    "NoSycophancyScorer",
    "EmotionScorer",
    "TerseScorer",
    "ArbitraryRankAblation",
    "DirectionalAblation",
    "Obliterate",
    "Liberate",
]

# Version
__version__ = "0.1.0"