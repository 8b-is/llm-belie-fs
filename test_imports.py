#!/usr/bin/env python3
import sys
sys.path.insert(0, '/Users/peterlodri/workspace/llm-belie-fs/src')

from llm_beliefs import __version__
from llm_beliefs.scorer import KeywordRateScorer, NoSlopScorer, NoHumorScorer, NoSycophancyScorer, EmotionScorer, TerseScorer
from llm_beliefs.modifier import ArbitraryRankAblation, DirectionalAblation
from llm_beliefs.config import load_config, get_default_config

print(f"Version: {__version__}")
print("Scorers imported successfully")
print("Modifiers imported successfully")

# Test config
config = get_default_config()
print(f"Default config loaded: {len(config)} keys")

# Test scorer instantiation
kr = KeywordRateScorer()
print(f"KeywordRateScorer created: {kr}")

ns = NoSlopScorer()
print(f"NoSlopScorer created: {ns}")

print("All imports and basic tests passed!")