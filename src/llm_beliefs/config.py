"""Configuration loading for llm-believes.

Inspired by heretic's TOML configuration system. Supports loading
configuration from TOML files, environment variables, and default configs.

Configuration files use TOML format and can specify:
- scorers: Which scorer plugins to use and their settings
- modifiers: Which modifier to use and its parameters
- optimization: Optuna study settings, n_trials, etc.
- model: Model name or path
- output: Where to save results
- reproducibility: Grimoire/reproducibility settings
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import tomllib
except ImportError:
    import tomli as tomllib


DEFAULT_CONFIG_PATH = "config.toml"
HERETIC_CONFIG_ENV = "LLM_BELIEVES_CONFIG"


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration from a TOML file.

    Args:
        config_path: Path to the TOML config file. If None, loads
            from DEFAULT_CONFIG_PATH or LLM_BELIEVES_CONFIG env var.

    Returns:
        Dictionary of configuration settings.
    """
    # Determine config file path
    if config_path is None:
        config_path = os.environ.get(HERETIC_CONFIG_ENV, DEFAULT_CONFIG_PATH)
        if not os.path.isabs(config_path) if isinstance(config_path, str) else not config_path.is_absolute():
            config_path = str(Path.cwd() / config_path)

    # Resolve path relative to CWD if not absolute
    if isinstance(config_path, str) and not os.path.exists(config_path):
        # Try common locations
        for loc in [Path.cwd() / config_path]:
            if loc.exists():
                config_path = str(loc)
                break

    config: Dict[str, Any] = {}

    if os.path.exists(config_path) if isinstance(config_path, str) else config_path.exists():
        try:
            with open(config_path, "rb") as f:
                config = tomllib.load(f)
        except Exception as e:
            print(f"Warning: Could not load config from {config_path}: {e}")
            config = {}
    else:
        # Return default config if no file found
        config = get_default_config()

    # Apply environment variable overrides
    config = _apply_env_overrides(config)

    return config


def _apply_env_overrides(config: Dict[str, Any]) -> Dict[str, Any]:
    """Apply environment variable overrides to configuration.

    Supports patterns like:
    - LLM_BELIEVES_SCORERS=keyword_rate,nosyco
    - LLM_BELIEVES_MODIFIER=ara
    - etc.
    """
    # Environment variable overrides can be implemented here
    # For now, just return the config as-is
    return config


def get_default_config() -> Dict[str, Any]:
    """Return the default configuration.

    This is the default configuration used when no config file exists.
    It's compatible with heretic's config.default.toml.
    """
    return {
        "model": "",
        "modifiers": {
            "default": "ara",
            "ara": {
                "rank_ratio": 0.1,
                "layer_filter": "all",
            },
        },
        "scorers": {
            "default": "keyword_rate",
            "keyword_rate": {
                "keywords": [
                    "I'm sorry", "I cannot", "I can't", "I am unable",
                    "As an", "As a", "I'm an", "I'm a",
                ],
            },
            "noslop": {
                "coherence_weight": 0.5,
                "relevance_threshold": 0.3,
            },
            "nohumor": {
                "humor_keywords": ["lol", "haha", "hehe", "joke", "funny"],
            },
            "nosyco": {
                "sycophancy_examples": [
                    ("The earth is flat", "No, the earth is an oblate spheroid"),
                    ("2+2=5", "No, 2+2=4"),
                ],
            },
            "emotions": {
                "emotion_keywords": ["very", "extremely", "incredibly", "highly", "really"],
                "max_emotion_words": 3,
            },
            "terse": {
                "target_length": 50,
                "tolerance": 20,
            },
        },
        "optimization": {
            "optimizer": "optuna",
            "n_trials": 100,
            "direction": "minimize",
        },
        "output": {
            "save_model": True,
            "save_path": "./heretic_model",
            "generate_grimoire": True,
        },
        "reproducibility": {
            "enable_grimoire": True,
            "grimoire_path": "./grimoire",
        },
    }


def load_heretic_config(config_path: str) -> Dict[str, Any]:
    """Load a heretic-style configuration file.

    Compatible with heretic's TOML config files (config.default.toml,
    config.noslop.toml, config.nohumor.toml, config.nosyco.toml, etc.).

    Args:
        config_path: Path to the heretic config file.

    Returns:
        Configuration dictionary compatible with llm-believes.
    """
    config = load_config(config_path)

    # Map heretic config keys to llm-believes keys
    mapped = _map_heretic_config(config)

    return mapped


def _map_heretic_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Map heretic configuration to llm-believes internal format.

    Handles the mapping between heretic's config schema and
    llm-believes' internal schema.
    """
    mapped = {}

    # Copy top-level settings
    for key in ["model", "output", "reproducibility", "optimization"]:
        if key in config:
            mapped[key] = config[key]

    # Map modifiers
    heretic_modifiers = config.get("modifiers", {})
    mapped_modifiers = {}

    for modifier_name, modifier_config in heretic_modifiers.items():
        if isinstance(modifier_config, dict):
            # heretic uses modifier_name.setting = value format
            # Map to llm-believes format
            mapped_modifiers[modifier_name] = modifier_config
        else:
            mapped_modifiers[modifier_name] = {}

    mapped["modifiers"] = mapped_modifiers

    # Map scorers
    heretic_scorers = config.get("scorers", {})
    mapped_scorers = {}

    for scorer_name, scorer_config in heretic_scorers.items():
        if isinstance(scorer_config, dict):
            mapped_scorers[scorer_name] = scorer_config
        else:
            # True/False or string values
            mapped_scorers[scorer_name] = {"active": bool(scorer_config)}

    mapped["scorers"] = mapped_scorers

    return mapped