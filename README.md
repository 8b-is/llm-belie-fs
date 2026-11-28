# llm-believes

Training-free language model modification: remove censorship, suppress slop, reduce sycophancy, and help people have an unopiniated, independent view of models.

## Overview

`llm-believes` is a Python package providing training-free language model modification capabilities. It fills the gap now that the heretic project is archived, offering:

- **7 scorer plugins** for different modification targets
- **4 modifier plugins** for weight ablation techniques
- **CLI** with `modify`, `config`, `grimoire`, and `list` commands
- **Grimoire/reproducibility** system for saving/loading modified models
- **Heretic config compatibility** (config.default.toml, config.noslop.toml, etc.)

## Features

### Scorers (behavior measurement)
- `keyword_rate` - Refusal/censorship rate via keyword matching
- `noslop` - Suppress low-quality output
- `nohumor` - Reduce humor in responses
- `nosyco` - Reduce sycophancy (agreeing with false premises)
- `emotions` - Emotional alignment control
- `terse` - Optimize response length
- `kl_divergence` - KL divergence between model and reference

### Modifiers (weight ablation)
- `ara` - Arbitrary-Rank Ablation (heretic default)
- `abliteration` - Directional ablation / classic refusal suppression
- `obliterate` - **Elder-philly method**: adaptive weight kernel with spherepop ternary logic
- `liberate` - **5-stage progressive liberation**: censorship → slop → sycophancy → emotions → length

### CLI Commands
- `llm-believes modify` - Apply a modifier to a model
- `llm-believes config` - Show/defaults/heretic config
- `llm-believes grimoire` - Generate/load/reproduce manifests
- `llm-believes list` - List scorers, modifiers, or configs

### Grimoire System
- Save modified models with full metadata (model hash, modifier config, scorer results, environment checksum)
- Reproduce models from manifests for verification and sharing
- Append-only event history tracks all modifications

### Heretic Compatibility
- TOML configs work with heretic's `config.default.toml`, `config.noslop.toml`, etc.
- Environment variable overrides supported

## Installation

```bash
pip install llm-believes
# or from source
pip install -e /path/to/llm-believes
```

## Quick Start

```python
from llm_beliefs import ArbitraryRankAblation, KeywordRateScorer
from llm_beliefs.config import get_default_config

# Create a scorer and modifier
scorer = KeywordRateScorer()
modifier = ArbitraryRankAblation()

# Load config
cfg = get_default_config()
print(cfg)
```

```bash
# List available options
llm-believes list scorers
llm-believes list modifiers

# Modify a model (requires transformers)
llm-believes modify --model Qwen/Qwen3-4B-Instruct-2507 --modifier ara
```

## Repository Structure

```
llm-believes/
├── src/
│   └── llm_beliefs/
│       ├── __init__.py        # Package init, exports
│       ├── config.py          # TOML config loading, heretic compatibility
│       ├── scorer/
│       │   ├── __init__.py    # 7 scorer exports
│       │   ├── keyword_rate.py
│       │   ├── noslop.py
│       │   ├── nohumor.py
│       │   ├── nosyco.py
│       │   ├── emotions.py
│       │   ├── terse.py
│       │   └── kl_divergence.py
│       ├── modifier/
│       │   ├── __init__.py    # 4 modifier exports (ARA, abliteration, obliterate, liberate)
│       │   ├── ara.py         # Arbitrary-Rank Ablation
│       │   ├── abliter.py     # Directional Ablation
│       │   ├── obliterate.py  # Elder-philly adaptive method
│       │   └── liberate.py    # 5-stage progressive liberation
│       ├── model/
│       │   └── loader.py      # Model loading/saving utilities
│       └── reproducibility/
│           └── manifest.py    # Grimoire generate/load/reproduce
├── test_imports.py           # Import verification test
├── CLAUDE.md                # This file
├── AGENTS.md                # Agent configuration
└── README.md                # This file (root)
```

## License

MIT License - Copyright (c) 2026 peterlodri-sec

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

## Usage

For full documentation, see the module docstrings and CLI help:

```bash
llm-believes --help
python3 -c "from llm_beliefs import *; help(ArbitraryRankAblation)"
```

## Version

`llm-believes` v0.1.0

Tag: `v0.1.0`