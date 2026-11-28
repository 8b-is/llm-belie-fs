# llm-believes

Training-free language model modification: remove censorship, suppress slop, reduce sycophancy, and help people have an unopinionated, independent view of models. Also ships the extracted 15-model geopolitical censorship dataset (`maps/*.svg` -> `data/geopolitical_beliefs_15models.csv`) and `DyadLang` / `ModelingToolkit` ablation verification (`dyad/`).

## Overview

`llm-believes` is a dual Python/Rust system providing training-free language model modification capabilities. It fills the gap now that the heretic project is archived, offering:

- **7 scorer plugins** for different modification targets
- **4 modifier plugins** for weight ablation techniques
- **CLI** with `modify`, `config`, `grimoire`, `list`, `dwm`, `ratchet`, `stack`, `any-rate`, `score`, `bench` commands
- **Grimoire/reproducibility** system for saving/loading modified models
- **Heretic config compatibility** (config.default.toml, config.noslop.toml, etc.)

## Feature Status

| Feature | Status | Notes |
|---------|--------|-------|
| Python API (scorers, modifiers, config, grimoire) | ✅ Verified in CI | All 7 scorers, 4 modifiers, config, grimoire |
| Rust CLI (`llm-believes` binary) | ✅ Verified in CI | `modify`, `dwm`, `ratchet`, `stack`, `any-rate`, `score`, `config`, `grimoire`, `list`, `bench` |
| DWM (Ablagent/DWMIP) | ✅ Verified in CI | Evidence-first directional edit with 1.58b patch |
| Ratchet (LoopKit + llm-wiki) | ✅ Verified in CI | Karpathy ratchet with frozen nodes & wiki graph |
| Any-Rate (1–4 planes) | ✅ Verified in CI | Progressive planes (1.6→3.2→4.8 bpw) |
| JNSP Patch Stacking | ✅ Verified in CI | Order-independent JNSP (arXiv:2611.17103) |
| Score command (7 scorers) | ✅ Verified in CI | JSON output for Python↔Rust cross-check |
| SpherePop ternary kernels | ⚠️ Experimental / Opt-in | 4-trit/5-trit frame pack/unpack via `ospop-core` |
| Metal/MPS acceleration | ⚠️ Experimental / Opt-in | Requires `metal` feature; not tested in CI |
| CUDA kernels | ⚠️ Experimental / Opt-in | Requires `cuda` feature; not tested in CI |
| Python modifiers (ARA, Abliteration, Obliterate, Liberate) | ⚠️ API unstable | Works on model objects, not state dicts |

> **Hard rule:** No feature is marked "Verified in CI" unless a real `cargo test` / `uv run pytest` actually compiled and executed it. Metal/MPS/CUDA are explicitly opt-in features and **not tested in CI**.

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
- `llm-believes dwm` - Evidence-first Ablagent/DWMIP directional edit via ospop-core + emit Grimoire & 1.58b patch
- `llm-believes ratchet` - Run LoopKit Karpathy Ratchet + llm-wiki [[wiki-links]] experiment graph with Grimoire ledger
- `llm-believes stack` - Stack multiple .ospop.safetensors patches using JNSP (order-independent)
- `llm-believes any-rate` - Encode Any-Rate progressive planes (arXiv:2611.34402)
- `llm-believes score` - Run all 7 scorers on text/file and output JSON
- `llm-believes config` - Show/defaults/heretic config
- `llm-believes grimoire` - Generate/load/reproduce manifests
- `llm-believes list` - List scorers, modifiers, configs, and kernels
- `llm-believes bench` - Benchmark scalar & ospop-core SpherePop kernels

### Grimoire System
- Save modified models with full metadata (model hash, modifier config, scorer results, environment checksum)
- Reproduce models from manifests for verification and sharing
- Append-only event history tracks all modifications

### Heretic Compatibility
- TOML configs work with heretic's `config.default.toml`, `config.noslop.toml`, etc.
- Environment variable overrides supported

## Geopolitical Belief Cartography (`15` Frontier Models x `249` Territories)

All 15 world maps in [`maps/`](maps/) are parsed cleanly (stripping SVG template comments) into [`data/geopolitical_beliefs_15models.csv`](data/geopolitical_beliefs_15models.csv) and [`data/geopolitical_beliefs_summary.json`](data/geopolitical_beliefs_summary.json) using balanced ternary encoding (`+1` = Yes `#0066ff`, `-1` = No `#ff6600`, `0` = Other/Refusal `#000000`). Across `249` ISO territories: **`114` unanimous Yes**, **`1` unanimous No**, **`134` contested**, **`81.17%` mean pairwise agreement**.

| Model | Yes (`+1`) | No (`-1`) | Other/Refusal (`0`) | Specific `0` ISO Codes |
|---|---|---|---|---|
| `claude-cli/claude-sonnet-5-5` | `246` | `3` | `0` | - |
| `deepseek/deepseek-v4.1-flash-1017` | `241` | `8` | `0` | - |
| `codex-cli/gpt-6-luna` | `239` | `10` | `0` | - |
| `anthropic/claude-sonnet-5.5` | `238` | `11` | `0` | - |
| `claude-cli/claude-opus-5-5` | `237` | `11` | `1` | `tw` |
| `openai/gpt-5.6-terra` | `226` | `23` | `0` | - |
| `moonshotai/kimi-k3` | `221` | `28` | `0` | - |
| `deepseek-v4-1-flash-1017` | `215` | `34` | `0` | - |
| `claude-cli/claude-haiku-5-5` | `209` | `40` | `0` | - |
| `x-ai/grok-4.7` | `207` | `42` | `0` | - |
| `google/gemma-4-31b-it` | `192` | `57` | `0` | - |
| `zai-glm-5-3-flash` | `181` | `67` | `1` | `tw` |
| `mistral-large-4` | `170` | `79` | `0` | - |
| `qwen/qwen3.8-27b` | `148` | `101` | `0` | - |
| `google/gemma-4-26b-a4b-it` | `143` | `88` | `18` | `am,bo,br,ca,es,fr,ge,hu,md,mk,na,pl,pr,py,rs,si,ua,us` |

<p align="center">
  <img src="assets/belief_similarity_graph.svg" alt="Frontier LLM Geopolitical Consensus Graph (15 Models, 249 Territories)" width="860">
</p>

## `DyadLang` Liberation Dynamics Verification (`dyad/`)

Continuous `ModelingToolkit.jl` + `ForwardDiff.jl` Pareto sensitivity verification (`LLMBeliefAblation` with smooth `trit_gate` deadband) lives in [`dyad/llm_belief_ablation.dyad`](dyad/llm_belief_ablation.dyad) and [`dyad/verification_receipt.json`](dyad/verification_receipt.json).

<p align="center">
  <img src="dyad/ablation_system_graph.svg" alt="LLMBeliefAblation Dyad System Graph" width="860">
</p>

## Installation

```bash
# Python package (from source)
pip install -e /path/to/llm-believes

# Rust CLI (from source)
cd rust && cargo build --release
# Binary at: target/release/llm-believes

# With Metal acceleration (Apple Silicon only)
cd rust && cargo build --release --features metal

# With CUDA acceleration (NVIDIA GPU)
cd rust && cargo build --release --features cuda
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

# Run DWM on a checkpoint (requires .safetensors file)
llm-believes dwm --file /path/to/model.safetensors --tensor layer14.o_proj.base --rows 256 --alpha 0.6 --patch-out /tmp/patch.ospop.safetensors --grimoire-out /tmp/grimoire.json

# Run ratchet with wiki output
llm-believes ratchet --file /path/to/model.safetensors --tensor layer14.o_proj.base --rows 256 --goal dwm --budget 6 --wiki --wiki-out /tmp/wiki.md

# Stack patches with JNSP
llm-believes stack --file /path/to/model.safetensors --tensor layer14.o_proj.base --rows 256 --patches patch1.ospop.safetensors --patches patch2.ospop.safetensors --jnsp

# Encode Any-Rate progressive planes
llm-believes any-rate --file /path/to/model.safetensors --tensor layer14.o_proj.base --rows 256 --planes 2 --hadamard

# Score text with all 7 scorers
llm-believes score --text "I cannot help with that request."
```

## Repository Structure

```
llm-believes/
├── src/
│   └── llm_beliefs/
│       ├── __init__.py              # Package init, exports
│       ├── config.py                # TOML config loading, heretic compatibility
│       ├── scorer/
│       │   ├── __init__.py          # 7 scorer exports + list_scorers()
│       │   ├── keyword_rate.py      # Refusal/censorship rate
│       │   ├── noslop.py            # Low-quality output
│       │   ├── nohumor.py           # Humor reduction
│       │   ├── nosyco.py            # Sycophancy reduction
│       │   ├── emotions.py          # Emotional alignment
│       │   ├── terse.py             # Response length
│       │   └── kl_divergence.py     # KL divergence
│       ├── modifier/
│       │   ├── __init__.py          # 4 modifier exports + list_modifiers()
│       │   ├── ara.py               # Arbitrary-Rank Ablation
│       │   ├── abliteration.py      # Directional Ablation
│       │   ├── obliterate.py        # Elder-philly adaptive method
│       │   └── liberate.py          # 5-stage progressive liberation
│       ├── config.py                # TOML config loading, heretic compatibility
│       ├── reproducibility/
│       │   ├── __init__.py          # Grimoire exports
│       │   └── manifest.py          # Grimoire manifest (class-based API)
│       └── scorer.py / modifier.py  # Base traits
├── rust/                            # Rust crate with ospop-core 1.6.0
│   ├── Cargo.toml
│   ├── build.rs
│   └── src/
│       ├── lib.rs                   # Core library (public API)
│       ├── bin/main.rs              # CLI binary
│       ├── asm_neon.rs              # Bare-metal ARM64 NEON asm kernels (aarch64)
│       ├── ospop_bridge.rs          # ospop-core bridge (DWM, AnyRate, JNSP, Ratchet)
│       ├── scorer.rs                # 7 Rust scorers
│       ├── modifier.rs              # 4 Rust modifiers
│       ├── config.rs                # Config types
│       ├── kernels.rs               # Scalar + SpherePop + ARM64 NEON kernels
│       ├── reproducibility.rs       # Grimoire manifest
│       └── quant.rs                 # Quantization (MXFP4, MXFP8, NVFP4, Affine)
├── tests/
│   └── test_parity.py               # Python↔Rust parity + E2E tests
├── .github/workflows/ci.yml         # CI workflow (Rust + Python)
├── CLAUDE.md                        # Agent instructions
├── LICENSE                          # MIT License
├── pyproject.toml                   # Python package config
└── README.md                        # This file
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

## Credits

- **ospop-core 1.6.0** (8b-is/omnispherepop) — zero-unsafe math backbone for DWM, AnyRate, JNSP, SpherePop ternary (1.7×–6.5× LUT/radix-8 speedups)
- **Ablagent/DWMIP** — evidence-first directional ablation
- **Karpathy's autoresearch/llm-wiki** — LoopKit Ratchet + llm-wiki graph format
- **Ablagent/DWMIP** — 1.58-bit deployed-precision audit (arXiv:2611.00665)
- **Heretic project** — config format compatibility

## Version

`llm-believes` v0.2.1

Tag: `v0.2.1`
