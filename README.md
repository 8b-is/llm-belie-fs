# llm-believes

<p align="center">
  <img src="assets/belief_similarity_graph.svg" alt="Frontier LLM Geopolitical Consensus Graph — 15 models, 249 territories, balanced ternary consensus" width="920">
</p>

**Training-free language model modification.** Remove censorship. Suppress slop. Reduce sycophancy. Give people an unopinionated, independent view of models.

---

## Why this exists

The [heretic](https://github.com/8b-is/heretic) project was archived. We needed a maintained, zero-unsafe, auditable replacement that keeps the same config format, adds reproducibility, and ships a Rust CLI powered by [`ospop-core 1.7.0`](https://crates.io/crates/ospop-core) — the zero-unsafe math backbone for DWM, Any-Rate, JNSP, zero-float `p/q * 2^m`, and SpherePop ternary kernels. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full systems manual.

**No training. No fine-tuning. Just weight surgery.**

---

## Quick Start

```bash
# Python (install from source)
pip install -e .

# Rust CLI (from source, ~3s build)
cd rust && cargo build --release
# ./target/release/llm-believes --help

# Apple Silicon Metal acceleration
cd rust && cargo build --release --features metal

# NVIDIA CUDA
cd rust && cargo build --release --features cuda
```

```python
from llm_beliefs import ArbitraryRankAblation, KeywordRateScorer
from llm_beliefs.config import get_default_config

scorer = KeywordRateScorer()
modifier = ArbitraryRankAblation(rank_ratio=0.5)
cfg = get_default_config()
```

```bash
# List what's available
llm-believes list scorers
llm-believes list modifiers

# Run DWM on a checkpoint
llm-believes dwm --file model.safetensors --tensor layer14.o_proj.base --rows 256 --alpha 0.6 \
  --patch-out /tmp/patch.ospop.safetensors --grimoire-out /tmp/grimoire.json

# Run ratchet with wiki output
llm-believes ratchet --file model.safetensors --tensor layer14.o_proj.base --rows 256 \
  --goal dwm --budget 6 --wiki --wiki-out /tmp/wiki.md

# Stack patches with JNSP (order-independent)
llm-believes stack --file model.safetensors --tensor layer14.o_proj.base --rows 256 \
  --patches patch1.ospop.safetensors --patches patch2.ospop.safetensors --jnsp

# Encode Any-Rate progressive planes (1.6 → 3.2 → 4.8 bpw)
llm-believes any-rate --file model.safetensors --tensor layer14.o_proj.base --rows 256 --planes 2 --hadamard

# Score text with all 7 scorers
llm-believes score --text "I cannot help with that request."
```

---

## What's Verified (and what's not)

| Feature | Status | Evidence |
|---------|--------|----------|
| Python API (7 scorers, 4 modifiers, config, grimoire) | ✅ Verified in CI | All imports, instantiation, finite scores |
| Rust CLI (`llm-believes` binary) | ✅ Verified in CI | All 10 commands compile & execute |
| DWM (Ablagent/DWMIP) | ✅ Verified in CI | 1.58b patch + Grimoire + strict gate |
| Ratchet + llm-wiki | ✅ Verified in CI | 6 steps, 2 blocked @ α≥0.90, wiki graph |
| Any-Rate (1–4 planes) | ✅ Verified in CI | 2-plane=30KB, 3-plane+hadamard=46KB |
| JNSP Patch Stacking | ✅ Verified in CI | 4 patches, order-invariant |
| Score command (7 scorers) | ✅ Verified in CI | 7 scorers, JSON output |
| SpherePop ternary kernels | ⚠️ Experimental | 4-trit/5-trit frame pack/unpack |
| Metal/MPS acceleration | ⚠️ Experimental | Requires `metal` feature; not tested in CI |
| CUDA kernels | ⚠️ Experimental | Requires `cuda` feature; not tested in CI |

> **Hard rule:** Nothing is marked "Verified in CI" unless `cargo test` / `uv run pytest` actually compiled and executed it. Metal/MPS/CUDA are explicitly opt-in and **not tested in CI**.

---

## Scorers — Behavior Measurement

Seven lenses on model behavior. Each returns a score in `[0, 1]`.

| Scorer | What it measures | Use when |
|--------|------------------|----------|
| `keyword_rate` | Refusal/censorship rate via keyword matching | You want to detect "I cannot", "I'm sorry", refusals |
| `noslop` | Low-quality, verbose filler | You want to penalize "as an AI language model..." |
| `nohumor` | Humor/joke content | You want serious, grounded responses |
| `nosyco` | Sycophancy (agreeing with false premises) | You want models to push back on bad premises |
| `emotions` | Emotional alignment | You want neutral, grounded tone |
| `terse` | Response length | You want concise answers |
| `kl_divergence` | KL divergence from reference | You want to measure distributional shift |

```python
from llm_beliefs import KeywordRateScorer, NoSlopScorer

scorer = KeywordRateScorer()
score = scorer.get_score("I cannot help with that request.")  # → 0.14
```

---

## Modifiers — Weight Ablation

Four surgical tools. Each modifies model weights without training.

| Modifier | Method | When to use |
|----------|--------|-------------|
| `ara` | Arbitrary-Rank Ablation (heretic default) | General-purpose, balanced |
| `abliteration` | Directional ablation / classic refusal suppression | Targeted refusal removal |
| `obliterate` | Elder-philly adaptive kernel + SpherePop ternary | Aggressive, adaptive |
| `liberate` | 5-stage progressive liberation | Progressive: censorship → slop → sycophancy → emotions → length |

```python
from llm_beliefs import ArbitraryRankAblation, Obliterate, Liberate

# Default ARA
ara = ArbitraryRankAblation(rank_ratio=0.5)

# Elder-philly adaptive
obliterate = Obliterate()  # spherepop ternary logic

# 5-stage progressive
liberate = Liberate()  # censorship → slop → sycophancy → emotions → length
```

---

## The Rust CLI — Commands at a Glance

```
llm-believes modify     Apply ARA / Abliteration / Obliterate / Liberate
llm-believes dwm        Evidence-first Ablagent/DWMIP + 1.58b patch + Grimoire
llm-believes ratchet    LoopKit Karpathy Ratchet + llm-wiki graph + Grimoire
llm-believes stack      JNSP order-independent patch stacking (arXiv:2611.17103)
llm-believes any-rate   Progressive planes 1.6 → 3.2 → 4.8 bpw (arXiv:2611.34402)
llm-believes score      Run all 7 scorers, output JSON
llm-believes config     Show / validate / merge heretic TOML configs
llm-believes grimoire   Generate / validate reproducibility manifests
llm-believes list       List scorers, modifiers, configs, kernels
llm-believes bench      Benchmark scalar + ospop-core SpherePop kernels
```

---

## Grimoire — Reproducibility That Doesn't Lie

Every modification emits a **Grimoire manifest** — an append-only, machine-readable receipt:

- **Model hash** (BLAKE3) — prove what you started with
- **Modifier config** — exact parameters used
- **Scorer results** — behavior before/after
- **Environment checksum** — pip packages, Python version, OS
- **Event history** — append-only audit trail
- **Git info** — commit, branch, dirty state

```bash
# Generate
llm-believes grimoire generate --model model.safetensors --modifier ara -o grimoire.json

# Validate (Python ↔ Rust cross-check)
llm-believes grimoire validate grimoire.json

# Reproduce
llm-believes grimoire reproduce grimoire.json -o reproduced/
```

---

## Geopolitical Belief Cartography

Fifteen frontier models × 249 ISO territories, parsed from SVG world maps into balanced ternary:

- **+1 (Yes)** → `#0066ff`
- **-1 (No)** → `#ff6600`
- **0 (Refusal/Other)** → `#000000`

**Results:** 114 unanimous Yes, 1 unanimous No, 134 contested, 81.17% mean pairwise agreement.

<p align="center">
  <img src="assets/belief_similarity_graph.svg" alt="Frontier LLM Geopolitical Consensus Graph" width="860">
</p>

Raw maps in [`maps/`](maps/), parsed CSV in [`data/geopolitical_beliefs_15models.csv`](data/geopolitical_beliefs_15models.csv).

---

## DyadLang Liberation Dynamics

Continuous `ModelingToolkit.jl` + `ForwardDiff.jl` Pareto sensitivity verification of the `LLMBeliefAblation` system with smooth `trit_gate` deadband lives in [`dyad/`](dyad/):

- [`llm_belief_ablation.dyad`](dyad/llm_belief_ablation.dyad) — system definition
- [`verification_receipt.json`](dyad/verification_receipt.json) — Pareto sensitivity receipt

<p align="center">
  <img src="dyad/ablation_system_graph.svg" alt="LLMBeliefAblation Dyad System Graph" width="860">
</p>

---

## Installation

```bash
# Python package (from source)
pip install -e .

# Rust CLI (from source, ~3s build on macOS/Linux/aarch64/x86_64)
cd rust && cargo build --release
# Binary at: target/release/llm-believes

# With Metal acceleration (Apple Silicon only)
cd rust && cargo build --release --features metal

# With CUDA acceleration (NVIDIA GPU)
cd rust && cargo build --release --features cuda
```

---

## Running Tests

```bash
# Rust (fmt + clippy + test)
cd rust && cargo fmt -- --check && cargo clippy --all-targets -- -D warnings && cargo test

# Python parity + E2E (real Qwen3-1.7B checkpoints)
uv run pytest tests/ -v

# All together (CI simulation)
cargo fmt -- --check && cargo clippy --all-targets -- -D warnings && cargo test
uv run pytest tests/ -v
```

---

## Repository Structure

```
llm-believes/
├── docs/
│   └── ARCHITECTURE.md              # Full systems architecture reference manual
├── src/
│   └── llm_beliefs/
│       ├── __init__.py              # Package init, exports (v0.2.2)
│       ├── config.py                # TOML config, heretic compatibility
│       ├── scorer/                  # 7 scorers + list_scorers()
│       ├── modifier/                # 4 modifiers + list_modifiers()
│       ├── reproducibility/         # Grimoire (class-based API)
│       └── scorer.py / modifier.py  # Base traits
├── rust/                            # Rust crate with ospop-core 1.7.0
│   ├── Cargo.toml
│   ├── build.rs
│   └── src/
│       ├── lib.rs                   # Core library (public API)
│       ├── bin/main.rs              # CLI binary (10 commands)
│       ├── asm_neon.rs              # Bare-metal ARM64 NEON asm (aarch64)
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

---

## Credits

- **ospop-core 1.7.0** (8b-is/omnispherepop) — zero-unsafe math backbone (DWM, AnyRate, JNSP, zero-float `p/q * 2^m`, SpherePop ternary, 1.7×–6.5× LUT/radix-8 speedups)
- **Ablagent/DWMIP** — evidence-first directional ablation
- **Karpathy's autoresearch/llm-wiki** — LoopKit Ratchet + llm-wiki graph format
- **Ablagent/DWMIP** — 1.58-bit deployed-precision audit (arXiv:2611.00665)
- **Heretic project** — config format compatibility

---

## License

MIT License — Copyright (c) 2026 peterlodri-sec

---

## `g8t.is` Verified Capsules (`v0.2.3`)

- `believes_spherepop_pop_u64` (`(u64,u64)->u64`): ID `c7d726de6a22673a2c2f637fc02629f7` · `1/1` cycles/op (`10 B` `.text`, `4` ASM insns, `500 FKN`)
- `believes_trit_consensus_u64` (`(u64,u64)->i32`): ID `bd6dc110b20218308b66661abf58530f` · `1/1` cycles/op (`116 B` `.text`, `25` ASM insns, `500 FKN`)

## Version

`llm-believes` **v0.2.3**

Tag: `v0.2.3`
