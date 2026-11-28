# `llm-believes` (`llm-belie-fs`) Architecture Reference (`v0.2.2`)

> Definitive technical manual for **`llm-believes`** — a training-free language model modification, behavioral measurement, and reproducibility system pairing a Python plugin SDK with a Rust CLI backed by [`ospop-core 1.7.0`](https://crates.io/crates/ospop-core), bare-metal ARM64 NEON kernels, and append-only Grimoire manifests.

---

## Reading Paths

| Audience | Recommended Path |
|---|---|
| **ML / Alignment Researcher** | [Executive Summary](#1-executive-summary) → [Scorers & Modifiers](#4-core-components) → [Grimoire Reproducibility](#5-data-models--grimoire-manifests) |
| **Rust / Systems Contributor** | [System Architecture](#2-system-architecture) → [`ospop_bridge.rs` & `asm_neon.rs`](#42-rust-crate-rustsrc) → [Verification Matrix](#7-verification--performance) |
| **Heretic Migrator** | [Design Decisions](#3-design-decisions) → [Config & Integration Points](#6-integration-points) → [Troubleshooting](#9-troubleshooting--glossary) |

---

## 1. Executive Summary

After the archival of `heretic`, practitioners lacked a maintained, auditable, training-free toolkit for measuring and modifying LLM behavior (refusal rates, slop, sycophancy, emotional tone, conciseness, and distributional shift) without full fine-tuning. **`llm-believes`** solves this with a dual-language architecture:

- **Zero-unsafe math backbone (`ospop-core 1.7.0`):** Delegates `.safetensors` IO, Ablagent/DWMIP rank-one projection, `arXiv:2611.00665` 1.58-bit deployed-precision audits, Any-Rate progressive planes (`1.6 → 4.8 bpw`), JNSP order-independent patch stacking (`arXiv:2611.17103`), exact zero-float `p/q * 2^m` scaling (`ospop_core::pqm`), and LoopKit Karpathy ratchets to audited zero-unsafe Rust.
- **Python ↔ Rust parity:** All 7 behavioral scorers, 4 modifiers, Heretic-compatible TOML configs, and Grimoire manifests maintain schema and version consistency verified in CI (`tests/test_parity.py`).
- **Epistemic honesty rule:** Nothing is claimed as CI-verified unless `cargo test` and `uv run pytest` compile and run it; opt-in `metal` / `cuda` features are explicitly marked experimental.

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph User["Entry Surfaces"]
        CLI["Rust CLI: llm-believes (10 subcommands)"]
        PYSDK["Python SDK: llm_beliefs (PEP 621 / uv)"]
        CFG["Heretic-Compatible TOML Configs"]
        MAPS["15-Model Geopolitical Belief Dataset (maps/ + data/ + dyad/)"]
    end

    subgraph RustCore["Rust Engine (rust/src/)"]
        BRIDGE["ospop_bridge.rs (DWM, Ratchet, Any-Rate, JNSP)"]
        RSMOD["modifier.rs (ARA, Abliteration, Obliterate, Liberate)"]
        RSSCR["scorer.rs (7 Behavioral Scorers)"]
        KERN["kernels.rs + asm_neon.rs (Scalar + ARM64 NEON asm!)"]
        GRIM["reproducibility.rs (Append-Only Grimoire + BLAKE3/SHA-256)"]
    end

    subgraph PyCore["Python Package (src/llm_beliefs/)"]
        PYMOD["modifier/ (ara, abliteration, obliterate, liberate)"]
        PYSCR["scorer/ (keyword_rate, noslop, nohumor, nosyco, emotions, terse, kl)"]
        PYGRIM["reproducibility/manifest.py (GrimoireManifest)"]
    end

    subgraph Backbone["External Backbone & Capsules"]
        OSPOP["ospop-core 1.7.0 (crates.io, #![forbid(unsafe_code)])"]
        G8T["g8t.is Capsule (believes_spherepop_pop_u64, 10B / 4 insns)"]
    end

    CLI --> RustCore
    PYSDK --> PyCore
    CFG --> RustCore
    CFG --> PyCore
    BRIDGE --> OSPOP
    KERN -. "1/1 cyc/op Oracle" .-> G8T
    GRIM <-. "Parity Verified (test_parity.py)" .-> PYGRIM
    MAPS -. "Belief Consensus Analysis" .-> PyCore
```

---

## 3. Design Decisions

| Decision | Why We Made It | Trade-off |
|---|---|---|
| **Delegate safetensors & patch math to `ospop-core`** (`rust/src/ospop_bridge.rs`) | Avoids duplicating binary parsers, ternary codecs, DWM replay checks, and JNSP math; automatically inherits 1.7×–6.5× LUT speedups and `ospop_core::pqm`. | Couples Rust crate releases to published `ospop-core` SemVer versions. |
| **Zero-external-toolchain default feature set (`default = []`)** (`rust/Cargo.toml:27`) | Guarantees clean `< 5s` incremental builds on macOS/Linux without requiring CUDA SDK or Metal headers. | `metal` and `cuda` remain opt-in features outside default CI. |
| **Append-only Grimoire manifests** (`rust/src/reproducibility.rs`, `src/llm_beliefs/reproducibility/manifest.py`) | Every weight edit records BLAKE3/SHA-256 model hash, environment checksum, modifier config, scorer outputs, and event history so interventions are reproducible and auditable. | Adds a small JSON receipt artifact alongside every `.ospop.safetensors` patch. |
| **Strict Python ↔ Rust E2E parity suite** (`tests/test_parity.py`) | Exercises the real compiled `llm-believes` binary on real `Qwen3-1.7B` layer-14 checkpoints (`dwm`, `ratchet`, `any-rate`, `stack --jnsp`, `score`, `grimoire`, version parity). | Requires rebuilding the Rust binary before running version-consistency checks. |

---

## 4. Core Components

### 4.1 Python Package (`src/llm_beliefs/`)
- `src/llm_beliefs/__init__.py`: Package exports (`__version__`, all 7 scorers, 4 modifiers, config helpers).
- `src/llm_beliefs/scorer/`: `KeywordRateScorer`, `NoSlopScorer`, `NoHumorScorer`, `NoSycophancyScorer`, `EmotionScorer`, `TerseScorer`, `KLDivergenceScorer` (each returns a finite score in `[0, 1]`).
- `src/llm_beliefs/modifier/`: `ArbitraryRankAblation`, `DirectionalAblation`, `Obliterate`, `Liberate` (5-stage progressive: censorship → slop → sycophancy → emotions → length).
- `src/llm_beliefs/reproducibility/manifest.py`: Class-based `GrimoireManifest` generation, JSON export, validation, and environment checksumming.
- `src/llm_beliefs/config.py`: TOML config loader with Heretic format compatibility.

### 4.2 Rust Crate (`rust/src/`)
- `rust/src/bin/main.rs`: 10-command CLI (`modify`, `dwm`, `ratchet`, `stack`, `any-rate`, `score`, `config`, `grimoire`, `list`, `bench`).
- `rust/src/ospop_bridge.rs`: High-level bridge to `ospop-core 1.7.0` (`load_safetensors_state_dict`, `apply_dwm_with_grimoire`, `run_ratchet_with_grimoire`, `encode_anyrate_artifact`, `stack_patches_jnsp`).
- `rust/src/asm_neon.rs`: Bare-metal `aarch64` NEON `core::arch::asm!` kernels (`dot_ternary_i8`, `rank1_sub_f32`, `gemm_f32`) verified bit-exact against scalar fallbacks in `cargo test`.
- `rust/src/kernels.rs` & `rust/src/quant.rs`: Scalar + SpherePop 4-trit/5-trit kernels + MXFP4/MXFP8/NVFP4/Affine helpers.
- `rust/src/reproducibility.rs`: BLAKE3 / SHA-256 Grimoire manifest generator and validator.

### 4.3 Geopolitical Consensus Dataset & Formal Verification (`maps/`, `data/`, `dyad/`)
- `maps/` & `data/`: 15-model geopolitical censorship evaluation SVGs and ETL similarity graph (`assets/belief_similarity_graph.svg`).
- `dyad/`: Formal DyadLang verification models backing the belief consensus graph.

---

## 5. Data Models & Grimoire Manifests

```json
{
  "id": "uuid-v4",
  "model_hash": "blake3-hex-digest",
  "model_version": "0.2.2",
  "modifier": "dwm",
  "modifier_version": "0.2.2",
  "modifier_config": { "alpha": 0.6, "axis": "output", "group_size": 128 },
  "scorer_results": { "keyword_rate": 0.14, "noslop": 0.08 },
  "environment_checksum": "sha256-of-toolchain-and-os",
  "event_history": [
    { "step": 1, "action": "KEEP", "metric": 0.042, "patch_bytes": 15478 }
  ]
}
```

---

## 6. Integration Points

- **Upstream Math Backbone:** `ospop-core = "1.7.0"` from [crates.io](https://crates.io/crates/ospop-core).
- **Heretic Config Compatibility:** Drop-in TOML loading for existing Heretic intervention configs.
- **Portable Patch Exchange:** `.ospop.safetensors` patches produced by `llm-believes dwm` / `any-rate` are 100% interchangeable with `ospop` CLI and `ospop-mcp`.
- **G8T.is Equivalence Capsule:** `believes_spherepop_pop_u64` (`c7d726de…29f7`, `10 B`, `4` insns, `1/1` cyc/op, `500 FKN` crown).

---

## 7. Verification & Performance

| Suite / Benchmark | Status | Measured Output |
|---|---|---|
| Rust formatting & lint (`cargo fmt -- --check`, `cargo clippy --all-targets -- -D warnings`) | **Verified** | Clean (`0` warnings) |
| Rust unit & bridge tests (`cargo test`) | **Verified** | **16 / 16 passed** (incl. `asm_neon`, `ospop_bridge`, `reproducibility`, 7 scorers, 4 modifiers) |
| Python ↔ Rust E2E parity (`uv run --with pytest pytest tests/ -v`) | **Verified** | **10 / 10 passed** (real `Qwen3-1.7B` checkpoint, Grimoire validation, version parity) |
| ARM64 NEON `asm!` MatMul (`256×256×256`, release) | **Measured (M-Series)** | `2.695 ms` (`12.45 GFLOPS`), SpherePop `1.46B trits/s` |
| `--features metal` / `--features cuda` | **Experimental** | Opt-in only; not executed in default CI |

---

## 8. Security & Auditability Model

1. **Zero-unsafe default math path:** All safetensors parsing, DWM projection, Any-Rate packing, and JNSP stacking execute inside `ospop-core` (`#![forbid(unsafe_code)]`).
2. **Scoped inline assembly:** `rust/src/asm_neon.rs` is gated to `#[cfg(target_arch = "aarch64")]` with explicit slice-length assertions and unit-test parity against scalar code.
3. **Fail-closed DWM release gate:** `--strict-gate` refuses release authorization without external behavioral evaluation receipts.

---

## 9. Troubleshooting & Glossary

- **Version mismatch in `test_version_consistency`:** Rebuild the release binary (`CARGO_TARGET_DIR=rust/target cargo build --release` inside `rust/`) before running `uv run --with pytest pytest tests/ -v`.
- **PEP 621 / `uv` editable install:** Uses `setuptools.build_meta` with `src/` package discovery (`pyproject.toml`).
- **Glossary:** *ARA* (Arbitrary-Rank Ablation), *DWMIP* (Directional Weight Modification Interchange Protocol), *Grimoire* (append-only reproducibility manifest), *JNSP* (Joint Null-Space Projection), *LoopKit* (Karpathy ratchet + `llm-wiki` graph).
