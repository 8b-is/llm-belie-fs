# llm-believes CLAUDE.md

This project provides training-free language model modification capabilities.

## System Architecture

The `llm-believes` package provides training-free LLM modification with:

- **7 scorer plugins**: keyword_rate, noslop, nohumor, nosyco, emotions, terse, kl_divergence
- **4 modifier plugins**: ArbitraryRankAblation, DirectionalAblation, Obliterate, Liberate
- **CLI** (Python + Rust): modify, dwm, ratchet, stack, any-rate, score, config, grimoire, list, bench commands
- **Grimoire system**: reproducibility manifests with model hash, config, scorer results, env checksum
- **Heretic config compatibility**: TOML configs work with heretic's format
- **ospop-core 1.7.0** (Rust): zero-unsafe math backbone (DWM, AnyRate, JNSP, zero-float `p/q * 2^m`, SpherePop)

## Key Files

### Python Package (`src/llm_beliefs/`)
- `__init__.py` - Package init, all exports (v0.2.2)
- `config.py` - TOML config loading, heretic compatibility
- `scorer/` - 7 scorer implementations + `list_scorers()`
- `modifier/` - 4 modifier implementations (ARA, Abliteration, Obliterate, Liberate) + `list_modifiers()`
- `config.py` - TOML config loading, heretic compatibility
- `reproducibility/manifest.py` - Grimoire class-based API (generate/load/export/validate)

### Rust Crate (`rust/`)
- `src/lib.rs` - Core library (public API)
- `src/bin/main.rs` - CLI binary with all commands
- `ospop_bridge.rs` - ospop-core bridge (DWM, AnyRate, JNSP, Ratchet)
- `scorer.rs` - 7 Rust scorers
- `modifier.rs` - 4 Rust modifiers
- `config.rs` - Config types
- `kernels.rs` - Scalar + SpherePop kernels
- `reproducibility.rs` - Grimoire manifest
- `quant.rs` - Quantization (MXFP4, MXFP8, NVFP4, Affine)

## CLI Usage

```bash
# Python package
llm-believes --help                    # Show all commands
llm-believes list scorers              # List available scorers
llm-believes list modifiers            # List available modifiers
llm-believes config                    # Show default config
llm-believes dwm --help                # DWM command help
llm-believes ratchet --help            # Ratchet command help
llm-believes stack --help              # Stack command help
llm-believes any-rate --help           # Any-Rate command help
llm-believes score --help              # Score command help
llm-believes grimoire --help           # Grimoire command help
llm-believes list --help               # List command help
llm-believes bench --help              # Benchmark command help

# Rust binary (after cargo build --release)
./target/release/llm-believes --help
```

## Development

```bash
# Python package
pip install -e .

# Run tests
python3 -c "import sys; sys.path.insert(0, 'src'); from test_all import *"

# Verify imports
python3 -c "
import sys
sys.path.insert(0, 'src')
from llm_beliefs import *
print('All imports OK')
"

# Rust crate
cd rust
cargo fmt -- --check
cargo clippy --all-targets -- -D warnings
cargo test

# Build release binary
cargo build --release          # CPU only
cargo build --release --features metal   # Apple Silicon Metal
cargo build --release --features cuda    # NVIDIA CUDA
```

## Testing

```bash
# Python parity + E2E tests
python3 tests/test_parity.py

# Rust tests
cd rust && cargo test

# CI locally
cargo fmt -- --check && cargo clippy --all-targets -- -D warnings && cargo test
uv run pytest tests/ -v
```
