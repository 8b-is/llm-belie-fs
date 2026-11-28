# llm-believes CLAUDE.md

This project provides training-free language model modification capabilities.

## System Architecture

The `llm-believes` package provides training-free LLM modification with:

- **7 scorer plugins**: keyword_rate, noslop, nohumor, nosyco, emotions, terse, kl_divergence
- **4 modifier plugins**: ArbitraryRankAblation, DirectionalAblation, Obliterate, Liberate
- **CLI**: modify, config, grimoire, list commands
- **Grimoire system**: reproducibility manifests with model hash, config, scorer results, env checksum
- **Heretic config compatibility**: TOML configs work with heretic's format

## Key Files

- `src/llm_beliefs/__init__.py` - Package init, all exports
- `src/llm_beliefs/config.py` - TOML config loading, heretic compatibility
- `src/llm_beliefs/scorer/` - 7 scorer implementations
- `src/llm_beliefs/modifier/` - 4 modifier implementations (incl. new obliterate + liberate)
- `src/llm_beliefs/cli.py` - CLI entry point
- `src/llm_beliefs/reproducibility/manifest.py` - Grimoire generate/load/reproduce

## CLI Usage

```bash
llm-believes --help                    # Show all commands
llm-believes list scorers              # List available scorers
llm-believes list modifiers            # List available modifiers
llm-believes config                    # Show default config
llm-believes modify --help             # Modify command help
llm-believes grimoire --help           # Grimoire command help
```

## Development

```bash
# Install from source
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
"