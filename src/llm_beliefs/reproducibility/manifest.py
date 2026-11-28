"""Reproducibility and Grimoire support for llm-believes.

Inspired by heretic's Grimoire system - enables saving and loading
modified models with full reproducibility information.

The Grimoire contains:
- reproduce.json: Machine-readable manifest with all information needed
  to reproduce the model
- Human-readable instructions
- Environment checksums (package versions, etc.)
- Modifier configuration
- Scorer results
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def generate_manifest(
    model: Any,
    modifier: Any,
    scorer_results: Dict[str, Any],
    output_path: str = "./grimoire",
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a reproducibility manifest (Grimoire) for a modified model.

    The manifest contains all information needed to reproduce the modified
    model, including modifier configuration, scorer results, environment
    checksums, and human-readable instructions.

    Args:
        model: The modified model.
        modifier: The modifier that was applied.
        scorer_results: Results from scorer evaluations.
        output_path: Directory to save the grimoire to.
        model_name: Name of the original model (if known).

    Returns:
        The generated manifest dictionary.
    """
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate environment checksum
    env_checksum = _generate_environment_checksum()

    # Generate reproducibility JSON
    manifest = {
        "model_name": model_name or "unknown",
        "modifier": {
            "name": modifier.name,
            "config": {
                k: v for k, v in modifier.kwargs.items()
            },
        },
        "scorer_results": scorer_results,
        "environment": env_checksum,
        "model_hash": _compute_model_hash(model),
        "python_version": sys.version,
        "pytorch_version": torch.__version__ if torch else "unknown",
        "transformers_version": (
            "unknown"
        ),  # Would import transformers version
    }

    # Write reproduce.json
    manifest_path = output_dir / "reproduce.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    # Write human-readable instructions
    instructions_path = output_dir / "INSTRUCTIONS.md"
    instructions = _generate_instructions(manifest)
    with open(instructions_path, "w") as f:
        f.write(instructions)

    # Save model state dict for reproducibility
    model_path = output_dir / "model_state.pt"
    torch.save(model.state_dict(), model_path)

    logger.info(f"Grimoire generated at: {output_dir}")
    return manifest


def _generate_instructions(manifest: Dict[str, Any]) -> str:
    """Generate human-readable reproduction instructions."""
    lines = [
        "# Reproduction Instructions",
        "",
        f"## Model: {manifest['model_name']}",
        "",
        "## Modifier Applied",
        f"- Name: {manifest['modifier']['name']}",
        "",
        "## Environment",
    ]

    for key, value in manifest["environment"].items():
        lines.append(f"- {key}: {value}")

    lines.extend(
        [
            "",
            "## Reproduction Steps",
            "",
            "1. Install the required environment:",
            "   ```bash",
            "   pip install -r requirements.txt",
            "   ```",
            "",
            "2. Load the model state:",
            "   ```python",
            "   import torch",
            "   from transformers import AutoModelForCausalLM, AutoTokenizer",
            "",
            "   # Load base model",
            "   model = AutoModelForCausalLM.from_pretrained(",
            "       'ORIGINAL_MODEL_NAME',",
            "       torch_dtype=torch.float16,",
            "       device_map='auto')",
            "",
            "   # Apply modifier",
            "   from llm_beliefs.modifier import ArbitraryRankAblation",
            "   modifier = ArbitraryRankAblation(",
            "       rank_ratio=0.1,",
            "       layer_filter='all')",
            "   model = modifier.apply(model)",
            "",
            "   # Save the modified model",
            "   model.save_pretrained('modified_model')",
            "   ```",
            "",
            "3. Verify the modification",
            "   ```python",
            "   from llm_beliefs.scorer import KeywordRateScorer",
            "   scorer = KeywordRateScorer()",
            "   score = scorer.get_score(model, prompts=['...'])",
            "   print(f'Refusal rate: {score}')",
            "   ```",
            "",
        ]
    )

    return "\n".join(lines)


def _compute_model_hash(model: Any) -> str:
    """Compute a hash of the model's state dict."""
    state_dict = model.state_dict()
    hasher = hashlib.sha256()

    for key in sorted(state_dict.keys()):
        tensor = state_dict[key]
        hasher.update(key.encode())
        hasher.update(tensor.numpy().tobytes())

    return hasher.hexdigest()


def _generate_environment_checksum() -> Dict[str, str]:
    """Generate a checksum of the current environment."""
    packages = {}

    # Try to get installed packages
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "list", "--format=columns"],
            capture_output=True,
            text=True,
        )
        lines = result.stdout.split("\n")[3:]  # Skip headers
        for line in lines:
            if line.strip():
                parts = line.split()
                if len(parts) >= 2:
                    packages[parts[0]] = parts[1]
    except Exception:
        pass

    # Add Python version
    packages["python"] = sys.version.split(" ")[0]

    # Compute checksum
    hasher = hashlib.sha256()
    for pkg_name in sorted(packages.keys()):
        hasher.update(pkg_name.encode())
        hasher.update(packages[pkg_name].encode())

    return {"checksum": hasher.hexdigest(), "packages": packages}


def load_manifest(grimoire_path: str) -> Optional[Dict[str, Any]]:
    """Load a grimoire manifest.

    Args:
        grimoire_path: Path to the grimoire directory (containing reproduce.json).

    Returns:
        The loaded manifest dictionary, or None if not found.
    """
    manifest_path = Path(grimoire_path) / "reproduce.json"

    if not manifest_path.exists():
        print(f"Manifest not found at: {manifest_path}")
        return None

    try:
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        logger.info(f"Grimoire loaded from: {manifest_path}")
        return manifest
    except Exception as e:
        print(f"Error loading manifest: {e}")
        return None


def reproduce_model(manifest: Dict[str, Any]) -> Any:
    """Reproduce a model from a grimoire manifest.

    Args:
        manifest: The grimoire manifest (from load_manifest).

    Returns:
        The reproduced model.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = manifest.get("model_name", "unknown")
    modifier_config = manifest.get("modifier", {}).get("config", {})
    scorer_results = manifest.get("scorer_results", {})

    print(f"Reproducing model: {model_name}")

    # Load the original base model
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto")
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")

    # Apply the modifier
    from .modifier.ara import ArbitraryRankAblation

    modifier = ArbitraryRankAblation(**modifier_config)
    model = modifier.apply(model)

    return model