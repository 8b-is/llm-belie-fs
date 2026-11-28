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
import logging
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from dataclasses import dataclass
from uuid import uuid4

logger = logging.getLogger(__name__)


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
# ===== Class-based API (for Rust parity) =====

@dataclass
class GrimoireEvent:
    """A single event in the Grimoire's append-only history."""
    event_type: str
    description: str
    timestamp: str
    data: Optional[Dict[str, Any]] = None
    actor: str = "llm-believes/cli"

@dataclass
class GrimoireManifest:
    """A complete Grimoire manifest for reproducibility."""
    id: str
    model_hash: str
    model_version: str
    modifier: str
    modifier_version: str
    modifier_config: Dict[str, Any]
    scorer_results: Dict[str, float]
    environment_checksum: str
    created_at: str
    session_id: Optional[str] = None
    event_history: List[GrimoireEvent] = None
    git_info: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if self.event_history is None:
            self.event_history = []

def generate_manifest(
    model_hash: str,
    model_version: str,
    modifier: str,
    modifier_config: Optional[Dict[str, Any]] = None,
    scorer_results: Optional[Dict[str, float]] = None,
    environment_checksum: Optional[str] = None,
    session_id: Optional[str] = None,
    *,
    env_checksum: Optional[str] = None,
) -> GrimoireManifest:
    """Generate a Grimoire manifest with class-based API."""
    resolved_env = environment_checksum or env_checksum or compute_env_checksum()
    return GrimoireManifest(
        id=str(uuid4()),
        model_hash=model_hash,
        model_version=model_version,
        modifier=modifier,
        modifier_version="0.2.0",
        modifier_config=modifier_config if modifier_config is not None else {},
        scorer_results=scorer_results if scorer_results is not None else {},
        environment_checksum=resolved_env,
        created_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        session_id=session_id,
    )

def export_manifest(manifest: GrimoireManifest, path: str) -> None:
    """Export a GrimoireManifest to JSON file."""
    # Convert to dict for JSON serialization
    data = {
        'id': manifest.id,
        'model_hash': manifest.model_hash,
        'model_version': manifest.model_version,
        'modifier': manifest.modifier,
        'modifier_version': manifest.modifier_version,
        'modifier_config': manifest.modifier_config,
        'scorer_results': manifest.scorer_results,
        'environment_checksum': manifest.environment_checksum,
        'created_at': manifest.created_at,
        'session_id': manifest.session_id,
        'event_history': [
            {
                'event_type': e.event_type,
                'description': e.description,
                'timestamp': e.timestamp,
                'data': e.data,
                'actor': e.actor,
            }
            for e in manifest.event_history
        ],
        'git_info': manifest.git_info,
    }
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)

def load_manifest(path: str) -> GrimoireManifest:
    """Load a GrimoireManifest from JSON file."""
    with open(path, 'r') as f:
        data = json.load(f)
    
    event_history = [
        GrimoireEvent(
            event_type=e['event_type'],
            description=e['description'],
            timestamp=e['timestamp'],
            data=e.get('data'),
            actor=e.get('actor', 'llm-believes/cli'),
        )
        for e in data.get('event_history', [])
    ]
    
    return GrimoireManifest(
        id=data['id'],
        model_hash=data['model_hash'],
        model_version=data['model_version'],
        modifier=data['modifier'],
        modifier_version=data['modifier_version'],
        modifier_config=data['modifier_config'],
        scorer_results=data['scorer_results'],
        environment_checksum=data['environment_checksum'],
        created_at=data['created_at'],
        session_id=data.get('session_id'),
        event_history=event_history,
        git_info=data.get('git_info'),
    )

def validate_manifest(manifest: GrimoireManifest) -> None:
    """Validate a GrimoireManifest."""
    if not manifest.id:
        raise ValueError("Manifest ID is empty")
    if not manifest.model_hash:
        raise ValueError("Model hash is empty")
    if not manifest.modifier:
        raise ValueError("Modifier is empty")
    if not manifest.environment_checksum:
        raise ValueError("Environment checksum is empty")


def compute_env_checksum() -> str:
    """Compute environment checksum for reproducibility."""
    packages: Dict[str, str] = {}
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "list", "--format=columns"],
            capture_output=True,
            text=True,
        )
        lines = result.stdout.split("\n")[3:]
        for line in lines:
            if line.strip():
                parts = line.split()
                if len(parts) >= 2:
                    packages[parts[0]] = parts[1]
    except Exception:
        pass
    packages["python"] = sys.version.split(" ")[0]
    hasher = hashlib.sha256()
    for pkg_name in sorted(packages.keys()):
        hasher.update(pkg_name.encode())
        hasher.update(packages[pkg_name].encode())
    return hasher.hexdigest()


def compute_blake3_checksum(data: bytes) -> str:
    """Compute BLAKE3 checksum of bytes, falling back to SHA-256 if blake3 is unavailable."""
    try:
        import blake3  # type: ignore

        return blake3.blake3(data).hexdigest()
    except ImportError:
        return hashlib.sha256(data).hexdigest()


def model_hash(state_dict: Dict[str, Any]) -> str:
    """Compute a deterministic hash over a tensor state dict."""
    hasher = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        val = state_dict[key]
        hasher.update(key.encode())
        if hasattr(val, "tobytes"):
            hasher.update(val.tobytes())
        elif hasattr(val, "detach"):
            hasher.update(val.detach().cpu().numpy().tobytes())
        else:
            hasher.update(repr(val).encode())
    return hasher.hexdigest()

