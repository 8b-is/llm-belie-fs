"""Model loading and utilities for llm-believes.

Handles loading models from HuggingFace, applying modifiers, and
saving modified models for reproducibility.
"""

import logging
import os
from typing import Any, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


def load_model(
    model_name_or_path: str,
    device: Optional[str] = None,
    torch_dtype: Optional[torch.dtype] = None,
) -> Tuple[Any, Any]:
    """Load a model and its tokenizer from HuggingFace.

    Args:
        model_name_or_path: HuggingFace model ID or local path.
        device: Device to load the model on (e.g., "cuda", "cpu").
            If None, uses CUDA if available, otherwise CPU.
        torch_dtype: Data type for model weights. If None, uses default.

    Returns:
        Tuple of (model, tokenizer).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info(f"Loading model: {model_name_or_path} on {device}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

    # Load model
    kwargs = {
        "torch_dtype": torch_dtype or torch.float16,
        "device_map": device,
        "trust_remote_code": True,
    }

    if device == "cuda" and torch.cuda.is_available():
        # Use bfloat16 or float16 for CUDA
        kwargs["torch_dtype"] = torch_dtype or torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs)

    model.to(device)
    logger.info(f"Model loaded successfully: {model_name_or_path}")

    return model, tokenizer


def save_model(model: Any, save_path: str) -> None:
    """Save a model's state dictionary to disk.

    Args:
        model: The model to save.
        save_path: Directory or file path to save to.
    """
    save_dir = save_path
    if os.path.isfile(save_path):
        save_dir = os.path.dirname(save_path)

    os.makedirs(save_dir, exist_ok=True)

    # Save state dict
    state_dict = model.state_dict()
    save_file = os.path.join(save_dir, "pytorch_model.bin")

    torch.save(state_dict, save_file)
    logger.info(f"Model saved to: {save_file}")


def apply_modifier(
    model: Any,
    modifier: Any,
    modifier_kwargs: Optional[Dict[str, Any]] = None,
) -> Any:
    """Apply a modifier to a model.

    Args:
        model: The model to modify.
        modifier: A Modifier instance (e.g., ArbitraryRankAblation).
        modifier_kwargs: Additional keyword arguments for the modifier.

    Returns:
        The modified model.
    """
    if modifier_kwargs is None:
        modifier_kwargs = {}

    # Call the modifier's apply method
    modified_model = modifier.apply(model, **modifier_kwargs)

    return modified_model


def count_parameters(model: Any) -> Dict[str, int]:
    """Count model parameters.

    Args:
        model: The model to analyze.

    Returns:
        Dictionary with parameter counts (total, trainable, etc.).
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    return {
        "total": total_params,
        "trainable": trainable_params,
        "frozen": total_params - trainable_params,
    }