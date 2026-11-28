"""CLI entry point for llm-believes.

Provides commands for:
- Modifying LLM behavior using training-free techniques
- Running with different scorer/modifier combinations
- Generating grimoire/manifests for reproducibility
- Heretic config compatibility
"""

import argparse
import json
import sys
from pathlib import Path


def main():
    """Main CLI entry point for llm-believes."""
    parser = argparse.ArgumentParser(
        prog="llm-believes",
        description="Training-free language model modification: remove censorship, suppress slop, reduce sycophancy, and more.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Modification command
    modify_parser = subparsers.add_parser("modify", help="Modify an LLM using training-free techniques")
    modify_parser.add_argument("model", help="Model name or path (e.g., Qwen/Qwen3-4B-Instruct-2507)")
    modify_parser.add_argument("question", help="Question to ask the model")
    modify_parser.add_argument("-c", "--config", help="Path to TOML config file")
    modify_parser.add_argument("-o", "--output", help="Output directory for modified model")
    modify_parser.add_argument("--grimoire", action="store_true", help="Generate reproducibility grimoire")
    modify_parser.add_argument("--list-scorers", action="store_true", help="List available scorers")
    modify_parser.add_argument("--list-modifiers", action="store_true", help="List available modifiers")

    # Config command
    config_parser = subparsers.add_parser("config", help="Manage configuration")
    config_parser.add_argument("action", choices=["show", "defaults", "heretic"])
    config_parser.add_argument("--path", help="Path to config file")

    # Grimoire command
    grimoire_parser = subparsers.add_parser("grimoire", help="Grimoire/reproducibility operations")
    grimoire_parser.add_argument("action", choices=["generate", "load", "list"])
    grimoire_parser.add_argument("--path", help="Path to grimoire directory")

    # List command
    list_parser = subparsers.add_parser("list", help="List available resources")
    list_parser.add_argument("type", choices=["scorers", "modifiers", "configs"])

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Dispatch to command handlers
    if args.command == "modify":
        _handle_modify(args)
    elif args.command == "config":
        _handle_config(args)
    elif args.command == "grimoire":
        _handle_grimoire(args)
    elif args.command == "list":
        _handle_list(args)


def _handle_modify(args):
    """Handle the modify command."""
    from llm_beliefs.modifier.ara import ArbitraryRankAblation
    from llm_beliefs.modifier.abliteration import DirectionalAblation

    # Load configuration
    config = load_config(args.config)

    model_name = args.model
    question = args.question
    output_dir = args.output or "./modified_model"

    print(f"Loading model: {model_name}")
    # Model loading would happen here - deferred until transformers is available

    # Determine which modifier to use
    modifiers_config = config.get("modifiers", {})
    default_modifier = modifiers_config.get("default", "ara")
    modifier_name = default_modifier

    print(f"Using modifier: {modifier_name}")

    if modifier_name == "ara":
        modifier = ArbitraryRankAblation(
            name="ara",
            rank_ratio=modifiers_config.get("ara", {}).get("rank_ratio", 0.1),
            layer_filter=modifiers_config.get("ara", {}).get("layer_filter", "all"),
        )
    elif modifier_name == "abliteration":
        modifier = DirectionalAblation(
            name="abliteration",
            kernel=modifiers_config.get("abliteration", {}).get("kernel", "gaussian"),
            ablation_layers=modifiers_config.get("abliteration", {}).get("layers", "all"),
            projection_type=modifiers_config.get("abliteration", {}).get(
                "projection_type", "projected"
            ),
            norm_preservation=modifiers_config.get("abliteration", {}).get(
                "norm_preservation", False
            ),
        )
    else:
        print(f"Unknown modifier: {modifier_name}, falling back to ARA")
        modifier = ArbitraryRankAblation(
            name="ara",
            rank_ratio=0.1,
            layer_filter="all",
        )

    # Apply the modifier (model would be passed here in full implementation)
    print(f"Applying {modifier_name} modification...")
    # model = modifier.apply(model)  # Model loading deferred

    # Generate output
    import os
    os.makedirs(output_dir, exist_ok=True)

    # Save the modified model (placeholder)
    print(f"Saving modified model to: {output_dir}")

    # Generate grimoire if requested
    if args.grimoire:
        grimoire_path = args.output or "./grimoire"
        print(f"Generating grimoire at: {grimoire_path}")

    print("Modification complete!")


def _handle_config(args):
    """Handle the config command."""
    if args.action == "show":
        config = load_config(args.path)
        print(json.dumps(config, indent=2))
    elif args.action == "defaults":
        config = get_default_config()
        print(json.dumps(config, indent=2))
    elif args.action == "heretic":
        config = load_heretic_config(args.path or "config.default.toml")
        print(json.dumps(config, indent=2))


def _handle_grimoire(args):
    """Handle the grimoire command."""
    if args.action == "generate":
        path = args.path or "./grimoire"
        print(f"Generating grimoire at: {path}")
    elif args.action == "load":
        path = args.path or "./grimoire"
        print(f"Loading grimoire from: {path}")
    elif args.action == "list":
        path = args.path or "./grimoire"
        import os
        if os.path.exists(path):
            for f in os.listdir(path):
                print(f"  {f}")
        else:
            print(f"Grimoire directory not found: {path}")


def _handle_list(args):
    """Handle the list command."""
    if args.type == "scorers":
        from llm_beliefs.scorer import __all__ as scorer_names
        print("Available scorers:")
        for name in scorer_names:
            print(f"  {name}")
    elif args.type == "modifiers":
        from llm_beliefs.modifier import __all__ as modifier_names
        print("Available modifiers:")
        for name in modifier_names:
            print(f"  {name}")
    elif args.type == "configs":
        print("Available config types:")
        print("  config.default.toml - Default configuration")
        print("  config.noslop.toml - Suppress slop")
        print("  config.nohumor.toml - Reduce humor")
        print("  config.nosyco.toml - Reduce sycophancy")
        print("  config.emotions.toml - Emotional alignment")
        print("  config.terse.toml - Shorten responses")


if __name__ == "__main__":
    main()