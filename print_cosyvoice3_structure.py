#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path


def add_repo_paths():
    repo_root = Path(__file__).resolve().parents[1]
    matcha_root = repo_root / "third_party" / "Matcha-TTS"
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(matcha_root))


def count_parameters(module):
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable


def print_tree(module, max_depth, depth=0, prefix=""):
    if depth >= max_depth:
        return
    children = list(module.named_children())
    for i, (name, child) in enumerate(children):
        is_last = i == len(children) - 1
        connector = "\\-- " if is_last else "|-- "
        print(f"{prefix}{connector}{name}: {child.__class__.__name__}")
        next_prefix = f"{prefix}{'    ' if is_last else '|   '}"
        print_tree(child, max_depth=max_depth, depth=depth + 1, prefix=next_prefix)


def print_one_module(title, module, show_full, max_depth):
    total, trainable = count_parameters(module)
    print(f"\n==== {title} ====")
    print(f"class: {module.__class__.__name__}")
    print(f"params(total): {total:,}")
    print(f"params(trainable): {trainable:,}")
    if show_full:
        print(module)
    else:
        print(module.__class__.__name__)
        print_tree(module, max_depth=max_depth)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Print CosyVoice3 model structure and parameter counts."
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="pretrained_models/Fun-CosyVoice3-0.5B",
        help="Path to Fun-CosyVoice3-0.5B model directory.",
    )
    parser.add_argument(
        "--part",
        type=str,
        choices=["all", "llm", "flow", "hift"],
        default="all",
        help="Which part of model to print.",
    )
    parser.add_argument(
        "--max_depth",
        type=int,
        default=2,
        help="Max depth for tree print when --show_full is not set.",
    )
    parser.add_argument(
        "--show_full",
        action="store_true",
        help="Print full module repr (very verbose).",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Load model with fp16=True.",
    )
    parser.add_argument(
        "--cpu_only",
        action="store_true",
        help="Force CPU mode (set CUDA_VISIBLE_DEVICES='').",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.cpu_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    add_repo_paths()

    try:
        from cosyvoice.cli.cosyvoice import AutoModel
    except ModuleNotFoundError as exc:
        missing_pkg = getattr(exc, "name", "unknown")
        raise SystemExit(
            "Missing dependency: '{}'. Please install dependencies first, for example:\n"
            "  python3 -m pip install -r requirements.txt".format(missing_pkg)
        )

    cosyvoice = AutoModel(
        model_dir=args.model_dir,
        load_trt=False,
        load_vllm=False,
        load_sglang=False,
        fp16=args.fp16,
    )
    model = cosyvoice.model

    print(f"Loaded model_dir: {args.model_dir}")
    print(f"wrapper class: {cosyvoice.__class__.__name__}")
    print(f"core class: {model.__class__.__name__}")

    if args.part in ("all", "llm"):
        print_one_module("LLM", model.llm, show_full=args.show_full, max_depth=args.max_depth)
    if args.part in ("all", "flow"):
        print_one_module("FLOW", model.flow, show_full=args.show_full, max_depth=args.max_depth)
    if args.part in ("all", "hift"):
        print_one_module("HIFT", model.hift, show_full=args.show_full, max_depth=args.max_depth)


if __name__ == "__main__":
    main()
