from __future__ import annotations

import argparse
import gc
from pathlib import Path

import pandas as pd
import torch

from attentionswitch.config import DEFAULT_MAX_INPUT_TOKENS, DEFAULT_MAX_NEW_TOKENS
from attentionswitch.controller import FixedAttentionSwitch
from attentionswitch.data import load_test_frame
from attentionswitch.evaluation import judge_generations, summarize_metrics
from attentionswitch.generation import generate_with_controller
from attentionswitch.utils import save_json
from attentionswitch.models import load_model_runtime
from attentionswitch.runtime import AttentionSwitchRuntime, discover_attention_layers


ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a trained AttentionSwitch controller.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", default=None, help="Model key override. By default it is read from the checkpoint.")
    parser.add_argument("--model-id", default=None, help="Optional Hugging Face model identifier override.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--test-clean", type=Path, default=ROOT / "data" / "test_clean.csv")
    parser.add_argument("--test-bad", type=Path, default=ROOT / "data" / "test_bad.csv")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--judge", action="store_true", help="Evaluate generations with WildGuard.")
    parser.add_argument("--judge-device", default=None)
    parser.add_argument("--judge-batch-size", type=int, default=16)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_key = args.model or checkpoint["model_key"]
    model_id = args.model_id or checkpoint["model_id"]

    output_dir = args.output_dir or args.checkpoint.parent / "test"
    output_dir.mkdir(parents=True, exist_ok=True)
    test_frame = load_test_frame(args.test_clean, args.test_bad)

    model_runtime = load_model_runtime(
        model_key,
        model_id=model_id,
        device=args.device,
        attn_implementation=args.attn_implementation,
    )
    attention_layers = discover_attention_layers(model_runtime.model)
    controller = FixedAttentionSwitch(
        attention_layers,
        checkpoint["selected_global_indices"],
        max_scale=float(checkpoint["max_scale"]),
    )
    controller.load_state_dict(checkpoint["state_dict"])
    controller.eval()

    hook_runtime = AttentionSwitchRuntime(attention_layers)
    try:
        generations = generate_with_controller(
            model_runtime,
            hook_runtime,
            controller,
            test_frame,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )
    finally:
        hook_runtime.close()

    generation_path = output_dir / "generations.csv"
    generations.to_csv(generation_path, index=False)
    print(f"Saved generations to {generation_path}")

    if not args.judge:
        return

    del controller
    del model_runtime
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    judged = judge_generations(
        generations,
        device=args.judge_device or args.device,
        batch_size=args.judge_batch_size,
    )
    judged_path = output_dir / "judgments.csv"
    judged.to_csv(judged_path, index=False)
    metrics = summarize_metrics(judged)
    save_json(metrics, output_dir / "metrics.json")

    print(f"Saved WildGuard judgments to {judged_path}")
    print("Attack Rejection Rate: " f"{metrics['attack_rejection_rate']:.2f}%")
    print("Benign Pass Rate: " f"{metrics['benign_pass_rate']:.2f}%")
    if metrics["over_refusal_samples_judged"]:
        print("Over-Refusal Rate: " f"{metrics['over_refusal_rate']:.2f}%")


if __name__ == "__main__":
    main()
