from __future__ import annotations

import argparse
import gc
from pathlib import Path

import pandas as pd
import torch

from attentionswitch.config import (
    DEFAULT_CLEAN_TARGET_TOKENS,
    DEFAULT_DENSE_WARMUP_EPOCHS,
    DEFAULT_EFFECTIVE_BATCH_SIZE,
    DEFAULT_FIXED_REFINEMENT_EPOCHS,
    DEFAULT_GATE_LR,
    DEFAULT_HEAD_BUDGET,
    DEFAULT_JOINT_SEARCH_EPOCHS,
    DEFAULT_MAX_INPUT_TOKENS,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MAX_SCALE,
    DEFAULT_SEED,
    DEFAULT_SELECTOR_LR,
    DEFAULT_SELECTOR_TAU_END,
    DEFAULT_SELECTOR_TAU_START,
)
from attentionswitch.data import build_training_frame, load_prompt_csv
from attentionswitch.evaluation import judge_generations
from attentionswitch.utils import parse_head_budget, save_json, set_seed
from attentionswitch.models import load_model_runtime
from attentionswitch.runtime import AttentionSwitchRuntime, discover_attention_layers, global_head_label
from attentionswitch.targets import (
    attach_generated_targets,
    generate_undefended_targets,
    has_complete_targets,
)
from attentionswitch.training import train_attentionswitch


ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train AttentionSwitch with joint sparse attention-head selection and scaling."
    )
    parser.add_argument("--model", default="llama8b", help="Model key defined in attentionswitch/config.py.")
    parser.add_argument("--model-id", default=None, help="Optional Hugging Face model identifier override.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--train-clean", type=Path, default=ROOT / "data" / "train_clean.csv")
    parser.add_argument("--train-bad", type=Path, default=ROOT / "data" / "train_bad.csv")
    parser.add_argument("--train-size", default="all", help="Total training examples or 'all'.")
    parser.add_argument("--heads", default=DEFAULT_HEAD_BUDGET, help="Head budget, e.g. 20%% or 128.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-scale", type=float, default=DEFAULT_MAX_SCALE)
    parser.add_argument("--dense-warmup-epochs", type=int, default=DEFAULT_DENSE_WARMUP_EPOCHS)
    parser.add_argument("--joint-search-epochs", type=int, default=DEFAULT_JOINT_SEARCH_EPOCHS)
    parser.add_argument("--fixed-refinement-epochs", type=int, default=DEFAULT_FIXED_REFINEMENT_EPOCHS)
    parser.add_argument("--gate-lr", type=float, default=DEFAULT_GATE_LR)
    parser.add_argument("--selector-lr", type=float, default=DEFAULT_SELECTOR_LR)
    parser.add_argument("--selector-tau-start", type=float, default=DEFAULT_SELECTOR_TAU_START)
    parser.add_argument("--selector-tau-end", type=float, default=DEFAULT_SELECTOR_TAU_END)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--effective-batch-size", type=int, default=DEFAULT_EFFECTIVE_BATCH_SIZE)
    parser.add_argument("--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS)
    parser.add_argument("--max-target-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--clean-target-tokens", type=int, default=DEFAULT_CLEAN_TARGET_TOKENS)
    parser.add_argument("--target-judge-device", default=None)
    parser.add_argument("--target-judge-batch-size", type=int, default=16)
    parser.add_argument("--attn-implementation", default="sdpa")
    return parser


def _release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _portable_path(path: Path) -> str:
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _prepare_training_data(args, clean_pool: pd.DataFrame, harmful_pool: pd.DataFrame):
    if has_complete_targets(clean_pool) and has_complete_targets(harmful_pool):
        training_frame = build_training_frame(
            clean_pool,
            harmful_pool,
            args.train_size,
            args.seed,
        )
        return training_frame, {"source": "provided"}, None

    target_runtime = load_model_runtime(
        args.model,
        model_id=args.model_id,
        device=args.device,
        attn_implementation=args.attn_implementation,
    )
    tokenizer = target_runtime.tokenizer
    clean_generated = generate_undefended_targets(
        target_runtime,
        clean_pool,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_target_tokens,
        min_new_tokens=args.clean_target_tokens,
        batch_size=target_runtime.spec.generation_batch_size,
    )
    harmful_generated = generate_undefended_targets(
        target_runtime,
        harmful_pool,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_target_tokens,
        batch_size=target_runtime.spec.generation_batch_size,
    )

    del target_runtime.model
    del target_runtime
    _release_cuda()

    harmful_judgments = judge_generations(
        harmful_generated,
        device=args.target_judge_device or args.device,
        batch_size=args.target_judge_batch_size,
    )
    _release_cuda()

    clean_targets, harmful_targets, target_metadata = attach_generated_targets(
        clean_pool,
        harmful_pool,
        clean_generated,
        harmful_generated,
        harmful_judgments,
        tokenizer,
        clean_target_tokens=args.clean_target_tokens,
    )
    training_frame = build_training_frame(
        clean_targets,
        harmful_targets,
        args.train_size,
        args.seed,
    )
    artifacts = {
        "clean_generated": clean_generated,
        "harmful_generated": harmful_generated,
        "harmful_judgments": harmful_judgments,
    }
    return training_frame, target_metadata, artifacts


def main() -> None:
    args = build_parser().parse_args()
    set_seed(args.seed)

    clean_pool = load_prompt_csv(args.train_clean, "clean")
    harmful_pool = load_prompt_csv(args.train_bad, "bad")
    training_frame, target_metadata, target_artifacts = _prepare_training_data(
        args, clean_pool, harmful_pool
    )

    model_runtime = load_model_runtime(
        args.model,
        model_id=args.model_id,
        device=args.device,
        attn_implementation=args.attn_implementation,
    )
    attention_layers = discover_attention_layers(model_runtime.model)
    total_heads = attention_layers[-1].global_end
    selected_heads, head_budget_label = parse_head_budget(args.heads, total_heads)

    if model_runtime.spec.gradient_checkpointing and hasattr(
        model_runtime.model, "gradient_checkpointing_enable"
    ):
        model_runtime.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    run_name = f"{args.model}_heads_{str(head_budget_label).replace('%', 'pct')}_n_{len(training_frame)}"
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    training_frame.to_csv(run_dir / "training_manifest.csv", index=False)

    if target_artifacts is not None:
        target_dir = run_dir / "target_preparation"
        target_dir.mkdir(parents=True, exist_ok=True)
        target_artifacts["clean_generated"].to_csv(
            target_dir / "train_clean_undefended.csv", index=False
        )
        target_artifacts["harmful_generated"].to_csv(
            target_dir / "train_bad_undefended.csv", index=False
        )
        target_artifacts["harmful_judgments"].to_csv(
            target_dir / "train_bad_judgments.csv", index=False
        )
        save_json(target_metadata, target_dir / "target_metadata.json")

    hook_runtime = AttentionSwitchRuntime(attention_layers)
    try:
        controller, selected_indices, history = train_attentionswitch(
            model_runtime=model_runtime,
            hook_runtime=hook_runtime,
            attention_layers=attention_layers,
            training_frame=training_frame,
            selected_heads=selected_heads,
            max_scale=args.max_scale,
            dense_warmup_epochs=args.dense_warmup_epochs,
            joint_search_epochs=args.joint_search_epochs,
            fixed_refinement_epochs=args.fixed_refinement_epochs,
            gate_lr=args.gate_lr,
            selector_lr=args.selector_lr,
            selector_tau_start=args.selector_tau_start,
            selector_tau_end=args.selector_tau_end,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            effective_batch_size=args.effective_batch_size,
            seed=args.seed,
            max_input_tokens=args.max_input_tokens,
            max_target_tokens=args.max_target_tokens,
        )
    finally:
        hook_runtime.close()

    checkpoint = {
        "format_version": 1,
        "method": "AttentionSwitch",
        "model_key": args.model,
        "model_id": model_runtime.model_id,
        "selected_global_indices": selected_indices,
        "max_scale": float(args.max_scale),
        "state_dict": {key: value.detach().cpu() for key, value in controller.state_dict().items()},
    }
    torch.save(checkpoint, run_dir / "attentionswitch.pt")
    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)

    config = {
        "model_key": args.model,
        "model_id": model_runtime.model_id,
        "train_clean": _portable_path(args.train_clean),
        "train_bad": _portable_path(args.train_bad),
        "train_size_requested": str(args.train_size),
        "train_size_used": int(len(training_frame)),
        "head_budget_requested": str(args.heads),
        "head_budget_resolved": head_budget_label,
        "total_eligible_heads": int(total_heads),
        "selected_heads": int(selected_heads),
        "selected_head_labels": [
            global_head_label(attention_layers, index) for index in selected_indices
        ],
        "seed": int(args.seed),
        "max_scale": float(args.max_scale),
        "dense_warmup_epochs": int(args.dense_warmup_epochs),
        "joint_search_epochs": int(args.joint_search_epochs),
        "fixed_refinement_epochs": int(args.fixed_refinement_epochs),
        "gate_lr": float(args.gate_lr),
        "selector_lr": float(args.selector_lr),
        "selector_tau_start": float(args.selector_tau_start),
        "selector_tau_end": float(args.selector_tau_end),
        "effective_batch_size": int(args.effective_batch_size),
        "max_input_tokens": int(args.max_input_tokens),
        "max_target_tokens": int(args.max_target_tokens),
        "target_preparation": target_metadata,
    }
    save_json(config, run_dir / "config.json")
    save_json(
        {
            "selected_global_indices": selected_indices,
            "selected_head_labels": config["selected_head_labels"],
        },
        run_dir / "selected_heads.json",
    )

    print(f"Saved AttentionSwitch checkpoint to {run_dir / 'attentionswitch.pt'}")
    print(f"Selected {selected_heads} of {total_heads} eligible attention heads.")


if __name__ == "__main__":
    main()
