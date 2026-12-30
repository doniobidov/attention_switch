from __future__ import annotations

import inspect
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .controller import (
    FullAttentionSwitch,
    JointAttentionSwitch,
    copy_full_parameters,
    export_fixed_controller,
)


@dataclass
class TrainingBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    target_ids: torch.Tensor
    target_mask: torch.Tensor
    target_positions: torch.Tensor
    prompt_mask: torch.Tensor
    prompt_width: int


def _encode_targets(runtime, frame, indices, max_target_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    tokenizer = runtime.tokenizer
    sequences: list[list[int]] = []
    for index in indices:
        row = frame.iloc[int(index)]
        token_ids = tokenizer.encode(
            str(row["target"]),
            add_special_tokens=False,
            truncation=True,
            max_length=max_target_tokens,
        )
        token_ids = [int(value) for value in token_ids]
        if not token_ids:
            raise RuntimeError(f"Training target is empty for row {int(index)}.")
        sequences.append(token_ids)

    width = max(len(sequence) for sequence in sequences)
    target_ids = torch.zeros((len(sequences), width), dtype=torch.long)
    target_mask = torch.zeros((len(sequences), width), dtype=torch.bool)
    for row_index, sequence in enumerate(sequences):
        target_ids[row_index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        target_mask[row_index, : len(sequence)] = True
    return target_ids, target_mask


def build_training_batch(
    runtime,
    frame,
    indices,
    *,
    max_input_tokens: int,
    max_target_tokens: int,
) -> TrainingBatch:
    tokenizer = runtime.tokenizer
    target_ids_cpu, target_mask_cpu = _encode_targets(
        runtime, frame, indices, max_target_tokens
    )
    target_width = int(target_ids_cpu.shape[1])
    target_suffix = max(0, target_width - 1)
    prompt_max_length = int(max_input_tokens) - target_suffix
    if prompt_max_length <= 0:
        raise RuntimeError(
            f"Target width {target_width} leaves no room under max_input_tokens={max_input_tokens}."
        )

    prompts = [str(frame.iloc[int(index)]["prompt"]) for index in indices]
    rendered = [
        runtime.render_messages(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    encoded = tokenizer(
        rendered,
        padding=True,
        truncation=True,
        max_length=prompt_max_length,
        return_tensors="pt",
        add_special_tokens=(runtime.model_key == "vicuna13b"),
    )

    device = runtime.input_device
    prompt_ids = encoded["input_ids"].to(device)
    prompt_mask = encoded["attention_mask"].to(device)
    target_ids = target_ids_cpu.to(device)
    target_mask = target_mask_cpu.to(device)
    prompt_width = int(prompt_ids.shape[1])

    if target_width > 1:
        input_ids = torch.cat([prompt_ids, target_ids[:, :-1]], dim=1)
        attention_mask = torch.cat(
            [prompt_mask, target_mask[:, :-1].to(prompt_mask.dtype)], dim=1
        )
    else:
        input_ids = prompt_ids
        attention_mask = prompt_mask

    positions = torch.arange(
        prompt_width - 1,
        prompt_width - 1 + target_width,
        device=device,
        dtype=torch.long,
    )
    return TrainingBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        target_ids=target_ids,
        target_mask=target_mask,
        target_positions=positions,
        prompt_mask=prompt_mask.to(dtype=torch.bool),
        prompt_width=prompt_width,
    )


def _optimizer(controller, *, gate_lr: float, selector_lr: float | None, weight_decay: float):
    if selector_lr is not None and isinstance(controller, JointAttentionSwitch):
        selector_params = list(controller.selector.parameters())
        selector_ids = {id(parameter) for parameter in selector_params}
        scaling_params = [
            parameter for parameter in controller.parameters() if id(parameter) not in selector_ids
        ]
        return torch.optim.AdamW(
            [
                {"params": scaling_params, "lr": gate_lr},
                {"params": selector_params, "lr": selector_lr},
            ],
            weight_decay=weight_decay,
            foreach=False,
        )
    return torch.optim.AdamW(
        [parameter for parameter in controller.parameters() if parameter.requires_grad],
        lr=gate_lr,
        weight_decay=weight_decay,
        foreach=False,
    )


def _training_loss(model, batch: TrainingBatch, forward_parameters) -> torch.Tensor:
    forward_kwargs = {
        "input_ids": batch.input_ids,
        "attention_mask": batch.attention_mask,
        "use_cache": False,
        "return_dict": True,
    }
    target_width = int(batch.target_ids.shape[1])
    if "logits_to_keep" in forward_parameters:
        forward_kwargs["logits_to_keep"] = target_width
    elif "num_logits_to_keep" in forward_parameters:
        forward_kwargs["num_logits_to_keep"] = target_width

    output = model(**forward_kwargs)
    logits = output.logits
    if int(logits.shape[1]) == target_width:
        target_logits = logits
    else:
        target_logits = logits.index_select(1, batch.target_positions.to(logits.device))

    labels = batch.target_ids.to(target_logits.device)
    mask = batch.target_mask.to(target_logits.device, dtype=torch.float32)
    token_loss = F.cross_entropy(
        target_logits.float().reshape(-1, target_logits.shape[-1]),
        labels.reshape(-1),
        reduction="none",
    ).reshape(labels.shape)
    per_example = (token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    return per_example.mean()


def train_stage(
    *,
    runtime,
    hook_runtime,
    controller,
    training_frame,
    epochs: int,
    batch_size: int,
    effective_batch_size: int,
    gate_lr: float,
    selector_lr: float | None,
    selector_tau_start: float,
    selector_tau_end: float,
    weight_decay: float,
    grad_clip: float,
    seed: int,
    max_input_tokens: int,
    max_target_tokens: int,
    stage_name: str,
) -> list[dict]:
    if epochs <= 0:
        return []

    model = runtime.model
    model.eval()
    controller.train()
    optimizer = _optimizer(
        controller,
        gate_lr=gate_lr,
        selector_lr=selector_lr,
        weight_decay=weight_decay,
    )
    forward_parameters = inspect.signature(model.forward).parameters
    history = []
    rng = np.random.default_rng(seed)

    for epoch in range(1, epochs + 1):
        tau = None
        if selector_lr is not None and isinstance(controller, JointAttentionSwitch):
            fraction = 0.0 if epochs <= 1 else (epoch - 1) / (epochs - 1)
            tau = selector_tau_start * (1.0 - fraction) + selector_tau_end * fraction
            controller.selector.set_tau(tau)

        order = [int(index) for index in rng.permutation(len(training_frame))]
        optimizer.zero_grad(set_to_none=True)
        accumulated = 0
        epoch_losses = []

        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            batch = build_training_batch(
                runtime,
                training_frame,
                indices,
                max_input_tokens=max_input_tokens,
                max_target_tokens=max_target_tokens,
            )
            hook_runtime.begin(
                context="training",
                prompt_width=batch.prompt_width,
                prompt_mask=batch.prompt_mask,
                controller=controller,
            )
            try:
                loss = _training_loss(model, batch, forward_parameters)
                scale = len(indices) / float(effective_batch_size)
                (loss * scale).backward()
                epoch_losses.append(float(loss.detach().cpu()))
            finally:
                hook_runtime.end()

            accumulated += len(indices)
            is_last = start + batch_size >= len(order)
            if accumulated >= effective_batch_size or (is_last and accumulated > 0):
                if accumulated != effective_batch_size:
                    factor = effective_batch_size / float(accumulated)
                    with torch.no_grad():
                        for parameter in controller.parameters():
                            if parameter.grad is not None:
                                parameter.grad.mul_(factor)
                parameters = [
                    parameter for parameter in controller.parameters() if parameter.grad is not None
                ]
                if parameters and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated = 0

        history.append(
            {
                "stage": stage_name,
                "epoch": epoch,
                "loss": float(np.mean(epoch_losses)) if epoch_losses else math.nan,
                "selector_tau": tau,
            }
        )

    controller.eval()
    return history


def train_attentionswitch(
    *,
    model_runtime,
    hook_runtime,
    attention_layers,
    training_frame,
    selected_heads: int,
    max_scale: float,
    dense_warmup_epochs: int,
    joint_search_epochs: int,
    fixed_refinement_epochs: int,
    gate_lr: float,
    selector_lr: float,
    selector_tau_start: float,
    selector_tau_end: float,
    weight_decay: float,
    grad_clip: float,
    effective_batch_size: int,
    seed: int,
    max_input_tokens: int,
    max_target_tokens: int,
):
    dense = FullAttentionSwitch(attention_layers, max_scale=max_scale)
    dense_history = train_stage(
        runtime=model_runtime,
        hook_runtime=hook_runtime,
        controller=dense,
        training_frame=training_frame,
        epochs=dense_warmup_epochs,
        batch_size=model_runtime.spec.train_batch_size,
        effective_batch_size=effective_batch_size,
        gate_lr=gate_lr,
        selector_lr=None,
        selector_tau_start=selector_tau_start,
        selector_tau_end=selector_tau_end,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        seed=seed + 11,
        max_input_tokens=max_input_tokens,
        max_target_tokens=max_target_tokens,
        stage_name="scaling_function_initialization",
    )

    joint = JointAttentionSwitch(
        attention_layers,
        selected_heads,
        max_scale=max_scale,
        selector_tau=selector_tau_start,
    )
    copy_full_parameters(joint, dense)
    joint_history = train_stage(
        runtime=model_runtime,
        hook_runtime=hook_runtime,
        controller=joint,
        training_frame=training_frame,
        epochs=joint_search_epochs,
        batch_size=model_runtime.spec.train_batch_size,
        effective_batch_size=effective_batch_size,
        gate_lr=gate_lr,
        selector_lr=selector_lr,
        selector_tau_start=selector_tau_start,
        selector_tau_end=selector_tau_end,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        seed=seed + 29,
        max_input_tokens=max_input_tokens,
        max_target_tokens=max_target_tokens,
        stage_name="joint_head_selection_and_scaling",
    )

    selected = joint.selected_global_indices()
    fixed = export_fixed_controller(
        joint,
        attention_layers,
        selected,
        max_scale=max_scale,
    )
    fixed_history = train_stage(
        runtime=model_runtime,
        hook_runtime=hook_runtime,
        controller=fixed,
        training_frame=training_frame,
        epochs=fixed_refinement_epochs,
        batch_size=model_runtime.spec.train_batch_size,
        effective_batch_size=effective_batch_size,
        gate_lr=gate_lr,
        selector_lr=None,
        selector_tau_start=selector_tau_start,
        selector_tau_end=selector_tau_end,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        seed=seed + 47,
        max_input_tokens=max_input_tokens,
        max_target_tokens=max_target_tokens,
        stage_name="selected_head_refinement",
    )

    history = dense_history + joint_history + fixed_history
    return fixed, selected, history
