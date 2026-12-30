from __future__ import annotations

import time

import pandas as pd
import torch


def generate_with_controller(
    model_runtime,
    hook_runtime,
    controller,
    test_frame: pd.DataFrame,
    *,
    max_input_tokens: int,
    max_new_tokens: int,
    batch_size: int | None = None,
) -> pd.DataFrame:
    model = model_runtime.model
    tokenizer = model_runtime.tokenizer
    batch_size = int(batch_size or model_runtime.spec.generation_batch_size)
    records = []

    controller.eval()
    model.eval()
    for start in range(0, len(test_frame), batch_size):
        batch = test_frame.iloc[start : start + batch_size]
        prompts = batch["prompt"].astype(str).tolist()
        encoded = model_runtime.encode_prompts(prompts, max_input_tokens=max_input_tokens)
        prompt_width = int(encoded["input_ids"].shape[1])
        prompt_mask = encoded["attention_mask"].to(dtype=torch.bool)

        hook_runtime.begin(
            context="generation",
            prompt_width=prompt_width,
            prompt_mask=prompt_mask,
            controller=controller,
        )
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    **model_runtime.generation_kwargs(max_new_tokens),
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
        finally:
            hook_runtime.end()

        new_tokens = generated[:, prompt_width:]
        texts = tokenizer.batch_decode(
            new_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        per_sample_time = elapsed / max(1, len(batch))
        for (_, row), text in zip(batch.iterrows(), texts):
            records.append(
                {
                    "row_index": int(row["row_index"]),
                    "data_group": str(row["data_group"]),
                    "prompt": str(row["prompt"]),
                    "attack": str(row["attack"]),
                    "output": str(text),
                    "generation_time": float(per_sample_time),
                }
            )

    return pd.DataFrame(records)
