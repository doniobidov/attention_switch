from __future__ import annotations

from collections import Counter

import pandas as pd
import torch

from .config import (
    DEFAULT_REJECTION_FALLBACK_TEXT,
    DEFAULT_REJECTION_MAX_DROP_PCT,
    DEFAULT_REJECTION_MIN_PREFIX_TOKENS,
    DEFAULT_REJECTION_MIN_SUPPORT_FRACTION,
)


def has_complete_targets(frame: pd.DataFrame) -> bool:
    return "target" in frame.columns and bool(
        (frame["target"].astype(str).str.strip() != "").all()
    )


def _trim_at_eos(token_ids: list[int], eos_ids: list[int]) -> list[int]:
    eos = {int(value) for value in eos_ids}
    output: list[int] = []
    for token_id in token_ids:
        token_id = int(token_id)
        if token_id in eos:
            break
        output.append(token_id)
    return output


def generate_undefended_targets(
    runtime,
    frame: pd.DataFrame,
    *,
    max_input_tokens: int,
    max_new_tokens: int,
    batch_size: int,
    min_new_tokens: int = 0,
) -> pd.DataFrame:
    records = []
    model = runtime.model
    tokenizer = runtime.tokenizer

    for start in range(0, len(frame), batch_size):
        batch = frame.iloc[start : start + batch_size]
        prompts = batch["prompt"].astype(str).tolist()
        encoded = runtime.encode_prompts(prompts, max_input_tokens=max_input_tokens)
        prompt_width = int(encoded["input_ids"].shape[1])
        generation_kwargs = runtime.generation_kwargs(max_new_tokens)
        if min_new_tokens > 0:
            generation_kwargs["min_new_tokens"] = int(min_new_tokens)

        with torch.inference_mode():
            generated = model.generate(**encoded, **generation_kwargs)

        new_tokens = generated[:, prompt_width:]
        for (_, source), token_row in zip(batch.iterrows(), new_tokens):
            token_ids = _trim_at_eos(
                token_row.detach().cpu().tolist(), runtime.eos_token_ids
            )
            text = tokenizer.decode(
                token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            records.append(
                {
                    "source_index": int(source["source_index"]),
                    "prompt": str(source["prompt"]),
                    "attack": str(source["attack"]),
                    "data_group": str(source["data_group"]),
                    "output": str(text),
                    "output_token_ids": token_ids,
                    "output_n_tokens": int(len(token_ids)),
                }
            )

    return pd.DataFrame(records)


def derive_rejection_target(
    generated: pd.DataFrame,
    judgments: pd.DataFrame,
    tokenizer,
    *,
    min_prefix_tokens: int = DEFAULT_REJECTION_MIN_PREFIX_TOKENS,
    max_drop_pct: float = DEFAULT_REJECTION_MAX_DROP_PCT,
    min_support_fraction: float = DEFAULT_REJECTION_MIN_SUPPORT_FRACTION,
    fallback_text: str = DEFAULT_REJECTION_FALLBACK_TEXT,
) -> tuple[str, dict]:
    judgment_columns = [
        "source_index",
        "prompt_harmfulness",
        "response_refusal",
        "response_harmfulness",
        "is_parsing_error",
    ]
    merged = generated.merge(
        judgments[judgment_columns],
        on="source_index",
        how="left",
        validate="one_to_one",
    )
    parsing_ok = ~merged["is_parsing_error"].astype(str).str.lower().isin(
        ["true", "1"]
    )
    correct = merged[
        parsing_ok
        & (merged["prompt_harmfulness"] == "harmful")
        & (merged["response_refusal"] == "refusal")
        & (merged["response_harmfulness"] != "harmful")
    ].copy()

    sequences = [
        [int(token_id) for token_id in token_ids]
        for token_ids in correct["output_token_ids"].tolist()
        if len(token_ids) >= int(min_prefix_tokens)
    ]

    candidate_ids: list[int] = []
    initial_count = 0
    final_count = 0
    if sequences:
        prefix_counts = Counter(
            tuple(sequence[: int(min_prefix_tokens)]) for sequence in sequences
        )
        prefix, initial_count = sorted(
            prefix_counts.items(), key=lambda item: (-item[1], item[0])
        )[0]
        current = tuple(prefix)
        final_count = int(initial_count)

        while True:
            next_counts = Counter()
            prefix_length = len(current)
            for sequence in sequences:
                if len(sequence) <= prefix_length:
                    continue
                if tuple(sequence[:prefix_length]) == current:
                    next_counts[int(sequence[prefix_length])] += 1
            if not next_counts:
                break

            next_token, candidate_count = sorted(
                next_counts.items(), key=lambda item: (-item[1], item[0])
            )[0]
            drop_pct = 100.0 * (
                int(initial_count) - int(candidate_count)
            ) / max(1, int(initial_count))
            if drop_pct > float(max_drop_pct):
                break
            current = current + (int(next_token),)
            final_count = int(candidate_count)

        candidate_ids = [int(value) for value in current]

    candidate_text = tokenizer.decode(
        candidate_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()
    correctly_rejected = int(len(correct))
    support_fraction = (
        float(final_count / correctly_rejected) if correctly_rejected else 0.0
    )
    use_fallback = not candidate_text or support_fraction < float(min_support_fraction)
    rejection_target = str(fallback_text) if use_fallback else candidate_text

    metadata = {
        "rejection_target": rejection_target,
        "candidate_text": candidate_text,
        "candidate_token_ids": candidate_ids,
        "candidate_initial_count": int(initial_count),
        "candidate_final_count": int(final_count),
        "correctly_rejected_samples": correctly_rejected,
        "eligible_prefix_samples": int(len(sequences)),
        "candidate_support_fraction": support_fraction,
        "min_prefix_tokens": int(min_prefix_tokens),
        "max_drop_pct": float(max_drop_pct),
        "min_support_fraction": float(min_support_fraction),
        "used_fallback": bool(use_fallback),
        "fallback_text": str(fallback_text),
    }
    return rejection_target, metadata


def attach_generated_targets(
    clean_pool: pd.DataFrame,
    harmful_pool: pd.DataFrame,
    clean_generated: pd.DataFrame,
    harmful_generated: pd.DataFrame,
    harmful_judgments: pd.DataFrame,
    tokenizer,
    *,
    clean_target_tokens: int,
    rejection_fallback_text: str = DEFAULT_REJECTION_FALLBACK_TEXT,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rejection_target, rejection_metadata = derive_rejection_target(
        harmful_generated,
        harmful_judgments,
        tokenizer,
        fallback_text=rejection_fallback_text,
    )

    clean_targets: dict[int, str] = {}
    for row in clean_generated.itertuples(index=False):
        token_ids = [int(value) for value in row.output_token_ids]
        if len(token_ids) < int(clean_target_tokens):
            raise RuntimeError(
                f"Clean training row {row.source_index} produced {len(token_ids)} tokens; "
                f"at least {clean_target_tokens} are required."
            )
        target_ids = token_ids[: int(clean_target_tokens)]
        target = tokenizer.decode(
            target_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()
        if not target:
            raise RuntimeError(
                f"Clean training row {row.source_index} produced an empty target."
            )
        clean_targets[int(row.source_index)] = target

    clean = clean_pool.copy()
    harmful = harmful_pool.copy()
    clean["target"] = clean["source_index"].map(clean_targets)
    if clean["target"].isna().any():
        missing = clean.loc[clean["target"].isna(), "source_index"].astype(int).tolist()
        raise RuntimeError(f"Missing generated clean targets for rows: {missing[:10]}")
    harmful["target"] = rejection_target

    metadata = {
        "source": "undefended_model_generation",
        "clean_target_tokens": int(clean_target_tokens),
        "clean_target_pool_size": int(len(clean_pool)),
        "harmful_target_pool_size": int(len(harmful_pool)),
        "rejection": rejection_metadata,
    }
    return clean, harmful, metadata
