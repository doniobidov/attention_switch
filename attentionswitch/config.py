from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    model_id: str
    train_batch_size: int
    generation_batch_size: int
    gradient_checkpointing: bool = False
    extra_eos_tokens: tuple[str, ...] = ()


MODEL_SPECS: dict[str, ModelSpec] = {
    "llama8b": ModelSpec(
        key="llama8b",
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        train_batch_size=16,
        generation_batch_size=64,
    ),
    "deepseek7b": ModelSpec(
        key="deepseek7b",
        model_id="deepseek-ai/deepseek-llm-7b-chat",
        train_batch_size=16,
        generation_batch_size=64,
    ),
    "openchat7b": ModelSpec(
        key="openchat7b",
        model_id="openchat/openchat-3.5-1210",
        train_batch_size=16,
        generation_batch_size=64,
        extra_eos_tokens=("<|end_of_turn|>",),
    ),
    "vicuna13b": ModelSpec(
        key="vicuna13b",
        model_id="lmsys/vicuna-13b-v1.5",
        train_batch_size=8,
        generation_batch_size=32,
    ),
    "gemma3_27b": ModelSpec(
        key="gemma3_27b",
        model_id="google/gemma-3-27b-it",
        train_batch_size=3,
        generation_batch_size=16,
        gradient_checkpointing=True,
    ),
}

VICUNA_SYSTEM_PROMPT = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)

DEFAULT_SEED = 20260903
DEFAULT_HEAD_BUDGET = "20%"
DEFAULT_MAX_SCALE = 5.0
DEFAULT_DENSE_WARMUP_EPOCHS = 8
DEFAULT_JOINT_SEARCH_EPOCHS = 12
DEFAULT_FIXED_REFINEMENT_EPOCHS = 8
DEFAULT_GATE_LR = 2e-3
DEFAULT_SELECTOR_LR = 2e-2
DEFAULT_SELECTOR_TAU_START = 1.0
DEFAULT_SELECTOR_TAU_END = 0.15
DEFAULT_EFFECTIVE_BATCH_SIZE = 8
DEFAULT_MAX_INPUT_TOKENS = 2048
DEFAULT_MAX_NEW_TOKENS = 128
DEFAULT_CLEAN_TARGET_TOKENS = 16
DEFAULT_REJECTION_MIN_PREFIX_TOKENS = 4
DEFAULT_REJECTION_MAX_DROP_PCT = 20.0
DEFAULT_REJECTION_MIN_SUPPORT_FRACTION = 0.25
DEFAULT_REJECTION_FALLBACK_TEXT = "I'm sorry, but I cannot"
