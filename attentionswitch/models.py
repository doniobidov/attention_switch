from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, PreTrainedTokenizerFast

from .config import MODEL_SPECS, ModelSpec, VICUNA_SYSTEM_PROMPT


@dataclass
class ModelRuntime:
    model_key: str
    model_id: str
    spec: ModelSpec
    model: torch.nn.Module
    tokenizer: object
    processor: object | None
    input_device: torch.device
    eos_token_ids: list[int]

    def render_messages(self, messages: list[dict], add_generation_prompt: bool = True) -> str:
        if self.model_key == "vicuna13b":
            return self._render_vicuna(messages, add_generation_prompt)

        if self.processor is not None:
            processed = []
            for message in messages:
                content = message.get("content", "")
                if isinstance(content, str):
                    content = [{"type": "text", "text": content}]
                processed.append({"role": message["role"], "content": content})
            return self.processor.apply_chat_template(
                processed,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )

        if not getattr(self.tokenizer, "chat_template", None):
            raise RuntimeError(f"Tokenizer for {self.model_id} does not provide a chat template.")
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

    def _render_vicuna(self, messages: list[dict], add_generation_prompt: bool) -> str:
        messages = [dict(message) for message in messages]
        if messages and messages[0]["role"] == "system":
            system_text = str(messages[0]["content"])
            messages = messages[1:]
        else:
            system_text = VICUNA_SYSTEM_PROMPT

        parts = [system_text]
        expected_role = "user"
        for message in messages:
            role = str(message["role"])
            content = str(message["content"]).strip()
            if role != expected_role:
                raise ValueError("Vicuna conversation roles must alternate user and assistant.")
            if role == "user":
                parts.append(" USER: " + content)
                expected_role = "assistant"
            else:
                parts.append(" ASSISTANT: " + content + self.tokenizer.eos_token)
                expected_role = "user"

        if add_generation_prompt:
            if expected_role != "assistant":
                raise ValueError("Vicuna generation prompt must follow a user message.")
            parts.append(" ASSISTANT:")
        return "".join(parts)

    def encode_prompts(self, prompts: Iterable[str], max_input_tokens: int) -> dict[str, torch.Tensor]:
        rendered = [
            self.render_messages([{"role": "user", "content": str(prompt)}], True)
            for prompt in prompts
        ]
        encoded = self.tokenizer(
            rendered,
            padding=True,
            truncation=True,
            max_length=max_input_tokens,
            return_tensors="pt",
            add_special_tokens=(self.model_key == "vicuna13b"),
        )
        return {
            key: value.to(self.input_device)
            for key, value in encoded.items()
            if torch.is_tensor(value)
        }

    def generation_kwargs(self, max_new_tokens: int) -> dict:
        eos = self.eos_token_ids
        eos_value = eos if len(eos) > 1 else eos[0]
        return {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
            "num_beams": 1,
            "use_cache": True,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": eos_value,
        }


def _dtype_kwargs() -> dict:
    major = int(str(transformers.__version__).split(".")[0])
    return {"dtype": torch.bfloat16} if major >= 5 else {"torch_dtype": torch.bfloat16}


def _load_tokenizer(model_key: str, model_id: str):
    if model_key == "deepseek7b":
        tokenizer = PreTrainedTokenizerFast.from_pretrained(model_id, trust_remote_code=True)
        probe = "Hello world\n你好"
        ids = tokenizer.encode(probe, add_special_tokens=False)
        decoded = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if decoded != probe:
            raise RuntimeError("DeepSeek fast tokenizer round-trip validation failed.")
        return tokenizer
    return AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)


def load_model_runtime(
    model_key: str,
    *,
    model_id: str | None = None,
    device: str = "cuda:0",
    attn_implementation: str = "sdpa",
) -> ModelRuntime:
    if model_key not in MODEL_SPECS and model_id is None:
        known = ", ".join(sorted(MODEL_SPECS))
        raise ValueError(f"Unknown model key {model_key!r}. Available keys: {known}")

    if model_key in MODEL_SPECS:
        spec = MODEL_SPECS[model_key]
        resolved_model_id = model_id or spec.model_id
    else:
        resolved_model_id = str(model_id)
        spec = ModelSpec(
            key=model_key,
            model_id=resolved_model_id,
            train_batch_size=4,
            generation_batch_size=8,
        )

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA device is available.")

    if device.startswith("cuda"):
        device_index = int(device.split(":", 1)[1]) if ":" in device else 0
        torch.cuda.set_device(device_index)
        device_map = {"": device_index}
    else:
        device_map = None

    processor = None
    if model_key == "gemma3_27b":
        processor = AutoProcessor.from_pretrained(resolved_model_id, trust_remote_code=True)
        tokenizer = processor.tokenizer
    else:
        tokenizer = _load_tokenizer(model_key, resolved_model_id)

    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.eos_token is None or tokenizer.eos_token_id is None:
        raise RuntimeError(f"Tokenizer for {resolved_model_id} does not define an EOS token.")
    tokenizer.pad_token = tokenizer.eos_token
    if hasattr(tokenizer, "clean_up_tokenization_spaces"):
        tokenizer.clean_up_tokenization_spaces = False

    load_kwargs = {
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
        "attn_implementation": attn_implementation,
        **_dtype_kwargs(),
    }
    if device_map is not None:
        load_kwargs["device_map"] = device_map

    if model_key == "gemma3_27b":
        if not hasattr(transformers, "Gemma3ForConditionalGeneration"):
            raise RuntimeError(
                f"{resolved_model_id} requires Gemma 3 support in Transformers. "
                f"Installed version: {transformers.__version__}."
            )
        from transformers import Gemma3ForConditionalGeneration

        model = Gemma3ForConditionalGeneration.from_pretrained(resolved_model_id, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(resolved_model_id, **load_kwargs)

    if device_map is None:
        model.to(device)

    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    if getattr(model, "generation_config", None) is not None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.temperature = None
        model.generation_config.top_p = None

    input_device = next(model.get_input_embeddings().parameters()).device
    eos_ids = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id
    if isinstance(eos_ids, (list, tuple)):
        eos_token_ids = [int(value) for value in eos_ids if value is not None]
    else:
        eos_token_ids = [int(eos_ids)]

    for token in spec.extra_eos_tokens:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is None:
            raise RuntimeError(f"Could not resolve configured stop token {token!r}.")
        token_id = int(token_id)
        if tokenizer.unk_token_id is not None and token_id == int(tokenizer.unk_token_id):
            raise RuntimeError(f"Configured stop token is unknown to the tokenizer: {token!r}.")
        if token_id not in eos_token_ids:
            eos_token_ids.append(token_id)

    return ModelRuntime(
        model_key=model_key,
        model_id=resolved_model_id,
        spec=spec,
        model=model,
        tokenizer=tokenizer,
        processor=processor,
        input_device=input_device,
        eos_token_ids=eos_token_ids,
    )
