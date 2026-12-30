from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class AttentionLayerInfo:
    decoder_index: int
    eligible_index: int
    attention: nn.Module
    q_proj: nn.Module
    o_proj: nn.Module
    num_heads: int
    head_dim: int
    global_start: int
    global_end: int


def _text_config(model):
    return getattr(model.config, "text_config", model.config)


def _decoder_layers(model):
    candidates = [
        getattr(model, "model", None),
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(model, "language_model", None),
    ]
    for candidate in candidates:
        if candidate is not None and hasattr(candidate, "layers"):
            return candidate.layers
    raise RuntimeError("Could not locate decoder layers.")


def discover_attention_layers(model) -> list[AttentionLayerInfo]:
    decoder_layers = _decoder_layers(model)
    config = _text_config(model)
    configured_heads = int(getattr(config, "num_attention_heads"))
    infos = []
    offset = 0

    for layer_index, layer in enumerate(decoder_layers):
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            continue
        q_proj = getattr(attention, "q_proj", None)
        o_proj = getattr(attention, "o_proj", None)
        if q_proj is None or o_proj is None:
            continue

        in_features = getattr(o_proj, "in_features", None)
        if in_features is None:
            weight = getattr(o_proj, "weight", None)
            if weight is None:
                continue
            in_features = int(weight.shape[1])

        if int(in_features) % configured_heads != 0:
            raise RuntimeError(
                f"Layer {layer_index}: o_proj width {in_features} is not divisible by "
                f"num_attention_heads={configured_heads}."
            )

        head_dim = int(in_features) // configured_heads
        infos.append(
            AttentionLayerInfo(
                decoder_index=layer_index,
                eligible_index=len(infos),
                attention=attention,
                q_proj=q_proj,
                o_proj=o_proj,
                num_heads=configured_heads,
                head_dim=head_dim,
                global_start=offset,
                global_end=offset + configured_heads,
            )
        )
        offset += configured_heads

    if not infos:
        raise RuntimeError("No eligible q_proj/o_proj attention layers were found.")
    return infos


def global_head_label(attention_layers: list[AttentionLayerInfo], global_index: int) -> str:
    for info in attention_layers:
        if info.global_start <= global_index < info.global_end:
            return f"L{info.decoder_index}H{global_index - info.global_start}"
    return f"G{global_index}"


class AttentionSwitchRuntime:
    def __init__(self, attention_layers: list[AttentionLayerInfo]) -> None:
        self.attention_layers = attention_layers
        self.active = False
        self.context: str | None = None
        self.prompt_width = 0
        self.prompt_mask: torch.Tensor | None = None
        self.controller = None
        self.query_cache: dict[int, torch.Tensor] = {}
        self.handles = []
        self._register_hooks()

    def begin(
        self,
        *,
        context: str,
        prompt_width: int,
        prompt_mask: torch.Tensor,
        controller,
    ) -> None:
        self.active = True
        self.context = str(context)
        self.prompt_width = int(prompt_width)
        self.prompt_mask = prompt_mask
        self.controller = controller
        self.query_cache = {}
        if hasattr(controller, "begin_forward"):
            controller.begin_forward()

    def end(self) -> None:
        controller = self.controller
        if controller is not None and hasattr(controller, "end_forward"):
            controller.end_forward()
        self.active = False
        self.context = None
        self.prompt_width = 0
        self.prompt_mask = None
        self.controller = None
        self.query_cache = {}

    def close(self) -> None:
        self.end()
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    @staticmethod
    def _query_from_projection(output: torch.Tensor, info: AttentionLayerInfo) -> torch.Tensor:
        if not torch.is_tensor(output) or output.ndim != 3:
            raise RuntimeError(f"Unexpected q_proj output at layer {info.decoder_index}.")
        batch, sequence, width = output.shape
        base_width = info.num_heads * info.head_dim
        if width == base_width:
            query = output.reshape(batch, sequence, info.num_heads, info.head_dim)
        elif width == 2 * base_width:
            query = output.reshape(batch, sequence, info.num_heads, 2 * info.head_dim)[
                ..., : info.head_dim
            ]
        else:
            raise RuntimeError(
                f"Layer {info.decoder_index}: q_proj width {width}; expected "
                f"{base_width} or {2 * base_width}."
            )
        return query.permute(0, 2, 1, 3).contiguous()

    def _register_hooks(self) -> None:
        for info in self.attention_layers:
            eligible_index = info.eligible_index

            def q_hook(module, inputs, output, _index=eligible_index, _info=info):
                if self.active:
                    self.query_cache[_index] = self._query_from_projection(output, _info)

            def o_pre_hook(module, inputs, _index=eligible_index, _info=info):
                if not self.active or self.controller is None or not inputs:
                    return None
                query = self.query_cache.pop(_index, None)
                if query is None:
                    raise RuntimeError(f"Missing q projection cache for layer {_info.decoder_index}.")

                hidden = inputs[0]
                if not torch.is_tensor(hidden) or hidden.ndim != 3:
                    raise RuntimeError(f"Unexpected o_proj input at layer {_info.decoder_index}.")
                batch, sequence, width = hidden.shape
                expected_width = _info.num_heads * _info.head_dim
                if width != expected_width:
                    raise RuntimeError(
                        f"Layer {_info.decoder_index}: o_proj width {width}; expected {expected_width}."
                    )

                if self.context == "generation":
                    gated_width = self.prompt_width if sequence == self.prompt_width else 0
                elif self.context == "training":
                    gated_width = min(self.prompt_width, sequence)
                else:
                    raise RuntimeError(f"Unknown runtime context {self.context!r}.")

                if gated_width <= 0:
                    return None
                if query.shape[2] < gated_width:
                    raise RuntimeError("Query cache is shorter than the gated prompt prefix.")

                scale = self.controller.layer_scale(
                    _index, query[:, :, :gated_width, :]
                )
                if scale is None:
                    return None

                prompt_mask = self.prompt_mask[:, :gated_width].to(hidden.device, dtype=torch.bool)
                scale = scale.to(hidden.device, dtype=torch.float32)
                scale = torch.where(prompt_mask[:, None, :], scale, torch.ones_like(scale))

                reshaped = hidden.reshape(batch, sequence, _info.num_heads, _info.head_dim)
                prefix = (
                    reshaped[:, :gated_width].float()
                    * scale.permute(0, 2, 1).unsqueeze(-1)
                )
                if gated_width < sequence:
                    modified = torch.cat(
                        [prefix.to(reshaped.dtype), reshaped[:, gated_width:]], dim=1
                    )
                else:
                    modified = prefix.to(reshaped.dtype)
                modified = modified.reshape(batch, sequence, width)
                if len(inputs) == 1:
                    return (modified,)
                return (modified,) + tuple(inputs[1:])

            self.handles.append(info.q_proj.register_forward_hook(q_hook))
            self.handles.append(info.o_proj.register_forward_pre_hook(o_pre_hook))
