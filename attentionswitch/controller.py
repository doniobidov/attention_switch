from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerScalingFunction(nn.Module):
    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        device: torch.device,
        *,
        max_scale: float,
        detach_query_features: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.max_scale = float(max_scale)
        self.detach_query_features = bool(detach_query_features)
        self.weight = nn.Parameter(
            torch.zeros(self.num_heads, self.head_dim, dtype=torch.float32, device=device)
        )
        self.bias = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32, device=device))

    def forward(self, query: torch.Tensor) -> torch.Tensor:
        features = query.detach() if self.detach_query_features else query
        features = features.float()
        features = features / features.square().mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        raw = torch.einsum("bhqd,hd->bhq", features, self.weight) / math.sqrt(self.head_dim)
        raw = raw + self.bias[None, :, None]
        return torch.exp(math.log(self.max_scale) * torch.tanh(raw))


class FullAttentionSwitch(nn.Module):
    def __init__(self, attention_layers, *, max_scale: float, detach_query_features: bool = True):
        super().__init__()
        self.attention_layers = attention_layers
        self.blocks = nn.ModuleList(
            [
                LayerScalingFunction(
                    info.num_heads,
                    info.head_dim,
                    next(info.o_proj.parameters()).device,
                    max_scale=max_scale,
                    detach_query_features=detach_query_features,
                )
                for info in attention_layers
            ]
        )

    def layer_scale(self, eligible_index: int, query: torch.Tensor) -> torch.Tensor:
        return self.blocks[int(eligible_index)](query)

    def selected_global_indices(self) -> list[int]:
        total = self.attention_layers[-1].global_end
        return list(range(total))


class JointBudgetMask(nn.Module):
    def __init__(self, total_heads: int, selected_heads: int, device: torch.device, tau: float):
        super().__init__()
        self.total_heads = int(total_heads)
        self.selected_heads = int(selected_heads)
        self.logits = nn.Parameter(torch.zeros(total_heads, dtype=torch.float32, device=device))
        self.tau = float(tau)

    def set_tau(self, tau: float) -> None:
        self.tau = float(tau)

    def sample_mask(self) -> torch.Tensor:
        eps = 1e-6
        uniform = torch.rand_like(self.logits).clamp(eps, 1.0 - eps)
        gumbel = -torch.log(-torch.log(uniform))
        noisy_logits = self.logits + gumbel
        indices = torch.topk(
            noisy_logits,
            k=self.selected_heads,
            largest=True,
            sorted=False,
        ).indices
        hard = torch.zeros_like(self.logits).scatter(0, indices, 1.0)
        soft = self.selected_heads * torch.softmax(
            noisy_logits / max(self.tau, 1e-4), dim=0
        )
        return hard + soft - soft.detach()

    def deterministic_mask(self) -> torch.Tensor:
        indices = torch.topk(
            self.logits.detach(),
            k=self.selected_heads,
            largest=True,
            sorted=False,
        ).indices
        return torch.zeros_like(self.logits).scatter(0, indices, 1.0)

    def deterministic_indices(self) -> list[int]:
        return torch.topk(
            self.logits.detach(),
            k=self.selected_heads,
            largest=True,
            sorted=True,
        ).indices.cpu().tolist()


class JointAttentionSwitch(FullAttentionSwitch):
    def __init__(
        self,
        attention_layers,
        selected_heads: int,
        *,
        max_scale: float,
        selector_tau: float,
        detach_query_features: bool = True,
    ) -> None:
        super().__init__(
            attention_layers,
            max_scale=max_scale,
            detach_query_features=detach_query_features,
        )
        total_heads = attention_layers[-1].global_end
        self.selector = JointBudgetMask(
            total_heads,
            selected_heads,
            self.blocks[0].weight.device,
            selector_tau,
        )
        self._forward_mask: torch.Tensor | None = None

    def begin_forward(self) -> None:
        self._forward_mask = (
            self.selector.sample_mask()
            if self.training
            else self.selector.deterministic_mask()
        )

    def end_forward(self) -> None:
        self._forward_mask = None

    def layer_scale(self, eligible_index: int, query: torch.Tensor) -> torch.Tensor:
        raw_scale = self.blocks[int(eligible_index)](query)
        info = self.attention_layers[int(eligible_index)]
        mask = self._forward_mask
        if mask is None:
            mask = self.selector.deterministic_mask()
        local_mask = mask[info.global_start : info.global_end].to(
            raw_scale.device, raw_scale.dtype
        )
        return 1.0 + local_mask[None, :, None] * (raw_scale - 1.0)

    def selected_global_indices(self) -> list[int]:
        return self.selector.deterministic_indices()


class SparseLayerScalingFunction(nn.Module):
    def __init__(
        self,
        local_heads: Sequence[int],
        head_dim: int,
        num_heads: int,
        device: torch.device,
        *,
        max_scale: float,
        detach_query_features: bool = True,
    ) -> None:
        super().__init__()
        self.local_heads = tuple(int(head) for head in local_heads)
        self.head_dim = int(head_dim)
        self.num_heads = int(num_heads)
        self.max_scale = float(max_scale)
        self.detach_query_features = bool(detach_query_features)
        count = len(self.local_heads)
        self.weight = nn.Parameter(torch.zeros(count, head_dim, dtype=torch.float32, device=device))
        self.bias = nn.Parameter(torch.zeros(count, dtype=torch.float32, device=device))

    def forward(self, query: torch.Tensor) -> torch.Tensor | None:
        if not self.local_heads:
            return None
        indices = torch.tensor(self.local_heads, dtype=torch.long, device=query.device)
        features = query.index_select(1, indices)
        features = features.detach() if self.detach_query_features else features
        features = features.float()
        features = features / features.square().mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        raw = torch.einsum("bkqd,kd->bkq", features, self.weight) / math.sqrt(self.head_dim)
        raw = raw + self.bias[None, :, None]
        selected_scale = torch.exp(math.log(self.max_scale) * torch.tanh(raw))
        basis = F.one_hot(indices, num_classes=self.num_heads).to(selected_scale.dtype)
        delta = torch.einsum("bkq,kh->bhq", selected_scale - 1.0, basis)
        return 1.0 + delta


class FixedAttentionSwitch(nn.Module):
    def __init__(
        self,
        attention_layers,
        global_indices: Sequence[int],
        *,
        max_scale: float,
        detach_query_features: bool = True,
    ) -> None:
        super().__init__()
        self.attention_layers = attention_layers
        self.global_indices = tuple(sorted(set(int(index) for index in global_indices)))
        blocks = []
        for info in attention_layers:
            local_heads = [
                index - info.global_start
                for index in self.global_indices
                if info.global_start <= index < info.global_end
            ]
            blocks.append(
                SparseLayerScalingFunction(
                    local_heads,
                    info.head_dim,
                    info.num_heads,
                    next(info.o_proj.parameters()).device,
                    max_scale=max_scale,
                    detach_query_features=detach_query_features,
                )
            )
        self.blocks = nn.ModuleList(blocks)

    def layer_scale(self, eligible_index: int, query: torch.Tensor) -> torch.Tensor | None:
        return self.blocks[int(eligible_index)](query)

    def selected_global_indices(self) -> list[int]:
        return list(self.global_indices)


def copy_full_parameters(destination: FullAttentionSwitch, source: FullAttentionSwitch) -> None:
    with torch.no_grad():
        for destination_block, source_block in zip(destination.blocks, source.blocks):
            destination_block.weight.copy_(source_block.weight)
            destination_block.bias.copy_(source_block.bias)


def export_fixed_controller(
    source: FullAttentionSwitch,
    attention_layers,
    global_indices: Sequence[int],
    *,
    max_scale: float,
    detach_query_features: bool = True,
) -> FixedAttentionSwitch:
    destination = FixedAttentionSwitch(
        attention_layers,
        global_indices,
        max_scale=max_scale,
        detach_query_features=detach_query_features,
    )
    selected = set(int(index) for index in global_indices)
    with torch.no_grad():
        for info, destination_block, source_block in zip(
            attention_layers, destination.blocks, source.blocks
        ):
            local_heads = [
                index - info.global_start
                for index in sorted(selected)
                if info.global_start <= index < info.global_end
            ]
            if not local_heads:
                continue
            indices = torch.tensor(local_heads, device=source_block.weight.device, dtype=torch.long)
            destination_block.weight.copy_(
                source_block.weight.index_select(0, indices).to(destination_block.weight.device)
            )
            destination_block.bias.copy_(
                source_block.bias.index_select(0, indices).to(destination_block.bias.device)
            )
    return destination
