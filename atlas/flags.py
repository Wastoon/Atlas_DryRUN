"""Branchless token flags, sequence layouts, range-based masks, and sequence packing (§G.1)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntFlag
from typing import List, Sequence, Tuple

import torch


class TokenFlags(IntFlag):
    """Per-token bitmask controlling branchless conditioning operations (Figure G1 & Table G1)."""

    NONE = 0
    MODULATION = 0b0001
    ROPE = 0b0010
    CAMERA = 0b0100
    NULL_CAMERA = 0b1000

    @classmethod
    def text(cls) -> "TokenFlags":
        return cls.NONE

    @classmethod
    def scale_anchor(cls) -> "TokenFlags":
        return cls.ROPE | cls.CAMERA

    @classmethod
    def posed_view(cls) -> "TokenFlags":
        return cls.MODULATION | cls.ROPE | cls.CAMERA

    @classmethod
    def unposed_view(cls) -> "TokenFlags":
        return cls.MODULATION | cls.ROPE | cls.NULL_CAMERA


class BlockRole(str, Enum):
    """Role of a block in an autoregressive / teacher-forcing layout."""

    INPUT = "input"
    CLEAN_OUTPUT = "clean_output"
    NOISY_OUTPUT = "noisy_output"


@dataclass(frozen=True)
class BlockSpec:
    """Metadata of one block in a sequence layout (contains no tensors)."""

    kind: str  # "text", "anchors", "view", "depth"
    role: BlockRole
    num_tokens: int
    order_index: int  # Autoregressive step index (inputs share 0; view i has index i >= 1)
    grid_shape: Tuple[int, int] | None = None


@dataclass(frozen=True)
class QueryKeyRange:
    """Contiguous query slice [q_start, q_end) attending to key slice [k_start, k_end)."""

    q_start: int
    q_end: int
    k_start: int
    k_end: int


class SequenceLayout:
    """Ordered list of blocks defining task structure and attention masks without recompilation."""

    def __init__(self, blocks: Sequence[BlockSpec]) -> None:
        self.blocks: List[BlockSpec] = list(blocks)
        offsets: List[Tuple[int, int]] = []
        cursor = 0
        for blk in self.blocks:
            offsets.append((cursor, cursor + blk.num_tokens))
            cursor += blk.num_tokens
        self.offsets = offsets
        self.total_tokens = cursor

    @classmethod
    def teacher_forcing(
        cls,
        num_text_tokens: int,
        num_anchor_tokens: int,
        view_grids: Sequence[Tuple[int, int]],
    ) -> "SequenceLayout":
        """Double-sequence teacher forcing layout (§F.1):
        [text, anchors, clean_1..clean_{V-1}, noisy_1..noisy_V] (2V - 1 view copies).
        """
        blocks: List[BlockSpec] = []
        if num_text_tokens > 0:
            blocks.append(BlockSpec("text", BlockRole.INPUT, num_text_tokens, order_index=0))
        if num_anchor_tokens > 0:
            blocks.append(BlockSpec("anchors", BlockRole.INPUT, num_anchor_tokens, order_index=0))

        num_views = len(view_grids)
        # Clean copies b_1 .. b_{V-1} (clean copy of last view omitted as nothing attends to it)
        for idx in range(num_views - 1):
            gh, gw = view_grids[idx]
            blocks.append(
                BlockSpec(
                    kind="view",
                    role=BlockRole.CLEAN_OUTPUT,
                    num_tokens=gh * gw,
                    order_index=idx + 1,
                    grid_shape=(gh, gw),
                )
            )
        # Noisy copies ~b_1 .. ~b_V
        for idx in range(num_views):
            gh, gw = view_grids[idx]
            blocks.append(
                BlockSpec(
                    kind="view",
                    role=BlockRole.NOISY_OUTPUT,
                    num_tokens=gh * gw,
                    order_index=idx + 1,
                    grid_shape=(gh, gw),
                )
            )
        return cls(blocks)

    @classmethod
    def inference_prefix(
        cls,
        num_text_tokens: int,
        num_anchor_tokens: int,
        clean_view_grids: Sequence[Tuple[int, int]],
        active_noisy_grid: Tuple[int, int] | None = None,
    ) -> "SequenceLayout":
        """Block-causal layout used during autoregressive rollout inference."""
        blocks: List[BlockSpec] = []
        if num_text_tokens > 0:
            blocks.append(BlockSpec("text", BlockRole.INPUT, num_text_tokens, order_index=0))
        if num_anchor_tokens > 0:
            blocks.append(BlockSpec("anchors", BlockRole.INPUT, num_anchor_tokens, order_index=0))
        for idx, (gh, gw) in enumerate(clean_view_grids):
            blocks.append(
                BlockSpec(
                    kind="view",
                    role=BlockRole.CLEAN_OUTPUT,
                    num_tokens=gh * gw,
                    order_index=idx + 1,
                    grid_shape=(gh, gw),
                )
            )
        if active_noisy_grid is not None:
            gh, gw = active_noisy_grid
            blocks.append(
                BlockSpec(
                    kind="view",
                    role=BlockRole.NOISY_OUTPUT,
                    num_tokens=gh * gw,
                    order_index=len(clean_view_grids) + 1,
                    grid_shape=(gh, gw),
                )
            )
        return cls(blocks)

    def build_ranges(self, is_global: bool, base_offset: int = 0) -> List[QueryKeyRange]:
        """Build merged query-key ranges (§G.1 & §G.2: merging adjacent key ranges gives R <= 3V)."""
        ranges: List[QueryKeyRange] = []
        for q_idx, q_blk in enumerate(self.blocks):
            q0, q1 = self.offsets[q_idx]
            if q0 == q1:
                continue
            if not is_global:
                ranges.append(
                    QueryKeyRange(q0 + base_offset, q1 + base_offset, q0 + base_offset, q1 + base_offset)
                )
                continue

            allowed_k: List[Tuple[int, int]] = []
            for k_idx, k_blk in enumerate(self.blocks):
                k0, k1 = self.offsets[k_idx]
                if k0 == k1:
                    continue
                # Rule (§G.1): Each token attends to its own block and, in global layers,
                # to every non-noisy block earlier in the autoregressive order.
                same_block = q_idx == k_idx
                earlier_clean_input = (
                    k_blk.role != BlockRole.NOISY_OUTPUT
                    and (
                        k_blk.order_index < q_blk.order_index
                        or (q_blk.order_index == 0 and k_idx < q_idx)
                    )
                )
                if same_block or earlier_clean_input:
                    allowed_k.append((k0, k1))

            # Merge adjacent key intervals to minimize range count R
            allowed_k.sort(key=lambda pair: pair[0])
            merged: List[Tuple[int, int]] = []
            for k0, k1 in allowed_k:
                if merged and merged[-1][1] == k0:
                    merged[-1] = (merged[-1][0], k1)
                else:
                    merged.append((k0, k1))
            for k0, k1 in merged:
                ranges.append(
                    QueryKeyRange(q0 + base_offset, q1 + base_offset, k0 + base_offset, k1 + base_offset)
                )
        return ranges

    def build_mask(self, is_global: bool, device: torch.device | None = None) -> torch.Tensor:
        """Materialize boolean attention mask [S, S] where True indicates allowed attention."""
        mask = torch.zeros((self.total_tokens, self.total_tokens), dtype=torch.bool, device=device)
        for r in self.build_ranges(is_global=is_global, base_offset=0):
            mask[r.q_start : r.q_end, r.k_start : r.k_end] = True
        return mask


@dataclass
class PackedSequence:
    """Flat batchless sequence pack (§G.1) isolating heterogeneous sequences via range masks."""

    layouts: List[SequenceLayout]
    sequence_offsets: List[Tuple[int, int]]
    padded_length: int

    def build_ranges(self, is_global: bool) -> List[QueryKeyRange]:
        all_ranges: List[QueryKeyRange] = []
        for layout, (start, _) in zip(self.layouts, self.sequence_offsets):
            all_ranges.extend(layout.build_ranges(is_global=is_global, base_offset=start))
        return all_ranges

    def build_mask(self, is_global: bool, device: torch.device | None = None) -> torch.Tensor:
        mask = torch.zeros((self.padded_length, self.padded_length), dtype=torch.bool, device=device)
        for r in self.build_ranges(is_global=is_global):
            mask[r.q_start : r.q_end, r.k_start : r.k_end] = True
        # Ensure padding tokens at the tail attend to themselves to avoid NaN in softmax
        used = self.sequence_offsets[-1][1] if self.sequence_offsets else 0
        if used < self.padded_length:
            idx = torch.arange(used, self.padded_length, device=device)
            mask[idx, idx] = True
        return mask


def pack_layouts(layouts: Sequence[SequenceLayout], pad_to: int | None = None) -> PackedSequence:
    """Concatenate multiple heterogeneous SequenceLayouts into one fixed-length pack."""
    offsets: List[Tuple[int, int]] = []
    cursor = 0
    for layout in layouts:
        offsets.append((cursor, cursor + layout.total_tokens))
        cursor += layout.total_tokens
    padded = pad_to if pad_to is not None else cursor
    if padded < cursor:
        raise ValueError(f"pad_to ({padded}) is smaller than total packed tokens ({cursor})")
    return PackedSequence(list(layouts), offsets, padded)
