#!/usr/bin/env python3
"""Lightweight real-time bridge: syncs metrics.jsonl + media/*.png into TensorBoard tb_logs/.

Designed to run alongside an already-running training job without interrupting it.
Stop this bridge before resuming a run that writes native SummaryWriter events to tb_logs/
so curves remain a single continuous series.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, Set

import numpy as np
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

MEDIA_RE = re.compile(r"^step_(\d+)_(.+)\.png$")


def _load_png_chw(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.uint8)  # [H, W, 3]
    return np.transpose(arr, (2, 0, 1))  # [3, H, W]


def _make_comparison_stack(gt_path: Path, seq_path: Path, bit_path: Path) -> np.ndarray:
    """Stack GT / Sequential / Bit-Reversal vertically with 4px dark separators."""
    imgs = [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in (gt_path, seq_path, bit_path)]
    w = min(im.shape[1] for im in imgs)
    cropped = [im[:, :w, :] for im in imgs]
    sep = np.full((4, w, 3), 32, dtype=np.uint8)
    stacked = np.concatenate([cropped[0], sep, cropped[1], sep, cropped[2]], axis=0)
    return np.transpose(stacked, (2, 0, 1))


def sync_once(
    run_dir: Path,
    writer: SummaryWriter,
    seen_lines: int,
    seen_media: Set[str],
    seen_comp_steps: Set[int],
) -> int:
    changed = False
    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.is_file():
        with metrics_path.open("r", encoding="utf-8") as f:
            lines = f.readlines()
        for line in lines[seen_lines:]:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            step = int(row.get("step", 0))
            for k, v in row.items():
                if k == "step":
                    continue
                if isinstance(v, (int, float)) and np.isfinite(v):
                    writer.add_scalar(k, float(v), global_step=step)
                    changed = True
        seen_lines = len(lines)

    media_dir = run_dir / "media"
    if media_dir.is_dir():
        step_files: Dict[int, Dict[str, Path]] = {}
        for p in sorted(media_dir.glob("step_*.png")):
            m = MEDIA_RE.match(p.name)
            if not m:
                continue
            step = int(m.group(1))
            tag = m.group(2)
            step_files.setdefault(step, {})[tag] = p
            if p.name not in seen_media:
                try:
                    chw = _load_png_chw(p)
                    writer.add_image(f"media/val_{tag}", chw, global_step=step, dataformats="CHW")
                    seen_media.add(p.name)
                    changed = True
                except Exception as exc:
                    print(f"[tb-bridge] warn: failed to read {p.name}: {exc}", flush=True)

        for step, tags in sorted(step_files.items()):
            if step in seen_comp_steps:
                continue
            if {"gt", "sequential", "bit_reversal"}.issubset(tags.keys()):
                try:
                    comp = _make_comparison_stack(tags["gt"], tags["sequential"], tags["bit_reversal"])
                    writer.add_image("media/val_comparison_gt_seq_bitrev", comp, global_step=step, dataformats="CHW")
                    seen_comp_steps.add(step)
                    changed = True
                except Exception as exc:
                    print(f"[tb-bridge] warn: failed to stack step {step}: {exc}", flush=True)

    if changed:
        writer.flush()
    return seen_lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Live metrics.jsonl + media PNG -> TensorBoard bridge")
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--tb-dir", type=str, default=None, help="Defaults to <run-dir>/tb_logs")
    parser.add_argument("--poll-interval", type=float, default=15.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    tb_dir = Path(args.tb_dir) if args.tb_dir else (run_dir / "tb_logs")
    tb_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=str(tb_dir))
    seen_lines = 0
    seen_media: Set[str] = set()
    seen_comp_steps: Set[int] = set()

    print(f"[tb-bridge] Watching {run_dir} -> {tb_dir} (poll={args.poll_interval}s)", flush=True)
    try:
        while True:
            prev = seen_lines
            prev_media = len(seen_media)
            seen_lines = sync_once(run_dir, writer, seen_lines, seen_media, seen_comp_steps)
            if seen_lines != prev or len(seen_media) != prev_media:
                print(
                    f"[tb-bridge] Synced {seen_lines} metric rows, {len(seen_media)} media images",
                    flush=True,
                )
            if args.once:
                break
            time.sleep(args.poll_interval)
    finally:
        writer.flush()
        writer.close()


if __name__ == "__main__":
    main()
