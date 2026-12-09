"""Standardized multi-view dataset loader for normalized Aria ADT and general posed 3D/4D scenes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from atlas.cameras import PinholeCamera
from atlas.data import arrange_views_in_lane_order, sample_covisibility_dfs_path


LANE_ORDERS = (
    "sequential",
    "reverse",
    "random_interpolation",
    "keyframes_fill_greedy",
    "keyframes_fill_time_sorted",
)


class AtlasMultiViewDataset(Dataset):
    """Loads standardized posed multi-view RGB+Depth sequences (e.g. Project Aria ADT).

    Expected directory layout under `dataset_root`:
      manifest.json
      sequences/<seq_name>/
        meta.json          # intrinsics, image_size, caption, has_depth, num_frames
        poses.npy          # [N, 4, 4] float32 cam_to_world (OpenCV +X right, +Y down, +Z fwd)
        timestamps.npy     # [N] float32 seconds
        covisibility.npy   # [N, N] float32 symmetric overlap in [0, 1]
        rgb/000000.jpg ...
        depth/000000.png ... (optional uint16 depth in millimeters; 0 = invalid)
    """

    def __init__(
        self,
        dataset_root: str | Path,
        split: str = "train",
        num_views: int = 8,
        image_size: int = 256,
        require_depth: bool = False,
        samples_per_epoch: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.root = Path(dataset_root)
        self.split = split
        self.num_views = num_views
        self.image_size = image_size
        self.require_depth = require_depth
        self.seed = seed

        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing dataset manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        seq_entries: List[Dict[str, Any]] = manifest["splits"][split]
        self.sequences: List[Dict[str, Any]] = []
        for entry in seq_entries:
            if entry.get("num_frames", 0) < num_views:
                continue
            if require_depth and not entry.get("has_depth", False):
                continue
            self.sequences.append(entry)

        if not self.sequences:
            raise RuntimeError(
                f"No valid sequences in {self.root} for split={split}, "
                f"num_views={num_views}, require_depth={require_depth}"
            )

        self.samples_per_epoch = samples_per_epoch or max(len(self.sequences) * 8, len(self.sequences))

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _load_rgb(self, path: Path) -> torch.Tensor:
        with Image.open(path) as im:
            im = im.convert("RGB")
            if im.size != (self.image_size, self.image_size):
                im = im.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1)  # [3, H, W] in [-1, 1]

    def _load_depth(self, path: Path) -> Tuple[torch.Tensor, torch.Tensor]:
        if not path.is_file():
            z = torch.zeros((self.image_size, self.image_size), dtype=torch.float32)
            return z, torch.zeros((self.image_size, self.image_size), dtype=torch.bool)
        with Image.open(path) as im:
            if im.size != (self.image_size, self.image_size):
                im = im.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
            arr_mm = np.asarray(im, dtype=np.float32)
        depth_m = torch.from_numpy(arr_mm / 1000.0)
        valid = (depth_m > 0.05) & (depth_m < 50.0)
        return depth_m, valid

    def __getitem__(self, index: int) -> Dict[str, Any]:
        rng = torch.Generator().manual_seed(self.seed + index * 10007)
        seq_entry = self.sequences[index % len(self.sequences)]
        seq_dir = self.root / "sequences" / seq_entry["name"]

        meta = json.loads((seq_dir / "meta.json").read_text(encoding="utf-8"))
        poses = np.load(seq_dir / "poses.npy")  # [N, 4, 4]
        timestamps = np.load(seq_dir / "timestamps.npy")  # [N]
        covis = torch.from_numpy(np.load(seq_dir / "covisibility.npy").astype(np.float32))
        n_total = poses.shape[0]

        # Sample V views either as contiguous temporal window (50%) or covisibility DFS path (50%)
        use_dfs = bool(torch.rand(1, generator=rng).item() < 0.5) and (self.split == "train")
        if use_dfs:
            picked = sample_covisibility_dfs_path(covis, num_views=self.num_views, max_overlap=0.7, generator=rng)
        else:
            max_stride = max(1, min(4, n_total // max(1, self.num_views)))
            stride = int(torch.randint(1, max_stride + 1, (1,), generator=rng).item()) if self.split == "train" else 1
            span = (self.num_views - 1) * stride + 1
            if span >= n_total:
                picked = np.linspace(0, n_total - 1, self.num_views).round().astype(int).tolist()
            else:
                start = int(torch.randint(0, n_total - span + 1, (1,), generator=rng).item()) if self.split == "train" else 0
                picked = [start + i * stride for i in range(self.num_views)]

        if self.split == "train":
            lane = LANE_ORDERS[int(torch.randint(0, len(LANE_ORDERS), (1,), generator=rng).item())]
            ordered = arrange_views_in_lane_order(picked, covis, order_name=lane, num_keyframes=2, generator=rng)
        else:
            lane = "sequential"
            ordered = sorted(picked)

        orig_h, orig_w = int(meta["image_height"]), int(meta["image_width"])
        scale_x = float(self.image_size) / float(orig_w)
        scale_y = float(self.image_size) / float(orig_h)
        intr = meta["intrinsics"]
        fx = float(intr["fx"]) * scale_x
        fy = float(intr["fy"]) * scale_y
        cx = float(intr["cx"]) * scale_x
        cy = float(intr["cy"]) * scale_y

        rgbs: List[torch.Tensor] = []
        depths: List[torch.Tensor] = []
        valids: List[torch.Tensor] = []
        c2ws: List[torch.Tensor] = []
        ts_list: List[float] = []

        t_min = float(min(timestamps[i] for i in ordered))
        for frame_idx in ordered:
            fname = f"{frame_idx:06d}"
            rgbs.append(self._load_rgb(seq_dir / "rgb" / f"{fname}.jpg"))
            d_m, v_m = self._load_depth(seq_dir / "depth" / f"{fname}.png")
            depths.append(d_m)
            valids.append(v_m)
            c2ws.append(torch.from_numpy(poses[frame_idx].astype(np.float32)))
            ts_list.append(float(timestamps[frame_idx] - t_min))

        return {
            "seq_name": seq_entry["name"],
            "lane_order": lane,
            "caption": str(meta.get("caption", "Indoor multi-view scene captured by a wearable camera.")),
            "rgb_images": torch.stack(rgbs, dim=0),  # [V, 3, H, W]
            "depth_maps": torch.stack(depths, dim=0),  # [V, H, W]
            "valid_masks": torch.stack(valids, dim=0),  # [V, H, W]
            "cam_to_worlds": torch.stack(c2ws, dim=0),  # [V, 4, 4]
            "timestamps": torch.tensor(ts_list, dtype=torch.float32),  # [V]
            "intrinsics": torch.tensor([fx, fy, cx, cy], dtype=torch.float32),  # [4]
            "has_depth": bool(meta.get("has_depth", False)),
        }


def make_pinhole_from_tensor(intr: torch.Tensor) -> PinholeCamera:
    return PinholeCamera(
        fx=float(intr[0].item()),
        fy=float(intr[1].item()),
        cx=float(intr[2].item()),
        cy=float(intr[3].item()),
    )
