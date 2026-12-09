"""Covisibility graph sampling, 5 training view orders (§F.2), and procedural 3D world generator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple

import torch

from atlas.cameras import CentralCamera, PinholeCamera
from atlas.modalities import (
    PatchLatentCodec,
    normalize_and_augment_scene_scale,
    sample_scale_anchors_fps,
)
from atlas.objectives import PosedViewSample, TrainingSequenceSample


def symmetrize_covisibility(covis: torch.Tensor) -> torch.Tensor:
    """Symmetrize covisibility matrix C_bar = max(C, C^T) (§F.2 'Covisibility sampling')."""
    return torch.maximum(covis, covis.T)


def sample_covisibility_dfs_path(
    covis: torch.Tensor,
    num_views: int,
    max_overlap: float = 0.5,
    generator: Optional[torch.Generator] = None,
) -> List[int]:
    """Sample V views via randomized DFS on graph with edges 0 < C_bar_{ij} <= 0.5 (§F.2)."""
    c_bar = symmetrize_covisibility(covis)
    n = int(c_bar.shape[0])
    target = min(num_views, n)
    if target <= 0:
        return []

    start = int(torch.randint(0, n, (1,), generator=generator).item())
    visited = [start]
    visited_set = {start}
    stack = [start]

    while stack and len(visited) < target:
        curr = stack[-1]
        row = c_bar[curr]
        neighbors = [
            j
            for j in range(n)
            if (j not in visited_set) and (0.0 < float(row[j].item()) <= max_overlap)
        ]
        if not neighbors:
            stack.pop()
            continue
        pick = neighbors[int(torch.randint(0, len(neighbors), (1,), generator=generator).item())]
        visited.append(pick)
        visited_set.add(pick)
        stack.append(pick)

    # Fallback fill if connected component had fewer than `target` nodes
    if len(visited) < target:
        remaining = [j for j in range(n) if j not in visited_set]
        perm = torch.randperm(len(remaining), generator=generator).tolist()
        for idx in perm[: target - len(visited)]:
            visited.append(remaining[idx])
    return visited


def farthest_point_keyframes_by_covisibility(
    covis: torch.Tensor,
    num_keyframes: int,
    generator: Optional[torch.Generator] = None,
) -> List[int]:
    """Select keyframes greedily minimizing max overlap: argmin_{j notin K} max_{i in K} C_bar_{ij} (§F.2)."""
    c_bar = symmetrize_covisibility(covis)
    n = int(c_bar.shape[0])
    k = min(num_keyframes, n)
    if k <= 0:
        return []

    first = int(torch.randint(0, n, (1,), generator=generator).item())
    chosen = [first]
    chosen_set = {first}
    max_cov = c_bar[first].clone()

    for _ in range(1, k):
        masked = max_cov.clone()
        for c in chosen_set:
            masked[c] = float("inf")
        nxt = int(torch.argmin(masked).item())
        chosen.append(nxt)
        chosen_set.add(nxt)
        max_cov = torch.maximum(max_cov, c_bar[nxt])
    return chosen


def arrange_views_in_lane_order(
    indices: Sequence[int],
    covis: torch.Tensor,
    order_name: str,
    num_keyframes: int = 2,
    generator: Optional[torch.Generator] = None,
) -> List[int]:
    """Arrange selected view indices in one of the 5 view-generation orders (Figure F2a):
      1. 'sequential'                 : natural temporal order
      2. 'reverse'                    : reverse temporal order
      3. 'random_interpolation'       : random anchors first, then remaining views
      4. 'keyframes_fill_greedy'      : minimal-overlap keyframes first, then fill greedily by overlap
      5. 'keyframes_fill_time_sorted' : keyframes sorted by time, then fill views sorted by time
    """
    idx_list = sorted(list(indices))
    v = len(idx_list)
    if v <= 1:
        return idx_list

    if order_name == "sequential":
        return idx_list
    if order_name == "reverse":
        return list(reversed(idx_list))

    sub_idx = torch.tensor(idx_list, dtype=torch.long)
    sub_cov = symmetrize_covisibility(covis[sub_idx][:, sub_idx])
    k = max(1, min(num_keyframes, v - 1))

    if order_name == "random_interpolation":
        perm = torch.randperm(v, generator=generator).tolist()
        return [idx_list[i] for i in perm]

    kf_local = farthest_point_keyframes_by_covisibility(sub_cov, k, generator=generator)
    kf_set = set(kf_local)
    rem_local = [i for i in range(v) if i not in kf_set]

    if order_name == "keyframes_fill_time_sorted":
        kf_sorted = sorted(kf_local)
        rem_sorted = sorted(rem_local)
        return [idx_list[i] for i in (kf_sorted + rem_sorted)]

    if order_name == "keyframes_fill_greedy":
        placed = list(kf_local)
        pool = set(rem_local)
        while pool:
            best_j = max(
                pool,
                key=lambda j: max(float(sub_cov[j, p].item()) for p in placed),
            )
            placed.append(best_j)
            pool.remove(best_j)
        return [idx_list[i] for i in placed]

    raise ValueError(f"Unknown lane order_name: {order_name}")


@dataclass
class ProceduralSceneData:
    """Rendered multi-view 4D sphere world with analytic RGB, metric depth, poses, and covisibility."""

    rgb_images: torch.Tensor  # [V, 3, H, W] in [-1, 1]
    depth_maps: torch.Tensor  # [V, H, W] metric z-depth (>0 valid)
    valid_masks: torch.Tensor  # [V, H, W] bool
    cam_to_worlds: torch.Tensor  # [V, 4, 4]
    timestamps: List[float]
    cameras: List[CentralCamera]
    covisibility: torch.Tensor  # [V, V]
    caption: str


def generate_procedural_4d_world(
    num_views: int = 6,
    height: int = 64,
    width: int = 64,
    dynamic: bool = True,
    seed: int = 0,
    device: torch.device | None = None,
) -> ProceduralSceneData:
    """Analytic ray-traced 3D/4D sphere scene with orbit cameras for self-contained dry-run verification."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dev = device or torch.device("cpu")

    # 3 colored spheres + textured ground plane
    base_centers = torch.tensor(
        [
            [-0.45, 0.05, 0.0],
            [0.45, -0.05, 0.15],
            [0.0, -0.25, -0.35],
        ],
        dtype=torch.float32,
    )
    jitter = 0.12 * (torch.rand((3, 3), generator=gen) - 0.5)
    base_centers = (base_centers + jitter).to(dev)
    radii = torch.tensor([0.34, 0.30, 0.26], device=dev, dtype=torch.float32)
    palette = torch.tensor(
        [
            [0.92, 0.28, 0.24],
            [0.22, 0.68, 0.88],
            [0.95, 0.78, 0.22],
        ],
        device=dev,
        dtype=torch.float32,
    )

    focal = 0.85 * float(max(height, width))
    cam = PinholeCamera(fx=focal, fy=focal, cx=0.5 * width, cy=0.5 * height)

    ys, xs = torch.meshgrid(
        torch.arange(height, device=dev, dtype=torch.float32) + 0.5,
        torch.arange(width, device=dev, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    uv = torch.stack([xs, ys], dim=-1)  # [H, W, 2]
    rays_cam = cam.pixel_to_camera_ray(uv)  # [H, W, 3]

    rgbs: List[torch.Tensor] = []
    depths: List[torch.Tensor] = []
    valids: List[torch.Tensor] = []
    c2ws: List[torch.Tensor] = []
    timestamps: List[float] = []
    cameras: List[CentralCamera] = []

    radius_orbit = 2.4
    for v_idx in range(num_views):
        frac = v_idx / max(1, num_views)
        azim = 2.0 * math.pi * frac * 0.65 - 0.5
        elev = 0.22 + 0.10 * math.sin(2.0 * math.pi * frac)
        t_sec = float(v_idx) * 0.25 if dynamic else 0.0

        cam_pos = torch.tensor(
            [
                radius_orbit * math.cos(elev) * math.sin(azim),
                -radius_orbit * math.sin(elev),
                -radius_orbit * math.cos(elev) * math.cos(azim),
            ],
            device=dev,
            dtype=torch.float32,
        )
        # Camera looks at origin; OpenCV +Z forward, +Y down, +X right
        z_fwd = -cam_pos / torch.linalg.norm(cam_pos)
        world_down = torch.tensor([0.0, 1.0, 0.0], device=dev, dtype=torch.float32)
        x_right = torch.linalg.cross(world_down, z_fwd)
        x_right = x_right / torch.linalg.norm(x_right).clamp_min(1e-6)
        y_down = torch.linalg.cross(z_fwd, x_right)

        c2w = torch.eye(4, device=dev, dtype=torch.float32)
        c2w[:3, 0] = x_right
        c2w[:3, 1] = y_down
        c2w[:3, 2] = z_fwd
        c2w[:3, 3] = cam_pos

        rays_w = torch.einsum("ij,hwj->hwi", c2w[:3, :3], rays_cam)
        rays_w = rays_w / torch.linalg.norm(rays_w, dim=-1, keepdim=True)

        # Dynamic motion offset on sphere 0 when dynamic=True
        centers = base_centers.clone()
        if dynamic:
            centers[0, 1] = centers[0, 1] - 0.18 * math.sin(2.0 * math.pi * frac)

        best_t = torch.full((height, width), float("inf"), device=dev)
        img = torch.zeros((height, width, 3), device=dev)
        # Sky gradient background
        sky_mix = (0.5 * (rays_w[..., 1] + 1.0)).clamp(0.0, 1.0).unsqueeze(-1)
        img = (1.0 - sky_mix) * torch.tensor([0.16, 0.22, 0.36], device=dev) + sky_mix * torch.tensor(
            [0.65, 0.75, 0.88], device=dev
        )

        # Ground plane at y = +0.42 (since +Y is down)
        denom = rays_w[..., 1]
        t_plane = (0.42 - cam_pos[1]) / denom.where(denom.abs() > 1e-4, torch.ones_like(denom))
        hit_plane = (denom > 1e-4) & (t_plane > 0.1) & (t_plane < 8.0)
        pts_plane = cam_pos.view(1, 1, 3) + t_plane.unsqueeze(-1) * rays_w
        checker = ((torch.floor(pts_plane[..., 0] * 2.5) + torch.floor(pts_plane[..., 2] * 2.5)) % 2 == 0).to(
            torch.float32
        )
        plane_col = checker.unsqueeze(-1) * torch.tensor([0.36, 0.42, 0.38], device=dev) + (
            1.0 - checker.unsqueeze(-1)
        ) * torch.tensor([0.22, 0.26, 0.25], device=dev)
        best_t = torch.where(hit_plane, t_plane, best_t)
        img = torch.where(hit_plane.unsqueeze(-1), plane_col, img)

        # Ray-sphere intersections with Lambertian shading
        light_dir = torch.tensor([-0.5, -0.8, -0.4], device=dev)
        light_dir = light_dir / torch.linalg.norm(light_dir)
        for s_idx in range(3):
            oc = cam_pos.view(1, 1, 3) - centers[s_idx].view(1, 1, 3)
            b = (oc * rays_w).sum(dim=-1)
            c_val = (oc * oc).sum(dim=-1) - radii[s_idx] ** 2
            disc = b * b - c_val
            hit = disc > 0.0
            t_hit = -b - torch.sqrt(disc.clamp_min(0.0))
            closer = hit & (t_hit > 0.05) & (t_hit < best_t)
            hit_pt = cam_pos.view(1, 1, 3) + t_hit.unsqueeze(-1) * rays_w
            normal = (hit_pt - centers[s_idx].view(1, 1, 3)) / radii[s_idx]
            diff = (-(normal * light_dir.view(1, 1, 3)).sum(dim=-1)).clamp(0.15, 1.0)
            shaded = palette[s_idx].view(1, 1, 3) * diff.unsqueeze(-1)
            best_t = torch.where(closer, t_hit, best_t)
            img = torch.where(closer.unsqueeze(-1), shaded, img)

        valid = torch.isfinite(best_t)
        z_cam = torch.where(valid, best_t * rays_cam[..., 2], torch.zeros_like(best_t))

        rgbs.append((img.permute(2, 0, 1) * 2.0 - 1.0).clamp(-1.0, 1.0))
        depths.append(z_cam)
        valids.append(valid)
        c2ws.append(c2w)
        timestamps.append(t_sec)
        cameras.append(cam)

    c2w_stack = torch.stack(c2ws, dim=0)
    # Approximate covisibility from camera viewing-direction cosine overlap
    fwd_dirs = c2w_stack[:, :3, 2]
    cos_sim = torch.matmul(fwd_dirs, fwd_dirs.T).clamp(0.0, 1.0)
    covis = cos_sim.pow(2)

    caption = (
        "Three colorful spheres over a checkerboard courtyard with dynamic bouncing motion."
        if dynamic
        else "Three colorful spheres resting over a static checkerboard courtyard."
    )
    return ProceduralSceneData(
        rgb_images=torch.stack(rgbs, dim=0),
        depth_maps=torch.stack(depths, dim=0),
        valid_masks=torch.stack(valids, dim=0),
        cam_to_worlds=c2w_stack,
        timestamps=timestamps,
        cameras=cameras,
        covisibility=covis,
        caption=caption,
    )


def scene_to_training_sample(
    scene: ProceduralSceneData,
    codec: PatchLatentCodec,
    text_hidden: torch.Tensor,
    lane_order: str = "sequential",
    augment_scale: bool = True,
    generator: Optional[torch.Generator] = None,
) -> TrainingSequenceSample:
    """Convert ProceduralSceneData into a scale-augmented TrainingSequenceSample with FPS scale anchors."""
    c2w_scaled, depths_scaled, _ = normalize_and_augment_scene_scale(
        scene.cam_to_worlds,
        scene.depth_maps,
        augment=augment_scale,
        generator=generator,
    )
    latents = codec.encode(scene.rgb_images)  # [V, gh, gw, d_z]
    order = arrange_views_in_lane_order(
        list(range(scene.rgb_images.shape[0])),
        scene.covisibility,
        order_name=lane_order,
        generator=generator,
    )

    first_idx = order[0]
    anc_uv, anc_z = sample_scale_anchors_fps(
        depths_scaled[first_idx],
        valid_mask=scene.valid_masks[first_idx],
        max_anchors=12,
        random_prefix=True,
        generator=generator,
    )

    views = [
        PosedViewSample(
            latent=latents[i],
            timestamp=scene.timestamps[i],
            camera=scene.cameras[i],
            cam_to_world=c2w_scaled[i],
        )
        for i in order
    ]
    _, _, H, W = scene.rgb_images.shape
    return TrainingSequenceSample(
        views=views,
        text_hidden=text_hidden,
        anchor_uv=anc_uv,
        anchor_depth=anc_z,
        anchor_image_hw=(H, W),
        anchor_camera=scene.cameras[first_idx],
        anchor_cam_to_world=c2w_scaled[first_idx],
        anchor_timestamp=scene.timestamps[first_idx],
    )
