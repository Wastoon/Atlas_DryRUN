"""Central camera models and right-handed ray-frame SE(3) construction (§3.2 & §E.1.3)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple

import torch


def _safe_normalize(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return v / torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(eps)


class CentralCamera(ABC):
    """Abstract base class for central camera models supported by RICE."""

    @abstractmethod
    def pixel_to_camera_ray(self, uv: torch.Tensor) -> torch.Tensor:
        """Unproject pixel coordinates uv [..., 2] (x=col, y=row) to unit rays in camera space.
        Camera space convention (OpenCV): +X right, +Y down, +Z forward.
        """


@dataclass
class PinholeCamera(CentralCamera):
    """Standard perspective pinhole camera."""

    fx: float
    fy: float
    cx: float
    cy: float

    def pixel_to_camera_ray(self, uv: torch.Tensor) -> torch.Tensor:
        x = (uv[..., 0] - self.cx) / self.fx
        y = (uv[..., 1] - self.cy) / self.fy
        z = torch.ones_like(x)
        return _safe_normalize(torch.stack([x, y, z], dim=-1))


@dataclass
class BrownConradyCamera(CentralCamera):
    """Pinhole camera with radial (k1, k2, k3) and tangential (p1, p2) distortion."""

    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0
    undistort_iters: int = 8

    def pixel_to_camera_ray(self, uv: torch.Tensor) -> torch.Tensor:
        xd = (uv[..., 0] - self.cx) / self.fx
        yd = (uv[..., 1] - self.cy) / self.fy
        x, y = xd.clone(), yd.clone()
        for _ in range(self.undistort_iters):
            r2 = x * x + y * y
            radial = 1.0 + self.k1 * r2 + self.k2 * (r2**2) + self.k3 * (r2**3)
            dx = 2.0 * self.p1 * x * y + self.p2 * (r2 + 2.0 * x * x)
            dy = self.p1 * (r2 + 2.0 * y * y) + 2.0 * self.p2 * x * y
            x = (xd - dx) / radial.clamp_min(1e-6)
            y = (yd - dy) / radial.clamp_min(1e-6)
        return _safe_normalize(torch.stack([x, y, torch.ones_like(x)], dim=-1))


@dataclass
class EquidistantFisheyeCamera(CentralCamera):
    """Equidistant fisheye camera: r = f * theta."""

    fx: float
    fy: float
    cx: float
    cy: float

    def pixel_to_camera_ray(self, uv: torch.Tensor) -> torch.Tensor:
        mx = (uv[..., 0] - self.cx) / self.fx
        my = (uv[..., 1] - self.cy) / self.fy
        theta = torch.sqrt(mx * mx + my * my)
        phi = torch.atan2(my, mx)
        sin_t = torch.sin(theta)
        ray = torch.stack([sin_t * torch.cos(phi), sin_t * torch.sin(phi), torch.cos(theta)], dim=-1)
        return _safe_normalize(ray)


@dataclass
class KannalaBrandtCamera(CentralCamera):
    """Kannala-Brandt fisheye camera: r(theta) = theta + k1*theta^3 + k2*theta^5 + k3*theta^7 + k4*theta^9."""

    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    k4: float = 0.0
    newton_iters: int = 8

    def pixel_to_camera_ray(self, uv: torch.Tensor) -> torch.Tensor:
        mx = (uv[..., 0] - self.cx) / self.fx
        my = (uv[..., 1] - self.cy) / self.fy
        r = torch.sqrt(mx * mx + my * my)
        theta = r.clamp(max=1.55)
        for _ in range(self.newton_iters):
            t2 = theta * theta
            f_val = theta * (1.0 + t2 * (self.k1 + t2 * (self.k2 + t2 * (self.k3 + t2 * self.k4)))) - r
            df_val = 1.0 + t2 * (
                3.0 * self.k1 + t2 * (5.0 * self.k2 + t2 * (7.0 * self.k3 + 9.0 * self.k4 * t2))
            )
            theta = (theta - f_val / df_val.clamp_min(1e-6)).clamp(min=0.0, max=3.10)
        phi = torch.atan2(my, mx)
        sin_t = torch.sin(theta)
        ray = torch.stack([sin_t * torch.cos(phi), sin_t * torch.sin(phi), torch.cos(theta)], dim=-1)
        return _safe_normalize(ray)


def patch_grid_coordinates(
    image_height: int,
    image_width: int,
    stride: int = 16,
    centered_rope: bool = True,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute patch-center pixel coordinates uv [N, 2] and RoPE (row, col) coordinates [N, 2].
    Centered RoPE (§E.1.5) counts rows and columns from the center of each view.
    """
    gh = image_height // stride
    gw = image_width // stride
    rows = torch.arange(gh, device=device, dtype=dtype)
    cols = torch.arange(gw, device=device, dtype=dtype)
    rr, cc = torch.meshgrid(rows, cols, indexing="ij")

    # Pixel centers (u = col_px, v = row_px)
    u_px = (cc + 0.5) * stride
    v_px = (rr + 0.5) * stride
    uv_px = torch.stack([u_px, v_px], dim=-1).reshape(-1, 2)

    if centered_rope:
        rope_r = rr - 0.5 * (gh - 1)
        rope_c = cc - 0.5 * (gw - 1)
    else:
        rope_r = rr
        rope_c = cc
    rope_rc = torch.stack([rope_r, rope_c], dim=-1).reshape(-1, 2)
    return uv_px, rope_rc


def build_ray_frames(
    camera: CentralCamera,
    cam_to_world: torch.Tensor,
    uv_px: torch.Tensor,
) -> torch.Tensor:
    """Construct right-handed SE(3) ray frames T_i [..., 4, 4] in world space (§3.2 & Figure E1).

    For patch i:
      - Origin is camera center c_i in world coordinates.
      - z-axis points along the world viewing ray d_i.
      - x-axis points along (y_cam_world x d_i), where y_cam_world points down the image (+Y_cam).
      - y-axis = z x x completes the right-handed SO(3) basis (det R_i = +1).
    """
    orig_dtype = cam_to_world.dtype
    c2w = cam_to_world.to(torch.float32)
    uv = uv_px.to(device=c2w.device, dtype=torch.float32)

    rays_cam = camera.pixel_to_camera_ray(uv)  # [..., 3]
    rot_c2w = c2w[..., :3, :3]  # [..., 3, 3]
    center_w = c2w[..., :3, 3]  # [..., 3]

    # World ray d_i = R_c2w @ ray_cam
    d_w = _safe_normalize(torch.einsum("...ij,...j->...i", rot_c2w, rays_cam))
    # Camera's +Y axis (pointing down the image) in world space
    y_down_w = _safe_normalize(rot_c2w[..., :, 1])
    if y_down_w.shape != d_w.shape:
        y_down_w = y_down_w.expand_as(d_w)

    cross_yd = torch.linalg.cross(y_down_w, d_w, dim=-1)
    # Fallback axis if ray happens to be collinear with +Y_cam (e.g., extreme >180 deg fisheye pole)
    x_cam_w = _safe_normalize(rot_c2w[..., :, 0]).expand_as(d_w)
    fallback = torch.linalg.cross(d_w, x_cam_w, dim=-1)
    use_fallback = torch.linalg.norm(cross_yd, dim=-1, keepdim=True) < 1e-5
    e_x = _safe_normalize(torch.where(use_fallback, fallback, cross_yd))
    e_z = d_w
    e_y = _safe_normalize(torch.linalg.cross(e_z, e_x, dim=-1))

    rot_ray = torch.stack([e_x, e_y, e_z], dim=-1)  # columns are [e_x, e_y, e_z]
    if center_w.shape != d_w.shape:
        center_w = center_w.expand_as(d_w)

    T = torch.zeros(d_w.shape[:-1] + (4, 4), device=c2w.device, dtype=torch.float32)
    T[..., :3, :3] = rot_ray
    T[..., :3, 3] = center_w
    T[..., 3, 3] = 1.0
    return T.to(orig_dtype)


def invert_se3(T: torch.Tensor) -> torch.Tensor:
    """Analytic SE(3) inverse T^{-1} = [[R^T, -R^T c], [0, 1]]."""
    R = T[..., :3, :3]
    c = T[..., :3, 3]
    Rt = R.transpose(-1, -2)
    T_inv = torch.zeros_like(T)
    T_inv[..., :3, :3] = Rt
    T_inv[..., :3, 3] = -torch.einsum("...ij,...j->...i", Rt, c)
    T_inv[..., 3, 3] = 1.0
    return T_inv
