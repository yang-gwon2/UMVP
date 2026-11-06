import math
from typing import Dict, Literal, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor


class PositionGetter:
    """Generates and caches 2D spatial positions for patches in a grid."""

    def __init__(self) -> None:
        self.position_cache: Dict[Tuple[int, int], torch.Tensor] = {}

    def __call__(self, batch_size: int, height: int, width: int, device: torch.device) -> torch.Tensor:
        if (height, width) not in self.position_cache:
            y_coords = torch.arange(height, device=device)
            x_coords = torch.arange(width, device=device)
            self.position_cache[height, width] = torch.cartesian_prod(y_coords, x_coords)

        cached_positions = self.position_cache[height, width]
        return cached_positions.view(1, height * width, 2).expand(batch_size, -1, -1).clone()


def _rotate_half(x: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    if inverse:
        return torch.cat((x2, -x1), dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class NormalizedRotaryPositionEmbedding2D(nn.Module):
    """DINOv3-aligned 2D Rotary Position Embedding."""

    def __init__(
        self,
        *,
        head_dim: int,
        base: float = 100.0,
        normalize_coords = "separate",
        dtype: Union[torch.dtype, None] = None,
        device: Union[torch.device, None] = None,
        **ignored_kwargs,
    ) -> None:
        super().__init__()
        if len(ignored_kwargs) > 0:
            # maintain parity with DINOv3 implementation that warns on ignored kwargs
            pass

        if head_dim % 4 != 0:
            raise ValueError("head_dim must be divisible by 4 for 2D RoPE")

        self.head_dim = head_dim
        self.base = base
        self.normalize_coords = normalize_coords
        self.dtype = dtype

        quarter_dim = head_dim // 4
        self.register_buffer(
            "periods",
            torch.empty(quarter_dim, device=device, dtype=dtype),
            persistent=True,
        )
        self.register_buffer(
            "periods_cam",
            torch.empty(quarter_dim // 2, device=device, dtype=dtype),
            persistent=True,
        )
        self._init_periods() # 16
        self._init_periods_cam() # 8

        # sin/cos tables per (H, W, device, dtype, cam); they depend only on
        # the grid size and the period buffers, so build them once.
        self._sincos_cache = {}

    def _load_from_state_dict(self, *args, **kwargs):
        self._sincos_cache.clear()  # period buffers may change
        super()._load_from_state_dict(*args, **kwargs)

    def get_sincos(self, H: int, W: int, device: torch.device, dtype: torch.dtype, cam: bool) -> Tuple[Tensor, Tensor]:
        key = (H, W, str(device), dtype, cam)
        if key not in self._sincos_cache:
            fn = self._get_sincos_for_grid_cam if cam else self._get_sincos_for_grid
            self._sincos_cache[key] = fn(H, W, device, dtype)
        return self._sincos_cache[key]

    def _init_periods(self) -> None:
        quarter_dim = self.periods.shape[0]
        half_dim = self.head_dim // 2
        exponents = 2 * torch.arange(quarter_dim, device=self.periods.device, dtype=self.dtype) / half_dim
        periods = self.base ** exponents
        self.periods.data.copy_(periods)

    def _init_periods_cam(self) -> None:
        quarter_dim_cam = self.periods_cam.shape[0]
        half_dim = self.head_dim // 4
        exponents = 2 * torch.arange(quarter_dim_cam, device=self.periods_cam.device, dtype=self.dtype) / half_dim
        periods = self.base ** exponents
        self.periods_cam.data.copy_(periods)

    def _get_sincos_for_grid(self, H: int, W: int, device: torch.device, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        dd = {"device": device, "dtype": dtype}

        coords_h = torch.arange(0.5, H, **dd) / H
        coords_w = torch.arange(0.5, W, **dd) / W

        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1)  # [H, W, 2]
        coords = coords.flatten(0, 1)  # [HW, 2]
        coords = 2.0 * coords - 1.0

        periods = self.periods.to(device=device, dtype=dtype)
        angles = (2 * math.pi * coords[:, :, None]) / periods[None, None, :]  # [HW, 2, D/4]
        angles = angles.flatten(1, 2)  # [HW, D/2]
        angles = torch.cat((angles, angles), dim=-1)  # [HW, D]

        cos = torch.cos(angles)
        sin = torch.sin(angles)
        return sin, cos

    def _get_sincos_for_grid_cam(self, H: int, W: int, device: torch.device, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        dd = {"device": device, "dtype": dtype}

        coords_h = torch.arange(0.5, H, **dd) / H
        coords_w = torch.arange(0.5, W, **dd) / W

        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1)  # [H, W, 2]
        coords = coords.flatten(0, 1)  # [HW, 2]
        coords = 2.0 * coords - 1.0

        periods_cam = self.periods_cam.to(device=device, dtype=dtype)
        angles = (2 * math.pi * coords[:, :, None]) / periods_cam[None, None, :]  # [HW, 2, D/4]
        angles = angles.flatten(1, 2)  # [HW, D/2]
        angles = torch.cat((angles, angles), dim=-1)  # [HW, D]

        cos = torch.cos(angles)
        sin = torch.sin(angles)
        return sin, cos

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor, matrix=None, inverse=False, hw=None) -> torch.Tensor:
        """hw: (H, W) grid extent, i.e. max(positions) + 1 per axis. Pass it to
        avoid reading it back from the GPU (a host sync) on every call."""
        # Validate inputs
        assert tokens.size(-1) % 2 == 0, "Feature dimension must be even"
        assert positions.ndim == 3 and positions.shape[-1] == 2, "Positions must have shape (batch_size, n_tokens, 2)"

        B, _, N, C_head = tokens.shape
        # if C_head != self.head_dim:
            # raise ValueError(f"Head dim {C_head} doesn't match configured {self.head_dim}")

        if hw is None:
            H = int(positions[..., 0].max().item() + 1)
            W = int(positions[..., 1].max().item() + 1)
        else:
            H, W = hw

        if matrix is not None:
            sin_cam, cos_cam = self.get_sincos(H, W, tokens.device, tokens.dtype, cam=True)
        else:
            sin, cos = self.get_sincos(H, W, tokens.device, tokens.dtype, cam=False)

        if matrix is not None:
            indices = (positions[..., 0] * W + positions[..., 1]).long()
            flat_indices = indices.view(-1)
            gathered_sin_cam = sin_cam[flat_indices].view(B, 1, N, C_head //2)
            gathered_cos_cam = cos_cam[flat_indices].view(B, 1, N, C_head //2)
            cam_chunk, spatial_chunk = tokens.chunk(2, dim=-1)
            rotated_spatial = (spatial_chunk * gathered_cos_cam) + \
                (_rotate_half(spatial_chunk, inverse) * gathered_sin_cam)
            rotated_cam = _apply_tiled_projmat(cam_chunk, matrix)
            return torch.cat((rotated_cam, rotated_spatial), dim=-1)
        else:
            indices = (positions[..., 0] * W + positions[..., 1]).long()
            flat_indices = indices.view(-1)
            gathered_sin = sin[flat_indices].view(B, 1, N, C_head)
            gathered_cos = cos[flat_indices].view(B, 1, N, C_head)            
            return (tokens * gathered_cos) + (_rotate_half(tokens, inverse) * gathered_sin)



def _apply_tiled_projmat(
    feats: torch.Tensor,  # (batch, num_heads, seqlen, feat_dim)
    matrix: torch.Tensor,  # (batch, cameras, D, D)
) -> torch.Tensor:
    """Apply projection matrix to features."""
    # - seqlen => (cameras, patches_x * patches_y)
    # - feat_dim => (feat_dim // 4, 4)
    (batch, num_heads, seqlen, feat_dim) = feats.shape
    cameras = matrix.shape[1]
    assert seqlen > cameras and seqlen % cameras == 0
    D = matrix.shape[-1]
    assert matrix.shape == (batch, cameras, D, D)
    assert feat_dim % D == 0

    # Autocasted
    return torch.einsum(
        "bcij,bncpkj->bncpki",
        matrix,
        feats.reshape((batch, num_heads, cameras, -1, feat_dim // D, D)),
    ).reshape(feats.shape)

