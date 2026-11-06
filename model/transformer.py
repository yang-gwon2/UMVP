import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# src: https://github.com/pytorch/benchmark/blob/main/torchbenchmark/models/llama/model.py#L28
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)

        return output * self.weight.type_as(x)

class MLP(nn.Module):

    def __init__(self, dim, inter_multi=4, bias=False):
        super().__init__()
        intermediate_dim = int(dim * inter_multi)
        self.c_fc = nn.Linear(dim, intermediate_dim, bias=bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(intermediate_dim, dim, bias=bias)

    def forward(self, x, *args):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x

class SelfAttention(nn.Module):
    """
    Self-attention layer
    Reference: https://github.com/facebookresearch/dino/blob/7c446df5b9f45747937fb0d72314eb9f7b66930a/vision_transformer.py#L68-L92
    """

    def __init__(
        self,
        dim,
        head_dim,
        use_qk_norm=True,
        causal=False,
        bias=False,
        rope=None,
    ):
        super().__init__()
        assert dim % head_dim == 0
        self.dim = dim
        self.head_dim = head_dim

        self.to_qkv = nn.Linear(dim, 3 * dim, bias=bias)
        self.c_proj = nn.Linear(dim, dim, bias=bias)
        self.use_qk_norm = use_qk_norm

        if self.use_qk_norm:
            self.q_norm = RMSNorm(head_dim)
            self.k_norm = RMSNorm(head_dim)

        self.causal = causal
        self.rope = rope

    def forward(self, x, prope, xsa, info, pos_emb=None, hw=None):
        """
        x: (b, l, d)
        hw: (H, W) RoPE grid extent of pos_emb (see NormalizedRotaryPositionEmbedding2D)
        """
        qkv = self.to_qkv(x)
        q, k, v = rearrange(qkv, "b l (qkv nh dh) -> qkv b nh l dh", qkv=3, dh=self.head_dim)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if prope:
            P, P_T, P_inv = prope_matrices(info["Ks"], info["w2c"])
            q = self.rope(q, pos_emb, matrix=P_T, hw=hw)
            k = self.rope(k, pos_emb, matrix=P_inv, hw=hw)
            v = self.rope(v, pos_emb, matrix=P_inv, hw=hw)
        else:
            q = self.rope(q, pos_emb, hw=hw)
            k = self.rope(k, pos_emb, hw=hw)

        x = F.scaled_dot_product_attention(
            q, k, v, is_causal=self.causal,
        )
        if xsa:
            Vn = torch.nn.functional.normalize(v, dim=-1)
            x = x - (x * Vn).sum(dim=-1, keepdim=True) * Vn        
        if prope:
            x = self.rope(x, pos_emb, matrix=P, inverse=True, hw=hw)

        x = rearrange(x, "b nh l dh -> b l (nh dh)")

        x = self.c_proj(x)
        return x
    
class TransformerBlock(nn.Module):
    def __init__(self, dim, bias, head_dim, inter_multi, use_qk_norm, rope=None):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim, bias=bias, eps=1e-5)
        self.attn = SelfAttention(
            dim=dim, bias=bias, head_dim=head_dim, 
            use_qk_norm=use_qk_norm, rope=rope
        )

        self.ln2 = nn.LayerNorm(dim, bias=bias, eps=1e-5)
        self.mlp = MLP(dim=dim, bias=bias, inter_multi=inter_multi)

    def forward(self, x, prope, xsa, info, pos_emb=None, hw=None):
        x = x + self.attn(self.ln1(x), prope, xsa, info, pos_emb=pos_emb, hw=hw)
        x = x + self.mlp(self.ln2(x))
        return x
    

def prope_matrices(Ks, w2c):
    """(P, P_T, P_inv) of PRoPE for cameras Ks (..., 3, 3), w2c (..., 4, 4)."""
    P = torch.einsum("...ij,...jk->...ik", _lift_K(Ks), w2c)
    P_T = P.transpose(-1, -2)
    P_inv = torch.einsum(
        "...ij,...jk->...ik",
        _invert_SE3(w2c),
        _lift_K(_invert_K(Ks)),
    )
    return P, P_T, P_inv


@torch.jit.script
def _invert_SE3(transforms: torch.Tensor) -> torch.Tensor:
    """Invert a 4x4 SE(3) matrix."""
    assert transforms.shape[-2:] == (4, 4)
    Rinv = transforms[..., :3, :3].transpose(-1, -2)
    out = torch.zeros_like(transforms)
    out[..., :3, :3] = Rinv
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", Rinv, transforms[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out

@torch.jit.script
def _lift_K(Ks: torch.Tensor) -> torch.Tensor:
    """Lift 3x3 matrices to homogeneous 4x4 matrices."""
    assert Ks.shape[-2:] == (3, 3)
    out = torch.zeros(Ks.shape[:-2] + (4, 4), device=Ks.device)
    out[..., :3, :3] = Ks
    out[..., 3, 3] = 1.0
    return out

@torch.jit.script
def _invert_K(Ks: torch.Tensor) -> torch.Tensor:
    """Invert 3x3 intrinsics matrices. Assumes no skew."""
    assert Ks.shape[-2:] == (3, 3)
    out = torch.zeros_like(Ks)
    out[..., 0, 0] = 1.0 / Ks[..., 0, 0]
    out[..., 1, 1] = 1.0 / Ks[..., 1, 1]
    out[..., 0, 2] = -Ks[..., 0, 2] / Ks[..., 0, 0]
    out[..., 1, 2] = -Ks[..., 1, 2] / Ks[..., 1, 1]
    out[..., 2, 2] = 1.0
    return out
