from contextlib import nullcontext

import torch
from torch import nn
from easydict import EasyDict as edict
from einops.layers.torch import Rearrange
from einops import rearrange
from gsplat import rasterization
import torch.nn.functional as F
import os
import time
from model.transformer import TransformerBlock
from model.utils import (
    compute_rays, 
    compute_plucmap,
)
import numpy as np
from sh_cuda.mvp_cuda import spherical_harmonics_opacity
from model.norm_rope import NormalizedRotaryPositionEmbedding2D, PositionGetter


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag

def _init_weights(module):
    if isinstance(module, nn.Linear):
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.RMSNorm, nn.LayerNorm)):
        module.reset_parameters()
    elif isinstance(module, nn.Embedding):
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)


class GaussianRenderer(torch.autograd.Function):
    CHUNK_SIZE = 1
    
    @staticmethod
    def render(xyz, feature, scale, rotation, opacity, test_c2w, test_intr, 
               W, H, sh_degree, near_plane, far_plane, sh_degree_opacity):
        batch_dims = xyz.shape[:-2]
        N = xyz.shape[-2]
        C = test_c2w.shape[-3]
        K = (sh_degree + 1) ** 2
        K_opacity = (sh_degree_opacity + 1) ** 2
        
        # dim check
        assert (xyz.shape == batch_dims + (N, 3)), xyz.shape
        assert (feature.shape == batch_dims + (N, K, 3)), feature.shape
        assert (scale.shape == batch_dims + (N, 3)), scale.shape
        assert (rotation.shape == batch_dims + (N, 4)), rotation.shape
        assert (opacity.shape == batch_dims + (N, K_opacity, 1)), opacity.shape
        assert (test_c2w.shape == batch_dims + (C, 4, 4)), test_c2w.shape
        assert (test_intr.shape == batch_dims + (C, 4))
        
        scale = scale.exp()
        rotation = F.normalize(rotation, p=2, dim=-1) # Not necessary, normalized in gsplat
        batch_dims = xyz.shape[:-2]
        C = test_c2w.shape[-3]
        
        test_w2c = test_c2w.float().inverse() # (..., C, 4, 4)
        
        test_intr_i = torch.zeros(batch_dims + (C, 3, 3), device=test_w2c.device, dtype=test_w2c.dtype)
        test_intr_i[..., 0, 0] = test_intr[..., 0]
        test_intr_i[..., 1, 1] = test_intr[..., 1]
        test_intr_i[..., 0, 2] = test_intr[..., 2]
        test_intr_i[..., 1, 2] = test_intr[..., 3]
        test_intr_i[..., 2, 2] = 1.0 # (..., C, 3, 3)
        
        bg_color = torch.ones(batch_dims + (C, 3), device=test_intr.device, dtype=test_intr.dtype)
        
        rendering, _, _ = rasterization(xyz, rotation, scale, opacity, feature,
                                        test_w2c, test_intr_i, W, H, sh_degree=sh_degree, 
                                        sh_degree_opacity=sh_degree_opacity,
                                        near_plane=near_plane, far_plane=far_plane,
                                        packed=False,
                                        absgrad=False,
                                        sparse_grad=False,                                        
                                        render_mode="RGB",
                                        backgrounds=bg_color,
                                        rasterize_mode='classic') # (..., C, H, W, 3) 
        return rendering # (..., C, H, W, 3)

    @staticmethod
    def forward(ctx, xyz, feature, scale, rotation, opacity, test_c2ws, test_intr,
                W, H, sh_degree, near_plane, far_plane, sh_degree_opacity):
        ctx.save_for_backward(xyz, feature, scale, rotation, opacity, test_c2ws, test_intr)
        ctx.W = W
        ctx.H = H
        ctx.sh_degree = sh_degree
        ctx.near_plane = near_plane
        ctx.far_plane = far_plane
        ctx.sh_degree_opacity = sh_degree_opacity # [2026-01-19 / Hyeongbhin] 
        
        chunk_size = GaussianRenderer.CHUNK_SIZE
        
        with torch.no_grad():
            B, V, _ = test_intr.shape
            renderings = torch.zeros(B, V, H, W, 3).to(xyz.device)
            for ib in range(B):
                for iv in range(0, V, chunk_size):
                    iv_end = min(iv + chunk_size, V)
                    renderings[ib, iv:iv_end] = GaussianRenderer.render(xyz[ib], feature[ib], scale[ib], rotation[ib],
                                                             opacity[ib],
                                                             test_c2ws[ib, iv:iv_end], test_intr[ib, iv:iv_end], W, H, sh_degree, near_plane, far_plane,
                                                             sh_degree_opacity)
        renderings = renderings.requires_grad_()
        return renderings

    @staticmethod
    def backward(ctx, grad_output):
        xyz, feature, scale, rotation, opacity, test_c2ws, test_intr = ctx.saved_tensors
        xyz = xyz.detach().requires_grad_()
        feature = feature.detach().requires_grad_()
        scale = scale.detach().requires_grad_()
        rotation = rotation.detach().requires_grad_()
        opacity = opacity.detach().requires_grad_()
        W = ctx.W
        H = ctx.H
        sh_degree = ctx.sh_degree
        near_plane = ctx.near_plane
        far_plane = ctx.far_plane
        sh_degree_opacity = ctx.sh_degree_opacity
        
        chunk_size = GaussianRenderer.CHUNK_SIZE
        
        with torch.enable_grad():
            B, V, _ = test_intr.shape
            for ib in range(B):
                for iv in range(0, V, chunk_size):
                    iv_end = min(iv + chunk_size, V)
                    renderings = GaussianRenderer.render(xyz[ib], feature[ib], scale[ib], rotation[ib], 
                                                        opacity[ib],
                                                        test_c2ws[ib, iv:iv_end], test_intr[ib, iv:iv_end], W, H, sh_degree, near_plane, far_plane, 
                                                        sh_degree_opacity)
                    renderings.backward(grad_output[ib, iv:iv_end])

        return xyz.grad, feature.grad, scale.grad, rotation.grad, opacity.grad, None, None, None, None, None, None, None, None


class UMVPModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.compile_network = config.get("compile", False)
        self.check_time = config.get("check_time", False)
        self.dim1 = config.model.dim1
        self.dim2 = config.model.dim2
        self.dim3 = config.model.dim3
        self.pose_keys = ["ray_o", "ray_d", "o_cross_d"]
        self.posed_image_keys = self.pose_keys + ["normalized_image"]
        self.color_dim = 3 * (self.config.model.gaussians.sh_degree + 1) ** 2
        self.opacity_dim = 1 * (self.config.model.gaussians.opacity_degree + 1) ** 2        
        self._init_tokenizers()
        GaussianRenderer.CHUNK_SIZE = self.config.training.get("chunk_size", 1)

        self.rope = NormalizedRotaryPositionEmbedding2D(
            head_dim=config.model.head_dim,
        )
        self.pos_getter = PositionGetter()

        self.stage1 = [
            TransformerBlock(
                config.model.dim1, False, # bias
                config.model.head_dim, config.model.inter_multi,
                config.model.qk_norm, rope=self.rope)
            for _ in range(config.model.stage1_nlayer)
        ]
        self.stage1 = nn.ModuleList(self.stage1)
        self.stage2 = [
            TransformerBlock(
                config.model.dim2, False, # bias
                config.model.head_dim, config.model.inter_multi,
                config.model.qk_norm, rope=self.rope)
            for _ in range(config.model.stage2_nlayer)
        ]
        self.stage2 = nn.ModuleList(self.stage2)

        self.stage3 = [
            TransformerBlock(
                config.model.dim3, False, # bias
                config.model.head_dim, config.model.inter_multi,
                config.model.qk_norm, rope=self.rope)
            for _ in range(config.model.stage3_nlayer)
        ]
        self.stage3 = nn.ModuleList(self.stage3)

        self.stage2_dec = [
            TransformerBlock(
                config.model.dim2+256, False, # bias
                config.model.head_dim, config.model.inter_multi,
                config.model.qk_norm, rope=self.rope)
            for _ in range(config.model.stage2_dec_nlayer)
        ]
        self.stage2_dec = nn.ModuleList(self.stage2_dec)

        self.stage1_dec = [
            TransformerBlock(
                config.model.dim1+256, False, # bias
                config.model.head_dim, config.model.inter_multi,
                config.model.qk_norm, rope=self.rope)
            for _ in range(config.model.stage1_dec_nlayer)
        ]
        self.stage1_dec = nn.ModuleList(self.stage1_dec)
        

        self.patch_size = config.model.patch_size
        self.num_register_tokens = config.model.num_register_tokens
        self.group_size = config.model.group_size

        self.register_token_init = nn.Parameter(torch.randn(1, 1, self.num_register_tokens, config.model.dim1))
        

        self.enc_down_block1 = nn.Sequential(
            nn.Conv2d(self.dim1, self.dim2, kernel_size=2, stride=2, padding=0, groups=self.dim1, bias=True),
        )
        self.enc_down_block2 = nn.Sequential(
            nn.Conv2d(self.dim2, self.dim3, kernel_size=2, stride=2, padding=0, groups=self.dim2, bias=True),
        )
        self.enc_reg_proj1 = nn.Linear(self.dim1, self.dim2)
        self.enc_reg_proj1.apply(_init_weights)        
        self.enc_reg_proj2 = nn.Linear(self.dim2, self.dim3)
        self.enc_reg_proj2.apply(_init_weights)        

        self.dec_up_block1 = nn.Sequential(
            nn.ConvTranspose2d(self.dim3, self.dim3, kernel_size=2, stride=2, padding=0, bias=True),
        )
        self.dec_up_block2 = nn.Sequential(
            nn.ConvTranspose2d(self.dim2 + 256, self.dim2 + 256, kernel_size=2, stride=2, padding=0, bias=True),
        )        

        self.dec_fuse_block1 = DPTSkipFusionLN(
            decoder_channels=self.dim3,
            skip_channels=self.dim2,
            out_channels=self.dim2 + 256,
        )

        self.dec_fuse_block2 = DPTSkipFusionLN(
            decoder_channels=self.dim2 + 256,
            skip_channels=self.dim1,
            out_channels=self.dim1 + 256,
        )

        self.apply(_init_weights)
        nn.init.normal_(self.register_token_init, mean=0.0, std=0.02)

        # checkpoints saved before the module renames still load (any nesting:
        # EMA copy, DDP "module." prefix, training resume)
        self.register_load_state_dict_pre_hook(_rename_legacy_keys)

        self._perm_cache = {}

        from model.loss import LossComputer
        self.loss_computer = LossComputer(config)

    def train(self, mode=True):
        """Override the train method to keep the loss computer in eval mode"""
        super().train(mode)
        self.loss_computer.eval()
        return self

    def _init_tokenizers(self):
        """Initialize the image and target pose tokenizers, and image token decoder"""
        # Image tokenizer
        self.image_tokenizer = self._create_tokenizer(
            in_channels = self.config.model.in_channels,
            patch_size = self.config.model.patch_size,
            d_model = self.config.model.dim1
        )
    


        self.gaussian_decoder = nn.Sequential(
            nn.LayerNorm(self.dim1+256, bias=False),
            nn.Linear(
                self.dim1 + 256, 
                (self.config.model.patch_size ** 2) * \
                    (3 + self.color_dim + 3 + 4 + self.opacity_dim), #256-> 1936 
                    #decoder1, decoder2
                bias=False))

    def _create_tokenizer(self, in_channels, patch_size, d_model):
        """Helper function to create a tokenizer with given config"""
        tokenizer = nn.Sequential(
            Rearrange(
                "b v c (hh ph) (ww pw) -> b (v hh ww) (ph pw c)",
                ph=patch_size, pw=patch_size),
            nn.Linear(
                in_channels * (patch_size**2), d_model, bias=False),
            nn.LayerNorm(d_model, bias=False))

        return tokenizer

    def render_one(self, xyz, feature, scale, rotation, opacity, test_c2w, test_intr, 
               W, H, sh_degree, near_plane, far_plane, sh_degree_opacity):
        scale = scale.exp()
        rotation = F.normalize(rotation, p=2, dim=-1)
        test_w2c = test_c2w.float().inverse().unsqueeze(0) # (1, 4, 4)
        
        test_intr_i = torch.zeros(3, 3).to(test_intr.device)
        test_intr_i[0, 0] = test_intr[0]
        test_intr_i[1, 1] = test_intr[1]
        test_intr_i[0, 2] = test_intr[2]
        test_intr_i[1, 2] = test_intr[3]
        test_intr_i[2, 2] = 1
        test_intr_i = test_intr_i.unsqueeze(0) # (1, 3, 3)
        rendering, _, _ = rasterization(xyz, rotation, scale, opacity, feature,
                                        test_w2c, test_intr_i, W, H, sh_degree=sh_degree, 
                                        sh_degree_opacity=sh_degree_opacity,
                                        near_plane=near_plane, far_plane=far_plane,
                                        packed=False,
                                        absgrad=False,
                                        sparse_grad=False,                                        
                                        render_mode="RGB",
                                        backgrounds=torch.ones(1, 3).to(test_intr.device),
                                        rasterize_mode='classic') # (1, H, W, 3) 
        return rendering # (1, H, W, 3)
    
    def forward(
        self,
        input_data_dict,
        target_data_dict,
        eval_mode=False,
    ):
        if self.check_time:
            torch.cuda.synchronize()
            tic = time.time()
        args = (input_data_dict["image"], input_data_dict["fxfycxcy"], input_data_dict["c2w"])
        if self.compile_network and _use_compiled_network():
            gaussians = self._compiled_predict_gaussians(*args)
        else:
            gaussians = self.predict_gaussians(*args)
        if self.check_time:
            # network only: forward start to just before rasterization
            torch.cuda.synchronize()
            print("time: ", time.time() - tic)
        return self._render_and_loss(gaussians, input_data_dict, target_data_dict, eval_mode)

    def _compiled_predict_gaussians(self, *args):
        """predict_gaussians as one full-graph torch.compile graph, the same
        treatment the MVP baseline gets (compiles once per input shape)."""
        fn = self.__dict__.get("_compiled_fn")
        if fn is None:
            # keep eager's bf16 rounding points inside fused kernels
            torch._inductor.config.emulate_precision_casts = True
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            fn = torch.compile(self.predict_gaussians, fullgraph=True, dynamic=False)
            self.__dict__["_compiled_fn"] = fn
        # build_perm reads values on the host: build it before entering the graph
        image = args[0]
        self._stage3_perm(image.shape[1], image.device)
        # inputs are slices of the batch whose strides depend on the number of target
        # views (.contiguous() keeps them: batch size 1); fresh copies with standard
        # strides keep one compiled graph for every scene
        return fn(*(a.clone(memory_format=torch.contiguous_format) for a in args))

    def predict_gaussians(self, image, i_fxfycxcy, i_c2w):
        """The network: input views -> Gaussian parameters."""
        # Do not autocast during the data processing stage
        with torch.autocast(device_type="cuda", enabled=False), torch.no_grad():
            b, v, _, h, w = image.size()

            ray_o, ray_d = compute_plucmap(i_fxfycxcy, i_c2w, h, w)
            o_cross_d = torch.cross(ray_o, ray_d, dim=2)
            i_normalized_image = image * 2.0 - 1.0
            i_raymap_images = torch.concat([ray_o, ray_d, o_cross_d, i_normalized_image], dim=2)

            Ks = torch.eye(3, dtype=i_c2w.dtype, device=i_c2w.device).unsqueeze(0).unsqueeze(0)
            Ks = Ks.repeat(b, v, 1, 1).clone() 
            # normalize intrinsics
            Ks[:, :, 0, 0] = i_fxfycxcy[:, :, 0] / w
            Ks[:, :, 1, 1] = i_fxfycxcy[:, :, 1] / h
            Ks[:, :, 0, 2] = (i_fxfycxcy[:, :, 2] / w) - 0.5
            Ks[:, :, 1, 2] = (i_fxfycxcy[:, :, 3] / h) - 0.5
            Ks[:, :, 2, 2] = 1.0
            i_w2c = torch.inverse(i_c2w)
        
        # RoPE grid extents, max(position) + 1 per axis. Register tokens sit at
        # (0, 0) and shift the patch grid by +1, so the "_rg" grids are one larger.
        hh1, ww1 = h // self.patch_size, w // self.patch_size
        hh2, ww2 = hh1 // 2, ww1 // 2
        hh3, ww3 = hh2 // 2, ww2 // 2
        rg = 1 if self.num_register_tokens > 0 else 0
        hw1_og, hw2_og = (hh1, ww1), (hh2, ww2)
        hw1_rg, hw2_rg, hw3_rg = (hh1 + rg, ww1 + rg), (hh2 + rg, ww2 + rg), (hh3 + rg, ww3 + rg)

        pos_emb1_og = self.pos_getter(b*v, h//self.patch_size, w//self.patch_size, device=i_c2w.device)
        pos_emb2_og = self.pos_getter(b*v, h//(self.patch_size*2), w//(self.patch_size*2), device=i_c2w.device)
        pos_emb3_og = self.pos_getter(b*v, h//(self.patch_size*4), w//(self.patch_size*4), device=i_c2w.device)
        if self.num_register_tokens > 0:
            pos_emb1 = pos_emb1_og + 1
            pos_emb2 = pos_emb2_og + 1
            pos_emb3 = pos_emb3_og + 1
            special_pos = torch.zeros(b*v, self.num_register_tokens, 2, device=pos_emb1.device, dtype=pos_emb1.dtype)
            pos_emb1_rg = torch.cat([special_pos, pos_emb1], dim=1)
            pos_emb2_rg = torch.cat([special_pos, pos_emb2], dim=1)
            pos_emb3_rg = torch.cat([special_pos, pos_emb3], dim=1)
        info_stage2 = camera_info(
            v,
            rearrange(
                i_w2c, "b (g v) ... -> (b g) v ...",
                g=v // self.group_size, v=self.group_size),
            rearrange(
                Ks, "b (g v) ... -> (b g) v ...",
                g=v // self.group_size, v=self.group_size),
        )
        info_stage3 = camera_info(
            v,
            rearrange(
                i_w2c, "b (g v) ... -> (b g) v ...",
                g=v // (self.group_size * 4), v=self.group_size * 4),
            rearrange(
                Ks, "b (g v) ... -> (b g) v ...",
                g=v // (self.group_size * 4), v=self.group_size * 4),
        )
        register_tokens = self.register_token_init.repeat(b, v, 1, 1)
        x = self.image_tokenizer(i_raymap_images)
        x = rearrange(x, "b (v l) d -> b v l d", v=v)
        x = torch.cat([register_tokens, x], dim=2)  # Add register tokens
        x = rearrange(x, "b v l d -> (b v) l d")
        x = self.run_stage1(x, True, None, pos_emb=pos_emb1_rg, hw=hw1_rg)
        r_tokens1, i_tokens_e1_prev = x[:, :self.num_register_tokens], x[:, self.num_register_tokens:]
        r_tokens1 = self.enc_reg_proj1(r_tokens1)
        i_tokens_e1_ = rearrange(
            i_tokens_e1_prev, "b (hh ww) d -> b d hh ww",
            hh=hh1, ww=ww1)
        i_tokens_e1 = self.enc_down_block1(i_tokens_e1_)
        i_tokens_e1 = rearrange(
            i_tokens_e1, "b d hh ww -> b (hh ww) d",
            hh=hh1//2, ww=ww1//2)
        x = torch.cat([r_tokens1, i_tokens_e1], dim=1)
        x = self.run_stage2(x, True, info_stage2, pos_emb=pos_emb2_rg, hw=hw2_rg)
        r_tokens2, i_tokens_e2_prev = x[:, :self.num_register_tokens], x[:, self.num_register_tokens:]
        r_tokens2 = self.enc_reg_proj2(r_tokens2)
        i_tokens_e2_ = rearrange(
            i_tokens_e2_prev, "b (hh ww) d -> b d hh ww",
            hh=hh2, ww=ww2)
        i_tokens_e2 = self.enc_down_block2(i_tokens_e2_)
        i_tokens_e2 = rearrange(
            i_tokens_e2, "b d hh ww -> b (hh ww) d",
            hh=hh2//2, ww=ww2//2)
        x = torch.cat([r_tokens2, i_tokens_e2], dim=1)
        x = rearrange(x, "(b g v) l d -> (b g) (v l) d", g=v//(self.group_size*4), v=self.group_size*4)
        x = self.run_stage3(x, info_stage3, pos_emb=pos_emb3_rg, hw=hw3_rg)

        _, i_tokens3_prev = x[:, :self.num_register_tokens], x[:, self.num_register_tokens:]
        i_tokens_b = rearrange(
            i_tokens3_prev, "b (hh ww) d -> b d hh ww",
            hh=hh2//2, ww=ww2//2
        )
        i_tokens_b = self.dec_up_block1(i_tokens_b) # hh3 -> hh2, ww3 -> ww2
        i_tokens_b = self.dec_fuse_block1(i_tokens_b, i_tokens_e2_)
        i_tokens_b = rearrange(i_tokens_b, "b d hh ww -> b (hh ww) d", hh=hh2, ww=ww2)
        i_tokens_b = rearrange(i_tokens_b, "(b g v) l d -> (b g) (v l) d", g=v//self.group_size, v=self.group_size)
        i_tokens2_dec = self.run_stage2(i_tokens_b, False, info_stage2, pos_emb=pos_emb2_og, hw=hw2_og)
        i_tokens2_dec = rearrange(i_tokens2_dec, "b (hh ww) d -> b d hh ww", hh=hh2, ww=ww2)
        i_tokens2_dec = self.dec_up_block2(i_tokens2_dec) # hh2 -> hh1, ww2 -> ww1
        i_tokens2_dec = self.dec_fuse_block2(i_tokens2_dec, i_tokens_e1_)
        i_tokens2_dec = rearrange(i_tokens2_dec, "b d hh ww -> b (hh ww) d", hh=hh1, ww=ww1)
        i_tokens1_dec = self.run_stage1(i_tokens2_dec, False, None, pos_emb=pos_emb1_og, hw=hw1_og)

        output_tokens = rearrange(i_tokens1_dec, "(b v) l d -> b (v l) d", v=v)
        gaussians = self.gaussian_decoder(output_tokens)
        gaussians = rearrange(
            gaussians, "b (v hh ww) (ph pw d) -> b (v hh ph ww pw) d", v=v, 
            hh=h // self.config.model.patch_size, 
            ww=w // self.config.model.patch_size, 
            ph=self.config.model.patch_size, 
            pw=self.config.model.patch_size)
        xyz, feature, scale, rotation, opacity = torch.split(gaussians, [3, self.color_dim, 3, 4, self.opacity_dim], dim=-1)

        xyz = xyz.float() # (B, V*H*W, 3)
        feature = feature.float() # (B, V*H*W, 3 * (sh_degree + 1) ** 2)
        scale = scale.float() # (B, V*H*W, 3)
        rotation = rotation.float() # (B, V*H*W, 4)
        opacity = opacity.float() # (B, V*H*W, 1 * (opacity_degree + 1) ** 2)
        with torch.autocast(device_type="cuda", enabled=False):
            rayo_gs, rayd_gs = compute_rays(
                i_fxfycxcy, i_c2w, h, w) 
            scale = (scale + self.config.model.gaussians.scale_bias).clamp(max = self.config.model.gaussians.scale_max) 
            # opacity bias only for the sh0 component
            opacity[..., 0] = opacity[..., 0] + self.config.model.gaussians.opacity_bias
            feature = rearrange(feature, "b n (c d) -> b n d c", c=3).contiguous()
            opacity = rearrange(opacity, "b n (c d) -> b n d c", c=1).contiguous()

            dist = xyz.mean(dim=-1, keepdim=True).sigmoid() * self.config.model.gaussians.max_dist # (B, V*H*W, 1)
            xyz = dist * rayd_gs + rayo_gs

        gaussians = {
            "xyz": xyz,
            "feature": feature,
            "scale": scale,
            "rotation": rotation,
            "opacity": opacity,
        }
        return gaussians

    def _render_and_loss(self, gaussians, input_data_dict, target_data_dict, eval_mode):
        h, w = input_data_dict["image"].shape[-2:]
        t_c2w = target_data_dict["c2w"]
        t_fxfycxcy = target_data_dict["fxfycxcy"]
        xyz, opacity = gaussians["xyz"], gaussians["opacity"]

        with torch.autocast(device_type="cuda", enabled=False):
            # Rasterization
            renderings = GaussianRenderer.apply(
                gaussians["xyz"], gaussians["feature"], gaussians["scale"], 
                gaussians["rotation"], gaussians["opacity"], 
                t_c2w, t_fxfycxcy, w, h,
                self.config.model.gaussians.sh_degree,
                self.config.model.gaussians.near_plane,
                self.config.model.gaussians.far_plane,
                self.config.model.gaussians.opacity_degree
            ) # (B, V, H, W, 3)

        renderings = renderings.permute(0, 1, 4, 2, 3).contiguous() # (B, V, 3, H, W)

        if eval_mode:
            result = edict(
                input=input_data_dict,
                target=target_data_dict,
                render=renderings,
            )
            return result

        loss_metrics = self.loss_computer(
            renderings,
            target_data_dict["image"],
        )

        with torch.autocast(device_type="cuda", enabled=False):

            rand_dirs = torch.randn_like(xyz, requires_grad=False)
            opacity_random = spherical_harmonics_opacity(
                self.config.model.gaussians.opacity_degree,
                rand_dirs, opacity).mean()

        loss_metrics["opacity_loss"] = opacity_random * 0.0005
        loss_metrics["loss"] = loss_metrics["loss"] + loss_metrics["opacity_loss"]

        result = edict(
            input=input_data_dict,
            target=target_data_dict,
            loss_metrics=loss_metrics,
            render=renderings,
            )

        return result


    def _ckpt(self, block, *args):
        """Activation checkpointing while training; a plain call otherwise."""
        if self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(block, *args, use_reentrant=False)
        return block(*args)

    def run_stage1(self, x, enc, info, pos_emb=None, hw=None):
        if enc:        
            for i in range(len(self.stage1)):
                x=self._ckpt(self.stage1[i], x, False, False, info, pos_emb, hw)    
        else:
            for i in range(len(self.stage1_dec)):
                x=self._ckpt(self.stage1_dec[i], x, False, True, info, pos_emb, hw)
                
        return x
    
    def run_stage2(self, x, enc, info, pos_emb=None, hw=None):
        if enc:
            for i in range(len(self.stage2)):
                x = self._ckpt(self.stage2[i], x, False, False, info, pos_emb, hw)
            return x
        else:
            g = self.group_size
            v = info["num_input_views"]
            pos_emb = rearrange(
                    pos_emb, "(b g v) l ... -> (b g) (v l) ...", g=v//g, v=g)
            for i in range(len(self.stage2_dec)):
                x = self._ckpt(self.stage2_dec[i], x, True, True, info, pos_emb, hw)
            return rearrange(x, "(b g) (v l) d -> (b g v) l d", g=v//g, v=g)

    def _stage3_perm(self, v, device):
        g = self.group_size * 4
        key = (v, g, str(device))
        if key not in self._perm_cache:
            self._perm_cache[key] = build_perm(v, g).to(device)
        return self._perm_cache[key]

    def run_stage3(self, x, info, pos_emb=None, hw=None):
        g = self.group_size * 4
        v = info["num_input_views"]
        perm = self._stage3_perm(v, x.device)
        for i in range(len(self.stage3)):
            if i <= 3:
                x = rearrange(
                    x, "(b g) (v l) d -> (b g v) l d", g=v//g, v=g)                
                x = self._ckpt(self.stage3[i], x, False, False, info, pos_emb, hw)
                x = rearrange(
                    x, "(b g v) l d -> (b g) (v l) d", g=v//g, v=g)
            else:
                if i in [4, 6]:
                    pos_emb = rearrange(
                        pos_emb, "(b g v) l ... -> (b g) (v l) ...", g=v//g, v=g)
                    x= self._ckpt(self.stage3[i], x, True, True, info, pos_emb, hw)
                    pos_emb = rearrange(
                        pos_emb, "(b g) (v l) ... -> (b g v) l ...", g=v//g, v=g)
                elif i in [7, 8]:
                    if i == 7:
                        pos_emb = rearrange(
                            pos_emb, "(b g v) l ... -> b (g v l) ...", g=v//g, v=g)
                        x = rearrange(x, "(b g) (v l) d -> b (g v l) d", g=v//g, v=g)
                        info_glob = camera_info(
                            v,
                            rearrange(info["w2c"], "(b g) v ... -> b (g v) ...", g=v//g, v=g),
                            rearrange(info["Ks"], "(b g) v ... -> b (g v) ...", g=v//g, v=g),
                        )
                    x= self._ckpt(self.stage3[i], x, True, True, info_glob, pos_emb, hw)
                else:
                    if v == 16:
                        info_tmp = info # v//g == 1 when v ==16
                        pos_emb = rearrange(
                                pos_emb, "(b g v) l ... -> (b g) (v l) ...", g=v//g, v=g)
                        x = self._ckpt(self.stage3[i], x, True, True, info_tmp, pos_emb, hw)
                        pos_emb = rearrange(
                            pos_emb, "(b g) (v l) ... -> (b g v) l ...", g=v//g, v=g)                        
                    else:
                        w2c = info["w2c"] # (b g) v 4 4
                        Ks = info["Ks"] # (b g) v 3 3
                        w2c = rearrange(
                            w2c, "(b g) v ... -> b (g v) ...", g=v//g, v=g)
                        Ks = rearrange(
                            Ks, "(b g) v ... -> b (g v) ...", g=v//g, v=g)
                        info_tmp = camera_info(
                            v,
                            rearrange(w2c[:, perm], 
                            "b (g v) ... -> (b g) v ...", g=v//g, v=g), # swap
                            rearrange(Ks[:, perm],
                            "b (g v) ... -> (b g) v ...", g=v//g, v=g), # swap
                        )
                        pos_emb = rearrange(
                                pos_emb, "(b g v) l ... -> (b g) (v l) ...", g=v//g, v=g)
                        x = rearrange(x, "(b g) (v l) d -> b (g v) l d", g=v//g, v=g)
                        x = x[:, perm] # swap
                        x = rearrange(
                            x, "b (g v) l d -> (b g) (v l) d", g=v//g, v=g)
                        x = self._ckpt(self.stage3[i], x, True, True, info_tmp, pos_emb, hw)
                        x = rearrange(x, "(b g) (v l) d -> b (g v) l d", g=v//g, v=g)
                        x = x[:, perm] # swap back
                        x = rearrange(
                            x, "b (g v) l d -> (b g) (v l) d", g=v//g, v=g)
                        pos_emb = rearrange(
                            pos_emb, "(b g) (v l) ... -> (b g v) l ...", g=v//g, v=g)
        return rearrange(x, "b (g v l) d -> (b g v) l d", g=v//g, v=g)        

    def save_input_video(self, input_intr, input_c2ws, gaussian_dict, H, W, save_path, insert_frame_num = 16):
        """
        Interpolate input frames and save rendered video
        input_intr: (V, 4), (fx, fy, cx, cy)
        input_c2ws: (V, 4, 4)
        """
        import cv2
        from model.camera_utils import get_interpolated_poses_many
        import subprocess
        V = input_intr.shape[0]
        device = input_intr.device
        input_intr = input_intr.detach().cpu().float()
        input_c2ws = input_c2ws.detach().cpu().float()

        input_intr_mat = torch.zeros((V, 3, 3))
        input_intr_mat[:, 0, 0] = input_intr[:, 0]
        input_intr_mat[:, 1, 1] = input_intr[:, 1]
        input_intr_mat[:, 0, 2] = input_intr[:, 2]
        input_intr_mat[:, 1, 2] = input_intr[:, 3]
        input_c2ws = torch.cat([input_c2ws, input_c2ws[:1]], dim=0) # wrap around
        input_intr_mat = torch.cat([input_intr_mat, input_intr_mat[:1]], dim=0) # wrap around
        c2ws, intr_mat, _ = get_interpolated_poses_many(input_c2ws[:, :3, :4], input_intr_mat, steps_per_transition = insert_frame_num)
        V = c2ws.shape[0]
        c2ws_mat = torch.eye(4).unsqueeze(0).repeat(V, 1, 1)
        c2ws_mat[:, :3, :4] = c2ws
        intr_fxfycxcy = torch.zeros(V, 4)
        intr_fxfycxcy[:, 0] = intr_mat[:, 0, 0]
        intr_fxfycxcy[:, 1] = intr_mat[:, 1, 1]
        intr_fxfycxcy[:, 2] = intr_mat[:, 0, 2]
        intr_fxfycxcy[:, 3] = intr_mat[:, 1, 2]
        c2ws_mat = c2ws_mat.to(device)
        intr_fxfycxcy = intr_fxfycxcy.to(device)

        xyz = gaussian_dict["xyz"].detach().float().to(device) # (N, 3)
        feature = gaussian_dict["feature"].detach().float().to(device) # (N, (sh_degree+1)**2, 3)
        scale = gaussian_dict["scale"].detach().float().to(device) # (N, 3)
        rotation = gaussian_dict["rotation"].detach().float().to(device) # (N, 4)
        opacity = gaussian_dict["opacity"].detach().float().to(device)

        renderings = []
        with torch.autocast(enabled=False, device_type="cuda"):
            for i_v in range(V):
                rendering = self.render_one(xyz, feature, scale, rotation, opacity, 
                                            c2ws_mat[i_v], intr_fxfycxcy[i_v], W, H, 
                                            self.config.model.gaussians.sh_degree, 
                                            self.config.model.gaussians.near_plane, 
                                            self.config.model.gaussians.far_plane,
                                            self.config.model.gaussians.opacity_degree)
                rendering = rendering.squeeze(0).clamp(0, 1).cpu().numpy() # (H, W, 3)
                rendering = (rendering * 255).astype(np.uint8)
                rendering = cv2.cvtColor(rendering, cv2.COLOR_RGB2BGR)
                renderings.append(rendering)
        tmp_save_path = save_path.replace(".mp4", "_tmp.mp4")
        video_writer = cv2.VideoWriter(tmp_save_path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (W, H))
        for r in renderings:
            video_writer.write(r)
        video_writer.release()
        subprocess.run(f"ffmpeg -y -i {tmp_save_path} -vcodec libx264 -f mp4 {save_path} -loglevel quiet", shell=True) 
        os.remove(tmp_save_path)

    @torch.no_grad()
    def load_ckpt(self, load_path):
        if os.path.isdir(load_path):
            ckpt_names = [file_name for file_name in os.listdir(load_path) if file_name.endswith(".pt")]
            ckpt_names = sorted(ckpt_names, key=lambda x: x)
            ckpt_paths = [os.path.join(load_path, ckpt_name) for ckpt_name in ckpt_names]
        else:
            ckpt_paths = [load_path]
        checkpoint = torch.load(ckpt_paths[-1], map_location="cpu", weights_only=True)
        # the frozen VGG of the training loss is saved with the weights; it is rebuilt from
        # its own file when training, so only the network weights are loaded and checked
        state_dict = {k: v for k, v in checkpoint["ema"].items() if not k.startswith("loss_computer.")}
        status = self.load_state_dict(state_dict, strict=False)
        missing = [k for k in status.missing_keys if not k.startswith("loss_computer.")]
        if missing or status.unexpected_keys:
            raise RuntimeError(
                f"Checkpoint {ckpt_paths[-1]} does not match the model: "
                f"missing {missing}, unexpected {status.unexpected_keys}")
        return 0


# Module renames: old checkpoint key prefix -> current one.
LEGACY_KEY_PREFIXES = {
    "enc_merge_block": "enc_down_block",    # depthwise 2x2/s2 downsampling conv
    "enc_resize_block": "enc_reg_proj",     # register-token width projection
    "dec_merge_block": "dec_fuse_block",    # DPT skip fusion
}


def _rename_legacy_keys(module, state_dict, prefix, *args):
    for key in list(state_dict.keys()):
        if not key.startswith(prefix):
            continue
        rest = key[len(prefix):]
        for old, new in LEGACY_KEY_PREFIXES.items():
            if rest.startswith(old):
                state_dict[prefix + new + rest[len(old):]] = state_dict.pop(key)
                break


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)


class ResidualConvUnitLN(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.norm1 = LayerNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.norm2 = LayerNorm2d(channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act(out)
        out = self.conv2(out)
        out = self.norm2(out)
        out = self.act(out)
        return out + x


class DPTSkipFusionLN(nn.Module):
    def __init__(self, decoder_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.decoder_proj = nn.Conv2d(decoder_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.skip_proj = nn.Conv2d(skip_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.skip_rcu = ResidualConvUnitLN(out_channels)
        self.fuse_rcu = ResidualConvUnitLN(out_channels)
        self.out_proj = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, decoder_feat: torch.Tensor, skip_feat: torch.Tensor) -> torch.Tensor:
        decoder_feat = self.decoder_proj(decoder_feat)
        skip_feat = self.skip_proj(skip_feat)
        fused = decoder_feat + self.skip_rcu(skip_feat)
        fused = self.fuse_rcu(fused)
        return self.out_proj(fused)



def _use_compiled_network():
    """Inference (no grad) under bf16 CUDA autocast, the setting the compiled
    graph is built and validated for."""
    return (not torch.is_grad_enabled()
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16)


def camera_info(num_input_views, w2c, Ks):
    return {"num_input_views": num_input_views, "w2c": w2c, "Ks": Ks}


def build_perm(V, group_size):
    assert V % group_size == 0
    perm = torch.arange(V)
    num_groups = V // group_size

    for g in range(num_groups - 1):
        start = g * group_size
        end = start + group_size
        next_start = end

        # indices to swap
        a = [end - 4, end - 3, end - 2, end - 1]                              # last 4 of current group
        b = [next_start, next_start + 1, next_start + 2, next_start + 3]      # first 4 of next group

        # swap all 4 pairs (using temps to avoid overwrite)
        tmp0 = perm[a[0]].item()
        tmp1 = perm[a[1]].item()
        tmp2 = perm[a[2]].item()
        tmp3 = perm[a[3]].item()

        perm[a[0]] = perm[b[0]]
        perm[a[1]] = perm[b[1]]
        perm[a[2]] = perm[b[2]]
        perm[a[3]] = perm[b[3]]

        perm[b[0]] = tmp0
        perm[b[1]] = tmp1
        perm[b[2]] = tmp2
        perm[b[3]] = tmp3

    return perm
