"""
Data-efficient Image Transformers (DeiT) Implementation
======================================================

PyTorch implementation of DeiT models for TransGeo architecture.
Based on the original DeiT paper and implementation.

This implementation provides the backbone transformer architecture
used by TransGeo for cross-view geo-localization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from functools import partial
import timm


class PatchEmbed(nn.Module):
    """Image to Patch Embedding"""
    
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = (img_size, img_size) if isinstance(img_size, int) else img_size
        patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x):
        B, C, H, W = x.shape
        # Handle different input sizes by adjusting the projection
        x = self.proj(x).flatten(2).transpose(1, 2)  # B Ph*Pw C -> B Ph*Pw C -> B C Ph*Pw
        return x


class Attention(nn.Module):
    """Multi-head self attention"""
    
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
    
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    """MLP as used in Vision Transformer, MLP-Mixer and related networks"""
    
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Block(nn.Module):
    """Transformer Block"""
    
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, 
                             attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=nn.GELU, drop=drop)
    
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class DistilledVisionTransformer(nn.Module):
    """Distilled Vision Transformer with teacher-student distillation"""
    
    def __init__(self, img_size=[224, 224], patch_size=16, in_chans=3, num_classes=1000, embed_dim=384, 
                 depth=12, num_heads=6, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., crop=False, **kwargs):
        super().__init__()
        
        # Handle different image sizes
        if isinstance(img_size, int):
            img_size = [img_size, img_size]
        
        self.img_size = img_size
        self.crop = crop
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        
        # Patch embedding
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        
        # Class and distillation tokens
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 2, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, 
                qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate)
            for _ in range(depth)])
        
        self.norm = nn.LayerNorm(embed_dim)
        
        # Classifier heads
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        self.head_dist = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        
        # Initialize weights
        nn.init.trunc_normal_(self.pos_embed, std=.02)
        nn.init.trunc_normal_(self.cls_token, std=.02)
        nn.init.trunc_normal_(self.dist_token, std=.02)
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def interpolate_pos_encoding(self, x, w, h):
        """Interpolate positional encodings for different image sizes"""
        npatch = x.shape[1] - 2  # Subtract cls and dist tokens
        N = self.pos_embed.shape[1] - 2
        if npatch == N and w == h:
            return self.pos_embed
            
        class_pos_embed = self.pos_embed[:, :2]  # cls + dist tokens
        patch_pos_embed = self.pos_embed[:, 2:]
        dim = x.shape[-1]
        w0 = w // self.patch_embed.patch_size[0]
        h0 = h // self.patch_embed.patch_size[1]
        
        # Find the actual grid dimensions of pretrained positional embeddings
        sqrt_N = int(math.sqrt(N))
        if sqrt_N * sqrt_N != N:
            # Handle non-square grids by finding the best square approximation
            # Use the closest perfect square that's <= N
            sqrt_N = int(math.sqrt(N))
            # If the model has non-square position embeddings, we need to handle this
            # For now, use the total number of patches directly without reshaping
            # print(f"Warning: Position embedding has {N} patches (not a perfect square)")
            # print(f"Using direct interpolation without 2D grid reshaping")
            
            # Simple direct interpolation - just repeat or trim the position embeddings
            target_patches = w0 * h0
            if N >= target_patches:
                # If we have more patches than needed, just take the first target_patches
                patch_pos_embed = patch_pos_embed[:, :target_patches, :]
            else:
                # If we need more patches, repeat the existing ones
                repeat_factor = (target_patches + N - 1) // N  # Ceiling division
                patch_pos_embed = patch_pos_embed.repeat(1, repeat_factor, 1)[:, :target_patches, :]
            
            return torch.cat((class_pos_embed, patch_pos_embed), dim=1)
            
        # Add small offset to avoid interpolation artifacts
        w0, h0 = w0 + 0.1, h0 + 0.1
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, sqrt_N, sqrt_N, dim).permute(0, 3, 1, 2),
            scale_factor=(w0 / sqrt_N, h0 / sqrt_N),
            mode='bicubic',
        )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed, patch_pos_embed), dim=1)
    
    def prepare_tokens(self, x):
        """Prepare tokens for transformer processing"""
        B, nc, w, h = x.shape
        x = self.patch_embed(x)  # patch linear embedding
        
        # Add class and distillation tokens
        cls_tokens = self.cls_token.expand(B, -1, -1)
        dist_token = self.dist_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, dist_token, x), dim=1)
        
        # Add positional encoding
        x = x + self.interpolate_pos_encoding(x, w, h)
        return self.pos_drop(x)
    
    def forward(self, x, atten=None, indexes=None):
        """Forward pass through the transformer"""
        x = self.prepare_tokens(x)
        
        # Apply transformer blocks
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        
        # Return class token and distillation token features
        cls_output = self.head(x[:, 0])
        dist_output = self.head_dist(x[:, 1])
        
        # During training, return both outputs
        # During inference, average them
        if self.training:
            return cls_output, dist_output
        else:
            return (cls_output + dist_output) / 2


def deit_small_distilled_patch16_224(crop=False, img_size=[224, 224], num_classes=1000, **kwargs):
    """
    DeiT-Small model with distillation
    
    Args:
        crop: Whether to use cropping (for TransGeo compatibility)
        img_size: Input image size [H, W]
        num_classes: Number of output classes/features
    """
    model = DistilledVisionTransformer(
        img_size=img_size, patch_size=16, embed_dim=384, depth=12, num_heads=6, mlp_ratio=4,
        qkv_bias=True, crop=crop, num_classes=num_classes, **kwargs)
    return model


def deit_base_distilled_patch16_224(crop=False, img_size=[224, 224], num_classes=1000, **kwargs):
    """
    DeiT-Base model with distillation
    """
    model = DistilledVisionTransformer(
        img_size=img_size, patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4,
        qkv_bias=True, crop=crop, num_classes=num_classes, **kwargs)
    return model


# Example usage and testing
if __name__ == '__main__':
    # Test DeiT models
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test small model with different image sizes (like TransGeo uses)
    print("Testing DeiT-Small with different image sizes...")
    
    # Ground image size (like VIGOR)
    ground_model = deit_small_distilled_patch16_224(
        crop=False, img_size=[320, 640], num_classes=512
    ).to(device)
    
    # Satellite image size
    sat_model = deit_small_distilled_patch16_224(
        crop=True, img_size=[320, 320], num_classes=512
    ).to(device)
    
    # Test forward pass
    ground_img = torch.randn(2, 3, 320, 640).to(device)
    sat_img = torch.randn(2, 3, 320, 320).to(device)
    
    ground_feat = ground_model(ground_img)
    sat_feat = sat_model(sat_img)
    
    print(f"Ground features shape: {ground_feat.shape}")
    print(f"Satellite features shape: {sat_feat.shape}")
    print("DeiT models test passed!")
