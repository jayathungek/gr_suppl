from functools import partial

import torch
import torch.nn as nn

from affectembed.utils import trunc_normal_
from affectembed.models.common import (
    ARTransformer,
    CrossAttentionPredictor,
    Mlp,
    TubeletMasker
)


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed3d(nn.Module):
    def __init__(
        self,
        tubelet_size,
        temporal_stride=4,
        spatial_stride=16,
        in_chans=3,
        embed_dim=768,
    ):
        super().__init__()
        num_patches = (tubelet_size[0] // temporal_stride) * (tubelet_size[1] // spatial_stride) * (tubelet_size[2] // spatial_stride)
        self.num_patches = num_patches
        self.proj = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=(temporal_stride, spatial_stride, spatial_stride), 
            stride=(temporal_stride, spatial_stride, spatial_stride)
        )

    def forward(self, x):  # x: (B, C, T, H, W)
        x = self.proj(x)  # -> (B, D, T', H', W')
        x = x.flatten(2).transpose(1, 2)  # -> (B, N, D)
        return x


class VisionTransformer(nn.Module):
    """ Vision Transformer

    A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`  -
        https://arxiv.org/abs/2010.11929
    """
    def __init__(self, num_patches, num_classes=1000, embed_dim=768, depth=12,
                    num_heads=12, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                    drop_rate=0., attn_drop_rate=0., drop_path_rate=0., norm_layer=None):
        """
        Args:
            img_size (int, tuple): input image size
            patch_size (int, tuple): patch size
            in_chans (int): number of input channels
            num_classes (int): number of classes for classification head
            embed_dim (int): embedding dimension
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            qk_scale (float): override default qk scale of head_dim ** -0.5 if set
            representation_size (Optional[int]): enable and set representation layer (pre-logits) to this value if set
            drop_rate (float): dropout rate
            attn_drop_rate (float): attention dropout rate
            drop_path_rate (float): stochastic depth rate
            hybrid_backbone (nn.Module): CNN backbone to use in-place of PatchEmbed module
            norm_layer: (nn.Module): normalization layer
        """
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)


        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)


        # Classifier head
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


    def forward_features(self, x):
        x = self.pos_drop(x)
        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        return x


class EmoVAETranformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        frames = config["video"]["frames"]
        size = config["video"]["size"]
        embed_dim = config["model"]["embed_dim"]
        spatial_stride = config["video"]["spatial_stride"]
        temporal_stride = config["video"]["temporal_stride"]
        masking_pct = config["training"]["masking_pct"]
        video_size = [frames, size, size]
        self.patch_embed = PatchEmbed3d(
            video_size,
            embed_dim=embed_dim,
            temporal_stride=temporal_stride,
            spatial_stride=spatial_stride
        )
        num_patches = self.patch_embed.num_patches
        self.masker = TubeletMasker(masking_pct)

        self.vit_model = VisionTransformer(num_patches, embed_dim=embed_dim)
        self.ar_model = ARTransformer(embed_dim=embed_dim)
        # self.predictor = CrossAttentionPredictor(embed_dim=embed_dim)
        self.predictor = nn.TransformerDecoderLayer(
            d_model=embed_dim, nhead=8, dim_feedforward=2048, batch_first=True
        )

        self.mask_query_embed = nn.Parameter(torch.randn(1, 1, embed_dim))
            
    def forward(self, frames):
        B = frames.shape[0]
        tubelets = self.patch_embed(frames)
        pos_embed = self.vit_model.pos_embed.expand(B, -1, -1)[:, 1:, :]
        cls_token = self.vit_model.cls_token.expand(B, -1, -1) 
        cls_pos = self.vit_model.pos_embed[:, :1, :]           
        visible_tokens, masked_tokens, restore_ids, keep_ids, mask_ids = self.masker(tubelets)

        keep_ids = keep_ids.unsqueeze(-1).expand(-1, -1, pos_embed.size(2))
        visible_pos_embed = torch.gather(
            pos_embed,
            dim=1,
            index=keep_ids
        )

        visible_input = visible_tokens + visible_pos_embed
        visible_input = torch.cat([cls_token + cls_pos, visible_input], dim=1)

        visible_latents_full = self.vit_model.forward_features(visible_input) # B, N, D
        visible_latents = visible_latents_full[:, 1:]
        context = self.ar_model(visible_latents)

        _, M = mask_ids.shape
        masked_pos_embed = torch.gather(
            pos_embed,
            dim=1,
            index=mask_ids.unsqueeze(-1).expand(-1, -1, pos_embed.size(2))
        )
        mask_queries = self.mask_query_embed.expand(B, M, -1) + masked_pos_embed
        # predicted_latents = self.predictor(masked_queries, visible_latents)
        predicted_latents = self.predictor(
            tgt=mask_queries,
            memory=context
        )  # [B, M, D]

        with torch.no_grad():
            full_input = tubelets + pos_embed
            full_input = torch.cat([cls_token + cls_pos, full_input], dim=1)
            full_latents = self.vit_model.forward_features(full_input)
            all_latents = full_latents[:, 1:, :]
            video_embedding = full_latents[:, 0, :] # video cls token
            # video_embedding = all_latents.mean(dim=1) # video cls token
        
        mask_ids_exp = mask_ids.unsqueeze(-1).expand(-1, -1, all_latents.size(-1))
        target_latents = torch.gather(
            all_latents,
            dim=1,
            index=mask_ids_exp
        )
        return predicted_latents, target_latents, video_embedding

        