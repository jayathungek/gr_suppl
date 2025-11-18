import torch
import torch.nn as nn
from torch.autograd import Function


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.ReLU, drop=0.1):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        # self.fc2 = nn.Linear(hidden_features, hidden_features)
        # self.act2 = act_layer()
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features)
        # self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        # x = self.act2(x)
        # x = self.drop2(x)
        # x = self.fc3(x)
        # x = self.drop2(x)
        return x


class ARTransformer(nn.Module):
    def __init__(self, embed_dim=768, depth=4, heads=8, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    def forward(self, x):
        """
        x: [B, V, D] — visible latents from ViT
        Output: [B, V, D] — contextualized tokens
        """
        B, V, _ = x.shape

        # Causal mask: future tokens are masked out
        # Shape: [V, V], not batched
        mask = torch.triu(torch.ones(V, V, device=x.device), diagonal=1).bool()

        out = self.encoder(x, mask=mask)  # [B, V, D]
        return out


class CrossAttentionPredictor(nn.Module):
    def __init__(self, embed_dim=768, num_heads=8, ffn_dim=2048, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        
    def forward(self, queries, keys_values):
        """
        queries: [B, M, D] - masked queries
        keys_values: [B, V, D] - visible latents
        
        Returns:
          predicted latents: [B, M, D]
        """
        # Cross-attention: query=queries, key=values=keys_values
        attn_output, _ = self.cross_attn(queries, keys_values, keys_values)  # [B, M, D]
        
        # Add & Norm
        x = self.norm1(queries + attn_output)
        
        # FFN
        ffn_out = self.ffn(x)
        
        # Add & Norm
        out = self.norm2(x + ffn_out)
        
        return out


class TubeletMasker:
    def __init__(self, mask_pct):
        super().__init__()
        self.mask_pct = mask_pct
    
    def __call__(self, tubelets):
        if len(tubelets.shape) != 3:
            tubelets = tubelets.reshape(tubelets.shape[0], tubelets.shape[1], -1)
        B, N, D = tubelets.shape
        len_keep = int(N * (1 - self.mask_pct))

        noise = torch.rand(B, N, device=tubelets.device)  # noise for random shuffling
        ids_shuffle = torch.argsort(noise, dim=1)  # ascending noise
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        ids_mask = ids_shuffle[:, len_keep:]

        ids_keep, sort_idx = ids_keep.sort(dim=1)
        ids_mask, sort_idx = ids_mask.sort(dim=1)
        # Gather visible and masked tokens
        visible_tubelets = torch.gather(tubelets, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
        masked_tubelets = torch.gather(tubelets, dim=1, index=ids_mask.unsqueeze(-1).expand(-1, -1, D))

        return visible_tubelets, masked_tubelets, ids_restore, ids_keep, ids_mask


class SpeakerNorm(nn.Module):
    def __init__(self, num_speakers, embed_dim):
        self.speaker_embedding = nn.Embedding(num_speakers, embed_dim)
    
    def forward(self, embeds, speaker_ids):
        bias = self.speaker_embedding(speaker_ids)
        normalised_embeds = embeds - bias
        return normalised_embeds

        
class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


def grad_reverse(x, lambda_=1.0):
    return GradReverse.apply(x, lambda_)


class SpeakerAdversary(nn.Module):
    def __init__(self, embed_dim, num_speakers, hidden_dim=1024):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_speakers)
        )

    def forward(self, z, lambda_=1.0):
        z = grad_reverse(z, lambda_)  # reverse gradients
        return self.classifier(z)     # logits for speaker prediction
