import random 

import torch
import torch.nn as nn

from affectembed.models.common import CrossAttentionPredictor, TubeletMasker, Mlp, SpeakerAdversary


MODULE_LOOKUP = {
    2: {
        "Conv": nn.Conv2d,
        "BatchNorm": nn.BatchNorm2d
    },
    3: {
        "Conv": nn.Conv3d,
        "BatchNorm": nn.BatchNorm3d
    }
}

class VideoMasker:
    def __init__(self, block_size, video_size, mask_pct):
        self.t_block, self.h_block, self.w_block = block_size
        self.t_stride, self.h_stride, self.w_stride = block_size
        t_video, h_video, w_video = video_size
        self.mask_pct = mask_pct
        
        self.num_masked = int(
            ( t_video // self.t_block)
            * (h_video // self.h_block)
            * (w_video // self.w_block)
            * mask_pct
        )

    def __call__(self, video):
        """
        video: Tensor of shape (B, C, T, H, W)
        Returns:
            - masked_video: (B, T, C, H, W)
            - masked_latents: list of (batch_idx, t_idx, h_idx, w_idx) tuples
        """
        B, C, T, H, W = video.shape
        masked_video = video.clone()
        if self.mask_pct == 0.0:
            return masked_video, None
        masked_indices = []

        # Compute number of possible latent positions
        T_lat = T // self.t_stride
        H_lat = H // self.h_stride
        W_lat = W // self.w_stride


        for b in range(B):
            # Sample unique latent positions to mask
            sampled = set()
            while len(sampled) < self.num_masked:
                t_idx = random.randint(0, T_lat - 1)
                h_idx = random.randint(0, H_lat - 1)
                w_idx = random.randint(0, W_lat - 1)
                sampled.add((t_idx, h_idx, w_idx))

            pos_items = []
            for t_idx, h_idx, w_idx in sampled:
                # Map latent position to input block region
                t0 = t_idx * self.t_stride
                h0 = h_idx * self.h_stride
                w0 = w_idx * self.w_stride
                masked_video[b, :, t0:t0+self.t_block, h0:h0+self.h_block, w0:w0+self.w_block] = 0
                pos = torch.tensor([t_idx, h_idx, w_idx]).unsqueeze(0)
                pos_items.append(pos)
            pos_items = torch.cat(pos_items)
            masked_indices.append(pos_items.unsqueeze(0))
        masked_indices = torch.cat(masked_indices)
        return masked_video, masked_indices


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, input_dim, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        Conv = MODULE_LOOKUP[input_dim]["Conv"]
        BatchNorm = MODULE_LOOKUP[input_dim]["BatchNorm"]

        self.conv1 = Conv(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = BatchNorm(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = Conv(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = BatchNorm(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        return self.relu(out)



class ResNet3D(nn.Module):
    def __init__(self, embed_dim, block, layers):
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv3d(3, 64, kernel_size=(3, 5, 5), stride=(1, 2, 2), bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2))

        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)  # (T, H/4, W/4)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2) # (T/2, H/8, W/8)
        self.layer3 = self._make_layer(block, embed_dim, layers[2], stride=2) # (T/4, H/16, W/16)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(embed_dim, embed_dim)

    def _make_layer(self, block, out_channels, blocks, stride):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(self.in_channels, out_channels * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels * block.expansion)
            )

        layers = [block(3, self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(3, self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class ResNet2D(nn.Module):
    def __init__(self, embed_dim, block, layers):
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(1, 64, kernel_size=(5, 5), stride=(2, 2), bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=(3, 3), stride=(2, 2))

        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)  # (T, H/4, W/4)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2) # (T/2, H/8, W/8)
        self.layer3 = self._make_layer(block, embed_dim, layers[2], stride=2) # (T/4, H/16, W/16)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(embed_dim, embed_dim)

    def _make_layer(self, block, out_channels, blocks, stride):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion)
            )

        layers = [block(2, self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(2, self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def resnet18_3d(embed_dim):
    return ResNet3D(embed_dim, BasicBlock, [2, 2, 2, 2])


def resnet18_2d(embed_dim):
    return ResNet2D(embed_dim, BasicBlock, [2, 2, 2, 2])


def input_block_to_feature_index(t0, h0, w0, stride):
    s_t, s_h, s_w = stride
    return (t0 // s_t, h0 // s_h, w0 // s_w)


def extract_visible_latents(z_masked, mask_indices):
    """
    z_masked: (B, D, T', H', W')
    mask_indices: List of (t, h, w) tuples (masked positions)

    Returns:
        visible_latents: (B, V, D)
    """
    B, D, T, H, W = z_masked.shape


    # Build set of all indices
    all_indices = {(t, h, w) for t in range(T) for h in range(H) for w in range(W)}

    visible_indices = []
    for b in range(B):
        mask_set = set([(p[0].item(), p[1].item(), p[2].item()) for p in mask_indices[b]])
        visible_set = sorted(list(all_indices - mask_set))
        visible_indices.append(torch.tensor(visible_set).unsqueeze(0))
    visible_indices = torch.cat(visible_indices)

    # Convert z_masked to (B, T, H, W, D)
    visible_latents = get_latents_at_masks(z_masked, visible_indices)

    return visible_latents, visible_indices


def get_latents_at_masks(latents, masks):
    B, D, T, H, W = latents.shape
    l_perm = latents.permute(0, 2, 3, 4, 1).contiguous()  # (B, T, H, W, D)
    l_perm = l_perm.view(B, T*H*W, D)
    t = masks[:, :, 0]
    h = masks[:, :, 1]
    w = masks[:, :, 2]
    flat_idx = t * (H*W) + h * W + w

    batch_indices = torch.arange(B).unsqueeze(1).to(latents.device)
    visible_latents = l_perm[batch_indices, flat_idx]
    return visible_latents
    

class MaskQueryGenerator(nn.Module):
    def __init__(self, embed_dim, block_dims):
        super().__init__()
        self.T, self.H, self.W = block_dims
        self.pos_embed = nn.Embedding(self.T * self.H * self.W, embed_dim)

    def forward(self, masked_indices):
        """
        mask_indices: list of (t, h, w)
        Returns:
            mask_queries: (M, D)
        """
        t = masked_indices[:, :, 0]
        h = masked_indices[:, :, 1]
        w = masked_indices[:, :, 2]

        # Flatten (t, h, w) to a single position ID
        flat_ids = t * (self.H * self.W) + h * self.W + w  # shape: (B, N)

        # Lookup position embeddings
        pos_embeds = self.pos_embed(flat_ids.cuda())  # (B, N, D)

        # Apply MLP
        return pos_embeds # (B, N, D)


class Patch3d:
    def __init__(
        self,
        video_size,
        temporal_stride=4,
        spatial_stride=16,
    ):
        self.num_patches = (video_size[0] // temporal_stride) * (video_size[1] // spatial_stride) * (video_size[2] // spatial_stride)
        self.h_blocks = video_size[1] // spatial_stride
        self.w_blocks = video_size[2] // spatial_stride
        self.temporal_stride = temporal_stride
        self.spatial_stride = spatial_stride

    def index1d_to_thw(self, index1d, h_blocks, w_blocks):
        t = index1d // (h_blocks * w_blocks)
        remainder = index1d % (h_blocks * w_blocks)
        h = remainder // w_blocks
        w = remainder % w_blocks
        return t, h, w

    def __call__(self, frames):
        patches = []
        for i in range(self.num_patches):
            t, h, w = self.index1d_to_thw(i, self.h_blocks, self.w_blocks)
            start_t = t * self.temporal_stride
            start_h = h * self.spatial_stride
            start_w = w * self.spatial_stride

            patch = frames[
                :, :, 
                start_t:start_t + self.temporal_stride,
                start_h:start_h + self.spatial_stride,
                start_w:start_w + self.spatial_stride,
            ]
            patches.append(patch.unsqueeze(0)) # N, B, C, T, H, W
        patches = torch.cat(patches).permute(1, 0, 2, 3, 4, 5)
        return patches

class PatchSpec:
    def __init__(
        self,
        spec_width,
        spatial_stride=16,
        freq_patching=True
    ):
        self.num_patches = spec_width // spatial_stride
        self.spatial_stride = spatial_stride
        self.freq_patching = freq_patching


    def __call__(self, spectrograms):
        patches = []
        for i in range(self.num_patches):
            start = i * self.spatial_stride

            if self.freq_patching:
                patch = spectrograms[
                    :, :, 
                    start:start + self.spatial_stride,
                ]
            else:
                patch = spectrograms[
                    :,  
                    start:start + self.spatial_stride,
                    :
                ]
            patches.append(patch.unsqueeze(0)) # N, B, H, W
        patches = torch.cat(patches).permute(1, 0, 2, 3)
        return patches


class EmoVAEResnetGRL(nn.Module):
    def __init__(self, config):
        super().__init__()
        embed_dim = config["model"]["embed_dim"]
        frames = config["video"]["frames"]
        v_size = config["video"]["size"]
        v_spatial_stride = config["video"]["spatial_stride"]
        v_temporal_stride = config["video"]["temporal_stride"]
        v_masking_pct = config["video"]["masking_pct"]
        self.modalities = config["model"]["modalities"]
        ds = config["training"]["dataset"]
        num_speakers = config["datasets"][ds]["num_speakers"]
        self.grad_rev_warmup = config["training"]["grad_reversal_warmup"]
        
        self.tubelet_size = [v_temporal_stride, v_spatial_stride, v_spatial_stride]
        video_size = [frames, v_size, v_size]

        resnet_out_t = frames // v_temporal_stride
        resnet_out_h = resnet_out_w = v_size // v_spatial_stride
        self.num_tubelets = resnet_out_t * resnet_out_h * resnet_out_w


        self.tubelet_gen = Patch3d(
            video_size,
            temporal_stride=v_temporal_stride,
            spatial_stride=v_spatial_stride,
        )

        self.v_masker = TubeletMasker(mask_pct=v_masking_pct)
        self.v_resnet = resnet18_3d(embed_dim)
        self.a_resnet = resnet18_2d(embed_dim)

        self.v_predictor = CrossAttentionPredictor(embed_dim=embed_dim)
        self.a_predictor = CrossAttentionPredictor(embed_dim=embed_dim)

        self.v_pos_embed = nn.Parameter(torch.zeros(1, self.num_tubelets, embed_dim))
        # self.a_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))

        self.v_mask_query_embed = nn.Parameter(torch.randn(1, 1, embed_dim))
        # self.a_mask_query_embed = nn.Parameter(torch.randn(1, 1, embed_dim))

        self.speaker_adversarial_net = SpeakerAdversary(
            embed_dim=len(self.modalities) * embed_dim,
            num_speakers=num_speakers
        )

        
    def process_video(self, frames):
        B = frames.shape[0]
        pos_embed = self.v_pos_embed.expand(B, -1, -1)
        tubelets = self.tubelet_gen(frames)
        visible_tokens, _, _, keep_ids, masked_indices = self.v_masker(tubelets)
        B, N, _ = visible_tokens.shape
        visible_tokens = visible_tokens.reshape(B, N, -1, *self.tubelet_size)
        visible_latents = []

        for i in range(N):
            tubelet_batch = visible_tokens[:, i, :, :, :, :]
            out = self.v_resnet(tubelet_batch)
            visible_latents.append(out.unsqueeze(1))
        visible_latents = torch.cat(visible_latents, dim=1) # B, N, D
            
        keep_ids = keep_ids.unsqueeze(-1).expand(-1, -1, pos_embed.size(2))
        visible_pos_embed = torch.gather(
            pos_embed,
            dim=1,
            index=keep_ids
        )

        visible_latents = visible_latents + visible_pos_embed
        _, M = masked_indices.shape
        masked_pos_embed = torch.gather(
            pos_embed,
            dim=1,
            index=masked_indices.unsqueeze(-1).expand(-1, -1, pos_embed.size(2))
        )
        masked_queries = self.v_mask_query_embed.expand(B, M, -1) + masked_pos_embed
        predicted_latents = self.v_predictor(masked_queries, visible_latents)

        with torch.no_grad():
            all_latents = []
            for i in range(self.num_tubelets):
                tubelet_batch = tubelets[:, i, :, :, :, :]
                out = self.v_resnet(tubelet_batch)
                all_latents.append(out.unsqueeze(1))
            all_latents = torch.cat(all_latents, dim=1) # B, N, D
            video_embedding = all_latents.mean(dim=1) # video cls token
        
        mask_ids_exp = masked_indices.unsqueeze(-1).expand(-1, -1, all_latents.size(-1))
        target_latents = torch.gather(
            all_latents,
            dim=1,
            index=mask_ids_exp
        )

        return predicted_latents, target_latents, video_embedding


    def forward(self, epoch, frames, spec):
        frames = frames.cuda()
        spec = spec.cuda()
        if "video" in self.modalities:
            v_predicted_latents, v_target_latents, v_embedding = self.process_video(frames)
        else:
            v_predicted_latents, v_target_latents, v_embedding = None, None, None

        if "audio" in self.modalities:
            a_embedding = self.a_resnet(spec)
        else:
            a_embedding = None

        outputs = {
            "video": {
                "preds": v_predicted_latents,
                "targets": v_target_latents,
                "embeddings": v_embedding,
            },
            "audio": {
                "embeddings": a_embedding,
            }
        }
        
        return outputs
