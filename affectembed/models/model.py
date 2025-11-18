import torch
import torch.nn as nn

from affectembed.utils import toggle_model_dict_dataparallel, get_backbone


class EmoClassifier(nn.Module):
    def __init__(self, config, pretrained_model_dict, num_labels):
        super().__init__()
        self.config = config
        self.modalities = self.config["model"]["modalities"]
        self.num_modalities = len(self.modalities)

        backbone = get_backbone(self.config)
        self.encoder = backbone(self.config)
        print(f"Using backbone: {self.encoder.__class__.__name__}")

        if pretrained_model_dict is not None:
            model_dict = toggle_model_dict_dataparallel(pretrained_model_dict)
            self.encoder.load_state_dict(model_dict)
            # for param in self.encoder.parameters():
            #     param.requires_grad = False

        embed_dim = config["model"]["embed_dim"]
        self.classification_head = nn.Sequential(
            nn.Linear(self.num_modalities * embed_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_labels),
            nn.Dropout(0.2)
        )

    def forward(self, epoch, frames, spec):
        model_outputs = self.encoder(epoch, frames, spec)
        video_embedding = model_outputs["video"]["embeddings"]
        audio_embedding = model_outputs["audio"]["embeddings"]

        if (video_embedding is not None) and (audio_embedding is not None):
            cls_embedding = torch.cat((video_embedding, audio_embedding), dim=1)
        else:
            cls_embedding = next(item for item in [video_embedding, audio_embedding] if item is not None)
        emo_logits = self.classification_head(cls_embedding)
        return emo_logits