import torch
import torch.nn.functional as F


class InfoNCELoss(torch.nn.Module):
    """modified from https://github.com/arashkhoeini/infonce/blob/main/infonce/infonce.py"""
    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, preds, targets):
        # Normalize features to have unit norm
        B, M, D = preds.shape
        preds = F.normalize(preds, dim=1).view(B * M, D)
        targets = F.normalize(targets, dim=1).view(B * M, D)
        
        # Compute similarity matrix
        logits = torch.matmul(preds, targets.T) / self.temperature


        # Create a mask where negatives from the same video are masked out
        same_video_mask = torch.zeros(B * M, B * M, dtype=torch.bool, device=logits.device)
        for i in range(B):
            indices = slice(i * M, (i + 1) * M)
            same_video_mask[indices, indices] = True  # Mark same-video indices as True

        # Set those logits to a very low value so they don’t contribute
        logits.masked_fill_(same_video_mask & ~torch.eye(B * M, dtype=torch.bool, device=logits.device), float('-inf'))

        labels = torch.arange(B * M, device=preds.device)
        return F.cross_entropy(logits, labels)

        
class ContrastiveLoss(torch.nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR"""
    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07):
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features):
        """Compute loss for model. It is essentially an
        implementation of SimCLR unsupervised loss:
        https://arxiv.org/pdf/2002.05709.pdf

        Args:
            features: hidden vector of shape [bsz, n_views, ...].
        Returns:
            A loss scalar.
        """
        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))
        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        mask = torch.eye(batch_size, dtype=features.dtype).to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
        # if torch.any(torch.isnan(log_prob)):
        #     print("NaN after logprob")
        #     exit()

        # compute mean of log-likelihood over positive
        # modified to handle edge cases when there is no positive pair
        # for an anchor point. 
        # Edge case e.g.:- 
        # features of shape: [4,1,...]
        # labels:            [0,1,1,2]
        # loss before mean:  [nan, ..., ..., nan] 
        mask_pos_pairs = mask.sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, 1, mask_pos_pairs)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss   


class MultimodalLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.infonce = InfoNCELoss()
        self.contrastive_loss = ContrastiveLoss()
    
    def forward(self, model_outputs):
        v_preds = model_outputs["video"]["preds"]
        v_targets = model_outputs["video"]["targets"]
        v_embeds = model_outputs["video"]["embeddings"]

        a_embeds = model_outputs["audio"]["embeddings"]

        if v_preds is not None:
            v_cpc_loss = self.infonce(v_preds, v_targets)
        else:
            v_cpc_loss = 0

        
        if (v_embeds is not None) and (a_embeds is not None):
            vid_embeds = F.normalize(v_embeds, dim=1)
            audio_embeds = F.normalize(a_embeds, dim=1)
            vid_aud = torch.cat(
                (vid_embeds.unsqueeze(1), audio_embeds.unsqueeze(1)),
                dim=1
            )
            mm_loss = self.contrastive_loss(vid_aud)
        else:
            mm_loss = 0
        return v_cpc_loss + mm_loss
