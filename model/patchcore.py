"""PatchCore implementation (feature extractor, coreset subsampling, scoring).

Reference: Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022.

Pipeline
--------
1. A frozen ImageNet-pretrained WideResNet-50 produces mid-level feature maps
   (layer2 + layer3).  Features are locally aggregated (3x3 average pooling),
   layer3 is upsampled to layer2's resolution, and the two are concatenated and
   reduced to FEATURE_DIM channels.
2. "Training" stores patch features of defect-free images in a memory bank,
   reduced with greedy k-center coreset subsampling.  No gradient descent is used.
3. At inference, each patch's anomaly score is its distance to the nearest memory
   bank entry.  The max patch score is the image-level anomaly score and the
   patch score grid, upsampled, is the anomaly (localisation) map.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import torchvision

import config


def pick_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FeatureExtractor(torch.nn.Module):
    """Frozen WideResNet-50 returning aggregated mid-level patch features."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        if not pretrained:
            torch.manual_seed(0)  # test-only random backbone must be identical at train and inference time
        net = torchvision.models.wide_resnet50_2(weights=weights)
        self.stem = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """Return (B, H'*W', FEATURE_DIM) patch features and the (H', W') grid size."""
        x = self.stem(x)
        x = self.layer1(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, stride=1, padding=1)
        f3 = F.avg_pool2d(f3, 3, stride=1, padding=1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        feats = torch.cat([f2, f3], dim=1)                 # (B, 1536, H', W')
        b, c, h, w = feats.shape
        feats = feats.permute(0, 2, 3, 1).reshape(b, h * w, c)
        feats = F.adaptive_avg_pool1d(feats.reshape(b * h * w, 1, c), config.FEATURE_DIM)
        return feats.reshape(b, h * w, config.FEATURE_DIM), (h, w)


@torch.no_grad()
def greedy_coreset(features: torch.Tensor, ratio: float, device: torch.device,
                   proj_dim: int = 128, seed: int = 0) -> torch.Tensor:
    """Greedy k-center coreset selection on a random projection of the features."""
    n = features.shape[0]
    k = max(1, int(n * ratio))
    if k >= n:
        return features
    gen = torch.Generator().manual_seed(seed)
    proj = torch.randn(features.shape[1], proj_dim, generator=gen) / (proj_dim ** 0.5)
    reduced = (features @ proj).to(device)
    selected = [int(torch.randint(0, n, (1,), generator=gen))]
    min_d = torch.cdist(reduced, reduced[selected[0]].unsqueeze(0)).squeeze(1)
    for _ in range(k - 1):
        idx = int(torch.argmax(min_d))
        selected.append(idx)
        d = torch.cdist(reduced, reduced[idx].unsqueeze(0)).squeeze(1)
        min_d = torch.minimum(min_d, d)
    return features[torch.tensor(selected)]


@torch.no_grad()
def nearest_distance(queries: torch.Tensor, bank: torch.Tensor, chunk: int = config.NN_CHUNK) -> torch.Tensor:
    """For each query vector, the Euclidean distance to its nearest neighbour in bank."""
    out = []
    for i in range(0, queries.shape[0], chunk):
        d = torch.cdist(queries[i:i + chunk], bank)
        out.append(d.min(dim=1).values)
    return torch.cat(out)


@torch.no_grad()
def score_images(extractor: FeatureExtractor, bank: torch.Tensor, batch: torch.Tensor):
    """Return (image_scores (B,), patch_score_grids (B, H', W')) for a normalised batch."""
    feats, (h, w) = extractor(batch)
    b = feats.shape[0]
    d = nearest_distance(feats.reshape(b * h * w, -1), bank).reshape(b, h, w)
    return d.reshape(b, -1).max(dim=1).values, d


def upsample_map(grid: torch.Tensor, size: int = config.IMAGE_SIZE) -> torch.Tensor:
    """(B, H', W') patch scores -> (B, size, size) smoothed anomaly maps."""
    m = F.interpolate(grid.unsqueeze(1), size=(size, size), mode="bilinear", align_corners=False)
    k = int(4 * config.GAUSSIAN_SIGMA + 1) | 1
    ax = torch.arange(k, dtype=m.dtype, device=m.device) - k // 2
    g = torch.exp(-(ax ** 2) / (2 * config.GAUSSIAN_SIGMA ** 2))
    g = (g / g.sum())
    m = F.conv2d(F.pad(m, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k))
    m = F.conv2d(F.pad(m, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1))
    return m.squeeze(1)
