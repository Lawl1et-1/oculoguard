"""Model construction (timm backbones) and inference helpers."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

# short name -> timm id (ImageNet-1k weights)
BACKBONES = {
    "resnet50": "resnet50.tv2_in1k",
    "resnet18": "resnet18.tv_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
}


def build_model(arch: str, num_classes: int = 5, drop_rate: float = 0.3, pretrained: bool = True) -> nn.Module:
    return timm.create_model(BACKBONES.get(arch, arch), pretrained=pretrained,
                             num_classes=num_classes, drop_rate=drop_rate)


def load_backbone_weights(model: nn.Module, path: str) -> None:
    """Load a self-supervised backbone (classifier head is left untouched)."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    head = model.pretrained_cfg.get("classifier", "fc") + "."
    sd = {k: v for k, v in sd.items() if not k.startswith(head)}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith(head)]
    if missing or unexpected:
        raise RuntimeError(f"backbone load mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")


def features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Pooled pre-logit features (dropout off, as in eval mode)."""
    was = model.training
    fmap = model.forward_features(x)
    pooled = model.forward_head(fmap, pre_logits=True)
    model.train(was)
    return pooled


@torch.no_grad()
def predict_logits(model: nn.Module, x: torch.Tensor, mc_samples: int = 0, drop_rate: float = 0.3):
    """Return logits (N,C) and, if mc_samples>0, MC-dropout logits (T,N,C).

    MC-dropout here is *last-layer* dropout: features are computed once in eval mode
    (BatchNorm frozen), then the classifier is applied T times with dropout active on
    the pooled features, matching the dropout used during training (timm drop_rate).
    """
    pre = model.forward_head(model.forward_features(x), pre_logits=True)
    fc = model.get_classifier()
    logits = fc(pre)
    if mc_samples <= 0:
        return logits, None
    mc = torch.stack([fc(F.dropout(pre, p=drop_rate, training=True)) for _ in range(mc_samples)])
    return logits, mc
