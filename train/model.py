"""Ettin-32M (ModernBERT-family) encoder with zero-initialized 2D bounding-box embeddings.

Architecture:
    - Backbone: `jhu-clsp/ettin-encoder-32m` (Apache-2.0, 8K RoPE context)
    - 2D Spatial Adapter: 6 learned lookup tables over quantized [0..1000]
      coordinates (x0, y0, x1, y1, w, h) -> LayerNorm -> zero-initialized Linear
      added residually to token embeddings before encoder layers.
      Zero-init guarantees step 0 equals the exact pretrained Ettin representation
      while letting gradients flow into all 6 coordinate tables on step 1.
    - Head: LayerNorm + Dropout + Linear(hidden_size, 1) binary per-token sensitivity logit.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel

DEFAULT_BACKBONE = "jhu-clsp/ettin-encoder-32m"


class SpatialEmbeddings2D(nn.Module):
    """Zero-initialized 2D layout residual embedding over quantized [0..1000] (x0, y0, x1, y1, w, h)."""

    def __init__(self, hidden_size: int, coord_dim: int = 64, max_coord: int = 1001):
        super().__init__()
        self.max_coord = max_coord
        self.x0_emb = nn.Embedding(max_coord, coord_dim)
        self.y0_emb = nn.Embedding(max_coord, coord_dim)
        self.x1_emb = nn.Embedding(max_coord, coord_dim)
        self.y1_emb = nn.Embedding(max_coord, coord_dim)
        self.w_emb = nn.Embedding(max_coord, coord_dim)
        self.h_emb = nn.Embedding(max_coord, coord_dim)

        for emb in (self.x0_emb, self.y0_emb, self.x1_emb, self.y1_emb, self.w_emb, self.h_emb):
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)

        self.norm = nn.LayerNorm(coord_dim * 6)
        self.proj = nn.Linear(coord_dim * 6, hidden_size)
        # Zero-init output projection so step 0 preserves exact pretrained backbone outputs
        # while coordinate embeddings receive non-zero gradients immediately on step 1.
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, bboxes: torch.Tensor) -> torch.Tensor:
        clamped = bboxes.clamp(0, self.max_coord - 1)
        feats = torch.cat(
            (
                self.x0_emb(clamped[..., 0]),
                self.y0_emb(clamped[..., 1]),
                self.x1_emb(clamped[..., 2]),
                self.y1_emb(clamped[..., 3]),
                self.w_emb(clamped[..., 4]),
                self.h_emb(clamped[..., 5]),
            ),
            dim=-1,
        )
        return self.proj(self.norm(feats))


class Ettin2DForPII(nn.Module):
    """Bidirectional screen-level PII token classifier with 2D layout awareness."""

    def __init__(
        self,
        encoder: nn.Module,
        hidden_size: int,
        *,
        coord_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = encoder
        self.hidden_size = hidden_size
        self.coord_dim = coord_dim
        self.spatial_embeddings = SpatialEmbeddings2D(hidden_size, coord_dim=coord_dim)
        self.head_norm = nn.LayerNorm(hidden_size)
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 1)

    @classmethod
    def from_pretrained_backbone(
        cls,
        backbone_name: str = DEFAULT_BACKBONE,
        *,
        coord_dim: int = 64,
        dropout: float = 0.1,
        attn_implementation: str = "sdpa",
    ) -> Ettin2DForPII:
        config = AutoConfig.from_pretrained(backbone_name)
        if hasattr(config, "reference_compile"):
            config.reference_compile = False
        kwargs: dict = {"config": config}
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        encoder = AutoModel.from_pretrained(backbone_name, **kwargs)
        return cls(
            encoder=encoder,
            hidden_size=int(config.hidden_size),
            coord_dim=coord_dim,
            dropout=dropout,
        )

    @classmethod
    def from_config(
        cls,
        config,
        *,
        coord_dim: int = 64,
        dropout: float = 0.1,
    ) -> Ettin2DForPII:
        if hasattr(config, "reference_compile"):
            config.reference_compile = False
        encoder = AutoModel.from_config(config)
        return cls(
            encoder=encoder,
            hidden_size=int(config.hidden_size),
            coord_dim=coord_dim,
            dropout=dropout,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        bboxes: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-token sensitivity logits of shape (B, L)."""
        tok_embeds = self.encoder.get_input_embeddings()(input_ids)
        fused = tok_embeds + self.spatial_embeddings(bboxes)
        out = self.encoder(inputs_embeds=fused, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        logits = self.classifier(self.head_drop(self.head_norm(hidden))).squeeze(-1)
        return logits

    def save_checkpoint(self, out_dir: str | Path, *, backbone_name: str, extra_meta: dict | None = None):
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        self.encoder.config.save_pretrained(root)
        torch.save(self.state_dict(), root / "model.pt")
        meta = {
            "backbone": backbone_name,
            "hidden_size": self.hidden_size,
            "coord_dim": self.coord_dim,
            **(extra_meta or {}),
        }
        (root / "checkpoint_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load_checkpoint(
        cls,
        ckpt_dir: str | Path,
        *,
        attn_implementation: str = "eager",
        map_location: str = "cpu",
    ) -> tuple[Ettin2DForPII, dict]:
        root = Path(ckpt_dir)
        meta = json.loads((root / "checkpoint_meta.json").read_text(encoding="utf-8"))
        config = AutoConfig.from_pretrained(root)
        if hasattr(config, "reference_compile"):
            config.reference_compile = False
        if attn_implementation:
            config._attn_implementation = attn_implementation
        model = cls.from_config(config, coord_dim=int(meta.get("coord_dim", 64)))
        state = torch.load(root / "model.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(state)
        return model, meta


def recall_weighted_focal_bce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    pos_weight: float = 2.5,
    gamma: float = 1.5,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Asymmetric recall-weighted focal BCE ignoring labels == -100.

    Supports optional per-sample weights (B,) so Pass-2 mined hard negatives can be
    cleanly upweighted without duplicating training records.
    """
    valid = labels >= 0
    if not valid.any():
        return logits.sum() * 0.0

    v_logits = logits[valid].float()
    v_targets = labels[valid].float()

    bce = F.binary_cross_entropy_with_logits(v_logits, v_targets, reduction="none")
    probs = torch.sigmoid(v_logits)
    pt = torch.where(v_targets > 0.5, probs, 1.0 - probs)
    focal = (1.0 - pt).clamp(min=1e-6).pow(gamma)
    weights = torch.where(v_targets > 0.5, float(pos_weight), 1.0)
    if sample_weights is not None:
        sw = sample_weights.to(logits.device, dtype=torch.float32).unsqueeze(-1).expand_as(labels)
        weights = weights * sw[valid]
    return (weights * focal * bce).mean()
