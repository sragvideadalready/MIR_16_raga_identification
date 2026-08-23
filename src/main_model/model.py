"""
src/main_model/model.py

CNN model definitions for temporal raga classification.
  TemporalCNN  - 1D CNN over (C, T) temporal tensors
  PhraseMLP    - MLP over phrase feature vector
  HybridCNN    - TemporalCNN + PhraseMLP with shared classifier head

AUDIT NOTE: No discrepancies vs. the documented baseline architecture were
found in this file. Content is unchanged from the uploaded
temporal_track_aggregation/cnn_model.py other than this module's location
(now src/main_model/model.py instead of
src/temporal_track_aggregation/training/cnn_model.py).
"""

import torch
import torch.nn as nn
from typing import Optional


# ── building blocks ────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """Conv1d -> BN -> ReLU -> Dropout."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 7,
                 stride: int = 1, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel,
                      stride=stride, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResConvBlock(nn.Module):
    """Two Conv1d layers with residual connection."""

    def __init__(self, channels: int, kernel: int = 7, dropout: float = 0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel,
                               padding=kernel // 2, bias=False)
        self.bn1   = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel,
                               padding=kernel // 2, bias=False)
        self.bn2   = nn.BatchNorm1d(channels)
        self.drop  = nn.Dropout(dropout)
        self.act   = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + residual)


class GlobalAvgPool1d(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=-1)   # (B, C, T) -> (B, C)


# ── TemporalCNN ────────────────────────────────────────────────────────────

class TemporalCNN(nn.Module):
    """
    1D CNN encoder for temporal tensors.
    Input:  (B, C_in, T)
    Output: (B, latent_dim)
    """

    def __init__(
        self,
        in_channels:  int,
        latent_dim:   int  = 128,
        dropout:      float = 0.3,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            # stage 1: local patterns
            ConvBlock(in_channels, 64,  kernel=7,  dropout=dropout),
            ConvBlock(64,          64,  kernel=7,  stride=2, dropout=dropout),  # T/2=600
            ResConvBlock(64,  kernel=7, dropout=dropout),

            # stage 2: mid-range phrases
            ConvBlock(64,  128, kernel=5, dropout=dropout),
            ConvBlock(128, 128, kernel=5, stride=2, dropout=dropout),  # T/4=300
            ResConvBlock(128, kernel=5, dropout=dropout),

            # stage 3: long-range structure
            ConvBlock(128, latent_dim, kernel=3, dropout=dropout),
            ConvBlock(latent_dim, latent_dim, kernel=3, stride=2, dropout=dropout),  # T/8=150
            ResConvBlock(latent_dim, kernel=3, dropout=dropout),

            GlobalAvgPool1d(),   # (B, latent_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


# ── PhraseMLP ──────────────────────────────────────────────────────────────

class PhraseMLP(nn.Module):
    """
    MLP encoder for fixed-length phrase vectors.
    Input:  (B, phrase_dim)
    Output: (B, latent_dim)
    """

    def __init__(
        self,
        phrase_dim:  int,
        latent_dim:  int   = 64,
        hidden_dim:  int   = 256,
        dropout:     float = 0.3,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(phrase_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, latent_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


# ── HybridCNN ──────────────────────────────────────────────────────────────

class HybridCNN(nn.Module):
    """
    Temporal CNN branch + Phrase MLP branch -> shared classifier.
    Input:
        temporal : (B, C_temporal, T)
        phrase   : (B, phrase_dim)
    Output:
        logits   : (B, n_classes)
    """

    def __init__(
        self,
        temporal_in_channels: int,
        phrase_dim:           int,
        n_classes:            int,
        temporal_latent:      int   = 128,
        phrase_latent:        int   = 64,
        dropout:              float = 0.3,
    ):
        super().__init__()
        self.temporal_branch = TemporalCNN(temporal_in_channels, temporal_latent, dropout)
        self.phrase_branch   = PhraseMLP(phrase_dim, phrase_latent, dropout=dropout)

        fused_dim = temporal_latent + phrase_latent
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(
        self,
        temporal: torch.Tensor,
        phrase:   torch.Tensor,
    ) -> torch.Tensor:
        t_feat = self.temporal_branch(temporal)   # (B, temporal_latent)
        p_feat = self.phrase_branch(phrase)        # (B, phrase_latent)
        fused  = torch.cat([t_feat, p_feat], dim=1)
        return self.classifier(fused)


# ── factory ────────────────────────────────────────────────────────────────

def build_model(
    mode:        str,
    n_classes:   int,
    in_channels: Optional[int] = None,
    phrase_dim:  Optional[int] = None,
    dropout:     float = 0.3,
) -> nn.Module:
    """
    mode: 'static' | 'movement' | 'phrase' | 'hybrid'
    Returns model with .forward() matching the mode.
    """
    if mode in ("static", "movement"):
        assert in_channels is not None
        cnn = TemporalCNN(in_channels, latent_dim=128, dropout=dropout)
        head = nn.Linear(128, n_classes)
        return _TemporalClassifier(cnn, head)

    if mode == "phrase":
        assert phrase_dim is not None
        mlp = PhraseMLP(phrase_dim, latent_dim=64, dropout=dropout)
        head = nn.Linear(64, n_classes)
        return _PhraseClassifier(mlp, head)

    if mode == "hybrid":
        assert in_channels is not None and phrase_dim is not None
        return HybridCNN(in_channels, phrase_dim, n_classes,
                         temporal_latent=128, phrase_latent=64, dropout=dropout)

    raise ValueError(f"Unknown mode: {mode}")


class _TemporalClassifier(nn.Module):
    def __init__(self, encoder: TemporalCNN, head: nn.Linear):
        super().__init__()
        self.encoder = encoder
        self.head    = head

    def forward(self, temporal: torch.Tensor, phrase=None) -> torch.Tensor:
        return self.head(self.encoder(temporal))


class _PhraseClassifier(nn.Module):
    def __init__(self, encoder: PhraseMLP, head: nn.Linear):
        super().__init__()
        self.encoder = encoder
        self.head    = head

    def forward(self, temporal=None, phrase: torch.Tensor = None) -> torch.Tensor:
        return self.head(self.encoder(phrase))
