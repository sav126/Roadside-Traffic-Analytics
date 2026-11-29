"""
Shared PyTorch LSTM architectures for:
  1. VideoTrafficLSTM — core video-derived short-term traffic forecasting (UA-DETRAC & live video)
  2. PEMSTrafficLSTM  — independent loop-detector sensor forecasting (PEMS03/04/07/08)

Kept strictly separate in checkpoints, scalers, and inference services.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class VideoTrafficLSTM(nn.Module):
    """
    Residual Multi-Step LSTM forecasting future video-derived traffic volume & active vehicle density.
    Uses a residual skip connection from the last observed target features (`target_indices=[0, 5]`)
    so predictions remain shift-invariant across unseen camera viewpoints with different baseline densities.
    """

    def __init__(
        self,
        input_size: int = 9,
        hidden_size: int = 64,
        num_layers: int = 2,
        horizon_steps: int = 3,
        output_size: int = 2,
        dropout: float = 0.2,
        target_indices: tuple[int, ...] = (0, 5),
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.horizon_steps = horizon_steps
        self.output_size = output_size
        self.target_indices = tuple(target_indices)

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, horizon_steps * output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, input_size)
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]  # (B, hidden_size)
        delta = self.head(last_hidden).view(-1, self.horizon_steps, self.output_size)
        if len(self.target_indices) == self.output_size:
            base = x[:, -1:, list(self.target_indices)]  # (B, 1, output_size)
            return base + delta
        return delta


class PEMSTrafficLSTM(nn.Module):
    """Independent per-sensor multi-step LSTM for Caltrans PEMS freeway flow forecasting."""

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        horizon_steps: int = 3,
        output_size: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.horizon_steps = horizon_steps
        self.output_size = output_size

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, horizon_steps * output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, input_size)
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        pred = self.head(last_hidden)
        return pred.view(-1, self.horizon_steps, self.output_size)
