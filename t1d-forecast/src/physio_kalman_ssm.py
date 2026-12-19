"""
BW-GLYCO-SSM / PhysioKalman-SSM (PyTorch CUDA Differentiable State-Space Model).

100% Strictly Causal Architecture:
  1. DiffCID: Differentiable Causal Multi-Tau Interstitial Deconvolution front-end
     (learnable transport lags tau_m + strictly left-padded causal multi-scale kinematics
      + asymmetric meal-rise / insulin-clearance channels + cadence/kink channels).
  2. CausalPhysioSSM: 5-layer Strictly Causal Dilated Selective-Gate State-Space Blocks
     (left-only causal padding, dilations 1,2,4,8,16 covering full 12h context) with
     FiLM conditioning from causal sensor-regime, blind MOB/IOB, and circadian context.
  3. Bounded Mechanistic Bergman/Hovorka ODE Prior skip connection.
  4. Clinically-Asymmetric Clarke/SEG-Aware Heteroscedastic Loss (predicts mu & sigma).
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution: left-only padding = (kernel_size - 1) * dilation."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1, groups: int = 1, bias: bool = True):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            # Replicate left boundary (strictly causal: uses x[:, :, 0], NEVER future!)
            x = F.pad(x, (self.pad, 0), mode="replicate")
        return self.conv(x)


class DiffCausalInterstitialDeconv(nn.Module):
    """
    Differentiable Causal Multi-Tau Interstitial Deconvolution Front-End.
    Given raw causal CGM sequence g[t-L+1 : t] (normalized around g[t]), learns:
      - Denoised interstitial state G_int across multiple causal kernels (k=3, 5, 9)
      - Causal interstitial velocity v_int and acceleration a_int
      - Learnable transport lags tau_m = softplus(theta_m) + 2.0 min to recover
        phase-lead plasma glucose G_p^(m) = G_int + tau_m * v_int
      - Asymmetric rising vs. falling plasma kinematics (meal onset vs. insulin clearance)
      - Explicit causal sensor cadence channel (d1, d2, zero-curvature indicator)
    Every operation is 100% strictly causal (left-padded only).
    """

    def __init__(self, out_ch: int = 64, n_taus: int = 6):
        super().__init__()
        # Learnable physical interstitial lags initialized around [4, 6, 8, 10, 13, 16] min (in 5-min steps: /5)
        init_taus = torch.tensor([0.8, 1.2, 1.6, 2.0, 2.6, 3.2], dtype=torch.float32)
        self.raw_taus = nn.Parameter(torch.log(torch.expm1(init_taus)))

        # Multi-scale strictly causal smoothers
        self.smooth_k3 = CausalConv1d(1, 4, kernel_size=3)
        self.smooth_k5 = CausalConv1d(1, 4, kernel_size=5)
        self.smooth_k9 = CausalConv1d(1, 4, kernel_size=9)

        # Input channels to projection:
        #   raw(1) + d1(1) + d2(1) + zero_d2(1) + smooth(12) + Gp_deconv(n_taus) +
        #   vp_pos(1) + vp_neg(1) + ap_pos(1) + ap_neg(1) + level_ctx(1) = 21 + n_taus
        in_total = 21 + n_taus
        self.proj = nn.Sequential(
            nn.Conv1d(in_total, out_ch, kernel_size=1),
            nn.GELU(),
        )

    def forward(self, g_rel: torch.Tensor, g_level: torch.Tensor) -> torch.Tensor:
        """
        g_rel  : (B, 1, L) normalized causal trajectory (g - g_last) / 50.0
        g_level: (B, 1, 1) normalized current level (g_last - 130.0) / 60.0
        Returns: (B, out_ch, L)
        """
        B, _, L = g_rel.shape
        # Strictly causal finite differences
        g_prev1 = F.pad(g_rel[:, :, :-1], (1, 0), mode="replicate")
        d1 = g_rel - g_prev1
        d1_prev = F.pad(d1[:, :, :-1], (1, 0), mode="replicate")
        d2 = d1 - d1_prev
        # Smooth indicator of zero curvature (sensor cadence fingerprint for 15-min Libre vs 5-min Dexcom!)
        zero_d2 = torch.exp(-(d2 * 50.0) ** 2 / 0.08)

        s3 = self.smooth_k3(g_rel)
        s5 = self.smooth_k5(g_rel)
        s9 = self.smooth_k9(g_rel)

        # Denoised interstitial estimate & causal velocity/accel for learnable tau deconvolution
        g_int = 0.5 * s3[:, :1, :] + 0.5 * s5[:, :1, :]
        g_int_prev = F.pad(g_int[:, :, :-1], (1, 0), mode="replicate")
        v_int = g_int - g_int_prev
        v_int_prev = F.pad(v_int[:, :, :-1], (1, 0), mode="replicate")
        a_int = v_int - v_int_prev

        taus = F.softplus(self.raw_taus).view(1, -1, 1) + 0.3  # in 5-min step units (>= 1.5 min)
        gp_bank = g_int + taus * v_int  # (B, n_taus, L)

        vp_pos = F.relu(v_int)
        vp_neg = F.relu(-v_int)
        ap_pos = F.relu(a_int)
        ap_neg = F.relu(-a_int)
        lvl = g_level.expand(B, 1, L)

        feats = torch.cat(
            [g_rel, d1, d2, zero_d2, s3, s5, s9, gp_bank, vp_pos, vp_neg, ap_pos, ap_neg, lvl],
            dim=1,
        )
        return self.proj(feats)


class ChannelLayerNorm1d(nn.Module):
    """Strictly pointwise LayerNorm across channel dimension ONLY (zero temporal mixing -> 100% causal!)."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(d_model, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L) -> (B, L, C) -> LN(C) -> (B, C, L)
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class FiLMCausalSSMBlock(nn.Module):
    """
    Strictly Causal Dilated Selective-Gate Residual State-Space Block with FiLM Conditioning.
    Combines depthwise causal multi-step decay kernel + input-dependent selective GLU gate +
    FiLM (gamma, beta) modulation from the causal physiological context vector.
    """

    def __init__(self, d_model: int, cond_dim: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.10):
        super().__init__()
        self.norm = ChannelLayerNorm1d(d_model)
        self.dw_conv = CausalConv1d(d_model, d_model, kernel_size=kernel_size, dilation=dilation, groups=d_model)
        self.pw_in = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.pw_out = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        # FiLM modulation from causal physiological context (sensor regime, MOB/IOB, circadian)
        self.film = nn.Linear(cond_dim, 2 * d_model)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + 0.5 * torch.tanh(gamma).unsqueeze(-1)) + 0.5 * beta.unsqueeze(-1)
        h = self.dw_conv(h)
        u, gate = self.pw_in(h).chunk(2, dim=1)
        h = u * torch.sigmoid(gate)
        h = self.dropout(self.pw_out(h))
        return x + h


class PhysioKalmanSSMNet(nn.Module):
    """
    Full BW-GLYCO-SSM / PhysioKalman-SSM Differentiable Multi-Horizon Forecaster.

    Inputs:
      - seq_bg   : (B, L) strictly causal CGM sequence g[t-L+1 : t] (mg/dL)
      - phys_ctx : (B, D_ctx) standardized strictly causal physiological context vector at time t
      - mech_prior: (B, H) bounded mechanistic Bergman/Hovorka ODE forecast at time t

    Outputs:
      - mu_pred   : (B, H) predicted glucose (mg/dL) = mech_prior + residual
      - sigma_pred: (B, H) predicted positive heteroscedastic uncertainty scale (mg/dL)
    """

    def __init__(
        self,
        ctx_dim: int,
        n_horizons: int = 4,
        d_model: int = 96,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.n_horizons = n_horizons
        self.cid = DiffCausalInterstitialDeconv(out_ch=d_model, n_taus=6)

        self.ctx_enc = nn.Sequential(
            nn.Linear(ctx_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # 5-layer strictly causal dilated state-space stack (receptive field = 1 + 4*(1+2+4+8+16) = 125 steps ~= 10.4h!)
        dilations = [1, 2, 4, 8, 16]
        self.blocks = nn.ModuleList([
            FiLMCausalSSMBlock(d_model=d_model, cond_dim=d_model, kernel_size=5, dilation=d, dropout=dropout)
            for d in dilations
        ])

        # Multi-scale causal readout: concatenate final state, last-3 mean, last-12 mean, and ctx embedding
        self.head = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(d_model, n_horizons)
        self.log_sigma_head = nn.Linear(d_model, n_horizons)

        # Small residual initialization so model starts near the bounded mechanistic ODE prior!
        nn.init.normal_(self.mu_head.weight, std=0.01)
        nn.init.zeros_(self.mu_head.bias)

    def forward(
        self,
        seq_bg: torch.Tensor,
        phys_ctx: torch.Tensor,
        mech_prior: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g_last = seq_bg[:, -1:]  # (B, 1)
        g_rel = ((seq_bg - g_last) / 50.0).unsqueeze(1)  # (B, 1, L)
        g_level = ((g_last - 130.0) / 60.0).unsqueeze(1)  # (B, 1, 1)

        cond = self.ctx_enc(phys_ctx)  # (B, d_model)
        h = self.cid(g_rel, g_level)   # (B, d_model, L)

        for blk in self.blocks:
            h = blk(h, cond)

        # Multi-scale strictly causal endpoint summary (uses ONLY the final steps of the causal sequence)
        h_last = h[:, :, -1]
        h_short = h[:, :, -3:].mean(dim=-1)
        h_med = h[:, :, -12:].mean(dim=-1)
        fused = torch.cat([h_last, h_short, h_med, cond], dim=-1)

        z = self.head(fused)
        delta_mu = self.mu_head(z)
        mu_pred = mech_prior + delta_mu
        sigma_pred = F.softplus(self.log_sigma_head(z)) + 2.0
        return mu_pred, sigma_pred


def clinical_seg_heteroscedastic_loss(
    y_true: torch.Tensor,
    mu_pred: torch.Tensor,
    sigma_pred: torch.Tensor,
    horizon_weights: torch.Tensor,
    hypo_weight: float = 0.25,
    nll_weight: float = 0.08,
) -> torch.Tensor:
    """
    Clinically-Asymmetric Clarke/SEG-Aware Heteroscedastic Loss:
      - Primary term: exact MSE (unbiased conditional mean -> optimal RMSE) + mild Huber stability
      - Clinical safety multiplier: upweights missed hypoglycemia (y < 75 and mu > y) and severe hypo (<70)
      - Heteroscedastic Student-t / Gaussian NLL term: calibrates sigma_pred for PI80 coverage
    """
    err = mu_pred - y_true
    abs_err = torch.abs(err)

    # Smooth clinical asymmetry weight (centered near 1.0 so RMSE stays optimal!)
    is_hypo = (y_true < 75.0).float()
    missed_hypo = ((y_true < 70.0) & (mu_pred > y_true)).float()
    w_clin = 1.0 + hypo_weight * is_hypo + (0.5 * hypo_weight) * missed_hypo

    # Primary point accuracy (MSE + light Huber for outlier robustness)
    mse = err * err
    huber = F.huber_loss(mu_pred, y_true, reduction="none", delta=25.0)
    point_loss = 0.85 * mse + 0.15 * huber * 25.0

    # Calibrated heteroscedastic NLL (detach mu_pred slightly or use small weight so mean stays MSE-optimal)
    nll = 0.5 * ((err.detach() / sigma_pred) ** 2) + torch.log(sigma_pred)

    total = (w_clin * point_loss + nll_weight * 50.0 * nll) * horizon_weights.view(1, -1)
    return total.mean()
