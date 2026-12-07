"""Cosine-schedule DDPM training loss and deterministic DDIM sampling with CFG."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DDIM_STEPS, GUIDANCE_SCALE, NUM_TIMESTEPS


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    ac = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi / 2) ** 2
    ac = ac / ac[0]
    return (1 - ac[1:] / ac[:-1]).clamp(1e-8, 0.999)


class Diffusion:
    def __init__(self, timesteps: int = NUM_TIMESTEPS, device: str = "cpu"):
        self.timesteps = timesteps
        betas = cosine_beta_schedule(timesteps).to(device)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.sqrt_ac = torch.sqrt(self.alphas_cumprod)
        self.sqrt_1mac = torch.sqrt(1.0 - self.alphas_cumprod)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        a = self.sqrt_ac[t]
        b = self.sqrt_1mac[t]
        while a.ndim < x0.ndim:
            a = a.unsqueeze(-1)
            b = b.unsqueeze(-1)
        return a * x0 + b * noise

    def training_loss(self, model: nn.Module, x0: torch.Tensor, t: torch.Tensor,
                      text_ids: torch.Tensor, T: int | None = None,
                      noise: torch.Tensor | None = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        pred = model(xt, t, text_ids, T=T)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def sample(self, model: nn.Module, shape: tuple[int, ...], text_ids: torch.Tensor,
               null_text_ids: torch.Tensor, steps: int = DDIM_STEPS,
               guidance: float = GUIDANCE_SCALE, T: int | None = None,
               init_noise: torch.Tensor | None = None,
               start_t: int | None = None) -> torch.Tensor:
        """Deterministic DDIM sampling. shape is [B,3,H,W] or [B,T,3,H,W].

        start_t < timesteps-1 turns this into an SDEdit-style refinement pass:
        init_noise must then be a noised clean video (see eval.refine).
        """
        device = text_ids.device
        x = init_noise if init_noise is not None else torch.randn(shape, device=device)
        t0 = self.timesteps - 1 if start_t is None else start_t
        ts = torch.linspace(t0, 0, steps + 1, device=device).long()
        for i in range(steps):
            t_batch = ts[i].expand(shape[0])
            if guidance > 1.0:
                eps_cond = model(x, t_batch, text_ids, T=T)
                eps_uncond = model(x, t_batch, null_text_ids, T=T)
                eps = eps_uncond + guidance * (eps_cond - eps_uncond)
            else:
                eps = model(x, t_batch, text_ids, T=T)

            ac_t = self.alphas_cumprod[ts[i]]
            ac_prev = self.alphas_cumprod[ts[i + 1]]
            x0 = (x - torch.sqrt(1.0 - ac_t) * eps) / torch.sqrt(ac_t)
            x0 = x0.clamp(-1.0, 1.0)
            eps = (x - torch.sqrt(ac_t) * x0) / torch.sqrt(1.0 - ac_t)
            x = torch.sqrt(ac_prev) * x0 + torch.sqrt(1.0 - ac_prev) * eps
        return x.clamp(-1.0, 1.0)
