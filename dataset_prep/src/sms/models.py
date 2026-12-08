"""Phase 5 networks: the refinement U-Net and the interpolator that wraps RIFE, refinement or the fallback.

All tensors are normalized brightness temperature, x = (T - 180) / 140, shape (B, 1, H, W); t is (B,).

    kind="rife"    fine-tuned RIFE:                      pred = RIFE(I0, I1, t)
    kind="refine"  frozen base + learned correction:     pred = base + UNet([I0, I1, base, t])
                   base="rife" (zero-shot or a fine-tuned checkpoint) or base="blend" (the U-Net fallback)

The U-Net's last layer starts at zero, so a refinement run begins exactly at its base method and can
only move away from it if that lowers the loss.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rife import rife_forward


def conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())


class UNet(nn.Module):
    """A small U-Net (about 2 M parameters at base=32, depth=3); output starts at exactly zero."""

    def __init__(self, in_ch: int, base: int = 32, depth: int = 3):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]
        self.depth = depth
        self.inc = conv_block(in_ch, chs[0])
        self.downs = nn.ModuleList([conv_block(chs[i], chs[i + 1]) for i in range(depth)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2) for i in reversed(range(depth))])
        self.up_blocks = nn.ModuleList([conv_block(chs[i] * 2, chs[i]) for i in reversed(range(depth))])
        self.out = nn.Conv2d(chs[0], 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2:]
        m = 2 ** self.depth
        x = F.pad(x, (0, -W % m, 0, -H % m), mode="replicate")
        skips = [self.inc(x)]
        for down in self.downs:
            skips.append(down(F.max_pool2d(skips[-1], 2)))
        h = skips.pop()
        for up, block in zip(self.ups, self.up_blocks):
            h = block(torch.cat([up(h), skips.pop()], dim=1))
        return self.out(h)[..., :H, :W]


class Interpolator(nn.Module):
    """One trainable interpolation model; see the module docstring for the kinds."""

    def __init__(self, kind: str, rife_model=None, base: str = "rife", unet_base: int = 32, context: bool = False):
        super().__init__()
        if kind not in ("rife", "refine"):
            raise ValueError(f"kind must be rife or refine, not {kind!r}")
        if base not in ("rife", "blend"):
            raise ValueError(f"base must be rife or blend, not {base!r}")
        if (kind == "rife" or base == "rife") and rife_model is None:
            raise ValueError("a RIFE model is needed for kind=rife or base=rife")
        if context and kind != "refine":
            raise ValueError("neighbour frames are used only by the refinement network")
        self.kind, self.base, self.context = kind, base, context
        self._rife = rife_model                          # Practical-RIFE's Model (a plain object)
        self.flownet = rife_model.flownet if rife_model is not None else None  # its nn.Module, registered here
        self.refine = UNet(in_ch=6 if context else 4, base=unet_base) if kind == "refine" else None
        if kind == "refine" and self.flownet is not None:
            for p in self.flownet.parameters():       # the base stays frozen while the U-Net learns
                p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.kind == "refine" and self.flownet is not None:
            self.flownet.eval()                        # a frozen base always runs in eval mode
        return self

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def base_prediction(self, I0: torch.Tensor, I1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self.base == "blend":
            tt = t.view(-1, 1, 1, 1)
            return (1 - tt) * I0 + tt * I1
        return rife_forward(self._rife, I0, I1, t)

    def forward(self, I0: torch.Tensor, I1: torch.Tensor, t: torch.Tensor, I_m1=None, I_2=None) -> torch.Tensor:
        if self.kind == "rife":
            return rife_forward(self._rife, I0, I1, t)
        with torch.no_grad():
            base = self.base_prediction(I0, I1, t)
        tmap = t.view(-1, 1, 1, 1).expand_as(I0)
        frames = [I_m1, I0, I1, I_2] if self.context else [I0, I1]
        return base + self.refine(torch.cat([*frames, base, tmap], dim=1))

    def trainable_state(self) -> dict:
        """Only what this run learned: RIFE's weights for kind=rife, the U-Net's for kind=refine."""
        return (self.flownet if self.kind == "rife" else self.refine).state_dict()
