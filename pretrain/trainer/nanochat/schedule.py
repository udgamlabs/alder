"""Per-update schedule used by the trainer and its fork continuity test."""
import math
from dataclasses import dataclass


def scaled_decay(base, batch, reference_batch, reference_tokens, horizon):
    return base * math.sqrt(batch / reference_batch) * (reference_tokens / (batch * horizon))


@dataclass
class Schedule:
    end: int
    horizon: int
    warmup_frac: float
    warmup_steps: int
    warmdown_ratio: float
    final_lr_frac: float
    muon_momentum: float
    decay: float
    flat: bool

    def get_lr_multiplier(self, it):
        warmup_iters = round(self.warmup_frac * self.horizon) if self.warmup_frac >= 0 else self.warmup_steps
        warmdown_iters = round(self.warmdown_ratio * self.end)
        if it < warmup_iters:
            return (it + 1) / warmup_iters
        elif it <= self.end - warmdown_iters:
            return 1.0
        else:
            progress = (self.end - it) / warmdown_iters
            return progress * 1.0 + (1 - progress) * self.final_lr_frac

    # Momentum scheduler for Muon optimizer (warms up to 0.97, warms down to 0.90 during LR warmdown)
    def get_muon_momentum(self, it):
        if self.muon_momentum >= 0:   # reasoning-core change (i): fixed momentum (little-lm 0.95)
            return self.muon_momentum
        warmdown_iters = round(self.warmdown_ratio * self.end)
        warmdown_start = self.end - warmdown_iters
        if it < 400:
            frac = it / 400
            return (1 - frac) * 0.85 + frac * 0.97
        elif it >= warmdown_start:
            progress = (it - warmdown_start) / warmdown_iters
            return 0.97 * (1 - progress) + 0.90 * progress
        else:
            return 0.97

    # Weight decay scheduler for Muon optimizer (cosine decay to zero over the course of training)
    def get_weight_decay(self, it):
        if self.flat:
            return self.decay
        return self.decay * 0.5 * (1 + math.cos(math.pi * it / self.end))

    def apply(self, step, groups):
        lrm = self.get_lr_multiplier(step)
        muon_momentum = self.get_muon_momentum(step)
        muon_weight_decay = self.get_weight_decay(step)
        for group in groups:
            group["lr"] = group["initial_lr"] * lrm
            if group.get("hyperball"):   # MuonH: linear decay to 0 over the whole run, no warmup (udgam2/specs/muonh.md)
                group["lr"] = group["initial_lr"] * max(0.0, 1.0 - step / self.end)
            if group['kind'] == 'muon':
                group["momentum"] = muon_momentum
                group["weight_decay"] = muon_weight_decay
        return lrm
