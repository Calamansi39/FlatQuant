import math

import torch
import torch.nn as nn


def build_teal_sparsifier(args):
    if not getattr(args, "teal", False):
        return None
    return TealInputSparsifier(
        target_sparsity=args.teal_sparsity,
        max_samples=args.teal_max_samples,
        apply_prefill=args.teal_apply_prefill,
        prefill_keep_ratio=args.teal_prefill_keep_ratio,
    )


class TealInputSparsifier(nn.Module):
    def __init__(self, target_sparsity=0.5, max_samples=200000, apply_prefill=False, prefill_keep_ratio=0.5):
        super().__init__()
        self.target_sparsity = target_sparsity
        self.max_samples = max_samples
        self.apply_prefill = apply_prefill
        self.prefill_keep_ratio = prefill_keep_ratio
        self.register_buffer("threshold", torch.tensor(0.0))
        self.enabled = False
        self.collecting = False
        self._samples = []
        self._num_samples = 0

    def reset_collection(self):
        self._samples = []
        self._num_samples = 0
        self.collecting = True

    def finish_collection(self):
        self.collecting = False
        if not self._samples:
            self.threshold.zero_()
            return
        samples = torch.cat(self._samples, dim=0).float()
        q = min(max(self.target_sparsity, 0.0), 0.9999)
        self.threshold.fill_(torch.quantile(samples, q).item())
        self._samples = []
        self._num_samples = 0

    def set_enabled(self, enabled=True):
        self.enabled = enabled

    def _collect_samples(self, x):
        if self._num_samples >= self.max_samples:
            return
        flat = x.detach().abs().reshape(-1)
        if flat.numel() == 0:
            return
        remaining = self.max_samples - self._num_samples
        step = max(math.ceil(flat.numel() / max(remaining, 1)), 1)
        sampled = flat[::step][:remaining].cpu()
        self._samples.append(sampled)
        self._num_samples += sampled.numel()

    def _apply_mask(self, x):
        if not self.enabled or self.threshold.item() <= 0:
            return x
        mask = x.abs() > self.threshold.to(x.device, x.dtype)
        return x * mask

    def forward(self, x):
        if self.collecting:
            self._collect_samples(x)
        if x.size(1) > 1 and not self.apply_prefill:
            return x
        if x.size(1) > 1 and self.apply_prefill:
            dense_prefix = int(x.size(1) * self.prefill_keep_ratio)
            suffix = self._apply_mask(x[:, dense_prefix:, :])
            return torch.cat([x[:, :dense_prefix, :], suffix], dim=1)
        return self._apply_mask(x)


def iter_teal_sparsifiers(model):
    for module in model.modules():
        if isinstance(module, TealInputSparsifier):
            yield module


@torch.no_grad()
def calibrate_teal(model, dataloader, dev):
    sparsifiers = list(iter_teal_sparsifiers(model))
    if not sparsifiers:
        return
    for module in sparsifiers:
        module.set_enabled(False)
        module.reset_collection()

    model.eval()
    model.to(dev)
    for batch in dataloader:
        sample = batch[0] if isinstance(batch, (list, tuple)) else batch
        model(sample.to(dev))

    for module in sparsifiers:
        module.finish_collection()
        module.set_enabled(True)
