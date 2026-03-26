import math
import os
import torch
import torch.nn as nn
import numpy as np


class RSparseState(nn.Module):
    def __init__(self, target_sparsity=0.5, sparse_ratio=0.5, max_samples=200000, prefill_ratio=0.5):
        super().__init__()
        self.target_sparsity = target_sparsity
        self.sparse_ratio = sparse_ratio
        self.max_samples = max_samples
        self.prefill_ratio = prefill_ratio
        self.register_buffer("threshold", torch.tensor(0.0))
        self.register_buffer("scale", torch.empty(0), persistent=False)
        self.register_buffer("U", torch.empty(0), persistent=False)
        self.register_buffer("S", torch.empty(0), persistent=False)
        self.register_buffer("V", torch.empty(0), persistent=False)
        self.enabled = False
        self.collecting = False
        self.rank = 0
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
        sparse_target = 1 - (1 - self.target_sparsity) * self.sparse_ratio
        q = min(max(sparse_target, 0.0), 0.9999)
        self.threshold.fill_(torch.quantile(samples, q).item())
        self._samples = []
        self._num_samples = 0

    def set_enabled(self, enabled=True):
        self.enabled = enabled

    def _collect_samples(self, x):
        if self._num_samples >= self.max_samples or self.scale.numel() == 0:
            return
        scaled = (x.detach() * self.scale.to(x).view(1, 1, -1)).abs().reshape(-1)
        if scaled.numel() == 0:
            return
        remaining = self.max_samples - self._num_samples
        step = max(math.ceil(scaled.numel() / max(remaining, 1)), 1)
        sampled = scaled[::step][:remaining].cpu()
        self._samples.append(sampled)
        self._num_samples += sampled.numel()

    def prepare(self, weight):
        out_features, in_features = weight.shape
        channels = max(int(in_features * (1 - self.target_sparsity) * self.sparse_ratio), 1)
        overall_budget = in_features * out_features * (1 - self.target_sparsity)
        sparse_budget = channels * out_features
        low_rank_budget = max(overall_budget - sparse_budget, 0)
        self.rank = max(int(low_rank_budget / max(in_features + out_features, 1)), 0)

        if self.rank == 0:
            self.scale = torch.ones(in_features, dtype=weight.dtype, device=weight.device)
            self.U = torch.empty(0, dtype=weight.dtype, device=weight.device)
            self.S = torch.empty(0, dtype=weight.dtype, device=weight.device)
            self.V = torch.empty(0, dtype=weight.dtype, device=weight.device)
            return

        w = weight.float()
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        rank = min(self.rank, s.numel())
        self.rank = rank
        self.U = u[:, :rank].to(weight.dtype).to(weight.device)
        self.S = s[:rank].to(weight.dtype).to(weight.device)
        self.V = vh[:rank, :].T.to(weight.dtype).to(weight.device)
        self.scale = (self.V * self.S.unsqueeze(0)).norm(dim=1).clamp(min=1e-6)


def iter_rsparse_modules(model):
    module_order = {
        "self_attn.q_proj": 0,
        "self_attn.k_proj": 1,
        "self_attn.v_proj": 2,
        "self_attn.o_proj": 3,
        "mlp.gate_proj": 4,
        "mlp.up_proj": 5,
        "mlp.down_proj": 6,
    }
    found = []
    for name, module in model.named_modules():
        state = getattr(module, "rsparse_state", None)
        if isinstance(state, RSparseState):
            found.append((name, module))

    def sort_key(item):
        name, _ = item
        parts = name.split(".")
        layer_idx = next((int(parts[i + 1]) for i, p in enumerate(parts[:-1]) if p == "layers"), -1)
        suffix = ".".join(parts[-2:])
        return (layer_idx, module_order.get(suffix, 999), name)

    for item in sorted(found, key=sort_key):
        yield item


def _load_sparse_config(path):
    if path is None:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(f"R-Sparse sparse config file not found: {path}")
    config = np.loadtxt(path, dtype=np.float64).reshape(-1)
    if config.size % 2 != 0:
        raise ValueError(f"R-Sparse sparse config must contain alpha/s pairs, got {config.size} values from {path}")
    return config


def _apply_sparse_config(modules, sparse_config):
    if sparse_config is None:
        return
    if sparse_config.size != len(modules) * 2:
        raise ValueError(
            f"R-Sparse sparse config size mismatch: got {sparse_config.size // 2} pairs "
            f"for {len(modules)} modules"
        )
    for idx, (_, module) in enumerate(modules):
        alpha = float(sparse_config[idx * 2])
        target_s = float(sparse_config[idx * 2 + 1])
        module.rsparse_state.sparse_ratio = alpha
        module.rsparse_state.target_sparsity = 1 - (1 - target_s) * alpha


@torch.no_grad()
def calibrate_rsparse(model, dataloader, dev, sparse_config_path=None):
    modules = list(iter_rsparse_modules(model))
    if not modules:
        return

    sparse_config = _load_sparse_config(sparse_config_path)
    _apply_sparse_config(modules, sparse_config)

    for _, module in modules:
        orig_weight = getattr(module, "rsparse_orig_weight", torch.empty(0, device=module.linear.weight.device))
        dense_weight = getattr(module, "rsparse_dense_weight", torch.empty(0, device=module.linear.weight.device))
        if getattr(module, "rsparse_pre_transform", False) and orig_weight.numel() != 0:
            dense_weight = orig_weight
        elif dense_weight.numel() == 0:
            dense_weight = module.linear.weight.data.detach()
        module.rsparse_state.prepare(dense_weight)
        module.rsparse_state.set_enabled(False)
        module.rsparse_state.reset_collection()

    model.eval()
    model.to(dev)
    for batch in dataloader:
        sample = batch[0] if isinstance(batch, (list, tuple)) else batch
        model(sample.to(dev))

    for _, module in modules:
        module.rsparse_state.finish_collection()
        module.rsparse_state.set_enabled(True)
