import math
import torch
import torch.nn as nn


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
    for module in model.modules():
        state = getattr(module, "rsparse_state", None)
        if isinstance(state, RSparseState):
            yield module


@torch.no_grad()
def calibrate_rsparse(model, dataloader, dev):
    modules = list(iter_rsparse_modules(model))
    if not modules:
        return

    for module in modules:
        module.rsparse_state.prepare(module.linear.weight.data.detach())
        module.rsparse_state.set_enabled(False)
        module.rsparse_state.reset_collection()

    model.eval()
    model.to(dev)
    for batch in dataloader:
        sample = batch[0] if isinstance(batch, (list, tuple)) else batch
        model(sample.to(dev))

    for module in modules:
        module.rsparse_state.finish_collection()
        module.rsparse_state.set_enabled(True)
