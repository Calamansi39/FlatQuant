import torch
import torch.nn as nn
import torch.nn.functional as F

from flatquant.quant_utils import WeightQuantizer, ActivationQuantizer
from flatquant.flat_utils import kronecker_matmul
from flatquant.rsparse_utils import RSparseState

class FlatQuantizedLinear(nn.Module):
    def __init__(self, args, linear: nn.Linear):
        super(FlatQuantizedLinear, self).__init__()
        self.args = args
        self.linear = linear

        self.weight_quantizer = WeightQuantizer()
        self.weight_quantizer.configure(args.w_bits, perchannel=True, sym=not(args.w_asym), mse=False)
        self.act_quantizer = ActivationQuantizer(bits=args.a_bits, sym=not(args.a_asym), lac=args.lac, groupsize=args.a_groupsize, )
        self.rsparse_pre_transform = getattr(args, "rsparse_pre_transform", False)
        self.rsparse_state = RSparseState(
            target_sparsity=args.rsparse_sparsity,
            sparse_ratio=args.rsparse_sparse_ratio,
            max_samples=args.rsparse_max_samples,
            prefill_ratio=args.rsparse_prefill_ratio,
        ) if getattr(args, "rsparse", False) else None
        if self.rsparse_state is not None:
            self.register_buffer("rsparse_orig_weight", torch.empty(0), persistent=False)
            self.register_buffer("rsparse_dense_weight", torch.empty(0), persistent=False)

        self.lwc = args.lwc
        if self.lwc:
            lwc_dim = self.linear.weight.shape[0] if self.lwc else -1
            init_value = 4.
            self.clip_factor_w_max = nn.Parameter(torch.ones((lwc_dim, 1))*init_value, requires_grad=True)
            self.clip_factor_w_min = nn.Parameter(torch.ones((lwc_dim, 1))*init_value, requires_grad=True)
            self.sigmoid = nn.Sigmoid()

        self._eval_mode = False

    def apply_wclip(self, weight):
        wmin, wmax = weight.min(1, keepdim=True)[0], weight.max(1, keepdim=True)[0]
        wmax *= self.sigmoid(self.clip_factor_w_max)
        wmin *= self.sigmoid(self.clip_factor_w_min)
        weight = torch.clamp(weight, min=wmin, max=wmax)
        return weight

    def apply_trans(self, weight, qa_trans):
        if isinstance(qa_trans, list):
            weight = kronecker_matmul(weight, qa_trans[0].to(weight), qa_trans[1].to(weight))
        else:
            weight = qa_trans(weight, inv_t=True)
        return weight

    def _ori_forward(self, hidden_states):
        return self.linear(hidden_states)

    def _train_forward(self, hidden_states, qa_trans=None, out_trans=None):
        weight = self.linear.weight.data
        # quantization-adaptive transform
        if qa_trans is not None:
            weight = self.apply_trans(weight, qa_trans)
        # learnable weight clipping 
        if self.lwc:
            weight = self.apply_wclip(weight)
        if out_trans is not None:
            weight = out_trans(weight.T).T
        
        # quantize weight
        self.weight_quantizer.find_params(weight)
        weight = self.weight_quantizer(weight)
        # quantize activation
        hidden_states = self.act_quantizer(hidden_states)

        if out_trans is not None and self.linear.bias is not None:
            bias = out_trans(self.linear.bias.data)
        else:
            bias = self.linear.bias
        output = F.linear(hidden_states, weight, bias)
        return output

    def forward(self, hidden_states, qa_trans=None, out_trans=None):
        if not self._eval_mode:
            return self._train_forward(hidden_states, qa_trans=qa_trans, out_trans=out_trans)
        else:
            return self._eval_forward(hidden_states)

    def _eval_forward(self, hidden_states):
        if self.rsparse_state is not None and (self.rsparse_state.enabled or self.rsparse_state.collecting):
            return self._eval_forward_rsparse(hidden_states)
        x_dtype = hidden_states.dtype
        hidden_states = self.act_quantizer(hidden_states).to(x_dtype)

        output = self.linear(hidden_states)
        return output

    def _eval_forward_rsparse(self, hidden_states):
        if self.rsparse_pre_transform:
            return self._eval_forward_rsparse_pretransform(hidden_states)
        x_dtype = hidden_states.dtype
        state = self.rsparse_state
        if state.collecting:
            state._collect_samples(hidden_states)
            dense_quantized = self.act_quantizer(hidden_states).to(x_dtype)
            return self.linear(dense_quantized)

        if hidden_states.size(1) > 1:
            if state.prefill_ratio >= 1:
                dense_prefix = hidden_states.size(1)
            else:
                dense_prefix = int(hidden_states.size(1) * max(1 - state.prefill_ratio, 0.0))
            prefix = hidden_states[:, :dense_prefix, :]
            suffix = hidden_states[:, dense_prefix:, :]
            outputs = []
            if prefix.numel() > 0:
                prefix_q = self.act_quantizer(prefix).to(x_dtype)
                outputs.append(self.linear(prefix_q))
            if suffix.numel() > 0:
                outputs.append(self._eval_forward_rsparse_suffix(suffix, x_dtype))
            return torch.cat(outputs, dim=1) if len(outputs) > 1 else outputs[0]
        return self._eval_forward_rsparse_suffix(hidden_states, x_dtype)

    def _eval_forward_rsparse_suffix(self, hidden_states, x_dtype):
        state = self.rsparse_state
        scaled = hidden_states * state.scale.to(hidden_states).view(1, 1, -1)
        mask = (scaled.abs() > state.threshold.to(hidden_states)).to(hidden_states.dtype)
        quantized = self.act_quantizer(hidden_states).to(x_dtype)

        sparse_output = self.linear(quantized * mask)
        if state.rank <= 0 or state.V.numel() == 0:
            return sparse_output

        # Keep the residual branch faithful to the original R-Sparse logic:
        # use the unquantized masked input and execute the low-rank path in bf16.
        low_rank_dtype = torch.bfloat16
        low_rank_input = (hidden_states * (1 - mask)).to(low_rank_dtype)
        factors = state.V.to(low_rank_dtype).to(low_rank_input.device)
        factors = factors * state.S.to(low_rank_dtype).to(low_rank_input.device).unsqueeze(0)
        low_rank_output = torch.matmul(torch.matmul(low_rank_input, factors), state.U.to(low_rank_dtype).to(low_rank_input.device).T)
        return sparse_output.to(low_rank_output.dtype) + low_rank_output

    def _dense_eval_from_pretransform(self, hidden_states, transform_fn=None):
        if transform_fn is not None:
            hidden_states = transform_fn(hidden_states)
        x_dtype = hidden_states.dtype
        hidden_states = self.act_quantizer(hidden_states).to(x_dtype)
        return self.linear(hidden_states)

    def _dense_train_from_pretransform(self, hidden_states, transform_fn=None):
        if transform_fn is not None:
            hidden_states = transform_fn(hidden_states)
        return self._train_forward(hidden_states)

    def _eval_forward_rsparse_pretransform(self, hidden_states, transform_fn=None):
        state = self.rsparse_state
        if state.collecting:
            state._collect_samples(hidden_states)
            return self._dense_eval_from_pretransform(hidden_states, transform_fn=transform_fn)

        if hidden_states.size(1) > 1:
            if state.prefill_ratio >= 1:
                dense_prefix = hidden_states.size(1)
            else:
                dense_prefix = int(hidden_states.size(1) * max(1 - state.prefill_ratio, 0.0))
            prefix = hidden_states[:, :dense_prefix, :]
            suffix = hidden_states[:, dense_prefix:, :]
            outputs = []
            if prefix.numel() > 0:
                outputs.append(self._dense_eval_from_pretransform(prefix, transform_fn=transform_fn))
            if suffix.numel() > 0:
                outputs.append(self._eval_forward_rsparse_pretransform_suffix(suffix, transform_fn=transform_fn))
            return torch.cat(outputs, dim=1) if len(outputs) > 1 else outputs[0]
        return self._eval_forward_rsparse_pretransform_suffix(hidden_states, transform_fn=transform_fn)

    def _eval_forward_rsparse_pretransform_suffix(self, hidden_states, transform_fn=None):
        state = self.rsparse_state
        scaled = hidden_states * state.scale.to(hidden_states).view(1, 1, -1)
        mask = (scaled.abs() > state.threshold.to(hidden_states)).to(hidden_states.dtype)
        sparse_output = self._dense_eval_from_pretransform(hidden_states * mask, transform_fn=transform_fn)
        if state.rank <= 0 or state.V.numel() == 0:
            return sparse_output

        low_rank_dtype = torch.bfloat16
        low_rank_input = (hidden_states * (1 - mask)).to(low_rank_dtype)
        factors = state.V.to(low_rank_dtype).to(low_rank_input.device)
        factors = factors * state.S.to(low_rank_dtype).to(low_rank_input.device).unsqueeze(0)
        low_rank_output = torch.matmul(torch.matmul(low_rank_input, factors), state.U.to(low_rank_dtype).to(low_rank_input.device).T)
        return sparse_output.to(low_rank_output.dtype) + low_rank_output

    def _train_forward_rsparse_pretransform(self, hidden_states, transform_fn=None):
        state = self.rsparse_state
        if state.collecting:
            state._collect_samples(hidden_states)
            return self._dense_train_from_pretransform(hidden_states, transform_fn=transform_fn)
        if not state.enabled or state.scale.numel() == 0:
            return self._dense_train_from_pretransform(hidden_states, transform_fn=transform_fn)

        if hidden_states.size(1) > 1:
            if state.prefill_ratio >= 1:
                dense_prefix = hidden_states.size(1)
            else:
                dense_prefix = int(hidden_states.size(1) * max(1 - state.prefill_ratio, 0.0))
            prefix = hidden_states[:, :dense_prefix, :]
            suffix = hidden_states[:, dense_prefix:, :]
            outputs = []
            if prefix.numel() > 0:
                outputs.append(self._dense_train_from_pretransform(prefix, transform_fn=transform_fn))
            if suffix.numel() > 0:
                outputs.append(self._train_forward_rsparse_pretransform_suffix(suffix, transform_fn=transform_fn))
            return torch.cat(outputs, dim=1) if len(outputs) > 1 else outputs[0]
        return self._train_forward_rsparse_pretransform_suffix(hidden_states, transform_fn=transform_fn)

    def _train_forward_rsparse_pretransform_suffix(self, hidden_states, transform_fn=None):
        state = self.rsparse_state
        scaled = hidden_states * state.scale.to(hidden_states).view(1, 1, -1)
        mask = (scaled.abs() > state.threshold.to(hidden_states)).to(hidden_states.dtype)
        sparse_output = self._dense_train_from_pretransform(hidden_states * mask, transform_fn=transform_fn)
        if state.rank <= 0 or state.V.numel() == 0:
            return sparse_output

        low_rank_dtype = torch.bfloat16
        low_rank_input = (hidden_states * (1 - mask)).to(low_rank_dtype)
        factors = state.V.to(low_rank_dtype).to(low_rank_input.device)
        factors = factors * state.S.to(low_rank_dtype).to(low_rank_input.device).unsqueeze(0)
        low_rank_output = torch.matmul(torch.matmul(low_rank_input, factors), state.U.to(low_rank_dtype).to(low_rank_input.device).T)
        return sparse_output.to(low_rank_output.dtype) + low_rank_output

    def forward_pretransform_rsparse(self, hidden_states, transform_fn=None):
        if self.rsparse_state is None:
            return self._dense_eval_from_pretransform(hidden_states, transform_fn=transform_fn)
        if not self._eval_mode:
            return self._train_forward_rsparse_pretransform(hidden_states, transform_fn=transform_fn)
        if not (self.rsparse_state.enabled or self.rsparse_state.collecting) or self.rsparse_state.scale.numel() == 0:
            return self._dense_eval_from_pretransform(hidden_states, transform_fn=transform_fn)
        return self._eval_forward_rsparse_pretransform(hidden_states, transform_fn=transform_fn)

    def reparameterize(self, qa_trans=None, out_trans=None):
        weight = self.linear.weight.data
        ori_dtype = weight.dtype
        orig_weight = weight.detach().clone()
        weight = weight.to(torch.float64)
        # quantization-adaptive transform
        if qa_trans is not None:
            weight = self.apply_trans(weight, qa_trans)
        if self.lwc:
            weight = self.apply_wclip(weight)
        if out_trans is not None:
            weight = out_trans(weight.T).T
        if out_trans is not None and self.linear.bias is not None:
            self.linear.bias.data = out_trans(self.linear.bias.data)
        
        self.linear.weight.data = weight.to(ori_dtype)
        if self.rsparse_state is not None:
            self.rsparse_orig_weight = orig_weight
            self.rsparse_dense_weight = self.linear.weight.data.detach().clone()
        self._eval_mode = True
