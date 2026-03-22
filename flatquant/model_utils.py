import torch
import transformers
import logging
import os
from flatquant.utils import skip
from flatquant.model_tools.llama_utils import apply_flatquant_to_llama
from flatquant.model_tools.llama31_utils import apply_flatquant_to_llama_31


def skip_initialization():
    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip


def resolve_model_path(model_name):
    if os.path.isdir(model_name):
        ref_file = os.path.join(model_name, "refs", "main")
        snapshots_dir = os.path.join(model_name, "snapshots")
        if os.path.isfile(ref_file) and os.path.isdir(snapshots_dir):
            with open(ref_file) as f:
                snapshot = f.read().strip()
            snapshot_dir = os.path.join(snapshots_dir, snapshot)
            if os.path.isdir(snapshot_dir):
                return snapshot_dir
    return model_name


def get_llama_config(model_name):
    config_dict, _ = transformers.LlamaConfig.get_config_dict(model_name)
    rope_scaling = config_dict.get("rope_scaling")
    if isinstance(rope_scaling, dict):
        rope_type = rope_scaling.get("type", rope_scaling.get("rope_type"))
        factor = rope_scaling.get("factor")
        if rope_type in {"linear", "dynamic"} and factor is not None:
            config_dict["rope_scaling"] = {"type": rope_type, "factor": factor}
        else:
            config_dict["rope_scaling"] = None
    return transformers.LlamaConfig.from_dict(config_dict)


def get_llama(model_name, hf_token):
    model_name = resolve_model_path(model_name)
    skip_initialization()
    config = get_llama_config(model_name)
    config._attn_implementation_internal = "eager"
    model = transformers.LlamaForCausalLM.from_pretrained(model_name,
                                                          torch_dtype='auto',
                                                          config=config,
                                                          use_auth_token=hf_token,
                                                          low_cpu_mem_usage=True)
    model.seqlen = 2048
    logging.info(f'---> Loading {model_name} Model with seq_len: {model.seqlen}')
    return model, apply_flatquant_to_llama


def get_llama_31(model_name, hf_token):
    model_name = resolve_model_path(model_name)
    skip_initialization()
    config = get_llama_config(model_name)
    config._attn_implementation_internal = "eager"
    model = transformers.LlamaForCausalLM.from_pretrained(model_name,
                                                          torch_dtype='auto',
                                                          config=config,
                                                          use_auth_token=hf_token,
                                                          low_cpu_mem_usage=True)
    model.seqlen = 2048
    logging.info(f'---> Loading {model_name} Model with seq_len: {model.seqlen}')
    return model, apply_flatquant_to_llama_31


def get_qwen2(model_name, hf_token):
    model_name = resolve_model_path(model_name)
    skip_initialization()
    try:
        from transformers import Qwen2ForCausalLM
    except ImportError:
        logging.error("Qwen2 model is not available in this version of 'transformers'. Please update the library.")
        raise ImportError("Qwen2 model is not available. Ensure you're using a compatible version of the 'transformers' library.")

    config = transformers.Qwen2Config.from_pretrained(model_name)
    config._attn_implementation_internal = "eager"
    model = Qwen2ForCausalLM.from_pretrained(model_name,
                                                          torch_dtype='auto',
                                                          config=config,
                                                          use_auth_token=hf_token,
                                                          low_cpu_mem_usage=True)
    model.seqlen = 2048
    logging.info(f'---> Loading {model_name} Model with seq_len: {model.seqlen}')

    from flatquant.model_tools.qwen_utils import apply_flatquant_to_qwen
    return model, apply_flatquant_to_qwen


def get_opt(model_name):
    skip_initialization()
    model = transformers.OPTForCausalLM.from_pretrained(model_name,
                                                        torch_dtype='auto',
                                                        low_cpu_mem_usage=True)
    model.seqlen = model.config.max_position_embeddings
    logging.info(f'---> Loading {model_name} Model with seq_len: {model.seqlen}')
    raise NotImplementedError("Post-processing for OPT model is not implemented yet.")


# Unified model loading function
def get_model(model_name, hf_token=None):
    if 'llama-3.1' in model_name.lower():
        return get_llama_31(model_name, hf_token)
    elif 'llama' in model_name:
        return get_llama(model_name, hf_token)
    elif 'qwen-2.5' in model_name:
        return get_qwen2(model_name, hf_token)
    else:
        raise ValueError(f'Unknown model {model_name}')
