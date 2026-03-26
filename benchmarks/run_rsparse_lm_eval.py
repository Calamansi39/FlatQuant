import argparse
import json
import os
import sys

import transformers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

LM_EVAL_REPO = os.environ.get("LM_EVAL_REPO", "/gemini/code/NMSparsity/lm-evaluation-harness")
if os.path.isdir(LM_EVAL_REPO) and LM_EVAL_REPO not in sys.path:
    sys.path.insert(0, LM_EVAL_REPO)

import flatquant.args_utils as args_utils
import flatquant.data_utils as data_utils
import flatquant.flat_utils as flat_utils
import flatquant.model_utils as model_utils
import flatquant.rsparse_utils as rsparse_utils
import flatquant.utils as utils
import gptq_utils
import lm_eval
from lm_eval import tasks as lm_eval_tasks
from lm_eval.models.huggingface import HFLM


def parse_runner_args():
    parser = argparse.ArgumentParser(description="Run FlatQuant+R-Sparse lm_eval benchmarks.")
    parser.add_argument("--model", required=True, help="Model path or HF name.")
    parser.add_argument("--matrix_path", required=True, help="Path to FlatQuant matrix directory.")
    parser.add_argument("--tasks", nargs="+", required=True, help="lm_eval task names.")
    parser.add_argument("--output_json", required=True, help="Where to write JSON results.")
    parser.add_argument("--limit", type=float, default=None, help="Optional sample limit for smoke tests.")
    parser.add_argument("--lm_eval_batch_size", type=int, default=8)
    parser.add_argument("--distribute_model", action="store_true")
    parser.add_argument("--rsparse_sparsity", type=float, default=0.5)
    parser.add_argument("--rsparse_sparse_ratio", type=float, default=0.5)
    parser.add_argument("--rsparse_sparse_config_file", type=str, default=None)
    parser.add_argument("--rsparse_max_samples", type=int, default=200000)
    parser.add_argument("--rsparse_prefill_ratio", type=float, default=0.1)
    parser.add_argument("--rsparse_pre_transform", action="store_true")
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--cali_dataset", type=str, default="wikitext2")
    parser.add_argument("--hf_token", type=str, default=None)
    return parser.parse_args()


def build_flatquant_args(runner_args):
    sys.argv = [
        "run_rsparse_lm_eval",
        "--model", runner_args.model,
        "--w_bits", "4",
        "--a_bits", "4",
        "--gptq",
        "--lwc",
        "--lac",
        "--cali_trans",
        "--add_diag",
        "--reload_matrix",
        "--matrix_path", runner_args.matrix_path,
        "--rsparse",
        "--rsparse_sparsity", str(runner_args.rsparse_sparsity),
        "--rsparse_sparse_ratio", str(runner_args.rsparse_sparse_ratio),
        "--rsparse_max_samples", str(runner_args.rsparse_max_samples),
        "--rsparse_prefill_ratio", str(runner_args.rsparse_prefill_ratio),
        "--cali_dataset", runner_args.cali_dataset,
        "--nsamples", str(runner_args.nsamples),
        "--lm_eval_batch_size", str(runner_args.lm_eval_batch_size),
    ]
    if runner_args.distribute_model:
        sys.argv.append("--distribute_model")
    if runner_args.rsparse_pre_transform:
        sys.argv.append("--rsparse_pre_transform")
    if runner_args.rsparse_sparse_config_file:
        sys.argv.extend(["--rsparse_sparse_config_file", runner_args.rsparse_sparse_config_file])
    if runner_args.hf_token:
        sys.argv.extend(["--hf_token", runner_args.hf_token])
    args, logger = args_utils.parser_gen()
    return args, logger


def register_requested_tasks(task_names):
    task_root = os.path.join(os.path.dirname(lm_eval.__file__), "tasks")
    required_dirs = set()
    for task_name in task_names:
        if task_name in {"arc_challenge", "arc_easy"}:
            required_dirs.add(os.path.join(task_root, "arc"))
        elif task_name == "boolq":
            required_dirs.add(os.path.join(task_root, "super_glue"))
        elif task_name == "rte":
            required_dirs.add(os.path.join(task_root, "glue"))
            required_dirs.add(os.path.join(task_root, "super_glue"))
        elif task_name == "openbookqa":
            required_dirs.add(os.path.join(task_root, "openbookqa"))
        elif task_name == "piqa":
            required_dirs.add(os.path.join(task_root, "piqa"))
        elif task_name == "winogrande":
            required_dirs.add(os.path.join(task_root, "winogrande"))
        elif task_name == "mmlu":
            required_dirs.add(os.path.join(task_root, "mmlu"))
    for task_dir in sorted(required_dirs):
        lm_eval_tasks.include_task_folder(task_dir)
        lm_eval_tasks.include_task_folder(task_dir, register_task=False)


def main():
    runner_args = parse_runner_args()
    args, logger = build_flatquant_args(runner_args)
    register_requested_tasks(runner_args.tasks)

    utils.seed_everything(seed=args.seed)
    model, apply_flatquant_to_model = model_utils.get_model(args.model, args.hf_token)
    model.eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model, use_fast=False, use_auth_token=args.hf_token
    )

    trainloader = data_utils.get_loaders(
        args,
        args.cali_dataset,
        tokenizer,
        nsamples=args.nsamples,
        seqlen=model.seqlen,
        eval_mode=False,
    )

    model = apply_flatquant_to_model(args, model)
    flat_utils.load_flat_matrices(args, model, path=args.matrix_path)
    flat_utils.reparameterize_model(model)
    gptq_utils.gptq_fwrd(model, trainloader, utils.DEV, args)
    rsparse_utils.calibrate_rsparse(
        model,
        trainloader,
        utils.DEV,
        sparse_config_path=args.rsparse_sparse_config_file,
    )
    if args.distribute_model:
        utils.distribute_model(model)
    else:
        model.to(utils.DEV)

    hflm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=args.lm_eval_batch_size)

    results = {}
    for task_name in runner_args.tasks:
        logger.info("Evaluating %s", task_name)
        eval_result = lm_eval.simple_evaluate(
            hflm,
            tasks=[task_name],
            batch_size=args.lm_eval_batch_size,
            limit=runner_args.limit,
        )["results"][task_name]
        metric_name = "acc_norm,none" if "acc_norm,none" in eval_result else "acc,none"
        metric_value = eval_result[metric_name] * 100.0
        results[task_name] = {
            "metric": metric_name,
            "value": metric_value,
            "raw": eval_result,
        }
        logger.info("%s %s = %.4f", task_name, metric_name, metric_value)

    summary = {
        "model": runner_args.model,
        "matrix_path": runner_args.matrix_path,
        "tasks": runner_args.tasks,
        "rsparse_sparsity": runner_args.rsparse_sparsity,
        "rsparse_sparse_ratio": runner_args.rsparse_sparse_ratio,
        "rsparse_sparse_config_file": runner_args.rsparse_sparse_config_file,
        "rsparse_prefill_ratio": runner_args.rsparse_prefill_ratio,
        "rsparse_pre_transform": runner_args.rsparse_pre_transform,
        "nsamples": runner_args.nsamples,
        "lm_eval_batch_size": runner_args.lm_eval_batch_size,
        "limit": runner_args.limit,
        "lm_eval_repo": LM_EVAL_REPO,
        "results": results,
    }
    metric_values = [item["value"] for item in results.values()]
    summary["acc_avg"] = sum(metric_values) / len(metric_values) if metric_values else None

    os.makedirs(os.path.dirname(runner_args.output_json), exist_ok=True)
    with open(runner_args.output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
