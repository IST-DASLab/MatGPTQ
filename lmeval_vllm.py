# lmeval.py for packed MatGPTQ checkpoints, served by the vLLM kernel plugin (--model vllm); SLICE_LEVEL picks the bitwidth.
# Copied from https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/__main__.py

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Union
import numpy as np
import torch

# the plugin registers "matgptq_quant" in this process only, so vLLM's engine has to stay in it
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # flashinfer's sampler compiles at first use: needs nvcc
# vLLM's compile-cache key ignores the quant method's code, so a graph cached by the old dequant plugin would be reused
os.environ.setdefault("VLLM_DISABLE_COMPILE_CACHE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "inference_lib"))
import vllm_matgptq  # noqa: E402,F401  registers "matgptq_quant"

from lm_eval import evaluator, utils
from lm_eval.tasks import eval_logger
from lm_eval.tasks import TaskManager
from lm_eval.utils import make_table

try:
    import wandb

    has_wandb = True
except ModuleNotFoundError:
    has_wandb = False

def _handle_non_serializable(o):
    if isinstance(o, np.int64) or isinstance(o, np.int32):
        return int(o)
    elif isinstance(o, set):
        return list(o)
    else:
        return str(o)


def parse_eval_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", "-m", default="vllm", help="Name of model e.g. `vllm`")
    parser.add_argument("--tasks", "-t", default=None, metavar="task1,task2", help="To get full list of tasks, use the command lm-eval --tasks list")
    parser.add_argument("--model_args", "-a", default="", help="Comma separated string arguments for model, e.g. `pretrained=EleutherAI/pythia-160m,dtype=float32`")
    parser.add_argument("--num_fewshot", "-f", type=int, default=None, metavar="N", help="Number of examples in few-shot context")
    parser.add_argument("--batch_size", "-b", type=str, default=1, metavar="auto|auto:N|N", help="Acceptable values are 'auto', 'auto:N' or N, where N is an integer. Default 1.")
    parser.add_argument("--max_batch_size", type=int, default=None, metavar="N", help="Maximal batch size to try with --batch_size auto.")
    parser.add_argument("--device", type=str, default=None, help="Device to use (e.g. cuda, cuda:0, cpu).")
    parser.add_argument("--output_path", "-o", default=None, type=str, metavar="DIR|DIR/file.json", help="The path to the output file where the result metrics will be saved. If the path is a directory and log_samples is true, the results will be saved in the directory. Else the parent directory will be used.")
    parser.add_argument("--limit", "-L", type=float, default=None, metavar="N|0<N<1", help="Limit the number of examples per task. " "If <1, limit is a percentage of the total number of examples.")
    parser.add_argument("--use_cache", "-c", type=str, default=None, metavar="DIR", help="A path to a sqlite db file for caching model responses. `None` if not caching.")
    parser.add_argument("--check_integrity", action="store_true", help="Whether to run the relevant part of the test suite for the tasks.")
    parser.add_argument("--write_out", "-w", action="store_true", default=False, help="Prints the prompt for the first few documents.")
    parser.add_argument("--log_samples", "-s", action="store_true", default=False, help="If True, write out all model outputs and documents for per-sample measurement and post-hoc analysis. Use with --output_path.")
    parser.add_argument("--show_config", action="store_true", default=False, help="If True, shows the the full config of all tasks at the end of the evaluation.")
    parser.add_argument("--include_path", type=str, default=None, metavar="DIR", help="Additional path to include if there are external tasks to include.")
    parser.add_argument("--gen_kwargs", default=None, help=("String arguments for model generation on greedy_until tasks," " e.g. `temperature=0,top_k=0,top_p=0`."))
    parser.add_argument("--verbosity", "-v", type=str.upper, default="INFO", metavar="CRITICAL|ERROR|WARNING|INFO|DEBUG", help="Controls the reported logging error level. Set to DEBUG when testing + adding new task configurations for comprehensive log output.")
    parser.add_argument("--seed", type=int, default=1, help="Seed for reproduction.")
    parser.add_argument("--apply_chat_template", action="store_true", help="Wrap prompts in the model's chat template. Required by the Llama task configs (gsm8k_llama, mmlu_llama, ifeval) on Instruct models.")
    parser.add_argument("--fewshot_as_multiturn", action="store_true", help="Present few-shot examples as separate chat turns. Only meaningful with --apply_chat_template.")
    # Logging params
    parser.add_argument("--log_wandb", default=False, action="store_true", help="Whether to log to W&B")

    return parser.parse_args()


def cli_evaluate(args: Union[argparse.Namespace, None] = None) -> None:
    if not args:
        # we allow for args to be passed externally, else we parse them ourselves
        args = parse_eval_args()
    print(args)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    eval_logger.setLevel(getattr(logging, f"{args.verbosity}"))
    eval_logger.info(f"Verbosity set to {args.verbosity}")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # Register default tasks + any extra paths
    include_paths = [args.include_path] if args.include_path else []
    task_manager = TaskManager(include_path=include_paths, verbosity=args.verbosity)

    if args.log_wandb:
        assert has_wandb, "`wandb` not installed, try pip install `wandb`"
        wandb.init(config=args)

    if args.limit:
        eval_logger.warning(" --limit SHOULD ONLY BE USED FOR TESTING. REAL METRICS SHOULD NOT BE COMPUTED USING LIMIT.")

    if args.tasks is None:
        task_names = None
    elif args.tasks == "list":
        eval_logger.info("Available Tasks:\n - {}".format("\n - ".join(sorted(task_manager.list_all_tasks()))))
        sys.exit()
    else:
        if os.path.isdir(args.tasks):
            import glob

            task_names = []
            yaml_path = os.path.join(args.tasks, "*.yaml")
            for yaml_file in glob.glob(yaml_path):
                config = utils.load_yaml_config(yaml_file)
                task_names.append(config)
        else:
            task_names = args.tasks.split(",")
            task_missing = [task for task in task_names if task not in task_manager.list_all_tasks() and "*" not in task]

            if task_missing:
                missing = ", ".join(task_missing)
                eval_logger.error(f"Tasks were not found: {missing}\n{utils.SPACING}Try `lm-eval --tasks list` for list of available tasks")
                raise ValueError(f"Tasks not found: {missing}. Try `lm-eval --tasks list` for list of available tasks, or '--verbosity DEBUG' to troubleshoot task registration issues.")


    if args.output_path:
        path = Path(args.output_path)
        if path.is_file() or Path(args.output_path).joinpath(f"seed{args.seed}.json").is_file():
            eval_logger.warning(f"File already exists at {path}. Results will be overwritten.")
            output_path_file = path.joinpath(f"seed{args.seed}.json")
            assert not path.is_file(), "File already exists"
        elif path.suffix in (".json", ".jsonl"):
            output_path_file = path
            path.parent.mkdir(parents=True, exist_ok=True)
            path = path.parent
        else:
            path.mkdir(parents=True, exist_ok=True)
            output_path_file = path.joinpath(f"seed{args.seed}.json")
    elif args.log_samples and not args.output_path:
        assert args.output_path, "Specify --output_path"

    eval_logger.info(f"Selected Tasks: {task_names}")

    results = evaluator.simple_evaluate(
        model=args.model,
        model_args=args.model_args,
        tasks=task_names,
        num_fewshot=args.num_fewshot,
        batch_size=args.batch_size,
        max_batch_size=args.max_batch_size,
        device=args.device,
        use_cache=args.use_cache,
        limit=args.limit,
        check_integrity=args.check_integrity,
        write_out=args.write_out,
        log_samples=args.log_samples,
        gen_kwargs=args.gen_kwargs,
        task_manager=task_manager,
        random_seed=args.seed,
        numpy_random_seed=args.seed,
        torch_random_seed=args.seed,
        fewshot_random_seed=args.seed,
        apply_chat_template=args.apply_chat_template,
        fewshot_as_multiturn=args.fewshot_as_multiturn,
    )

    if results is not None:
        if args.log_samples:
            samples = results.pop("samples")
        dumped = json.dumps(results, indent=2, default=_handle_non_serializable, ensure_ascii=False)
        if args.show_config:
            print(dumped)

        batch_sizes = ",".join(map(str, results["config"]["batch_sizes"]))

        if args.output_path:
            output_path_file.open("w").write(dumped)

            if args.log_samples:
                for task_name, config in results["configs"].items():
                    output_name = f"{re.sub(r"/|=", "__", args.model_args)}_{task_name}"
                    filename = path.joinpath(f"{output_name}.jsonl")
                    samples_dumped = json.dumps(
                        samples[task_name],
                        indent=2,
                        default=_handle_non_serializable,
                        ensure_ascii=False,
                    )
                    filename.open("w").write(samples_dumped)

        print(
            f"{args.model} ({args.model_args}), gen_kwargs: ({args.gen_kwargs}), limit: {args.limit}, num_fewshot: {args.num_fewshot}, "
            f"batch_size: {args.batch_size}{f' ({batch_sizes})' if batch_sizes else ''}"
        )
        print(make_table(results))
        if "groups" in results:
            print(make_table(results, "groups"))


if __name__ == "__main__":
    cli_evaluate()
