"""Shared PEFT model construction for baseline runners (avoids importing main as a module)."""
import os

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from fed_utils.client import GLUE_TASK_INFO

DEFAULT_LORA_TARGET_MODULES = [
    "q_proj", "v_proj", "k_proj", "o_proj",
    "gate_proj", "down_proj", "up_proj",
]

V8_SUPERNI_PAD_BASELINES = {"fedavg", "fedsa_lora"}


def resolve_local_optimizer(args):
    if args.local_optim != "auto":
        return args.local_optim
    if args.task_type == "seq_cls":
        return "adamw_torch"
    return "sgd" if args.baseline in {
        "fedavg", "fedrecall", "local_only_lora", "ditto_lora", "ffa_lora", "fedsa_lora",
    } else "adamw_torch"


def resolve_lora_target_modules(args):
    target_modules = list(args.lora_target_modules)
    if args.task_type == "seq_cls" and target_modules == DEFAULT_LORA_TARGET_MODULES:
        return ["query", "value"]
    return target_modules


def resolve_pad_token_id(tokenizer, task_type="causal_lm", baseline="fedavg", override=None):
    if override is not None:
        return int(override)
    if task_type == "causal_lm" and baseline in V8_SUPERNI_PAD_BASELINES:
        return 0
    if tokenizer.pad_token_id is not None:
        return tokenizer.pad_token_id
    return tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0


def model_and_tokenizer(
    global_model,
    task_type="causal_lm",
    glue_task=None,
    baseline="fedavg",
    device_map="auto",
    pad_token_id_override=None,
    model_torch_dtype="default",
):
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}

    tokenizer = AutoTokenizer.from_pretrained(global_model)
    tokenizer.pad_token_id = resolve_pad_token_id(
        tokenizer,
        task_type=task_type,
        baseline=baseline,
        override=pad_token_id_override,
    )
    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    model_load_kwargs = {
        "device_map": device_map,
        "trust_remote_code": True,
    }
    if model_torch_dtype != "default":
        model_load_kwargs["torch_dtype"] = dtype_map[model_torch_dtype]

    if task_type == "seq_cls":
        glue_key = str(glue_task).lower()
        num_labels = int(GLUE_TASK_INFO[glue_key]["num_labels"])
        model = AutoModelForSequenceClassification.from_pretrained(
            global_model,
            num_labels=num_labels,
            **model_load_kwargs,
        )
        tokenizer.padding_side = "right"
        model.config.pad_token_id = tokenizer.pad_token_id
    else:
        model = AutoModelForCausalLM.from_pretrained(
            global_model,
            **model_load_kwargs,
        )
        tokenizer.padding_side = "left"
        model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer


def build_lora_peft_model(args):
    """Attach LoRA adapter named 'local' (matches main.py / GeneralClient)."""
    model, tokenizer = model_and_tokenizer(
        global_model=args.global_model,
        task_type=args.task_type,
        glue_task=args.glue_task,
        baseline=args.baseline,
        device_map="auto",
        pad_token_id_override=getattr(args, "pad_token_id_override", None),
        model_torch_dtype=getattr(args, "model_torch_dtype", "default"),
    )
    target_modules = resolve_lora_target_modules(args)
    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="SEQ_CLS" if args.task_type == "seq_cls" else "CAUSAL_LM",
    )
    model = get_peft_model(model, config, adapter_name="local")
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True
    return model, tokenizer, target_modules


def resolve_run_output_dir(args, output_dir):
    """Same layout as FL_training: .../session/aggregation/num_clients"""
    out = os.path.join(output_dir, str(args.num_clients))
    return out


def default_schedule_dir():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "outputs",
        "schedules",
    )
