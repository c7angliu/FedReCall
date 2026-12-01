"""FLoRA stacking, round-end backbone merge, and fresh local LoRA adapters."""
import copy
import logging
import math
import os
import random
import shutil
from typing import Dict, List, Tuple

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from torch.nn.functional import normalize
from tqdm import tqdm

from fed_utils import GeneralClient, seed_torch
from utils.prompter import Prompter

from baseline.baseline_utils import (
    baseline_metric_row,
    build_round_summary_main,
    finalize_main_run_summary,
    generate_and_save_schedule,
    load_schedule,
    update_main_run_summary,
    write_client_metrics_csv,
    summarize_client_metrics,
    count_trainable_lora_params,
)
from baseline.fl_setup import (
    default_schedule_dir,
    model_and_tokenizer,
    resolve_lora_target_modules,
    resolve_local_optimizer,
    resolve_run_output_dir,
)
from fed_utils.fedrecall import (
    _lora_effective_fro_norm,
    get_client_cache_path,
    load_client_cache,
    remove_fedrecall_bypass_hooks,
)


FLORA_PROTOCOL = "flora_stack_merge_v2"


def _full_lora_state(model) -> Dict[str, torch.Tensor]:
    return {name: param.detach().cpu().clone() for name, param in model.named_parameters() if "lora_" in name}


def _trainable_lora_state(model) -> Dict[str, torch.Tensor]:
    return {name: param.detach().cpu().clone() for name, param in model.named_parameters() if param.requires_grad}


def _pair_lora_keys(state_keys) -> List[Tuple[str, str]]:
    """Return list of (A_key, B_key) for matching LoRA layers."""
    pairs = []
    a_keys = sorted(k for k in state_keys if "lora_A" in k and "weight" in k and "bias" not in k)
    for a_key in a_keys:
        b_key = a_key.replace("lora_A", "lora_B")
        if b_key in state_keys:
            pairs.append((a_key, b_key))
    return pairs


def _flora_aggregate(
    selected_client_ids: List[int],
    run_root: str,
    local_dataset_len_dict: Dict[int, int],
    epoch: int,
    lora_r: int,
    lora_alpha: int,
) -> Dict[str, torch.Tensor]:
    """Stack weighted A and unweighted B, without rank truncation."""
    if not selected_client_ids:
        raise ValueError("FLoRA aggregation requires at least one client.")
    if lora_r <= 0 or lora_alpha <= 0:
        raise ValueError("FLoRA requires positive LoRA rank and alpha.")
    if any(local_dataset_len_dict[cid] <= 0 for cid in selected_client_ids):
        raise ValueError("FLoRA aggregation requires nonempty local training sets.")
    weights = normalize(
        torch.tensor([local_dataset_len_dict[cid] for cid in selected_client_ids], dtype=torch.float32),
        p=1, dim=0,
    )
    blocks: Dict[str, List[torch.Tensor]] = {}
    pairs = None
    for k, cid in enumerate(selected_client_ids):
        path = os.path.join(run_root, str(cid), f"local_output_epoch_{epoch}", "pytorch_model.bin")
        sd = torch.load(path, map_location="cpu", weights_only=True)
        client_pairs = _pair_lora_keys(set(sd))
        if pairs is None:
            pairs = client_pairs
        if not pairs or client_pairs != pairs:
            raise ValueError("FLoRA clients must upload the same paired LoRA layers.")
        for (a_key, b_key) in pairs:
            a, b = sd[a_key].float(), sd[b_key].float()
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != lora_r or b.shape[1] != lora_r:
                raise ValueError(f"Unexpected FLoRA factor shapes for {a_key}/{b_key}.")
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError(f"Nonfinite FLoRA client factors for client {cid}.")
            blocks.setdefault(a_key, []).append(a * weights[k])
            blocks.setdefault(b_key, []).append(b)
    return {
        key: torch.cat(values, dim=0 if "lora_A" in key else 1)
        for key, values in blocks.items()
    }


def _attach_adapter(backbone, config):
    model = get_peft_model(backbone, copy.deepcopy(config), adapter_name="local")
    if int(os.environ.get("WORLD_SIZE", 1)) == 1 and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True
    return model


def _global_reference_norms(global_state, scaling):
    return {
        b_key: _lora_effective_fro_norm(
            b_matrix=global_state[b_key], a_matrix=global_state[a_key], scaling=scaling,
        )
        for a_key, b_key in _pair_lora_keys(set(global_state))
    }


def _merge_global_stack(backbone, local_config, global_state):
    pairs = _pair_lora_keys(set(global_state))
    if not pairs:
        raise ValueError("FLoRA global stack contains no paired LoRA factors.")
    stacked_rank = int(global_state[pairs[0][0]].shape[0])
    config = copy.deepcopy(local_config)
    config.r = stacked_rank
    config.lora_alpha = local_config.lora_alpha * stacked_rank / local_config.r
    model = _attach_adapter(backbone, config)
    parameters = dict(model.named_parameters())
    expected = {name for name in parameters if "lora_" in name}
    if expected != set(global_state):
        raise ValueError("FLoRA stack keys do not match the global adapter.")
    with torch.no_grad():
        for name, tensor in global_state.items():
            parameter = parameters[name]
            if parameter.shape != tensor.shape:
                raise ValueError(f"FLoRA stack shape mismatch: {name}.")
            parameter.copy_(tensor.to(device=parameter.device, dtype=parameter.dtype))
    return model.merge_and_unload(safe_merge=True)


def _save_flora_checkpoint(path, backbone, *, args, next_round, reference_norms,
                           uploaded_param_count, best_monitor_value, best_round, current_count,
                           plugin_active):
    caches = {}
    if plugin_active:
        for cid in range(args.num_clients):
            cache = load_client_cache(os.path.dirname(path), cid)
            if cache is not None:
                caches[cid] = cache
    payload = {
        "protocol": FLORA_PROTOCOL,
        "next_round": int(next_round),
        "lora_r": int(args.lora_r),
        "lora_alpha": float(args.lora_alpha),
        "plugin_active": bool(plugin_active),
        "backbone": {name: value.detach().cpu() for name, value in backbone.state_dict().items()},
        "reference_norms": dict(reference_norms),
        "client_caches": caches,
        "local_learning_rate": float(args.local_learning_rate),
        "uploaded_parameter_count": int(uploaded_param_count),
        "best_monitor_value": float(best_monitor_value),
        "best_round": int(best_round),
        "current_count": int(current_count),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    torch.save(payload, path + ".tmp")
    os.replace(path + ".tmp", path)


def run_flora(args, data_path: str, output_dir: str):
    if args.aggregation != "homo":
        logging.warning("FLoRA implementation supports aggregation='homo' only; overriding.")
        args.aggregation = "homo"

    seed_torch(args.seed)
    schedule_dir = default_schedule_dir()
    schedule_path = generate_and_save_schedule(args, schedule_dir)
    schedule = load_schedule(schedule_path)

    backbone, tokenizer = model_and_tokenizer(
        global_model=args.global_model,
        task_type=args.task_type,
        glue_task=args.glue_task,
        baseline=args.baseline,
        device_map="auto",
        pad_token_id_override=getattr(args, "pad_token_id_override", None),
        model_torch_dtype=getattr(args, "model_torch_dtype", "default"),
    )
    local_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=resolve_lora_target_modules(args),
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="SEQ_CLS" if args.task_type == "seq_cls" else "CAUSAL_LM",
    )
    scaling = float(args.lora_alpha) / float(args.lora_r)
    uploaded_param_count = 0

    prompter = Prompter(args.prompt_template_name)
    optim = resolve_local_optimizer(args)
    run_root = resolve_run_output_dir(args, output_dir)
    os.makedirs(run_root, exist_ok=True)

    # Optional FedReCall plugin
    plugin_active = bool(getattr(args, "fedrecall_enabled", False))
    if plugin_active:
        eta = float(getattr(args, "fedrecall_eta", -1.0))
        if not math.isfinite(eta) or eta < 0.0:
            raise ValueError("FLoRA+FedReCall requires an explicit nonnegative --fedrecall_eta.")
        from baseline.fedrecall_plugin import (
            before_local_training,
            after_local_training,
            after_round_aggregation,
        )

    reference_norms = {}
    checkpoint_path = os.path.join(run_root, "flora_state.pt")
    start_epoch = 0
    best_monitor_value = float("-inf")
    best_round = -1
    current_count = 0
    resume_epoch = getattr(args, "resume_epoch", None)
    if resume_epoch is not None and int(resume_epoch) > 0:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                "FLoRA stacking/merge resume requires flora_state.pt with the accumulated backbone; "
                "an adapter-only checkpoint is insufficient."
            )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("protocol") != FLORA_PROTOCOL:
            raise ValueError("FLoRA checkpoint protocol does not match stacking/merge.")
        if (int(checkpoint["next_round"]) != int(resume_epoch)
                or int(checkpoint["lora_r"]) != int(args.lora_r)
                or float(checkpoint["lora_alpha"]) != float(args.lora_alpha)
                or bool(checkpoint["plugin_active"]) != plugin_active):
            raise ValueError("FLoRA resume round, LoRA configuration, or plugin mode does not match.")
        backbone.load_state_dict(checkpoint["backbone"], strict=True)
        reference_norms = dict(checkpoint["reference_norms"])
        uploaded_param_count = int(checkpoint["uploaded_parameter_count"])
        args.local_learning_rate = float(checkpoint["local_learning_rate"])
        best_monitor_value = float(checkpoint["best_monitor_value"])
        best_round = int(checkpoint["best_round"])
        current_count = int(checkpoint["current_count"])
        if plugin_active:
            from fed_utils.fedrecall import save_client_cache
            for cid in range(args.num_clients):
                if cid in checkpoint["client_caches"]:
                    save_client_cache(run_root, cid, checkpoint["client_caches"][cid])
                else:
                    get_client_cache_path(run_root, cid).unlink(missing_ok=True)
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if torch.cuda.is_available() and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        start_epoch = int(resume_epoch)
        del checkpoint
    elif os.path.exists(checkpoint_path) or os.path.exists(os.path.join(run_root, "adapter_model.bin")):
        raise FileExistsError("Use a new output directory for a new FLoRA stacking/merge run.")
    previously_selected_clients_set = set()
    local_dataset_len_dict: Dict[int, int] = {}
    monitor_name = "accuracy" if args.task_type == "seq_cls" else "rougeL"
    patience = int(args.patience)

    for epoch in tqdm(range(start_epoch, args.num_communication_rounds)):
        if epoch == 15 and args.lr_decay:
            args.local_learning_rate = args.local_learning_rate / 2

        selected_clients_set = schedule[epoch]
        selected_client_ids = sorted(selected_clients_set)
        round_client_rows = []
        local_eval_results = local_train_results = 0.0
        local_eval_rouge_1 = local_eval_rouge_L = 0.0
        local_train_rouge_1 = local_train_rouge_L = 0.0
        local_eval_accuracy = local_train_accuracy = 0.0
        total_data_num = 0

        for client_id in selected_client_ids:
            train_path = os.path.join(data_path, f"local_training_{client_id}.json")
            train_data = load_dataset("json", data_files=train_path, cache_dir=args.cache_dir)
            local_dataset_len_dict[client_id] = len(train_data["train"])
            total_data_num += local_dataset_len_dict[client_id]

            model = _attach_adapter(backbone, local_config)
            if not uploaded_param_count:
                uploaded_param_count = count_trainable_lora_params(_trainable_lora_state(model))
            client = GeneralClient(
                client_id,
                model,
                tokenizer,
                prompter,
                data_path,
                run_root,
                cache_dir=args.cache_dir,
                hetero_lora=False,
                optim=optim,
                task_type=args.task_type,
                glue_task=args.glue_task,
                cutoff_len=args.cutoff_len,
                train_on_inputs=args.train_on_inputs,
            )
            client.preprare_local_dataset()

            bypass_ctx = None
            if plugin_active:
                bypass_ctx = before_local_training(
                    model=model,
                    client_id=client_id,
                    epoch=epoch,
                    run_root=run_root,
                    args=args,
                    client=client,
                    tokenizer=tokenizer,
                    reference_effective_norms=reference_norms,
                )

            pre_eval = client.test(epoch, args.local_micro_batch_size)

            client.build_local_trainer(
                tokenizer,
                args.local_micro_batch_size,
                args.local_batch_size // args.local_micro_batch_size,
                args.local_num_epochs,
                args.local_learning_rate,
                args.group_by_length,
                args.warmup,
                local_max_steps=args.local_max_steps,
                lr_decay=args.lr_decay,
            )
            client.initiate_local_training()
            post_eval = client.train()

            if plugin_active:
                # Snapshot CLEAN trained LoRA factors before terminate_local_training rolls back.
                clean_lora_state = {
                    name: param.detach().cpu().clone()
                    for name, param in model.named_parameters()
                    if param.requires_grad and "lora_" in name
                }
                after_local_training(
                    model=model,
                    client_id=client_id,
                    epoch=epoch,
                    run_root=run_root,
                    args=args,
                    bypass_context=bypass_ctx,
                    baseline_kind="flora",
                    clean_lora_state=clean_lora_state,
                )

            model, local_dataset_len_dict, previously_selected_clients_set, _ = client.terminate_local_training(
                epoch, local_dataset_len_dict, previously_selected_clients_set
            )
            del client
            remove_fedrecall_bypass_hooks(bypass_ctx)
            backbone = model.unload()
            del model

            w = float(local_dataset_len_dict[client_id])
            local_eval_results += float(pre_eval["eval_loss"]) * w
            local_train_results += float(post_eval["eval_loss"]) * w
            local_eval_rouge_1 += float(pre_eval.get("eval_rouge1", 0.0)) * w
            local_eval_rouge_L += float(pre_eval.get("eval_rougeL", 0.0)) * w
            local_train_rouge_1 += float(post_eval.get("eval_rouge1", 0.0)) * w
            local_train_rouge_L += float(post_eval.get("eval_rougeL", 0.0)) * w
            local_eval_accuracy += float(pre_eval.get("eval_accuracy", 0.0)) * w
            local_train_accuracy += float(post_eval.get("eval_accuracy", 0.0)) * w

            row = baseline_metric_row(epoch, client_id, local_dataset_len_dict[client_id], pre_eval, post_eval)
            gate = (bypass_ctx or {}).get("gate", {}) or {}
            row.update({
                "feddgc_bypass_enabled": int(bool((bypass_ctx or {}).get("enabled", False))),
                "feddgc_gate_passed": int(bool(gate.get("passed", False))),
                "feddgc_gate_loss_global": float(gate.get("loss_global", 0.0) or 0.0),
                "feddgc_gate_loss_bypass": float(gate.get("loss_bypass", 0.0) or 0.0),
                "feddgc_gate_loss_delta": float(gate.get("loss_delta", 0.0) or 0.0),
            })
            round_client_rows.append(row)

        # ===== FLoRA aggregation =====
        merged_factors = _flora_aggregate(
            selected_client_ids=selected_client_ids,
            run_root=run_root,
            local_dataset_len_dict=local_dataset_len_dict,
            epoch=epoch,
            lora_r=int(args.lora_r),
            lora_alpha=int(args.lora_alpha),
        )
        reference_norms = _global_reference_norms(merged_factors, scaling)
        torch.save(merged_factors, os.path.join(run_root, "adapter_model.bin"))

        # ===== FedReCall plugin: post-aggregation cache update =====
        if plugin_active:
            after_round_aggregation(
                run_root=run_root,
                epoch=epoch,
                selected_client_ids=selected_client_ids,
                local_dataset_len_dict=local_dataset_len_dict,
                args=args,
                baseline_kind="flora",
                global_lora_state=merged_factors,
            )
        backbone = _merge_global_stack(backbone, local_config, merged_factors)
        del merged_factors

        # ===== Logging =====
        client_metrics_csv = write_client_metrics_csv(run_root, epoch, round_client_rows)
        client_metric_summary = summarize_client_metrics(round_client_rows)

        global_pre_train_loss = local_eval_results / total_data_num if total_data_num else 0.0
        global_post_train_loss = local_train_results / total_data_num if total_data_num else 0.0
        global_pre_train_rouge_L = local_eval_rouge_L / total_data_num if total_data_num else 0.0
        global_pre_train_rouge_1 = local_eval_rouge_1 / total_data_num if total_data_num else 0.0
        global_post_train_rouge_L = local_train_rouge_L / total_data_num if total_data_num else 0.0
        global_post_train_rouge_1 = local_train_rouge_1 / total_data_num if total_data_num else 0.0
        global_pre_train_accuracy = local_eval_accuracy / total_data_num if total_data_num else 0.0
        global_post_train_accuracy = local_train_accuracy / total_data_num if total_data_num else 0.0
        current_monitor_value = (
            global_pre_train_accuracy if args.task_type == "seq_cls" else global_pre_train_rouge_L
        )

        round_summary_main = build_round_summary_main(
            run_root, epoch, client_metric_summary, total_data_num,
            global_pre_train_loss, global_post_train_loss, client_metrics_csv,
            args.task_type, global_pre_train_accuracy, global_post_train_accuracy,
            global_pre_train_rouge_L, global_pre_train_rouge_1,
            global_post_train_rouge_L, global_post_train_rouge_1,
        )
        round_summary_main["method"] = "flora"
        round_summary_main["fedrecall_plugin_active"] = bool(plugin_active)
        round_summary_main["uploaded_parameter_count"] = int(uploaded_param_count)
        round_summary_main["early_stop_monitor"] = monitor_name
        round_summary_main["early_stop_monitor_value"] = float(current_monitor_value)
        update_main_run_summary(run_root, args, round_summary_main)


        if args.local_checkpoint_retention_rounds != -1 and epoch >= args.local_checkpoint_retention_rounds:
            old_epoch = epoch - args.local_checkpoint_retention_rounds
            for cid in range(args.num_clients):
                old_dir = os.path.join(run_root, str(cid), f"local_output_epoch_{old_epoch}")
                if os.path.exists(old_dir):
                    shutil.rmtree(old_dir)

        should_stop = False
        if args.early_stop:
            if best_monitor_value < current_monitor_value:
                best_monitor_value = current_monitor_value
                best_round = epoch
                current_count = 0
            else:
                current_count += 1
            if current_count > patience:
                logging.info(
                    "Early stop at round %s: best round is %s with pre_train_%s %.6f",
                    epoch,
                    best_round,
                    monitor_name,
                    best_monitor_value,
                )
                should_stop = True

        _save_flora_checkpoint(
            checkpoint_path, backbone, args=args, next_round=epoch + 1,
            reference_norms=reference_norms, uploaded_param_count=uploaded_param_count,
            best_monitor_value=best_monitor_value, best_round=best_round,
            current_count=current_count, plugin_active=plugin_active,
        )
        if getattr(args, "save_round_postagg_checkpoints", False):
            round_dir = os.path.join(run_root, f"round_{epoch}")
            os.makedirs(round_dir, exist_ok=True)
            shutil.copy2(checkpoint_path, os.path.join(round_dir, "global_postagg.pt"))
        if should_stop:
            break

    meta = {
        "method": "flora",
        "fedrecall_plugin_active": bool(plugin_active),
        "uploaded_parameter_count": int(uploaded_param_count),
        "protocol": FLORA_PROTOCOL,
        "checkpoint": "flora_state.pt",
        "bypass_reference": "latest_global_increment",
    }
    torch.save(meta, os.path.join(run_root, "flora_meta.pt"))
    finalize_main_run_summary(run_root)
