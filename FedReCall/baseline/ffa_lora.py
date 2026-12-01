"""FFA-LoRA: freeze one LoRA factor, FedAvg the other (default: freeze A, train B)."""
import logging
import os
import shutil

import torch
from datasets import load_dataset
from tqdm import tqdm

from fed_utils import FedAvg, GeneralClient, seed_torch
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
from baseline.fl_setup import build_lora_peft_model, default_schedule_dir, resolve_local_optimizer, resolve_run_output_dir

def _resolve_fedrecall_plugin(args):
    """Load the causal-LM plugin included in this release."""
    if getattr(args, "task_type", "causal_lm") == "seq_cls":
        if getattr(args, "fedrecall_enabled", False):
            raise NotImplementedError(
                "FFA-LoRA+FedReCall sequence classification is not included in this release."
            )
        return None
    from baseline import ffa_fedrecall_ba_plugin as plugin
    return plugin


def _apply_ffa_freeze(model, freeze_target: str):
    if freeze_target == "A":
        for name, param in model.named_parameters():
            if "lora_A" in name:
                param.requires_grad = False
    elif freeze_target == "B":
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.requires_grad = False
    else:
        raise ValueError(f"Unknown ffa_freeze_target: {freeze_target}")


def _collect_trainable_lora_state(model):
    return {name: param.detach().cpu().clone() for name, param in model.named_parameters() if param.requires_grad}


def _full_lora_state(model):
    return {name: param.detach().cpu().clone() for name, param in model.named_parameters() if "lora_" in name}


def run_ffa_lora(args, data_path: str, output_dir: str):
    if getattr(args, "task_type", "causal_lm") == "seq_cls" and getattr(args, "fedrecall_enabled", False):
        _resolve_fedrecall_plugin(args)

    if args.aggregation != "homo":
        logging.warning("FFA-LoRA supports only aggregation='homo'; overriding.")
        args.aggregation = "homo"

    freeze_target = str(getattr(args, "ffa_freeze_target", "A"))
    if freeze_target == "B":
        logging.warning(
            "FFA-LoRA with freeze B / train A is usually ill-posed under default LoRA init (B=0). "
            "Gradients to A may be zero. Prefer freeze A / train B."
        )

    seed_torch(args.seed)
    schedule_dir = default_schedule_dir()
    schedule_path = generate_and_save_schedule(args, schedule_dir)
    schedule = load_schedule(schedule_path)

    model, tokenizer, _ = build_lora_peft_model(args)
    _apply_ffa_freeze(model, freeze_target)
    fedrecall_plugin = _resolve_fedrecall_plugin(args)

    init_lora_full = _full_lora_state(model)
    trainable_init = _collect_trainable_lora_state(model)
    uploaded_param_count = count_trainable_lora_params(trainable_init)

    prompter = Prompter(args.prompt_template_name)
    optim = resolve_local_optimizer(args)
    run_root = resolve_run_output_dir(args, output_dir)
    os.makedirs(run_root, exist_ok=True)

    global_params = {k: v.clone() for k, v in init_lora_full.items()}
    start_epoch = 0
    resume_epoch = getattr(args, "resume_epoch", None)
    if resume_epoch is not None and int(resume_epoch) > 0:
        adapter_path = os.path.join(run_root, "adapter_model.bin")
        if not os.path.exists(adapter_path):
            raise FileNotFoundError(
                f"Cannot resume FFA-LoRA from epoch {resume_epoch}: missing {adapter_path}"
            )
        loaded_global = torch.load(adapter_path, map_location="cpu")
        global_params = {k: v.detach().cpu().clone() for k, v in loaded_global.items()}
        start_epoch = int(resume_epoch)
        if args.lr_decay and start_epoch > 15:
            args.local_learning_rate = args.local_learning_rate / 2
        logging.info(
            "Resuming FFA-LoRA from epoch %s with global adapter %s",
            start_epoch,
            adapter_path,
        )
    previously_selected_clients_set = set()
    local_dataset_len_dict = {}
    monitor_name = "accuracy" if args.task_type == "seq_cls" else "rougeL"
    best_monitor_value = float("-inf")
    best_round = -1
    current_count = 0
    patience = int(args.patience)

    for epoch in tqdm(range(start_epoch, args.num_communication_rounds)):
        if epoch == 15 and args.lr_decay:
            args.local_learning_rate = args.local_learning_rate / 2

        selected_clients_set = schedule[epoch]
        selected_client_ids = sorted(selected_clients_set)
        round_client_rows = []
        local_eval_results = local_train_results = 0
        local_eval_rouge_1 = local_eval_rouge_L = 0
        local_train_rouge_1 = local_train_rouge_L = 0
        local_eval_accuracy = local_train_accuracy = 0
        total_data_num = 0
        client_directions_ba = {}

        for client_id in selected_client_ids:
            train_path = os.path.join(data_path, f"local_training_{client_id}.json")
            train_data = load_dataset("json", data_files=train_path, cache_dir=args.cache_dir)
            local_dataset_len_dict[client_id] = len(train_data["train"])
            total_data_num += local_dataset_len_dict[client_id]

            try:
                dev = next(model.parameters()).device
            except StopIteration:
                dev = torch.device("cpu")
            _ = model.load_state_dict({k: v.to(dev) for k, v in global_params.items()}, strict=False)

            # Load FedReCall cache from previous round
            cache = None
            if getattr(args, 'fedrecall_enabled', False) and epoch > 0:
                cache = fedrecall_plugin.load_client_cache_ffa_ba(run_root, client_id)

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

            # FedReCall Gate evaluation
            gate_result = {'evaluated': False, 'passed': False}
            bypass_ctx = None
            if cache and getattr(args, 'fedrecall_enabled', False):
                eta = getattr(args, 'fedrecall_eta', -1.0)
                if eta <= 0:
                    eta = 3.5  # Default for plugin mode
                if bool(getattr(args, 'fedrecall_gate_enabled', True)):
                    gate_result = fedrecall_plugin.evaluate_gate_ffa_ba(
                        model, cache, tokenizer, client,
                        eta=eta, args=args
                    )
                else:
                    gate_result = {
                        'evaluated': False,
                        'passed': True,
                        'reason': 'gate_disabled',
                    }
                if gate_result.get('passed', False):
                    bypass_ctx = fedrecall_plugin.register_bypass_ffa_ba(
                        model, cache, eta=eta, args=args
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

            # Remove bypass before saving
            if bypass_ctx:
                fedrecall_plugin.remove_bypass_hooks(bypass_ctx)

            # Build new cache: Phase 1 (capture local directions). Phase 2 finalize
            # runs after FedAvg so alpha is computed against post-aggregation B_global.
            if getattr(args, 'fedrecall_enabled', False):
                client_directions_ba[client_id] = fedrecall_plugin.collect_local_directions_ffa_ba(
                    model, client_id, epoch, args
                )

            model, local_dataset_len_dict, previously_selected_clients_set, _ = client.terminate_local_training(
                epoch, local_dataset_len_dict, previously_selected_clients_set
            )
            del client

            local_eval_results += float(pre_eval["eval_loss"]) * local_dataset_len_dict[client_id]
            local_train_results += float(post_eval["eval_loss"]) * local_dataset_len_dict[client_id]
            local_eval_rouge_1 += float(pre_eval.get("eval_rouge1", 0.0)) * local_dataset_len_dict[client_id]
            local_eval_rouge_L += float(pre_eval.get("eval_rougeL", 0.0)) * local_dataset_len_dict[client_id]
            local_train_rouge_1 += float(post_eval.get("eval_rouge1", 0.0)) * local_dataset_len_dict[client_id]
            local_train_rouge_L += float(post_eval.get("eval_rougeL", 0.0)) * local_dataset_len_dict[client_id]
            local_eval_accuracy += float(pre_eval.get("eval_accuracy", 0.0)) * local_dataset_len_dict[client_id]
            local_train_accuracy += float(post_eval.get("eval_accuracy", 0.0)) * local_dataset_len_dict[client_id]

            row = baseline_metric_row(epoch, client_id, local_dataset_len_dict[client_id], pre_eval, post_eval)
            if getattr(args, 'fedrecall_enabled', False):
                row.update({
                    "feddgc_bypass_enabled": int(bool(bypass_ctx and bypass_ctx.get("enabled", False))),
                    "feddgc_gate_passed": int(bool(gate_result.get("passed", False))),
                    "feddgc_gate_loss_global": float(gate_result.get("loss_global", 0.0)),
                    "feddgc_gate_loss_bypass": float(gate_result.get("loss_bypass", 0.0)),
                    "feddgc_gate_loss_delta": float(gate_result.get("loss_delta", 0.0)),
                })
            round_client_rows.append(row)

        merged_trainable = FedAvg(selected_client_ids, run_root, local_dataset_len_dict, epoch)
        new_global = {k: v.clone() for k, v in init_lora_full.items()}
        for k, v in merged_trainable.items():
            new_global[k] = v.clone()
        global_params = new_global
        torch.save(global_params, os.path.join(run_root, "adapter_model.bin"))

        if getattr(args, 'save_round_postagg_checkpoints', False):
            rd = os.path.join(run_root, f"round_{epoch}")
            os.makedirs(rd, exist_ok=True)
            torch.save(global_params, os.path.join(rd, "global_postagg.pt"))

        # FedReCall Phase 2: finalize cache with observed alpha using post-FedAvg global state.
        # For FFA, A is frozen (same for all) and B is averaged → all selected clients share
        # the same global view (B_global, A_frozen) = global_params.
        if getattr(args, 'fedrecall_enabled', False):
            for client_id in selected_client_ids:
                local_dirs = client_directions_ba.get(client_id)
                if local_dirs is None:
                    continue
                fedrecall_plugin.finalize_cache_ffa_ba(
                    local_dirs=local_dirs,
                    global_lora_state=global_params,
                    client_id=client_id,
                    epoch=epoch,
                    run_root=run_root,
                    args=args,
                )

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
            run_root,
            epoch,
            client_metric_summary,
            total_data_num,
            global_pre_train_loss,
            global_post_train_loss,
            client_metrics_csv,
            args.task_type,
            global_pre_train_accuracy,
            global_post_train_accuracy,
            global_pre_train_rouge_L,
            global_pre_train_rouge_1,
            global_post_train_rouge_L,
            global_post_train_rouge_1,
        )
        round_summary_main["ffa_freeze_target"] = freeze_target
        round_summary_main["uploaded_parameter_count"] = int(uploaded_param_count)
        round_summary_main["private_parameter_count"] = 0
        round_summary_main["feddgc_plugin_enabled"] = bool(getattr(args, 'fedrecall_enabled', False))
        round_summary_main["early_stop_monitor"] = monitor_name
        round_summary_main["early_stop_monitor_value"] = float(current_monitor_value)
        update_main_run_summary(run_root, args, round_summary_main)


        if args.local_checkpoint_retention_rounds != -1 and epoch >= args.local_checkpoint_retention_rounds:
            old_epoch = epoch - args.local_checkpoint_retention_rounds
            for cid in range(args.num_clients):
                old_dir = os.path.join(run_root, str(cid), f"local_output_epoch_{old_epoch}")
                if os.path.exists(old_dir):
                    shutil.rmtree(old_dir)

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
                break

    meta = {
        "method": "ffa_lora",
        "ffa_freeze_target": freeze_target,
        "uploaded_parameter_count": int(uploaded_param_count),
        "notes": "communication cost ~ FedAvg on trainable factor only",
    }
    torch.save(meta, os.path.join(run_root, "ffa_meta.pt"))
    finalize_main_run_summary(run_root)
