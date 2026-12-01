"""FedSA-LoRA: train A and B locally; FedAvg only on A; B stays client-private."""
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
    summarize_client_metrics,
    update_main_run_summary,
    write_client_metrics_csv,
    count_trainable_lora_params,
)
from baseline.fl_setup import build_lora_peft_model, default_schedule_dir, resolve_local_optimizer, resolve_run_output_dir
from baseline.fedsa_fedrecall_ba_plugin import (
    collect_local_directions_fedsa_ba,
    finalize_cache_fedsa_ba,
    load_client_cache_fedsa_ba,
    register_bypass_fedsa_ba,
    remove_bypass_hooks,
    evaluate_gate_fedsa_ba,
)


def _device_of(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _merge_lora_state(global_lora_a, client_b, init_b):
    state = {k: v.clone() for k, v in global_lora_a.items()}
    b_src = client_b if client_b is not None else init_b
    for k, v in b_src.items():
        state[k] = v.clone()
    return state


def _mean_or_none(values):
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _summarize_fedsa_fedrecall(gate_rows, finalized_cache_rows):
    cache_rows = [row for row in gate_rows if row.get("cache_layers", 0) > 0]
    evaluated_rows = [row for row in gate_rows if row.get("gate_evaluated", False)]
    applied_rows = [row for row in gate_rows if row.get("hook_count", 0) > 0]
    gate_pass_rate = (
        sum(1 for row in cache_rows if row.get("gate_passed", False)) / len(cache_rows)
        if cache_rows else 0.0
    )

    return {
        "cache_layers_mean": _mean_or_none(row.get("cache_layers", 0) for row in gate_rows),
        "new_cache_layers_mean": _mean_or_none(row.get("cache_layers", 0) for row in finalized_cache_rows),
        "selected_direction_count_total_mean": _mean_or_none(
            row.get("selected_direction_count_total", 0) for row in finalized_cache_rows
        ),
        "delta_norm_total_mean": _mean_or_none(row.get("delta_norm_total", 0.0) for row in finalized_cache_rows),
        "hook_count_mean": _mean_or_none(row.get("hook_count", 0) for row in gate_rows),
        "gate_pass_rate": gate_pass_rate,
        "bypass_norm_ratio_mean": _mean_or_none(row.get("bypass_norm_ratio") for row in applied_rows),
        "loss_global_mean": _mean_or_none(row.get("loss_global") for row in evaluated_rows),
        "loss_bypass_mean": _mean_or_none(row.get("loss_bypass") for row in evaluated_rows),
        "cache_client_count": len(cache_rows),
        "gate_evaluated_count": len(evaluated_rows),
        "bypass_applied_client_count": len(applied_rows),
    }




def run_fedsa_lora(args, data_path: str, output_dir: str):
    if args.aggregation != "homo":
        logging.warning("FedSA-LoRA supports only aggregation='homo'; overriding.")
        args.aggregation = "homo"

    seed_torch(args.seed)
    schedule_path = generate_and_save_schedule(args, default_schedule_dir())
    schedule = load_schedule(schedule_path)

    model, tokenizer, _ = build_lora_peft_model(args)
    prompter = Prompter(args.prompt_template_name)
    optim = resolve_local_optimizer(args)
    run_root = resolve_run_output_dir(args, output_dir)
    os.makedirs(run_root, exist_ok=True)

    init_lora_a = {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if "lora_A" in name
    }
    init_lora_b = {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if "lora_B" in name
    }
    global_lora_a = {k: v.clone() for k, v in init_lora_a.items()}
    client_lora_b_states = {}
    uploaded_param_count = count_trainable_lora_params(init_lora_a)
    private_param_count = count_trainable_lora_params(init_lora_b)

    previously_selected_clients_set = set()
    local_dataset_len_dict = {}

    start_epoch = 0
    if getattr(args, 'resume_epoch', None):
        start_epoch = args.resume_epoch
        ckpt_path = os.path.join(run_root, "adapter_model.bin")
        if os.path.isfile(ckpt_path):
            saved = torch.load(ckpt_path, map_location="cpu")
            global_lora_a = {k: v for k, v in saved.items() if "lora_A" in k}
            logging.info(f"[FedSA resume] Loaded global_lora_A from {ckpt_path} ({len(global_lora_a)} keys)")
        else:
            raise FileNotFoundError(f"Cannot resume: {ckpt_path} not found")

        import re as _re
        for cdir in os.listdir(run_root):
            cdir_full = os.path.join(run_root, cdir)
            if not os.path.isdir(cdir_full) or not cdir.isdigit():
                continue
            cid = int(cdir)
            epochs_found = []
            for sub in os.listdir(cdir_full):
                m = _re.match(r"local_output_epoch_(\d+)", sub)
                if m:
                    epochs_found.append(int(m.group(1)))
            if not epochs_found:
                continue
            latest_ep = max(epochs_found)
            adapter_file = os.path.join(cdir_full, f"local_output_epoch_{latest_ep}", "adapter_model.bin")
            if os.path.isfile(adapter_file):
                sd = torch.load(adapter_file, map_location="cpu")
                client_lora_b_states[cid] = {k: v for k, v in sd.items() if "lora_B" in k}
            previously_selected_clients_set.add(cid)

        logging.info(f"[FedSA resume] Restored B states for {len(client_lora_b_states)} clients, "
                     f"starting from epoch {start_epoch}")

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
        fedrecall_gate_rows = []
        fedrecall_finalized_cache_rows = []

        for client_id in selected_client_ids:
            train_path = os.path.join(data_path, f"local_training_{client_id}.json")
            train_data = load_dataset("json", data_files=train_path, cache_dir=args.cache_dir)
            local_dataset_len_dict[client_id] = len(train_data["train"])
            total_data_num += local_dataset_len_dict[client_id]

            merged = _merge_lora_state(global_lora_a, client_lora_b_states.get(client_id), init_lora_b)
            dev = _device_of(model)
            _ = model.load_state_dict({k: v.to(dev) for k, v in merged.items()}, strict=False)

            # Load FedReCall cache from previous round
            cache = None
            if getattr(args, 'fedrecall_enabled', False) and epoch > 0:
                cache = load_client_cache_fedsa_ba(run_root, client_id)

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
                gate_result = evaluate_gate_fedsa_ba(
                    model, cache, tokenizer, client,
                    eta=eta, args=args
                )
                if gate_result.get('passed', False):
                    bypass_ctx = register_bypass_fedsa_ba(
                        model, cache, eta=eta, args=args
                    )
            if getattr(args, 'fedrecall_enabled', False):
                fedrecall_gate_rows.append({
                    "client_id": int(client_id),
                    "cache_layers": len(cache.get("layers", {})) if cache else 0,
                    "selected_direction_count_total": int(cache.get("selected_direction_count_total", 0)) if cache else 0,
                    "delta_norm_total": float(cache.get("delta_norm_total", 0.0)) if cache else 0.0,
                    "gate_evaluated": bool(gate_result.get("evaluated", False)),
                    "gate_passed": bool(gate_result.get("passed", False)),
                    "loss_global": gate_result.get("loss_global"),
                    "loss_bypass": gate_result.get("loss_bypass"),
                    "hook_count": int(bypass_ctx.get("num_layers", 0)) if bypass_ctx else 0,
                    "bypass_norm_ratio": bypass_ctx.get("bypass_norm_ratio") if bypass_ctx else None,
                })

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
                remove_bypass_hooks(bypass_ctx)

            # Build new cache: Phase 1 (capture local directions). Phase 2 finalize
            # runs after FedAvg so alpha is computed against post-aggregation A_global.
            if getattr(args, 'fedrecall_enabled', False):
                client_directions_ba[client_id] = collect_local_directions_fedsa_ba(
                    model, client_id, epoch, args
                )

            lora_a_payload = {
                name: param.detach().clone()
                for name, param in client.model.named_parameters()
                if "lora_A" in name
            }
            single_output_dir = os.path.join(run_root, str(client_id), f"local_output_epoch_{epoch}")
            os.makedirs(single_output_dir, exist_ok=True)
            torch.save(lora_a_payload, os.path.join(single_output_dir, "pytorch_model.bin"))

            client_lora_b_states[int(client_id)] = {
                name: param.detach().cpu().clone()
                for name, param in client.model.named_parameters()
                if "lora_B" in name
            }

            _ = client.model.load_state_dict(client.params_dict_old, strict=False)
            del client

            local_eval_results += float(pre_eval["eval_loss"]) * local_dataset_len_dict[client_id]
            local_train_results += float(post_eval["eval_loss"]) * local_dataset_len_dict[client_id]
            local_eval_rouge_1 += float(pre_eval.get("eval_rouge1", 0.0)) * local_dataset_len_dict[client_id]
            local_eval_rouge_L += float(pre_eval.get("eval_rougeL", 0.0)) * local_dataset_len_dict[client_id]
            local_train_rouge_1 += float(post_eval.get("eval_rouge1", 0.0)) * local_dataset_len_dict[client_id]
            local_train_rouge_L += float(post_eval.get("eval_rougeL", 0.0)) * local_dataset_len_dict[client_id]
            local_eval_accuracy += float(pre_eval.get("eval_accuracy", 0.0)) * local_dataset_len_dict[client_id]
            local_train_accuracy += float(post_eval.get("eval_accuracy", 0.0)) * local_dataset_len_dict[client_id]

            row = baseline_metric_row(
                epoch, client_id, local_dataset_len_dict[client_id], pre_eval, post_eval
            )
            row.update({
                "feddgc_bypass_enabled": int(bool(bypass_ctx and bypass_ctx.get('num_layers', 0))),
                "feddgc_gate_passed": int(bool(gate_result.get('passed', False))),
                "feddgc_gate_loss_global": float(gate_result.get('loss_global', 0.0) or 0.0),
                "feddgc_gate_loss_bypass": float(gate_result.get('loss_bypass', 0.0) or 0.0),
                "feddgc_gate_loss_delta": float(gate_result.get('loss_delta', 0.0) or 0.0),
            })
            round_client_rows.append(row)
            previously_selected_clients_set = previously_selected_clients_set | {client_id}

        merged_a = FedAvg(selected_client_ids, run_root, local_dataset_len_dict, epoch)
        global_lora_a = {k: v.clone() for k, v in merged_a.items()}

        # FedReCall Phase 2: finalize cache with observed alpha using post-FedAvg A_global.
        # For FedSA, c's "global view" is (A_global_post_FedAvg, B_c private).
        if getattr(args, 'fedrecall_enabled', False):
            for client_id in selected_client_ids:
                local_dirs = client_directions_ba.get(client_id)
                if local_dirs is None:
                    continue
                client_b = client_lora_b_states.get(int(client_id))
                if client_b is None:
                    continue
                client_global_state = _merge_lora_state(global_lora_a, client_b, init_lora_b)
                cache_pack = finalize_cache_fedsa_ba(
                    local_dirs=local_dirs,
                    global_lora_state=client_global_state,
                    client_id=client_id,
                    epoch=epoch,
                    run_root=run_root,
                    args=args,
                )
                fedrecall_finalized_cache_rows.append({
                    "client_id": int(client_id),
                    "cache_layers": len(cache_pack.get("layers", {})),
                    "selected_direction_count_total": int(cache_pack.get("selected_direction_count_total", 0)),
                    "delta_norm_total": float(cache_pack.get("delta_norm_total", 0.0)),
                })

        adapter_ckpt = {k: v.clone() for k, v in global_lora_a.items()}
        for k, v in init_lora_b.items():
            adapter_ckpt[k] = v.clone()
        torch.save(adapter_ckpt, os.path.join(run_root, "adapter_model.bin"))

        if getattr(args, 'save_round_postagg_checkpoints', False):
            rd = os.path.join(run_root, f"round_{epoch}")
            os.makedirs(rd, exist_ok=True)
            torch.save(adapter_ckpt, os.path.join(rd, "global_postagg.pt"))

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
        round_summary_main["uploaded_parameter_count"] = int(uploaded_param_count)
        round_summary_main["private_parameter_count"] = int(private_param_count)
        fedrecall_round_summary = None
        if getattr(args, 'fedrecall_enabled', False):
            fedrecall_round_summary = _summarize_fedsa_fedrecall(
                fedrecall_gate_rows,
                fedrecall_finalized_cache_rows,
            )
            round_summary_main["fedsa_fedrecall"] = fedrecall_round_summary
        update_main_run_summary(run_root, args, round_summary_main)


        if args.local_checkpoint_retention_rounds != -1 and epoch >= args.local_checkpoint_retention_rounds:
            old_epoch = epoch - args.local_checkpoint_retention_rounds
            for cid in range(args.num_clients):
                old_dir = os.path.join(run_root, str(cid), f"local_output_epoch_{old_epoch}")
                if os.path.exists(old_dir):
                    shutil.rmtree(old_dir)

    torch.save(
        {"client_lora_B": {str(k): v for k, v in client_lora_b_states.items()}, "global_lora_A": global_lora_a},
        os.path.join(run_root, "final_client_B_states.pt"),
    )
    finalize_main_run_summary(run_root)
