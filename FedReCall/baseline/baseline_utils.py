"""
Shared helpers for federated baselines: metrics CSV/JSON, participation schedules.
"""
from __future__ import annotations

import csv
import json
import logging
import os
from typing import Any, Dict, List, Optional, Set

import numpy as np
import torch

from fed_utils import client_selection
from fed_utils.fedrecall import FEDRECALL_METHOD_VERSION


def resolve_selected_clients(args, selection_seed, epoch):
    """
    Resolve the participating client set for the current communication round.
    """
    if args.fixed_client_ids is not None and len(args.fixed_client_ids) > 0:
        selected_clients = sorted(set(args.fixed_client_ids))
        invalid_clients = [client_id for client_id in selected_clients if client_id < 0 or client_id >= args.num_clients]
        if invalid_clients:
            raise ValueError(f"fixed_client_ids out of range [0, {args.num_clients - 1}]: {invalid_clients}")
        return set(selected_clients)

    if args.fixed_client_selection:
        return client_selection(args.num_clients, args.client_selection_frac,
                              seed=selection_seed, other_info=0)

    return client_selection(args.num_clients, args.client_selection_frac,
                            seed=selection_seed, other_info=epoch)


def participation_schedule_filename(num_clients: int, frac: float, rounds: int, client_selection_seed: int) -> str:
    frac_tag = str(frac).replace(".", "p")
    return f"participation_n{num_clients}_p{frac_tag}_r{rounds}_cseed{client_selection_seed}.json"


def generate_and_save_schedule(args, schedule_dir: str, num_rounds: Optional[int] = None) -> str:
    """Build per-round client lists and save JSON. Independent of run_seed."""
    num_rounds = int(num_rounds if num_rounds is not None else args.num_communication_rounds)
    selection_seed = args.seed if args.client_selection_seed is None else args.client_selection_seed
    schedule: List[List[int]] = []
    for epoch in range(num_rounds):
        schedule.append([int(client_id) for client_id in sorted(resolve_selected_clients(args, selection_seed, epoch))])
    os.makedirs(schedule_dir, exist_ok=True)
    path = os.path.join(
        schedule_dir,
        participation_schedule_filename(
            int(args.num_clients), float(args.client_selection_frac), num_rounds, int(selection_seed)
        ),
    )
    payload = {
        "num_clients": int(args.num_clients),
        "client_selection_frac": float(args.client_selection_frac),
        "num_rounds": num_rounds,
        "client_selection_seed": int(selection_seed),
        "schedule": schedule,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    logging.info("Saved participation schedule to %s", path)
    return path


def load_schedule(path: str) -> List[Set[int]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return [set(int(x) for x in round_clients) for round_clients in payload["schedule"]]


def ensure_round_dir(output_dir, epoch):
    round_dir = os.path.join(output_dir, f"round_{epoch}")
    os.makedirs(round_dir, exist_ok=True)
    return round_dir


def write_client_metrics_csv(output_dir, epoch, rows):
    round_dir = ensure_round_dir(output_dir, epoch)
    csv_path = os.path.join(round_dir, "client_metrics.csv")
    fieldnames = [
        "round",
        "client_id",
        "train_samples",
        "pre_local_eval_loss",
        "clean_pre_local_eval_loss",
        "bypass_pre_local_eval_loss",
        "post_local_eval_loss",
        "local_gain",
        # The feddgc output prefix comes from FedReCall's former name, FedDGC.
        "feddgc_bypass_enabled",
        "feddgc_gate_passed",
        "feddgc_gate_loss_global",
        "feddgc_gate_loss_bypass",
        "feddgc_gate_loss_delta",
        "pre_local_eval_rouge1",
        "post_local_eval_rouge1",
        "pre_local_eval_rougeL",
        "post_local_eval_rougeL",
        "pre_local_eval_accuracy",
        "post_local_eval_accuracy",
        "local_accuracy_gain",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return csv_path


def summarize_client_metrics(rows):
    if not rows:
        return {
            "mean_pre": 0.0,
            "mean_post": 0.0,
            "mean_gain": 0.0,
            "median_pre": 0.0,
            "median_post": 0.0,
            "median_gain": 0.0,
            "worst_pre": 0.0,
            "worst_post": 0.0,
            "worst_gain": 0.0,
            "p90_pre": 0.0,
            "p90_post": 0.0,
            "client_count": 0,
        }

    def metric_float(row, key, fallback_key=None, default=0.0):
        value = row.get(key)
        if value is None or value == "":
            value = row.get(fallback_key) if fallback_key is not None else default
        try:
            return float(value)
        except (TypeError, ValueError):
            if fallback_key is not None and fallback_key != key:
                try:
                    return float(row.get(fallback_key, default))
                except (TypeError, ValueError):
                    pass
            return float(default)

    pre_vals = np.array([metric_float(row, "pre_local_eval_loss") for row in rows], dtype=np.float64)
    post_vals = np.array([metric_float(row, "post_local_eval_loss") for row in rows], dtype=np.float64)
    gain_vals = pre_vals - post_vals
    clean_pre_vals = np.array([
        metric_float(row, "clean_pre_local_eval_loss", "pre_local_eval_loss")
        for row in rows
    ], dtype=np.float64)
    pre_rouge1_vals = np.array([metric_float(row, "pre_local_eval_rouge1") for row in rows], dtype=np.float64)
    post_rouge1_vals = np.array([metric_float(row, "post_local_eval_rouge1") for row in rows], dtype=np.float64)
    pre_rouge_l_vals = np.array([metric_float(row, "pre_local_eval_rougeL") for row in rows], dtype=np.float64)
    post_rouge_l_vals = np.array([metric_float(row, "post_local_eval_rougeL") for row in rows], dtype=np.float64)
    pre_accuracy_vals = np.array([metric_float(row, "pre_local_eval_accuracy") for row in rows], dtype=np.float64)
    post_accuracy_vals = np.array([metric_float(row, "post_local_eval_accuracy") for row in rows], dtype=np.float64)
    accuracy_gain_vals = post_accuracy_vals - pre_accuracy_vals
    bypass_pairs = [
        (
            metric_float(row, "clean_pre_local_eval_loss", "pre_local_eval_loss"),
            metric_float(row, "bypass_pre_local_eval_loss", "pre_local_eval_loss"),
        )
        for row in rows
        if int(metric_float(row, "feddgc_bypass_enabled")) == 1
    ]
    bypass_pre_vals = np.array([pair[1] for pair in bypass_pairs], dtype=np.float64) if bypass_pairs else np.array([], dtype=np.float64)
    bypass_delta_vals = np.array([pair[1] - pair[0] for pair in bypass_pairs], dtype=np.float64) if bypass_pairs else np.array([], dtype=np.float64)
    return {
        "mean_pre": float(pre_vals.mean()),
        "mean_clean_pre": float(clean_pre_vals.mean()),
        "mean_bypass_pre_enabled": float(bypass_pre_vals.mean()) if bypass_pre_vals.size > 0 else 0.0,
        "mean_bypass_init_delta_enabled": float(bypass_delta_vals.mean()) if bypass_delta_vals.size > 0 else 0.0,
        "mean_post": float(post_vals.mean()),
        "mean_gain": float(gain_vals.mean()),
        "mean_pre_rouge1": float(pre_rouge1_vals.mean()),
        "mean_post_rouge1": float(post_rouge1_vals.mean()),
        "mean_pre_rougeL": float(pre_rouge_l_vals.mean()),
        "mean_post_rougeL": float(post_rouge_l_vals.mean()),
        "mean_pre_accuracy": float(pre_accuracy_vals.mean()),
        "mean_post_accuracy": float(post_accuracy_vals.mean()),
        "mean_accuracy_gain": float(accuracy_gain_vals.mean()),
        "median_pre": float(np.median(pre_vals)),
        "median_post": float(np.median(post_vals)),
        "median_gain": float(np.median(gain_vals)),
        "median_pre_accuracy": float(np.median(pre_accuracy_vals)),
        "median_post_accuracy": float(np.median(post_accuracy_vals)),
        "median_accuracy_gain": float(np.median(accuracy_gain_vals)),
        "worst_pre": float(pre_vals.max()),
        "worst_post": float(post_vals.max()),
        "worst_gain": float(gain_vals.min()),
        "worst_pre_accuracy": float(pre_accuracy_vals.min()),
        "worst_post_accuracy": float(post_accuracy_vals.min()),
        "worst_accuracy_gain": float(accuracy_gain_vals.min()),
        "p90_pre": float(np.percentile(pre_vals, 90)),
        "p90_post": float(np.percentile(post_vals, 90)),
        "p90_pre_accuracy": float(np.percentile(pre_accuracy_vals, 90)),
        "p90_post_accuracy": float(np.percentile(post_accuracy_vals, 90)),
        "client_count": int(len(rows)),
    }




def update_main_run_summary(output_dir, args, round_summary):
    summary_path = os.path.join(output_dir, "run_summary_main.json")
    if os.path.exists(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (json.JSONDecodeError, OSError, ValueError):
            payload = {
                "baseline": args.baseline,
                "selector": str(getattr(args, "fedrecall_selector", "fragility")) if args.baseline == "fedrecall" else "none",
                "feddgc_version": FEDRECALL_METHOD_VERSION if args.baseline == "fedrecall" else "none",
                "protocol": "v9_main",
                "seed": int(args.seed),
                "client_selection_seed": int(args.client_selection_seed if args.client_selection_seed is not None else args.seed),
                "num_clients": int(args.num_clients),
                "num_communication_rounds": int(args.num_communication_rounds),
                "round_summaries": [],
            }
    else:
        payload = {
            "baseline": args.baseline,
            "selector": str(getattr(args, "fedrecall_selector", "fragility")) if args.baseline == "fedrecall" else "none",
            "feddgc_version": FEDRECALL_METHOD_VERSION if args.baseline == "fedrecall" else "none",
            "protocol": "v9_main",
            "seed": int(args.seed),
            "client_selection_seed": int(args.client_selection_seed if args.client_selection_seed is not None else args.seed),
            "num_clients": int(args.num_clients),
            "num_communication_rounds": int(args.num_communication_rounds),
            "round_summaries": [],
        }

    round_summaries = [
        entry for entry in payload.get("round_summaries", [])
        if int(entry.get("round", -1)) != int(round_summary["round"])
    ]
    round_summaries.append(round_summary)
    round_summaries = sorted(round_summaries, key=lambda item: int(item["round"]))
    payload["round_summaries"] = round_summaries
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return summary_path


def finalize_main_run_summary(output_dir):
    summary_path = os.path.join(output_dir, "run_summary_main.json")
    if not os.path.exists(summary_path):
        return
    try:
        with open(summary_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (json.JSONDecodeError, OSError, ValueError):
        return

    rounds = payload.get("round_summaries", [])
    if not rounds:
        return

    last = rounds[-1]
    final_keys = [
        "weighted_avg_init_loss",
        "weighted_avg_personalized_loss",
        "weighted_local_gain",
        "macro_avg_init_loss",
        "macro_avg_clean_init_loss",
        "macro_avg_personalized_loss",
        "macro_avg_local_gain",
        "worst_personalized_loss",
        "median_personalized_loss",
        "p90_personalized_loss",
        "weighted_avg_init_rougeL",
        "weighted_avg_personalized_rougeL",
        "macro_avg_init_rougeL",
        "macro_avg_personalized_rougeL",
        "weighted_avg_init_accuracy",
        "weighted_avg_personalized_accuracy",
        "macro_avg_init_accuracy",
        "macro_avg_personalized_accuracy",
        "macro_avg_accuracy_gain",
    ]
    payload["final_round"] = {"round": last["round"]}
    for key in final_keys:
        payload["final_round"][key] = last.get(key)

    total = len(rounds)
    tail_start = max(0, total - 3)
    tail = rounds[tail_start:]
    if tail:
        n = len(tail)
        payload["tail_3_mean"] = {"rounds": [int(r["round"]) for r in tail]}
        for key in final_keys:
            payload["tail_3_mean"][key] = sum(float(r.get(key, 0.0) or 0.0) for r in tail) / n

    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def baseline_metric_row(
    epoch: int,
    client_id: int,
    train_samples: int,
    pre_local_eval: Dict[str, Any],
    post_local_eval: Dict[str, Any],
    clean_pre_local_eval_loss: Optional[float] = None,
) -> Dict[str, Any]:
    """One row for client_metrics.csv (non-FedReCall baselines)."""
    pre_loss = float(pre_local_eval.get("eval_loss", 0.0))
    post_loss = float(post_local_eval.get("eval_loss", 0.0))
    pre_accuracy = float(pre_local_eval.get("eval_accuracy", 0.0))
    post_accuracy = float(post_local_eval.get("eval_accuracy", 0.0))
    clean_pre = float(clean_pre_local_eval_loss) if clean_pre_local_eval_loss is not None else pre_loss
    return {
        "round": int(epoch),
        "client_id": int(client_id),
        "train_samples": int(train_samples),
        "pre_local_eval_loss": pre_loss,
        "clean_pre_local_eval_loss": clean_pre,
        "bypass_pre_local_eval_loss": "",
        "post_local_eval_loss": post_loss,
        "local_gain": float(pre_loss - post_loss),
        "feddgc_bypass_enabled": 0,
        "feddgc_gate_passed": 0,
        "feddgc_gate_loss_global": 0.0,
        "feddgc_gate_loss_bypass": 0.0,
        "feddgc_gate_loss_delta": 0.0,
        "pre_local_eval_rouge1": float(pre_local_eval.get("eval_rouge1", 0.0)),
        "post_local_eval_rouge1": float(post_local_eval.get("eval_rouge1", 0.0)),
        "pre_local_eval_rougeL": float(pre_local_eval.get("eval_rougeL", 0.0)),
        "post_local_eval_rougeL": float(post_local_eval.get("eval_rougeL", 0.0)),
        "pre_local_eval_accuracy": pre_accuracy,
        "post_local_eval_accuracy": post_accuracy,
        "local_accuracy_gain": float(post_accuracy - pre_accuracy),
    }


def build_round_summary_main(
    output_dir: str,
    epoch: int,
    client_metric_summary: Dict[str, Any],
    total_data_num: int,
    global_pre_train_loss: float,
    global_post_train_loss: float,
    client_metrics_csv: str,
    task_type: str,
    global_pre_train_accuracy: float = 0.0,
    global_post_train_accuracy: float = 0.0,
    global_pre_train_rouge_L: float = 0.0,
    global_pre_train_rouge_1: float = 0.0,
    global_post_train_rouge_L: float = 0.0,
    global_post_train_rouge_1: float = 0.0,
) -> Dict[str, Any]:
    weighted_avg_init_loss = float(global_pre_train_loss)
    weighted_avg_personalized_loss = float(global_post_train_loss)
    macro_avg_init_loss = float(client_metric_summary["mean_pre"])
    macro_avg_personalized_loss = float(client_metric_summary["mean_post"])
    macro_avg_local_gain = float(client_metric_summary["mean_gain"])
    weighted_local_gain = float(weighted_avg_init_loss - weighted_avg_personalized_loss)
    row: Dict[str, Any] = {
        "round": int(epoch),
        "client_count": int(client_metric_summary["client_count"]),
        "total_samples": int(total_data_num),
        "weighted_avg_init_loss": weighted_avg_init_loss,
        "weighted_avg_personalized_loss": weighted_avg_personalized_loss,
        "weighted_local_gain": weighted_local_gain,
        "macro_avg_init_loss": macro_avg_init_loss,
        "macro_avg_clean_init_loss": float(client_metric_summary.get("mean_clean_pre", macro_avg_init_loss)),
        "macro_avg_bypass_init_loss_enabled": float(client_metric_summary.get("mean_bypass_pre_enabled", 0.0)),
        "macro_avg_bypass_init_delta_enabled": float(client_metric_summary.get("mean_bypass_init_delta_enabled", 0.0)),
        "macro_avg_personalized_loss": macro_avg_personalized_loss,
        "macro_avg_local_gain": macro_avg_local_gain,
        "weighted_avg_init_rouge1": float(global_pre_train_rouge_1),
        "weighted_avg_personalized_rouge1": float(global_post_train_rouge_1),
        "weighted_avg_init_rougeL": float(global_pre_train_rouge_L),
        "weighted_avg_personalized_rougeL": float(global_post_train_rouge_L),
        "macro_avg_init_rouge1": float(client_metric_summary.get("mean_pre_rouge1", 0.0)),
        "macro_avg_personalized_rouge1": float(client_metric_summary.get("mean_post_rouge1", 0.0)),
        "macro_avg_init_rougeL": float(client_metric_summary.get("mean_pre_rougeL", 0.0)),
        "macro_avg_personalized_rougeL": float(client_metric_summary.get("mean_post_rougeL", 0.0)),
        "median_init_loss": float(client_metric_summary["median_pre"]),
        "median_personalized_loss": float(client_metric_summary["median_post"]),
        "median_local_gain": float(client_metric_summary["median_gain"]),
        "worst_init_loss": float(client_metric_summary["worst_pre"]),
        "worst_personalized_loss": float(client_metric_summary["worst_post"]),
        "worst_local_gain": float(client_metric_summary["worst_gain"]),
        "p90_init_loss": float(client_metric_summary["p90_pre"]),
        "p90_personalized_loss": float(client_metric_summary["p90_post"]),
        "client_metrics_csv": os.path.relpath(client_metrics_csv, output_dir).replace("\\", "/"),
    }
    if task_type == "seq_cls":
        row.update({
            "weighted_avg_init_accuracy": float(global_pre_train_accuracy),
            "weighted_avg_personalized_accuracy": float(global_post_train_accuracy),
            "weighted_accuracy_gain": float(global_post_train_accuracy - global_pre_train_accuracy),
            "macro_avg_init_accuracy": float(client_metric_summary.get("mean_pre_accuracy", 0.0)),
            "macro_avg_personalized_accuracy": float(client_metric_summary.get("mean_post_accuracy", 0.0)),
            "macro_avg_accuracy_gain": float(client_metric_summary.get("mean_accuracy_gain", 0.0)),
            "median_init_accuracy": float(client_metric_summary.get("median_pre_accuracy", 0.0)),
            "median_personalized_accuracy": float(client_metric_summary.get("median_post_accuracy", 0.0)),
            "median_accuracy_gain": float(client_metric_summary.get("median_accuracy_gain", 0.0)),
            "worst_init_accuracy": float(client_metric_summary.get("worst_pre_accuracy", 0.0)),
            "worst_personalized_accuracy": float(client_metric_summary.get("worst_post_accuracy", 0.0)),
            "worst_accuracy_gain": float(client_metric_summary.get("worst_accuracy_gain", 0.0)),
            "p90_init_accuracy": float(client_metric_summary.get("p90_pre_accuracy", 0.0)),
            "p90_personalized_accuracy": float(client_metric_summary.get("p90_post_accuracy", 0.0)),
        })
    return row




def count_trainable_lora_params(state_dict: Dict[str, torch.Tensor]) -> int:
    return int(sum(v.numel() for v in state_dict.values()))
