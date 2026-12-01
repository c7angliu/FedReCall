"""Client-private clean-pack FedReCall integration for FLoRA.

The client builds a cache from clean trained factors after aggregation and
checks the cache with a local mini-batch before reusing its frozen bypass.
"""
from __future__ import annotations

import math
import random
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from fed_utils.fedrecall import (
    FEDRECALL_EPS,
    FEDRECALL_METHOD_VERSION,
    FEDRECALL_SIGMA_FLOOR_RATIO,
    collect_local_pack,
    empty_bypass_result,
    evaluate_fedrecall_bypass_gate,
    load_client_cache,
    register_fedrecall_bypass_hooks,
    remove_fedrecall_bypass_hooks,
    save_client_cache,
    save_local_pack,
    load_local_pack,
    write_round_summary,
    write_selection_metrics_csv,
    update_run_summary,
)


PLUGIN_VARIANT_TAG = "fedrecall_plugin_clean_pack_v3_fedex_residual_eta_cap"
PLUGIN_DEFAULT_ETA = 3.5
FEDEX_ETA_CAP = 0.35
FLORA_CACHE_PROTOCOL = "flora_stack_merge_v2"


def is_plugin_enabled(args) -> bool:
    if not bool(getattr(args, "fedrecall_enabled", False)):
        return False
    return str(getattr(args, "baseline", "")) in {"flora", "fedex_lora"}


def _resolve_plugin_eta(args) -> Dict[str, object]:
    """Resolve the effective eta used by the plugin.

    FedEx already moves a cumulative residual into the base model, so the
    client-private bypass should be much weaker than the main FedReCall/FLoRA
    setting. We cap FedEx eta at 0.35 while preserving smaller explicit values.
    """
    raw_eta = float(getattr(args, "fedrecall_eta", -1.0))
    baseline = str(getattr(args, "baseline", ""))
    effective_eta = raw_eta
    capped = False
    reason = "raw_eta"

    if baseline == "fedex_lora":
        if raw_eta > FEDRECALL_EPS:
            effective_eta = min(raw_eta, FEDEX_ETA_CAP)
            capped = effective_eta < raw_eta
            reason = "fedex_eta_cap" if capped else "raw_eta"
        else:
            effective_eta = FEDEX_ETA_CAP
            capped = True
            reason = "fedex_default_eta_cap"

    return {
        "raw_eta": raw_eta,
        "effective_eta": float(effective_eta),
        "capped": bool(capped),
        "reason": reason,
    }


def _build_gate_batch(client, tokenizer, gate_batch_size: int) -> Optional[Dict[str, torch.Tensor]]:
    """Mirror of main.py:build_fedrecall_gate_batch — selects a small slice of the
    client's local training set, runs the data collator, returns a device-resident
    tensor dict suitable for model(**batch)."""
    if gate_batch_size <= 0 or not hasattr(client, "local_train_dataset"):
        return None
    if len(client.local_train_dataset) == 0:
        return None
    sample_count = min(int(gate_batch_size), int(len(client.local_train_dataset)))
    gate_dataset = client.local_train_dataset.select(range(sample_count))
    collator = client.build_data_collator(tokenizer)
    allowed_keys = {"input_ids", "attention_mask", "token_type_ids", "labels"}
    features = [
        {k: v for k, v in dict(gate_dataset[i]).items() if k in allowed_keys}
        for i in range(sample_count)
    ]
    batch = collator(features)
    try:
        device = next(client.model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    return {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}


# ============================================================
# Pre-/post-local-training hooks
# ============================================================

def before_local_training(
    *,
    model,
    client_id: int,
    epoch: int,
    run_root: str,
    args,
    client=None,
    tokenizer=None,
    reference_effective_norms: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:

    cache = load_client_cache(run_root, client_id)
    if cache is None:
        return empty_bypass_result()
    if reference_effective_norms is not None:
        if cache.get("flora_protocol") != FLORA_CACHE_PROTOCOL:
            raise ValueError("FLoRA cache is not from the stacking/merge implementation; use a new run directory.")

    # cache_only ablation: skip bypass registration
    ablation_mode = str(getattr(args, "fedrecall_ablation_mode", "none"))
    if ablation_mode == "cache_only":
        result = empty_bypass_result()
        result["gate"] = {"evaluated": False, "passed": False, "loss_global": 0.0,
                          "loss_bypass": 0.0, "loss_delta": 0.0, "seconds": 0.0,
                          "skipped_reason": "cache_only_ablation"}
        return result

    eta_info = _resolve_plugin_eta(args)
    eta_value = float(eta_info["effective_eta"])
    if reference_effective_norms is not None:
        if not math.isfinite(eta_value) or eta_value < 0.0:
            raise ValueError("FLoRA+FedReCall requires a nonnegative eta.")
        if eta_value <= FEDRECALL_EPS:
            return empty_bypass_result()
    eta_arg = eta_value if eta_value > FEDRECALL_EPS else None

    # Build gate batch. Default size = local_micro_batch_size (matches main).
    gate_batch_size = int(getattr(args, "fedrecall_gate_batch_size", 0))
    if gate_batch_size <= 0:
        gate_batch_size = int(getattr(args, "local_micro_batch_size", 2))
    gate_result: Optional[Dict[str, object]] = None
    if not bool(getattr(args, "fedrecall_gate_enabled", True)):
        gate_result = {"evaluated": False, "passed": True, "loss_global": 0.0,
                       "loss_bypass": 0.0, "loss_delta": 0.0, "seconds": 0.0,
                       "skipped_reason": "gate_disabled"}
    elif client is not None and tokenizer is not None:
        batch = _build_gate_batch(client, tokenizer, gate_batch_size)
        if batch is not None:
            gate_result = evaluate_fedrecall_bypass_gate(
                model, cache, batch, eta_value=eta_arg,
                reference_effective_norms=reference_effective_norms,
            )

    if gate_result is None:
        if reference_effective_norms is not None:
            return empty_bypass_result()
        gate_result = {"evaluated": False, "passed": True, "loss_global": 0.0,
                       "loss_bypass": 0.0, "loss_delta": 0.0, "seconds": 0.0,
                       "skipped_reason": "no_client_or_tokenizer_passed_to_plugin"}

    if gate_result.get("evaluated", False) and not gate_result.get("passed", False):
        # Gate failed: skip bypass for this client this round, train clean.
        result = empty_bypass_result()
        result["gate"] = dict(gate_result)
        return result

    bypass_result = register_fedrecall_bypass_hooks(
        model,
        cache,
        enabled=True,
        gate_result=gate_result,
        eta_value=eta_arg,
        reference_effective_norms=reference_effective_norms,
    )
    return bypass_result


def after_local_training(
    *,
    model,
    client_id: int,
    epoch: int,
    run_root: str,
    args,
    bypass_context: Optional[Dict[str, object]],
    baseline_kind: str,
    clean_lora_state: Dict[str, torch.Tensor],
) -> None:
    """Remove hooks, then build CLEAN local pack from the snapshot of trained factors.

    clean_lora_state must be the trained LoRA tensors BEFORE any rollback or
    bypass merge — snapshot it in the caller right after train() returns.
    """
    del baseline_kind
    remove_fedrecall_bypass_hooks(bypass_context)

    # Temporarily overwrite model's LoRA factors with the clean snapshot for
    # collect_local_pack (it reads from model.named_parameters()).
    # Then restore — but caller will roll back via terminate_local_training anyway.
    saved: Dict[str, torch.Tensor] = {}
    param_lookup = dict(model.named_parameters())
    with torch.no_grad():
        for name, tensor in clean_lora_state.items():
            if name in param_lookup:
                p = param_lookup[name]
                saved[name] = p.detach().clone()
                p.copy_(tensor.to(device=p.device, dtype=p.dtype))

    try:
        pack = collect_local_pack(
            model,
            eval_dataset=None,
            tokenizer=None,
            client_id=int(client_id),
            epoch=int(epoch),
            probe_batch_size=0,
            compute_proxy=False,
            active_cache_payload=None,
            include_active_cache=False,  # clean-pack variant
        )
        pack["plugin_variant"] = PLUGIN_VARIANT_TAG
    finally:
        with torch.no_grad():
            for name, tensor in saved.items():
                param_lookup[name].copy_(tensor)

    save_local_pack(run_root, client_id, epoch, pack)


def _select_one_client(
    *,
    epoch: int,
    client_id: int,
    pack: Dict[str, object],
    global_state: Dict[str, torch.Tensor],
    rho_max: float,
    selector: str,
    tail_start_quantile: float,
    seed: int,
    base_residual: Optional[Dict[str, torch.Tensor]] = None,
    base_residual_scaling: float = 1.0,
    ablation_mode: str = "none",
) -> Tuple[Dict[str, object], List[Dict[str, object]], Dict[str, int]]:

    use_tail = selector == "tail_restricted_fragility" or tail_start_quantile > 0.0
    eff_q = float(tail_start_quantile) if tail_start_quantile > 0.0 else 0.0
    if selector == "tail_restricted_fragility" and eff_q <= 0.0:
        eff_q = 0.6

    csv_rows: List[Dict[str, object]] = []
    counters = {"selected_total": 0, "tail_floor_total": 0, "eligible_total": 0,
                "tail_pool_total": 0, "budget_fallback": 0, "nan_count": 0}

    # Total client energy across layers (for g_dil normalization)
    client_energy = 0.0
    for lp in pack["layers"].values():
        sigma = lp["sigma"].float().cpu()
        client_energy += float(torch.sum(sigma ** 2).item())
    energy_denom = client_energy + FEDRECALL_EPS

    candidates: List[Dict[str, object]] = []
    row_refs: Dict[Tuple[str, int], Dict[str, object]] = {}
    layer_pack_index: Dict[str, Dict[str, object]] = {}

    for b_key, lp in pack["layers"].items():
        a_key = str(lp["a_key"])
        if a_key not in global_state or b_key not in global_state:
            raise KeyError(f"FedReCall plugin: global state missing layer {a_key}/{b_key}")
        global_a = global_state[a_key].detach().float().cpu()
        global_b = global_state[b_key].detach().float().cpu()
        residual_layer = None
        if base_residual is not None and a_key in base_residual:
            residual_layer = base_residual[a_key].detach().float().cpu()
        sigma = lp["sigma"].float().cpu()
        u_mat = lp["u"].float().cpu()
        vh_mat = lp["vh"].float().cpu()
        scaling = float(lp["scaling"])
        layer_name = str(lp["layer_name"])
        sigma_max = float(sigma[0].item()) if sigma.numel() > 0 else 0.0
        tau_l = max(FEDRECALL_EPS, FEDRECALL_SIGMA_FLOOR_RATIO * sigma_max)
        layer_pack_index[b_key] = lp

        n_dir = int(sigma.numel())
        for i in range(n_dir):
            sigma_i = float(sigma[i].item())
            u_vec = u_mat[:, i]
            vh_vec = vh_mat[i, :]
            alpha_lora = float(scaling * torch.dot(u_vec, global_b @ (global_a @ vh_vec)).item())
            alpha_residual = 0.0
            if residual_layer is not None:
                alpha_residual = float(base_residual_scaling * torch.dot(u_vec, residual_layer @ vh_vec).item())
            alpha = alpha_lora + alpha_residual
            alpha_pos = max(alpha, 0.0)
            retain_pos = float(alpha_pos / (sigma_i + FEDRECALL_EPS))
            delta_dil = max(0.0, sigma_i - alpha_pos)
            f_frag = float(delta_dil / max(sigma_i, tau_l))
            g_dil = float((delta_dil * delta_dil) / energy_denom)
            quantile_i = float(i) / float(n_dir) if n_dir > 0 else 0.0

            if delta_dil <= 0.0:
                eligible, reason = False, "zero_dilution_gap"
            elif sigma_i < tau_l:
                eligible, reason = False, "below_sigma_floor"
            elif use_tail and quantile_i < eff_q:
                # head_middle ablation: invert tail predicate
                if ablation_mode == "head_middle":
                    eligible, reason = True, ""  # head/middle directions are now eligible
                else:
                    eligible, reason = False, "outside_tail_pool"
            elif use_tail and quantile_i >= eff_q:
                # head_middle ablation: invert tail predicate
                if ablation_mode == "head_middle":
                    eligible, reason = False, "outside_head_middle_pool"
                else:
                    eligible, reason = True, ""
            else:
                eligible, reason = True, ""

            if (not use_tail) or quantile_i >= eff_q:
                counters["tail_pool_total"] += 1

            if not all(math.isfinite(v) for v in [sigma_i, alpha, alpha_pos, retain_pos, delta_dil, f_frag, g_dil]):
                counters["nan_count"] += 1

            entry = {
                "round": int(epoch), "client_id": int(client_id),
                "layer_name": layer_name, "a_key": a_key, "b_key": b_key,
                "direction_index": int(i), "quantile": quantile_i,
                "sigma": sigma_i, "alpha": alpha, "alpha_pos": alpha_pos,
                "alpha_lora": alpha_lora, "alpha_residual": alpha_residual,
                "retain_pos": retain_pos, "delta_dil": delta_dil, "tau_l": float(tau_l),
                "f_fragility": f_frag, "g_dil": g_dil,
                "fragility_score": (0.0 if selector == "random" else f_frag),
                "eligible": bool(eligible), "selected": False,
                "reason_excluded": reason,
            }
            row_refs[(b_key, i)] = entry
            if eligible:
                candidates.append(entry)
                counters["eligible_total"] += 1

    # Budget allocation
    eligible_energy = float(sum(c["g_dil"] for c in candidates))
    selected: List[Dict[str, object]] = []
    energy_used = 0.0
    if eligible_energy <= rho_max + FEDRECALL_EPS:
        for c in candidates:
            c["selected"] = True
            selected.append(c)
        energy_used = eligible_energy
    else:
        counters["budget_fallback"] = 1
        if selector == "random":
            rng = random.Random(seed + epoch * 200003 + client_id * 2009)
            ordered = candidates.copy()
            rng.shuffle(ordered)
        else:
            ordered = sorted(candidates,
                             key=lambda x: (float(x["fragility_score"]), float(x["delta_dil"])),
                             reverse=True)
        for c in ordered:
            if energy_used + float(c["g_dil"]) > rho_max + FEDRECALL_EPS:
                break
            c["selected"] = True
            selected.append(c)
            energy_used += float(c["g_dil"])

    # Build per-layer cache payloads
    selected_by_layer: Dict[str, List[Dict[str, object]]] = {}
    for entry in selected:
        selected_by_layer.setdefault(str(entry["b_key"]), []).append(entry)

    layer_payloads: Dict[str, Dict[str, object]] = {}
    for b_key, entries in selected_by_layer.items():
        lp = layer_pack_index[b_key]
        idxs = sorted(int(e["direction_index"]) for e in entries)
        delta = torch.tensor([row_refs[(b_key, i)]["delta_dil"] for i in idxs], dtype=torch.float32)

        # no_delta ablation: replace delta_i with equal amplitude (mean value)
        if ablation_mode == "no_delta" and delta.numel() > 0:
            equal_amplitude = float(delta.mean().item())
            delta = torch.full_like(delta, equal_amplitude)

        layer_payloads[b_key] = {
            "layer_name": str(lp["layer_name"]),
            "a_key": str(lp["a_key"]),
            "b_key": str(lp["b_key"]),
            "a_shape": list(lp["a_shape"]),
            "b_shape": list(lp["b_shape"]),
            "effective_shape": list(lp["effective_shape"]),
            "scaling": float(lp["scaling"]),
            "lora_rank": int(lp["lora_rank"]),
            "selected_indices": idxs,
            "selected_direction_count": int(len(idxs)),
            "delta": delta,
            "u": lp["u"][:, idxs].float().cpu().contiguous(),
            "vh": lp["vh"][idxs, :].float().cpu().contiguous(),
            "full_lora_bytes": int(lp["full_lora_bytes"]),
        }

    # CSV rows finalization
    for r in row_refs.values():
        r["selected"] = bool(r["selected"])
        if r["selected"]:
            counters["selected_total"] += 1
            if (not use_tail) or float(r["quantile"]) >= eff_q:
                counters["tail_floor_total"] += 1
        if not r["reason_excluded"] and not r["selected"]:
            r["reason_excluded"] = "not_selected"
        csv_rows.append({
            "round": int(r["round"]), "client_id": int(r["client_id"]),
            "layer_name": str(r["layer_name"]), "direction_index": int(r["direction_index"]),
            "quantile": float(r["quantile"]), "sigma": float(r["sigma"]),
            "alpha": float(r["alpha"]), "alpha_pos": float(r["alpha_pos"]),
            "alpha_lora": float(r["alpha_lora"]),
            "alpha_residual": float(r["alpha_residual"]),
            "retain_pos": float(r["retain_pos"]), "delta_dil": float(r["delta_dil"]),
            "tau_l": float(r["tau_l"]), "f_fragility": float(r["f_fragility"]),
            "g_dil": float(r["g_dil"]), "fragility_score": float(r["fragility_score"]),
            "eligible": int(bool(r["eligible"])), "selected": int(bool(r["selected"])),
            "reason_excluded": str(r["reason_excluded"]),
        })

    client_cache = {
        "client_id": int(client_id),
        "round": int(epoch),
        "selector": selector,
        "version": FEDRECALL_METHOD_VERSION,
        "plugin_variant": PLUGIN_VARIANT_TAG,
        "ablation_mode": str(ablation_mode),
        "lambda_next": 0.0,  # filled by caller
        "eta_next": 0.0,
        "rho_max": float(rho_max),
        "client_energy": float(client_energy),
        "selected_direction_count_total": int(sum(int(lp["selected_direction_count"]) for lp in layer_payloads.values())),
        "full_local_lora_bytes_total": int(pack["full_local_lora_bytes_total"]),
        "layers": layer_payloads,
    }
    return client_cache, csv_rows, counters


def after_round_aggregation(
    *,
    run_root: str,
    epoch: int,
    selected_client_ids: Sequence[int],
    local_dataset_len_dict: Dict[int, int],
    args,
    baseline_kind: str,
    global_lora_state: Dict[str, torch.Tensor],
    base_residual: Optional[Dict[str, torch.Tensor]] = None,
    base_residual_scaling: float = 1.0,
) -> None:

    del local_dataset_len_dict  

    selector = str(getattr(args, "fedrecall_selector", "tail_restricted_fragility"))
    if selector == "score":
        selector = "fragility"
    if selector not in {"fragility", "tail_restricted_fragility", "random"}:
        raise ValueError(f"Unsupported selector for plugin: {selector}")
    rho_max = float(getattr(args, "fedrecall_rho_max", 0.10))
    tail_q = float(getattr(args, "fedrecall_tail_start_quantile", 0.6))
    lambda_inject = float(getattr(args, "fedrecall_lambda", 1.0))
    eta_info = _resolve_plugin_eta(args)
    eta_inject_raw = float(eta_info["raw_eta"])
    eta_inject = float(eta_info["effective_eta"])
    seed = int(getattr(args, "seed", 42))
    ablation_mode = str(getattr(args, "fedrecall_ablation_mode", "none"))

    sel_start = time.perf_counter()
    all_csv_rows: List[Dict[str, object]] = []
    agg_counters = Counter()
    client_count = 0
    layer_count = 0
    direction_count = 0
    cache_bytes_total = 0
    cache_ratio_values: List[float] = []
    num_selected_per_client: Dict[str, int] = {}
    num_selected_per_layer: Counter = Counter()

    for cid in sorted(int(v) for v in selected_client_ids):
        try:
            pack = load_local_pack(run_root, cid, epoch)
        except FileNotFoundError:
            continue
        client_count += 1
        layer_count += len(pack["layers"])
        for lp in pack["layers"].values():
            direction_count += int(lp["sigma"].numel())

        client_cache, csv_rows, counters = _select_one_client(
            epoch=epoch, client_id=cid, pack=pack,
            global_state=global_lora_state, rho_max=rho_max,
            selector=selector, tail_start_quantile=tail_q, seed=seed,
            base_residual=base_residual,
            base_residual_scaling=base_residual_scaling,
            ablation_mode=ablation_mode,
        )
        client_cache["lambda_next"] = lambda_inject
        client_cache["eta_next"] = eta_inject
        client_cache["eta_raw"] = eta_inject_raw
        client_cache["eta_resolution"] = str(eta_info["reason"])
        if baseline_kind == "flora":
            client_cache["flora_protocol"] = FLORA_CACHE_PROTOCOL
        save_client_cache(run_root, cid, client_cache)

        all_csv_rows.extend(csv_rows)
        for k, v in counters.items():
            agg_counters[k] += v
        num_selected_per_client[str(cid)] = int(client_cache["selected_direction_count_total"])
        for b_key, lp_payload in client_cache["layers"].items():
            num_selected_per_layer[str(lp_payload["layer_name"])] += int(lp_payload["selected_direction_count"])

        # Cache bytes accounting
        client_bytes = 0
        for lp_payload in client_cache["layers"].values():
            for tname in ("delta", "u", "vh"):
                t = lp_payload[tname]
                client_bytes += int(t.numel() * t.element_size())
        cache_bytes_total += client_bytes
        if int(pack["full_local_lora_bytes_total"]) > 0:
            cache_ratio_values.append(float(client_bytes / int(pack["full_local_lora_bytes_total"])))

    selection_seconds = time.perf_counter() - sel_start

    # Persist CSV + round summary + update run summary
    write_selection_metrics_csv(run_root, epoch, all_csv_rows)
    round_summary = {
        "round": int(epoch),
        "version": FEDRECALL_METHOD_VERSION,
        "plugin_variant": PLUGIN_VARIANT_TAG,
        "ablation_mode": str(ablation_mode),
        "baseline_kind": str(baseline_kind),
        "base_residual_used": bool(base_residual is not None),
        "base_residual_scaling": float(base_residual_scaling) if base_residual is not None else 0.0,
        "selector": selector,
        "tail_start_quantile": tail_q,
        "rho_max": rho_max,
        "lambda_inject": lambda_inject,
        "eta_inject": eta_inject,
        "eta_raw": eta_inject_raw,
        "eta_resolution": str(eta_info["reason"]),
        "fedex_eta_capped": bool(eta_info["capped"]),
        "fedex_eta_cap": float(FEDEX_ETA_CAP),
        "num_selected_total": int(agg_counters["selected_total"]),
        "num_selected_per_client": num_selected_per_client,
        "num_selected_per_layer": dict(num_selected_per_layer),
        "selected_tail_floor_share": (
            float(agg_counters["tail_floor_total"] / agg_counters["selected_total"])
            if agg_counters["selected_total"] > 0 else 0.0
        ),
        "eligible_direction_total": int(agg_counters["eligible_total"]),
        "tail_pool_direction_total": int(agg_counters["tail_pool_total"]),
        "selected_fraction_of_all_directions": (
            float(agg_counters["selected_total"] / direction_count) if direction_count > 0 else 0.0
        ),
        "budget_fallback_client_count": int(agg_counters["budget_fallback"]),
        "nan_count": int(agg_counters["nan_count"]),
        "cache_bytes_total": int(cache_bytes_total),
        "cache_to_full_lora_ratio_mean": (
            float(sum(cache_ratio_values) / len(cache_ratio_values)) if cache_ratio_values else 0.0
        ),
        "selection_seconds": float(selection_seconds),
        "fedrecall_overhead_seconds": float(selection_seconds),
        "client_count": int(client_count),
        "layer_count": int(layer_count),
        "direction_count": int(direction_count),
    }
    write_round_summary(run_root, epoch, round_summary)
    update_run_summary(run_root, args=args, round_summary=round_summary)
