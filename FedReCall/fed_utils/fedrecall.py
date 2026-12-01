from __future__ import annotations

import csv
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch


FEDRECALL_EPS = 1e-12
FEDRECALL_METHOD_VERSION = "method_deltaw_v9"
FEDRECALL_SIGMA_FLOOR_RATIO = 1e-4


def _normalize_selector_name(selector: str) -> str:
    selector = str(selector).strip().lower()
    if selector == "score":
        return "fragility"
    if selector in {"fragility", "tail_restricted_fragility", "random"}:
        return selector
    raise ValueError(f"Unsupported FedReCall selector: {selector}")


def _is_lora_a_name(param_name: str) -> bool:
    return "lora_A" in param_name and "lora" in param_name


def _is_lora_b_name(param_name: str) -> bool:
    return "lora_B" in param_name and "lora" in param_name


def _layer_name_from_b_key(param_name: str) -> str:
    parts = param_name.split(".")
    for index, part in enumerate(parts):
        if part == "lora_B":
            return ".".join(parts[:index])
    raise ValueError(f"Parameter is not a LoRA-B tensor: {param_name}")


def _safe_svd(matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    try:
        return torch.linalg.svd(matrix, full_matrices=False)
    except RuntimeError:
        u_matrix, singular_values, vh_matrix = torch.linalg.svd(matrix.double(), full_matrices=False)
        return u_matrix.float(), singular_values.float(), vh_matrix.float()


def _safe_qr(matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    try:
        return torch.linalg.qr(matrix, mode="reduced")
    except RuntimeError:
        q_matrix, r_matrix = torch.linalg.qr(matrix.double(), mode="reduced")
        return q_matrix.float(), r_matrix.float()


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def _lora_effective_fro_norm(
    *,
    b_matrix: torch.Tensor,
    a_matrix: torch.Tensor,
    scaling: float,
) -> float:
    b = b_matrix.detach().float()
    a = a_matrix.detach().float()
    gram_b = b.T @ b
    gram_a = a @ a.T
    norm_sq = float((float(scaling) ** 2) * torch.sum(gram_b * gram_a.T).item())
    return float(math.sqrt(max(norm_sq, 0.0)))


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_client_cache_path(run_root: str | Path, client_id: int) -> Path:
    return Path(run_root) / str(client_id) / "fedrecall_cache_latest.pt"


def get_local_pack_path(run_root: str | Path, client_id: int, epoch: int) -> Path:
    return Path(run_root) / str(client_id) / f"local_output_epoch_{epoch}" / "fedrecall_local_pack.pt"


def get_round_metrics_path(run_root: str | Path, epoch: int) -> Path:
    return Path(run_root) / f"round_{epoch}" / "feddgc_selection_metrics.csv"


def get_round_summary_path(run_root: str | Path, epoch: int) -> Path:
    return Path(run_root) / f"round_{epoch}" / "feddgc_round_summary.json"


def get_run_summary_path(run_root: str | Path) -> Path:
    return Path(run_root) / "feddgc_run_summary.json"


def _write_json(path: Path, payload: Dict[str, object]) -> None:
    _ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _cache_requires_upgrade(payload: Optional[Dict[str, object]], payload_name: str) -> None:
    if not payload:
        return
    version = str(payload.get("version", ""))
    if version != FEDRECALL_METHOD_VERSION:
        raise ValueError(
            f"{payload_name} version mismatch: expected {FEDRECALL_METHOD_VERSION}, got {version or 'missing'}."
        )


def empty_bypass_result() -> Dict[str, object]:
    return {
        "enabled": False,
        "applied": False,
        "handles": [],
        "layer_diagnostics": [],
        "summary": summarize_bypass_diagnostics([]),
        "gate": {
            "evaluated": False,
            "passed": False,
            "loss_global": 0.0,
            "loss_bypass": 0.0,
            "loss_delta": 0.0,
            "seconds": 0.0,
        },
    }


def _iter_lora_layer_specs(model) -> List[Dict[str, object]]:
    specs: List[Dict[str, object]] = []
    for module_name, module in model.named_modules():
        lora_a = getattr(module, "lora_A", None)
        lora_b = getattr(module, "lora_B", None)
        scaling_map = getattr(module, "scaling", None)
        if lora_a is None or lora_b is None:
            continue
        adapter_names = sorted(set(lora_a.keys()) & set(lora_b.keys()))
        for adapter_name in adapter_names:
            a_module = lora_a[adapter_name]
            b_module = lora_b[adapter_name]
            if not hasattr(a_module, "weight") or not hasattr(b_module, "weight"):
                continue
            a_weight = a_module.weight
            b_weight = b_module.weight
            if not a_weight.requires_grad and not b_weight.requires_grad:
                continue
            key_prefix = f"{module_name}." if module_name else ""
            a_key = f"{key_prefix}lora_A.{adapter_name}.weight"
            b_key = f"{key_prefix}lora_B.{adapter_name}.weight"
            if isinstance(scaling_map, dict):
                scaling = float(scaling_map.get(adapter_name, 1.0))
            else:
                scaling = float(getattr(module, "scaling", 1.0))
            specs.append(
                {
                    "layer_name": _layer_name_from_b_key(b_key),
                    "adapter_name": str(adapter_name),
                    "a_key": a_key,
                    "b_key": b_key,
                    "scaling": float(scaling),
                    "lora_rank": int(a_weight.shape[0]),
                    "a_shape": list(a_weight.shape),
                    "b_shape": list(b_weight.shape),
                    "effective_shape": [int(b_weight.shape[0]), int(a_weight.shape[1])],
                    "dtype": str(a_weight.dtype),
                }
            )
    specs = sorted(specs, key=lambda item: str(item["b_key"]))
    if not specs:
        raise ValueError("FedReCall found no trainable paired LoRA A/B layers on the current model.")
    return specs


def _low_rank_sum_svd(
    left_factors: Sequence[torch.Tensor],
    right_factors: Sequence[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    filtered_pairs = [
        (left.float().cpu().contiguous(), right.float().cpu().contiguous())
        for left, right in zip(left_factors, right_factors)
        if left.numel() > 0 and right.numel() > 0 and left.shape[1] > 0 and right.shape[0] > 0
    ]
    if not filtered_pairs:
        raise ValueError("Low-rank SVD expects at least one non-empty factor pair.")
    left_concat = torch.cat([left for left, _ in filtered_pairs], dim=1)
    right_concat = torch.cat([right for _, right in filtered_pairs], dim=0)
    q_left, r_left = _safe_qr(left_concat)
    q_right, r_right = _safe_qr(right_concat.T)
    core_matrix = r_left @ r_right.T
    u_core, singular_values, vh_core = _safe_svd(core_matrix)
    u_matrix = q_left @ u_core
    vh_matrix = vh_core @ q_right.T
    return u_matrix.float().cpu().contiguous(), singular_values.float().cpu().contiguous(), vh_matrix.float().cpu().contiguous()


def _factorize_target_raw_update(
    *,
    b_matrix: torch.Tensor,
    a_matrix: torch.Tensor,
    u_selected: torch.Tensor,
    vh_selected: torch.Tensor,
    delta_effective: torch.Tensor,
    scaling: float,
    lambda_value: float,
    target_rank: int,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
    base_left = b_matrix.float().cpu().contiguous()
    base_right = a_matrix.float().cpu().contiguous()
    left_factors = [base_left]
    right_factors = [base_right]

    raw_delta = torch.zeros(0, dtype=torch.float32)
    if delta_effective.numel() > 0 and abs(float(lambda_value)) > FEDRECALL_EPS:
        if abs(float(scaling)) <= FEDRECALL_EPS:
            raise ValueError("FedReCall layer scaling is zero; cannot map effective correction back to raw LoRA factors.")
        raw_delta = (delta_effective.float().cpu() / float(scaling)).contiguous()
        left_factors.append(u_selected.float().cpu().contiguous())
        right_factors.append((float(lambda_value) * raw_delta).unsqueeze(1) * vh_selected.float().cpu().contiguous())

    u_matrix, singular_values, vh_matrix = _low_rank_sum_svd(left_factors, right_factors)
    s_max = float(singular_values.max().item()) if singular_values.numel() > 0 else 0.0
    nonzero_threshold = max(FEDRECALL_EPS, 1e-6 * s_max)
    nonzero_rank = int(torch.sum(singular_values > nonzero_threshold).item()) if singular_values.numel() > 0 else 0
    retained_rank = int(min(int(target_rank), int(nonzero_rank)))

    b_new = torch.zeros_like(base_left, dtype=torch.float32)
    a_new = torch.zeros_like(base_right, dtype=torch.float32)
    if retained_rank > 0:
        kept_u = u_matrix[:, :retained_rank]
        kept_s = singular_values[:retained_rank]
        kept_vh = vh_matrix[:retained_rank, :]
        b_new[:, :retained_rank] = kept_u * kept_s.unsqueeze(0)
        a_new[:retained_rank, :] = kept_vh
        retained_u = kept_u
        retained_v = kept_vh.T
    else:
        retained_u = torch.zeros(base_left.shape[0], 0, dtype=torch.float32)
        retained_v = torch.zeros(base_right.shape[1], 0, dtype=torch.float32)

    tail_singular_values = singular_values[retained_rank:]
    truncation_error = float(
        torch.linalg.vector_norm(tail_singular_values).item() / (torch.linalg.vector_norm(singular_values).item() + FEDRECALL_EPS)
    ) if singular_values.numel() > 0 else 0.0

    if raw_delta.numel() > 0 and retained_rank > 0:
        left_projection = retained_u.T @ u_selected.float().cpu().contiguous()
        right_projection = vh_selected.float().cpu().contiguous() @ retained_v
        projected_correction = (left_projection * raw_delta.unsqueeze(0)) @ right_projection
        selected_survival_ratio = float(
            torch.linalg.matrix_norm(projected_correction, ord="fro").item()
            / (torch.linalg.vector_norm(raw_delta).item() + FEDRECALL_EPS)
        )
        correction_raw_fro_sq = float(torch.sum(raw_delta ** 2).item())
    else:
        selected_survival_ratio = 0.0
        correction_raw_fro_sq = 0.0

    diagnostics = {
        "retained_rank": int(retained_rank),
        "nonzero_rank": int(nonzero_rank),
        "truncation_error": float(truncation_error),
        "selected_survival_ratio": float(selected_survival_ratio),
        "correction_raw_fro_sq": float(correction_raw_fro_sq),
    }
    return b_new, a_new, diagnostics


def _summarize_layer_diagnostics(layer_diagnostics: Sequence[Dict[str, object]]) -> Dict[str, object]:
    if not layer_diagnostics:
        return {
            "applied_layer_count": 0,
            "selected_direction_count_total": 0,
            "retained_rank_mean": 0.0,
            "retained_rank_min": 0.0,
            "retained_rank_max": 0.0,
            "retained_rank_weighted_mean": 0.0,
            "truncation_error_mean": 0.0,
            "truncation_error_min": 0.0,
            "truncation_error_max": 0.0,
            "truncation_error_weighted_mean": 0.0,
            "selected_survival_ratio_mean": 0.0,
            "selected_survival_ratio_min": 0.0,
            "selected_survival_ratio_max": 0.0,
            "selected_survival_ratio_weighted_mean": 0.0,
            "correction_raw_fro_sq_total": 0.0,
        }

    summary: Dict[str, object] = {
        "applied_layer_count": int(len(layer_diagnostics)),
        "selected_direction_count_total": int(sum(int(row.get("selected_direction_count", 0)) for row in layer_diagnostics)),
        "correction_raw_fro_sq_total": float(sum(float(row.get("correction_raw_fro_sq", 0.0)) for row in layer_diagnostics)),
    }
    for metric_name in ["retained_rank", "truncation_error", "selected_survival_ratio"]:
        values = [float(row.get(metric_name, 0.0)) for row in layer_diagnostics]
        weights = [float(row.get("correction_raw_fro_sq", 0.0)) for row in layer_diagnostics]
        weighted_denom = float(sum(weights))
        summary[f"{metric_name}_mean"] = float(sum(values) / len(values))
        summary[f"{metric_name}_min"] = float(min(values))
        summary[f"{metric_name}_max"] = float(max(values))
        summary[f"{metric_name}_weighted_mean"] = float(
            sum(value * weight for value, weight in zip(values, weights)) / weighted_denom
        ) if weighted_denom > 0.0 else float(sum(values) / len(values))
    return summary


def summarize_injection_diagnostics(results: Sequence[Dict[str, object]]) -> Dict[str, object]:
    all_layer_rows: List[Dict[str, object]] = []
    applied_client_count = 0
    for result in results:
        if bool(result.get("applied")):
            applied_client_count += 1
        all_layer_rows.extend(result.get("layer_diagnostics", []))
    summary = _summarize_layer_diagnostics(all_layer_rows)
    summary["applied_client_count"] = int(applied_client_count)
    summary["client_count"] = int(len(results))
    return summary


def _apply_cache_to_cpu_state_dict(
    *,
    base_state: Dict[str, torch.Tensor],
    cache_payload: Optional[Dict[str, object]],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    updated = {key: value.detach().clone().cpu() for key, value in base_state.items()}
    result = {
        "applied": False,
        "layer_diagnostics": [],
        "summary": _summarize_layer_diagnostics([]),
    }
    if not cache_payload or not cache_payload.get("layers"):
        return updated, result

    _cache_requires_upgrade(cache_payload, "FedReCall cache")
    lambda_value = float(cache_payload.get("lambda_next", 0.0))
    if abs(lambda_value) <= FEDRECALL_EPS:
        return updated, result

    layer_diagnostics: List[Dict[str, object]] = []
    for b_key, layer_cache in cache_payload["layers"].items():
        a_key = str(layer_cache["a_key"])
        if a_key not in updated or b_key not in updated:
            raise KeyError(f"FedReCall cache layer is missing from base_state: a_key={a_key}, b_key={b_key}")
        b_new, a_new, diagnostics = _factorize_target_raw_update(
            b_matrix=updated[b_key].float().cpu(),
            a_matrix=updated[a_key].float().cpu(),
            u_selected=layer_cache["u"].float().cpu(),
            vh_selected=layer_cache["vh"].float().cpu(),
            delta_effective=layer_cache["delta"].float().cpu(),
            scaling=float(layer_cache["scaling"]),
            lambda_value=float(lambda_value),
            target_rank=int(layer_cache["lora_rank"]),
        )
        updated[b_key] = b_new.to(dtype=updated[b_key].dtype)
        updated[a_key] = a_new.to(dtype=updated[a_key].dtype)
        layer_diagnostics.append(
            {
                "client_id": int(cache_payload.get("client_id", -1)),
                "source_round": int(cache_payload.get("round", -1)),
                "layer_name": str(layer_cache["layer_name"]),
                "a_key": a_key,
                "b_key": str(b_key),
                "selected_direction_count": int(layer_cache.get("selected_direction_count", int(layer_cache["delta"].numel()))),
                "lambda_next": float(lambda_value),
                **diagnostics,
            }
        )

    result = {
        "applied": bool(layer_diagnostics),
        "layer_diagnostics": layer_diagnostics,
        "summary": _summarize_layer_diagnostics(layer_diagnostics),
    }
    return updated, result


def collect_local_pack(
    model,
    eval_dataset,
    tokenizer,
    *,
    client_id: int,
    epoch: int,
    probe_batch_size: int,
    compute_proxy: bool = False,
    active_cache_payload: Optional[Dict[str, object]] = None,
    include_active_cache: bool = False,
) -> Dict[str, object]:
    del eval_dataset, tokenizer, probe_batch_size
    collect_start = time.perf_counter()
    layer_specs = _iter_lora_layer_specs(model)
    param_lookup = dict(model.named_parameters())
    active_layers = {}
    active_lambda = 0.0
    if include_active_cache and active_cache_payload and active_cache_payload.get("layers"):
        _cache_requires_upgrade(active_cache_payload, "FedReCall active cache")
        active_layers = dict(active_cache_payload.get("layers", {}))
        active_lambda = float(active_cache_payload.get("lambda_next", 0.0))

    layers: Dict[str, Dict[str, object]] = {}
    full_local_lora_bytes_total = 0
    lora_copy_seconds = 0.0
    qr_seconds = 0.0
    svd_seconds = 0.0
    layer_count = 0
    direction_count = 0

    for layer_spec in layer_specs:
        a_key = str(layer_spec["a_key"])
        b_key = str(layer_spec["b_key"])
        if a_key not in param_lookup or b_key not in param_lookup:
            raise KeyError(f"FedReCall local pack missing paired LoRA params: a_key={a_key}, b_key={b_key}")

        copy_start = time.perf_counter()
        a_matrix = param_lookup[a_key].detach().float().cpu().contiguous()
        b_matrix = param_lookup[b_key].detach().float().cpu().contiguous()
        lora_copy_seconds += time.perf_counter() - copy_start

        svd_start = time.perf_counter()
        if b_key in active_layers:
            layer_cache = active_layers[b_key]
            active_layer_lambda = float(layer_cache.get("lambda_effective", active_lambda))
            if abs(active_layer_lambda) <= FEDRECALL_EPS:
                active_layer_lambda = active_lambda
        if b_key in active_layers and abs(active_layer_lambda) > FEDRECALL_EPS:
            layer_cache = active_layers[b_key]
            base_left = b_matrix
            base_right = float(layer_spec["scaling"]) * a_matrix
            correction_left = layer_cache["u"].float().cpu().contiguous()
            correction_right = (
                active_layer_lambda
                * layer_cache["delta"].float().cpu().contiguous().unsqueeze(1)
                * layer_cache["vh"].float().cpu().contiguous()
            )
            u_matrix, singular_values, vh_matrix = _low_rank_sum_svd(
                [base_left, correction_left],
                [base_right, correction_right],
            )
        else:
            qr_start = time.perf_counter()
            q_b, r_b = _safe_qr(b_matrix)
            qr_seconds += time.perf_counter() - qr_start
            small_matrix = float(layer_spec["scaling"]) * (r_b @ a_matrix)
            u_small, singular_values, vh_matrix = _safe_svd(small_matrix)
            u_matrix = (q_b @ u_small).float().cpu().contiguous()
        singular_values = singular_values.float().cpu().contiguous()
        vh_matrix = vh_matrix.float().cpu().contiguous()
        svd_seconds += time.perf_counter() - svd_start

        layer_count += 1
        direction_count += int(singular_values.numel())
        full_lora_bytes = _tensor_bytes(a_matrix) + _tensor_bytes(b_matrix)
        full_local_lora_bytes_total += int(full_lora_bytes)

        layers[b_key] = {
            "layer_name": str(layer_spec["layer_name"]),
            "a_key": a_key,
            "b_key": b_key,
            "a_shape": list(a_matrix.shape),
            "b_shape": list(b_matrix.shape),
            "effective_shape": [int(b_matrix.shape[0]), int(a_matrix.shape[1])],
            "dtype": str(param_lookup[a_key].detach().dtype),
            "scaling": float(layer_spec["scaling"]),
            "lora_rank": int(layer_spec["lora_rank"]),
            "full_lora_bytes": int(full_lora_bytes),
            "sigma": singular_values,
            "u": u_matrix,
            "vh": vh_matrix,
        }

    if not layers:
        raise ValueError(f"FedReCall local pack found no paired LoRA A/B tensors for client={client_id}, epoch={epoch}")

    probe_meta = {
        "probe_loss": 0.0,
        "probe_batch_size": 0,
        "probe_batch_build_seconds": 0.0,
        "probe_batch_move_seconds": 0.0,
        "probe_forward_backward_seconds": 0.0,
        "probe_grad_extract_seconds": 0.0,
        "probe_total_seconds": 0.0,
        "proxy_enabled": False,
        "proxy_requested": bool(compute_proxy),
    }
    return {
        "client_id": int(client_id),
        "round": int(epoch),
        "version": FEDRECALL_METHOD_VERSION,
        "effective_update_includes_active_cache": bool(include_active_cache and active_layers and abs(active_lambda) > FEDRECALL_EPS),
        "probe_meta": probe_meta,
        "full_local_lora_bytes_total": int(full_local_lora_bytes_total),
        "profiling": {
            "collect_total_seconds": float(time.perf_counter() - collect_start),
            "lora_copy_seconds": float(lora_copy_seconds),
            "qr_seconds": float(qr_seconds),
            "svd_seconds": float(svd_seconds),
            "layer_count": int(layer_count),
            "direction_count": int(direction_count),
        },
        "layers": layers,
    }


def save_local_pack(run_root: str | Path, client_id: int, epoch: int, pack_payload: Dict[str, object]) -> Path:
    pack_path = get_local_pack_path(run_root, client_id, epoch)
    _ensure_dir(pack_path.parent)
    torch.save(pack_payload, pack_path)
    return pack_path


def load_local_pack(run_root: str | Path, client_id: int, epoch: int) -> Dict[str, object]:
    pack_path = get_local_pack_path(run_root, client_id, epoch)
    if not pack_path.exists():
        raise FileNotFoundError(f"Missing FedReCall local pack: {pack_path}")
    payload = torch.load(pack_path, map_location="cpu")
    _cache_requires_upgrade(payload, "FedReCall local pack")
    return payload


def load_client_cache(run_root: str | Path, client_id: int) -> Optional[Dict[str, object]]:
    cache_path = get_client_cache_path(run_root, client_id)
    if not cache_path.exists():
        return None
    return torch.load(cache_path, map_location="cpu")


def save_client_cache(run_root: str | Path, client_id: int, cache_payload: Dict[str, object]) -> Path:
    cache_path = get_client_cache_path(run_root, client_id)
    _ensure_dir(cache_path.parent)
    torch.save(cache_payload, cache_path)
    return cache_path


def reconstruct_layer_correction(layer_cache: Dict[str, object]) -> torch.Tensor:
    if "delta" not in layer_cache or int(layer_cache["delta"].numel()) == 0:
        shape = tuple(int(v) for v in layer_cache.get("effective_shape", []))
        return torch.zeros(shape, dtype=torch.float32)
    delta = layer_cache["delta"].float().cpu()
    u_selected = layer_cache["u"].float().cpu()
    vh_selected = layer_cache["vh"].float().cpu()
    return (u_selected * delta.unsqueeze(0)) @ vh_selected


def reconstruct_layer_correction_raw(layer_cache: Dict[str, object]) -> torch.Tensor:
    if "delta" not in layer_cache or int(layer_cache["delta"].numel()) == 0:
        shape = tuple(int(v) for v in layer_cache.get("effective_shape", []))
        return torch.zeros(shape, dtype=torch.float32)
    scaling = float(layer_cache.get("scaling", 1.0))
    if abs(scaling) <= FEDRECALL_EPS:
        raise ValueError("FedReCall layer scaling is zero; cannot reconstruct raw correction.")
    delta = (layer_cache["delta"].float().cpu() / scaling).contiguous()
    u_selected = layer_cache["u"].float().cpu()
    vh_selected = layer_cache["vh"].float().cpu()
    return (u_selected * delta.unsqueeze(0)) @ vh_selected


def _find_module_by_name(model, module_name: str):
    module_lookup = dict(model.named_modules())
    if module_name not in module_lookup:
        raise KeyError(f"FedReCall bypass target module not found: {module_name}")
    return module_lookup[module_name]


def _make_bypass_forward_hook(
    *,
    u_selected: torch.Tensor,
    vh_selected: torch.Tensor,
    delta_effective: torch.Tensor,
    lambda_value: float,
):
    u_cpu = u_selected.detach().float().cpu().contiguous()
    vh_cpu = vh_selected.detach().float().cpu().contiguous()
    delta_cpu = delta_effective.detach().float().cpu().contiguous()
    lambda_float = float(lambda_value)
    cached: Dict[Tuple[torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def hook(module, inputs, output):
        if not inputs:
            return output
        hidden = inputs[0]
        if not torch.is_tensor(hidden):
            return output
        if isinstance(output, tuple):
            output_tensor = output[0]
            output_tail = output[1:]
        else:
            output_tensor = output
            output_tail = None
        if not torch.is_tensor(output_tensor):
            return output

        device = hidden.device
        compute_dtype = torch.float32 if hidden.dtype in {torch.float16, torch.bfloat16} else hidden.dtype
        cache_key = (device, compute_dtype)
        if cache_key not in cached:
            cached[cache_key] = (
                u_cpu.to(device=device, dtype=compute_dtype),
                vh_cpu.to(device=device, dtype=compute_dtype),
                delta_cpu.to(device=device, dtype=compute_dtype),
            )
        u_dev, vh_dev, delta_dev = cached[cache_key]
        hidden_compute = hidden.to(dtype=compute_dtype)
        projected = torch.matmul(hidden_compute, vh_dev.T)
        projected = projected * delta_dev
        correction = torch.matmul(projected, u_dev.T) * lambda_float
        correction = correction.to(dtype=output_tensor.dtype)
        updated_output = output_tensor + correction
        if output_tail is not None:
            return (updated_output, *output_tail)
        return updated_output

    return hook


def summarize_bypass_diagnostics(results: Sequence[Dict[str, object]]) -> Dict[str, object]:
    client_count = int(len(results))
    enabled_results = [result for result in results if bool(result.get("enabled"))]
    gate_evaluated = [result.get("gate", {}) for result in results if bool(result.get("gate", {}).get("evaluated"))]
    gate_passed = [gate for gate in gate_evaluated if bool(gate.get("passed"))]
    layer_rows: List[Dict[str, object]] = []
    for result in enabled_results:
        layer_rows.extend(result.get("layer_diagnostics", []))

    def _mean(values: Sequence[float]) -> float:
        return float(sum(values) / len(values)) if values else 0.0

    return {
        "client_count": client_count,
        "enabled_client_count": int(len(enabled_results)),
        "enabled_layer_count": int(len(layer_rows)),
        "selected_direction_count_total": int(sum(int(row.get("selected_direction_count", 0)) for row in layer_rows)),
        "gate_client_count": int(len(gate_evaluated)),
        "gate_pass_count": int(len(gate_passed)),
        "gate_pass_rate": float(len(gate_passed) / len(gate_evaluated)) if gate_evaluated else 0.0,
        "gate_loss_global_mean": _mean([float(gate.get("loss_global", 0.0)) for gate in gate_evaluated]),
        "gate_loss_bypass_mean": _mean([float(gate.get("loss_bypass", 0.0)) for gate in gate_evaluated]),
        "gate_loss_delta_mean": _mean([float(gate.get("loss_delta", 0.0)) for gate in gate_evaluated]),
        "gate_forward_seconds_total": float(sum(float(gate.get("seconds", 0.0)) for gate in gate_evaluated)),
        "lambda_effective_mean": _mean([float(row.get("lambda_effective", 0.0)) for row in layer_rows]),
        "raw_cache_norm_ratio_mean": _mean([float(row.get("raw_cache_norm_ratio", 0.0)) for row in layer_rows]),
        "bypass_norm_ratio_mean": _mean([float(row.get("bypass_norm_ratio", 0.0)) for row in layer_rows]),
        "clean_lora_effective_norm_mean": _mean([float(row.get("clean_lora_effective_norm", 0.0)) for row in layer_rows]),
    }


def register_fedrecall_bypass_hooks(
    model,
    cache_payload: Optional[Dict[str, object]],
    *,
    enabled: bool,
    gate_result: Optional[Dict[str, object]] = None,
    eta_value: Optional[float] = None,
    reference_effective_norms: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    result = empty_bypass_result()
    if gate_result:
        result["gate"] = dict(gate_result)
    if not enabled or not cache_payload or not cache_payload.get("layers"):
        return result

    _cache_requires_upgrade(cache_payload, "FedReCall cache")
    eta_next = float(cache_payload.get("eta_next", -1.0)) if eta_value is None else float(eta_value)
    lambda_value = float(cache_payload.get("lambda_next", 0.0))
    use_eta = eta_next > FEDRECALL_EPS
    if not use_eta and abs(lambda_value) <= FEDRECALL_EPS:
        return result
    if reference_effective_norms is not None:
        for b_key in cache_payload["layers"]:
            reference_norm = float(reference_effective_norms[b_key])
            if not math.isfinite(reference_norm) or reference_norm < 0.0:
                raise ValueError(f"Invalid FedReCall reference norm for {b_key}: {reference_norm}")

    handles = []
    layer_diagnostics: List[Dict[str, object]] = []
    param_lookup = dict(model.named_parameters())
    for b_key, layer_cache in cache_payload["layers"].items():
        delta = layer_cache["delta"].float().cpu()
        if delta.numel() <= 0:
            continue
        a_key = str(layer_cache["a_key"])
        scaling = float(layer_cache.get("scaling", 1.0))
        c_norm = float(delta.norm().item())
        sba_norm = 0.0
        if a_key in param_lookup and b_key in param_lookup:
            sba_norm = _lora_effective_fro_norm(
                b_matrix=param_lookup[b_key].detach(),
                a_matrix=param_lookup[a_key].detach(),
                scaling=scaling,
            )
        elif use_eta:
            raise KeyError(f"FedReCall eta bypass missing paired LoRA params: a_key={a_key}, b_key={b_key}")

        reference_norm = sba_norm
        if reference_effective_norms is not None:
            reference_norm = float(reference_effective_norms[b_key])

        lambda_effective = float(lambda_value)
        if use_eta:
            lambda_effective = float(eta_next * reference_norm / (c_norm + FEDRECALL_EPS))
        layer_cache["lambda_effective"] = float(lambda_effective)
        layer_cache["eta_next"] = float(eta_next) if use_eta else -1.0
        layer_cache["raw_cache_norm"] = float(c_norm)
        layer_cache["clean_lora_effective_norm"] = float(sba_norm)
        layer_cache["reference_effective_norm"] = float(reference_norm)
        layer_cache["raw_cache_norm_ratio"] = float(c_norm / (reference_norm + FEDRECALL_EPS)) if reference_norm > 0.0 else 0.0
        layer_cache["bypass_norm_ratio"] = float((lambda_effective * c_norm) / (reference_norm + FEDRECALL_EPS)) if reference_norm > 0.0 else 0.0

        if abs(lambda_effective) <= FEDRECALL_EPS:
            continue
        module = _find_module_by_name(model, str(layer_cache["layer_name"]))
        hook = _make_bypass_forward_hook(
            u_selected=layer_cache["u"].float().cpu(),
            vh_selected=layer_cache["vh"].float().cpu(),
            delta_effective=delta,
            lambda_value=lambda_effective,
        )
        handles.append(module.register_forward_hook(hook))
        layer_diagnostics.append(
            {
                "client_id": int(cache_payload.get("client_id", -1)),
                "source_round": int(cache_payload.get("round", -1)),
                "layer_name": str(layer_cache["layer_name"]),
                "a_key": str(layer_cache["a_key"]),
                "b_key": str(b_key),
                "selected_direction_count": int(layer_cache.get("selected_direction_count", int(delta.numel()))),
                "lambda_next": float(lambda_value),
                "eta_next": float(eta_next) if use_eta else -1.0,
                "lambda_effective": float(lambda_effective),
                "raw_cache_norm": float(c_norm),
                "clean_lora_effective_norm": float(sba_norm),
                "reference_effective_norm": float(reference_norm),
                "raw_cache_norm_ratio": float(layer_cache["raw_cache_norm_ratio"]),
                "bypass_norm_ratio": float(layer_cache["bypass_norm_ratio"]),
                "correction_fro_sq": float(torch.sum(delta ** 2).item()),
            }
        )

    result.update(
        {
            "enabled": bool(layer_diagnostics),
            "applied": bool(layer_diagnostics),
            "handles": handles,
            "layer_diagnostics": layer_diagnostics,
            "summary": summarize_bypass_diagnostics([{"enabled": bool(layer_diagnostics), "layer_diagnostics": layer_diagnostics, "gate": result["gate"]}]),
        }
    )
    return result


def remove_fedrecall_bypass_hooks(bypass_result: Optional[Dict[str, object]]) -> None:
    if not bypass_result:
        return
    for handle in bypass_result.get("handles", []) or []:
        try:
            handle.remove()
        except Exception:
            pass
    bypass_result["handles"] = []


def evaluate_fedrecall_bypass_gate(
    model,
    cache_payload: Optional[Dict[str, object]],
    batch: Optional[Dict[str, torch.Tensor]],
    *,
    eta_value: Optional[float] = None,
    reference_effective_norms: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    gate = {
        "evaluated": False,
        "passed": False,
        "loss_global": 0.0,
        "loss_bypass": 0.0,
        "loss_delta": 0.0,
        "seconds": 0.0,
    }
    if not cache_payload or not cache_payload.get("layers") or not batch:
        return gate
    _cache_requires_upgrade(cache_payload, "FedReCall cache")
    eta_next = float(cache_payload.get("eta_next", -1.0)) if eta_value is None else float(eta_value)
    if eta_next <= FEDRECALL_EPS and abs(float(cache_payload.get("lambda_next", 0.0))) <= FEDRECALL_EPS:
        return gate

    was_training = bool(model.training)
    gate_start = time.perf_counter()
    model.eval()
    with torch.no_grad():
        global_outputs = model(**batch)
        global_loss = global_outputs["loss"] if isinstance(global_outputs, dict) else global_outputs[0]
    temp_result = register_fedrecall_bypass_hooks(
        model, cache_payload, enabled=True, gate_result=gate, eta_value=eta_value,
        reference_effective_norms=reference_effective_norms,
    )
    try:
        with torch.no_grad():
            bypass_outputs = model(**batch)
            bypass_loss = bypass_outputs["loss"] if isinstance(bypass_outputs, dict) else bypass_outputs[0]
    finally:
        remove_fedrecall_bypass_hooks(temp_result)
        if was_training:
            model.train()
    loss_global = float(global_loss.detach().float().item())
    loss_bypass = float(bypass_loss.detach().float().item())
    gate.update(
        {
            "evaluated": True,
            "passed": bool(loss_bypass < loss_global),
            "loss_global": loss_global,
            "loss_bypass": loss_bypass,
            "loss_delta": float(loss_bypass - loss_global),
            "seconds": float(time.perf_counter() - gate_start),
        }
    )
    return gate


def apply_cache_to_state_dict(
    base_state: Dict[str, torch.Tensor],
    cache_payload: Optional[Dict[str, object]],
) -> Dict[str, object]:
    updated_state, result = _apply_cache_to_cpu_state_dict(base_state=base_state, cache_payload=cache_payload)
    result["state_dict"] = updated_state
    return result


def apply_cached_correction_to_model(model, cache_payload: Optional[Dict[str, object]]) -> Dict[str, object]:
    result = {
        "applied": False,
        "layer_diagnostics": [],
        "summary": _summarize_layer_diagnostics([]),
    }
    if not cache_payload or not cache_payload.get("layers"):
        return result

    _cache_requires_upgrade(cache_payload, "FedReCall cache")
    lambda_value = float(cache_payload.get("lambda_next", 0.0))
    if abs(lambda_value) <= FEDRECALL_EPS:
        return result

    param_lookup = dict(model.named_parameters())
    layer_diagnostics: List[Dict[str, object]] = []
    with torch.no_grad():
        for b_key, layer_cache in cache_payload["layers"].items():
            a_key = str(layer_cache["a_key"])
            if a_key not in param_lookup or b_key not in param_lookup:
                raise KeyError(f"FedReCall cache layer is missing from model: a_key={a_key}, b_key={b_key}")
            b_param = param_lookup[b_key]
            a_param = param_lookup[a_key]
            b_new, a_new, diagnostics = _factorize_target_raw_update(
                b_matrix=b_param.detach().float().cpu(),
                a_matrix=a_param.detach().float().cpu(),
                u_selected=layer_cache["u"].float().cpu(),
                vh_selected=layer_cache["vh"].float().cpu(),
                delta_effective=layer_cache["delta"].float().cpu(),
                scaling=float(layer_cache["scaling"]),
                lambda_value=float(lambda_value),
                target_rank=int(layer_cache["lora_rank"]),
            )
            b_param.copy_(b_new.to(device=b_param.device, dtype=b_param.dtype))
            a_param.copy_(a_new.to(device=a_param.device, dtype=a_param.dtype))
            layer_diagnostics.append(
                {
                    "client_id": int(cache_payload.get("client_id", -1)),
                    "source_round": int(cache_payload.get("round", -1)),
                    "layer_name": str(layer_cache["layer_name"]),
                    "a_key": a_key,
                    "b_key": str(b_key),
                    "selected_direction_count": int(layer_cache.get("selected_direction_count", int(layer_cache["delta"].numel()))),
                    "lambda_next": float(lambda_value),
                    **diagnostics,
                }
            )

    return {
        "applied": bool(layer_diagnostics),
        "layer_diagnostics": layer_diagnostics,
        "summary": _summarize_layer_diagnostics(layer_diagnostics),
    }


def _cache_bytes(layer_payloads: Dict[str, Dict[str, object]]) -> int:
    total = 0
    for layer_payload in layer_payloads.values():
        total += _tensor_bytes(layer_payload["delta"].cpu())
        total += _tensor_bytes(layer_payload["u"].cpu())
        total += _tensor_bytes(layer_payload["vh"].cpu())
    return int(total)


def select_round_caches(
    *,
    epoch: int,
    selected_client_ids: Sequence[int],
    global_postagg_state: Dict[str, torch.Tensor],
    local_packs: Dict[int, Dict[str, object]],
    previous_caches: Dict[int, Optional[Dict[str, object]]],
    client_weights: Dict[int, float],
    rho_max: float,
    lambda_inject: float,
    eta_inject: float,
    selector: str,
    seed: int,
    pre_local_eval_mean: float,
    post_local_eval_mean: float,
    pack_overhead_seconds: float,
    tail_start_quantile: float = 0.0,
    ablation_mode: str = "none",
) -> Tuple[Dict[int, Dict[str, object]], List[Dict[str, object]], Dict[str, object]]:
    """FedReCall cache selection with ablation support.

    ablation_mode: 'none' (default), 'no_delta', 'cache_only', 'head_middle', 'clean_cache'
    - none: standard behavior
    - no_delta (full delta removal): drop the delta_i > 0 selection gate
      (use ALL tail directions with sigma_i >= tau_l) AND replace delta_i with
      constant 1 in the C construction. After this, delta does not appear in any
      algebraic role; bypass = (eta * ||sBA||_F / sqrt(K_tail)) * sum(u_i v_i^T).
    - cache_only: build cache but skip bypass registration (handled in main.py)
    - head_middle: invert tail predicate (select q_i < q_tail instead of >= q_tail)
    - clean_cache: build pack from clean LoRA only (handled in collect_local_pack)
    """
    del previous_caches, client_weights
    selector = _normalize_selector_name(selector)
    use_tail_restriction = selector == "tail_restricted_fragility" or tail_start_quantile > 0.0
    effective_tail_quantile = float(tail_start_quantile) if tail_start_quantile > 0.0 else 0.0
    if selector == "tail_restricted_fragility" and effective_tail_quantile <= 0.0:
        effective_tail_quantile = 0.6
    selection_start = time.perf_counter()
    csv_rows: List[Dict[str, object]] = []
    selected_caches: Dict[int, Dict[str, object]] = {}
    num_selected_per_client: Dict[str, int] = {}
    num_selected_per_layer_counter: Counter = Counter()
    cache_ratio_values: List[float] = []
    cache_bytes_total = 0
    eligibility_violation_count = 0
    budget_violation_count = 0
    nan_count = 0
    correction_energy_total = 0.0
    selected_direction_total = 0
    selected_tail_floor_total = 0
    eligible_direction_total = 0
    tail_pool_direction_total = 0
    budget_fallback_client_count = 0
    metric_eval_seconds = 0.0
    scoring_seconds = 0.0
    final_select_seconds = 0.0
    cache_materialize_seconds = 0.0
    row_finalize_seconds = 0.0
    client_count = 0
    layer_count = 0
    direction_count = 0

    for client_id in sorted(int(value) for value in selected_client_ids):
        client_count += 1
        pack = local_packs[int(client_id)]
        _cache_requires_upgrade(pack, "FedReCall local pack")
        lambda_next = float(lambda_inject)
        eta_next = float(eta_inject)
        client_rho_max = float(rho_max)

        client_energy = 0.0
        for layer_pack in pack["layers"].values():
            sigma = layer_pack["sigma"].float().cpu()
            client_energy += float(torch.sum(sigma ** 2).item())
        energy_denom = client_energy + FEDRECALL_EPS

        client_candidates: List[Dict[str, object]] = []
        client_row_refs: Dict[Tuple[str, int], Dict[str, object]] = {}
        client_selected_layer_payloads: Dict[str, Dict[str, object]] = {}
        client_energy_used = 0.0

        for b_key, layer_pack in pack["layers"].items():
            layer_count += 1
            a_key = str(layer_pack["a_key"])
            if a_key not in global_postagg_state or b_key not in global_postagg_state:
                raise KeyError(f"Global post-aggregation state is missing paired LoRA params: a_key={a_key}, b_key={b_key}")

            global_a = global_postagg_state[a_key].detach().float().cpu()
            global_b = global_postagg_state[b_key].detach().float().cpu()
            sigma = layer_pack["sigma"].float().cpu()
            u_matrix = layer_pack["u"].float().cpu()
            vh_matrix = layer_pack["vh"].float().cpu()
            scaling = float(layer_pack["scaling"])
            layer_name = str(layer_pack["layer_name"])
            sigma_max_layer = float(sigma[0].item()) if sigma.numel() > 0 else 0.0
            tau_l = max(FEDRECALL_EPS, FEDRECALL_SIGMA_FLOOR_RATIO * sigma_max_layer)
            raw_entries: List[Dict[str, object]] = []

            metric_eval_start = time.perf_counter()
            for direction_index in range(int(sigma.numel())):
                direction_count += 1
                sigma_i = float(sigma[direction_index].item())
                u_vec = u_matrix[:, direction_index]
                vh_vec = vh_matrix[direction_index, :]
                alpha = float(scaling * torch.dot(u_vec, global_b @ (global_a @ vh_vec)).item())
                alpha_pos = max(alpha, 0.0)
                retain_pos = float(alpha_pos / (sigma_i + FEDRECALL_EPS))
                delta_dil = max(0.0, sigma_i - alpha_pos)
                f_fragility = float(delta_dil / max(sigma_i, tau_l))
                g_dil = float((delta_dil * delta_dil) / energy_denom)

                total_directions = int(sigma.numel())
                quantile_i = float(direction_index) / float(total_directions) if total_directions > 0 else 0.0

                # Filter order (so ablation hooks compose correctly):
                #   1. sigma floor (numerical stability, always applies)
                #   2. tail restriction / head_middle inversion
                #   3. delta>0 selection gate (skipped in no_delta)
                if sigma_i < tau_l:
                    eligible = False
                    reason_excluded = "below_sigma_floor"
                elif use_tail_restriction and quantile_i < effective_tail_quantile:
                    # head_middle ablation: invert -> select head/middle
                    if ablation_mode == "head_middle":
                        if delta_dil <= 0.0:
                            eligible = False
                            reason_excluded = "zero_dilution_gap"
                        else:
                            eligible = True
                            reason_excluded = ""
                    else:
                        eligible = False
                        reason_excluded = "outside_tail_pool"
                elif use_tail_restriction and quantile_i >= effective_tail_quantile:
                    # In tail pool. head_middle excludes here; standard / no_delta admit.
                    if ablation_mode == "head_middle":
                        eligible = False
                        reason_excluded = "outside_head_middle_pool"
                    elif ablation_mode == "no_delta":
                        # no_delta: drop delta>0 gate inside the tail pool
                        eligible = True
                        reason_excluded = ""
                    elif delta_dil <= 0.0:
                        eligible = False
                        reason_excluded = "zero_dilution_gap"
                    else:
                        eligible = True
                        reason_excluded = ""
                else:
                    # No tail restriction in effect
                    if ablation_mode == "no_delta":
                        eligible = True
                        reason_excluded = ""
                    elif delta_dil <= 0.0:
                        eligible = False
                        reason_excluded = "zero_dilution_gap"
                    else:
                        eligible = True
                        reason_excluded = ""

                if (not use_tail_restriction) or quantile_i >= effective_tail_quantile:
                    tail_pool_direction_total += 1

                raw_entries.append(
                    {
                        "round": int(epoch),
                        "client_id": int(client_id),
                        "layer_name": layer_name,
                        "a_key": a_key,
                        "b_key": b_key,
                        "direction_index": int(direction_index),
                        "quantile": quantile_i,
                        "sigma": sigma_i,
                        "alpha": alpha,
                        "alpha_pos": alpha_pos,
                        "retain_pos": retain_pos,
                        "delta_dil": delta_dil,
                        "tau_l": float(tau_l),
                        "f_fragility": f_fragility,
                        "g_dil": g_dil,
                        "fragility_score": f_fragility,
                        "eligible": bool(eligible),
                        "selected": False,
                        "reason_excluded": reason_excluded,
                    }
                )
                if not all(math.isfinite(value) for value in [sigma_i, alpha, alpha_pos, retain_pos, delta_dil, f_fragility, g_dil]):
                    nan_count += 1
            metric_eval_seconds += time.perf_counter() - metric_eval_start

            scoring_start = time.perf_counter()
            if selector == "random":
                for entry in raw_entries:
                    entry["fragility_score"] = 0.0
            eligible_entries = [entry for entry in raw_entries if entry["eligible"]]
            eligible_direction_total += len(eligible_entries)
            client_candidates.extend(eligible_entries)
            for entry in raw_entries:
                client_row_refs[(entry["b_key"], int(entry["direction_index"]))] = entry
            scoring_seconds += time.perf_counter() - scoring_start

        selected_entries: List[Dict[str, object]] = []
        final_select_start = time.perf_counter()
        eligible_energy_total = float(sum(float(candidate["g_dil"]) for candidate in client_candidates))
        if eligible_energy_total <= client_rho_max + FEDRECALL_EPS:
            selected_entries = list(client_candidates)
            client_energy_used = eligible_energy_total
            for candidate in selected_entries:
                candidate["selected"] = True
        else:
            budget_fallback_client_count += 1
            if selector == "random":
                rng = random.Random(seed + epoch * 200003 + client_id * 2009)
                ordered_candidates = client_candidates.copy()
                rng.shuffle(ordered_candidates)
            else:
                ordered_candidates = sorted(
                    client_candidates,
                    key=lambda item: (float(item["fragility_score"]), float(item["delta_dil"])),
                    reverse=True,
                )
            for candidate in ordered_candidates:
                if client_energy_used + float(candidate["g_dil"]) > client_rho_max + FEDRECALL_EPS:
                    break
                candidate["selected"] = True
                selected_entries.append(candidate)
                client_energy_used += float(candidate["g_dil"])
        final_select_seconds += time.perf_counter() - final_select_start

        selected_by_layer: Dict[str, List[Dict[str, object]]] = {}
        for entry in selected_entries:
            selected_by_layer.setdefault(str(entry["b_key"]), []).append(entry)

        cache_materialize_start = time.perf_counter()
        for b_key, selected_layer_entries in selected_by_layer.items():
            layer_pack = pack["layers"][b_key]
            selected_indices = sorted(int(entry["direction_index"]) for entry in selected_layer_entries)
            delta = torch.tensor([client_row_refs[(b_key, index)]["delta_dil"] for index in selected_indices], dtype=torch.float32)

            # no_delta ablation: replace delta_i with constant 1 — delta no longer
            # influences amplitude. After eta calibration, lambda*C = (eta*||sBA||/sqrt(K)) * sum(u_i v_i^T).
            if ablation_mode == "no_delta" and delta.numel() > 0:
                delta = torch.ones_like(delta)

            u_selected = layer_pack["u"][:, selected_indices].float().cpu().contiguous()
            vh_selected = layer_pack["vh"][selected_indices, :].float().cpu().contiguous()
            client_selected_layer_payloads[b_key] = {
                "layer_name": str(layer_pack["layer_name"]),
                "a_key": str(layer_pack["a_key"]),
                "b_key": str(layer_pack["b_key"]),
                "a_shape": list(layer_pack["a_shape"]),
                "b_shape": list(layer_pack["b_shape"]),
                "effective_shape": list(layer_pack["effective_shape"]),
                "scaling": float(layer_pack["scaling"]),
                "lora_rank": int(layer_pack["lora_rank"]),
                "selected_indices": selected_indices,
                "selected_direction_count": int(len(selected_indices)),
                "delta": delta,
                "u": u_selected,
                "vh": vh_selected,
                "full_lora_bytes": int(layer_pack["full_lora_bytes"]),
            }
            num_selected_per_layer_counter[str(layer_pack["layer_name"])] += len(selected_indices)
        cache_materialize_seconds += time.perf_counter() - cache_materialize_start

        client_cache = {
            "client_id": int(client_id),
            "round": int(epoch),
            "selector": selector,
            "version": FEDRECALL_METHOD_VERSION,
            "ablation_mode": str(ablation_mode),
            "lambda_next": float(lambda_next),
            "eta_next": float(eta_next),
            "rho_max": float(client_rho_max),
            "client_energy": float(client_energy),
            "selected_direction_count_total": int(sum(int(layer["selected_direction_count"]) for layer in client_selected_layer_payloads.values())),
            "full_local_lora_bytes_total": int(pack["full_local_lora_bytes_total"]),
            "layers": client_selected_layer_payloads,
        }
        selected_caches[int(client_id)] = client_cache
        num_selected_per_client[str(client_id)] = int(client_cache["selected_direction_count_total"])
        client_cache_bytes = _cache_bytes(client_selected_layer_payloads)
        cache_bytes_total += client_cache_bytes
        if int(pack["full_local_lora_bytes_total"]) > 0:
            cache_ratio_values.append(float(client_cache_bytes / int(pack["full_local_lora_bytes_total"])))

        if client_energy_used > client_rho_max + FEDRECALL_EPS:
            budget_violation_count += 1

        row_finalize_start = time.perf_counter()
        for row in client_row_refs.values():
            row["selected"] = bool(row["selected"])
            if row["selected"]:
                if not bool(row["eligible"]):
                    eligibility_violation_count += 1
                correction_energy_total += float(row["g_dil"])
                selected_direction_total += 1
                if (not use_tail_restriction) or float(row["quantile"]) >= effective_tail_quantile:
                    selected_tail_floor_total += 1
            if not row["reason_excluded"] and not row["selected"]:
                row["reason_excluded"] = "not_selected"
            csv_rows.append(
                {
                    "round": int(row["round"]),
                    "client_id": int(row["client_id"]),
                    "layer_name": str(row["layer_name"]),
                    "direction_index": int(row["direction_index"]),
                    "quantile": float(row["quantile"]),
                    "sigma": float(row["sigma"]),
                    "alpha": float(row["alpha"]),
                    "alpha_pos": float(row["alpha_pos"]),
                    "retain_pos": float(row["retain_pos"]),
                    "delta_dil": float(row["delta_dil"]),
                    "tau_l": float(row["tau_l"]),
                    "f_fragility": float(row["f_fragility"]),
                    "g_dil": float(row["g_dil"]),
                    "fragility_score": float(row["fragility_score"]),
                    "eligible": int(bool(row["eligible"])),
                    "selected": int(bool(row["selected"])),
                    "reason_excluded": str(row["reason_excluded"]),
                }
            )
        row_finalize_seconds += time.perf_counter() - row_finalize_start

    selection_seconds = time.perf_counter() - selection_start
    round_summary = {
        "round": int(epoch),
        "version": FEDRECALL_METHOD_VERSION,
        "ablation_mode": str(ablation_mode),
        "selector": selector,
        "tail_start_quantile": float(effective_tail_quantile),
        "num_selected_total": int(sum(num_selected_per_client.values())),
        "num_selected_per_client": {key: int(value) for key, value in num_selected_per_client.items()},
        "num_selected_per_layer": {key: int(value) for key, value in dict(num_selected_per_layer_counter).items()},
        "correction_energy_total": float(correction_energy_total),
        "budget_utilization": float(correction_energy_total / (float(rho_max) * max(1, client_count))),
        "selected_tail_floor_share": float(selected_tail_floor_total / selected_direction_total) if selected_direction_total > 0 else 0.0,
        "eligible_direction_total": int(eligible_direction_total),
        "tail_pool_direction_total": int(tail_pool_direction_total),
        "selected_fraction_of_all_directions": float(selected_direction_total / direction_count) if direction_count > 0 else 0.0,
        "selected_fraction_of_tail_pool": float(selected_direction_total / tail_pool_direction_total) if tail_pool_direction_total > 0 else 0.0,
        "budget_fallback_client_count": int(budget_fallback_client_count),
        "cache_bytes_total": int(cache_bytes_total),
        "cache_to_full_lora_ratio_mean": float(sum(cache_ratio_values) / len(cache_ratio_values)) if cache_ratio_values else 0.0,
        "pre_local_eval_mean": float(pre_local_eval_mean),
        "post_local_eval_mean": float(post_local_eval_mean),
        "pack_overhead_seconds": float(pack_overhead_seconds),
        "selection_seconds": float(selection_seconds),
        "feddgc_overhead_seconds": float(pack_overhead_seconds + selection_seconds),
        "eligibility_violation_count": int(eligibility_violation_count),
        "budget_violation_count": int(budget_violation_count),
        "nan_count": int(nan_count),
        "profiling": {
            "client_count": int(client_count),
            "layer_count": int(layer_count),
            "direction_count": int(direction_count),
            "metric_eval_seconds": float(metric_eval_seconds),
            "scoring_seconds": float(scoring_seconds),
            "final_select_seconds": float(final_select_seconds),
            "cache_materialize_seconds": float(cache_materialize_seconds),
            "row_finalize_seconds": float(row_finalize_seconds),
            "selection_total_seconds": float(selection_seconds),
        },
    }
    return selected_caches, csv_rows, round_summary


def write_selection_metrics_csv(run_root: str | Path, epoch: int, rows: Sequence[Dict[str, object]]) -> Path:
    csv_path = get_round_metrics_path(run_root, epoch)
    _ensure_dir(csv_path.parent)
    fieldnames = [
        "round",
        "client_id",
        "layer_name",
        "direction_index",
        "quantile",
        "sigma",
        "alpha",
        "alpha_lora",
        "alpha_residual",
        "alpha_pos",
        "retain_pos",
        "delta_dil",
        "tau_l",
        "f_fragility",
        "g_dil",
        "fragility_score",
        "eligible",
        "selected",
        "reason_excluded",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return csv_path


def write_round_summary(run_root: str | Path, epoch: int, round_summary: Dict[str, object]) -> Path:
    json_path = get_round_summary_path(run_root, epoch)
    _write_json(json_path, round_summary)
    return json_path


def update_run_summary(
    run_root: str | Path,
    *,
    args,
    round_summary: Dict[str, object],
) -> Path:
    summary_path = get_run_summary_path(run_root)
    if summary_path.exists():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "baseline": args.baseline,
            "version": FEDRECALL_METHOD_VERSION,
            "selector": _normalize_selector_name(getattr(args, "fedrecall_selector", "fragility")),
            "seed": int(args.seed),
            "client_selection_seed": int(args.client_selection_seed if args.client_selection_seed is not None else args.seed),
            "fixed_client_ids": list(args.fixed_client_ids or []),
            "round_summaries": [],
        }

    round_summaries = [entry for entry in payload.get("round_summaries", []) if int(entry.get("round", -1)) != int(round_summary["round"])]
    round_summaries.append(round_summary)
    round_summaries = sorted(round_summaries, key=lambda item: int(item["round"]))
    payload["round_summaries"] = round_summaries
    _write_json(summary_path, payload)
    return summary_path
