"""FedReCall integration for FedSA-LoRA using the shared-A retention gap.

After aggregating A, decompose A_local - A_global and select its tail.
At the next participation, lift the cached correction through private B,
calibrate its norm against current BA, and gate the frozen output bypass.
"""
import logging
import os
import random
import torch
import torch.nn.functional as F
from typing import Dict, Optional

logger = logging.getLogger(__name__)

FEDSA_BA_PLUGIN_VERSION = 'fedsa_lora_ba_plugin_v3_deltaA'


def collect_local_directions_fedsa_ba(
    model,
    client_id: int,
    epoch: int,
    args,
) -> Dict:
    """Phase 1: cache A_local (trained) and B_local (private).

    NO SVD here. The dilution direction is ΔA = A_local - A_global, but A_global
    is only available after FedAvg. We snapshot A_local + B_local now, defer SVD
    to finalize_cache_fedsa_ba().
    """
    snapshot = {
        'client_id': client_id,
        'round': epoch,
        'layers': {},
    }

    for name, module in model.named_modules():
        if not hasattr(module, 'lora_B') or not hasattr(module, 'lora_A'):
            continue

        lora_a_dict = getattr(module, 'lora_A', None)
        lora_b_dict = getattr(module, 'lora_B', None)
        if lora_a_dict is None or lora_b_dict is None:
            continue

        adapter_names = sorted(set(lora_a_dict.keys()) & set(lora_b_dict.keys()))
        if not adapter_names:
            continue

        adapter_name = adapter_names[0]
        lora_b_module = lora_b_dict[adapter_name]
        lora_a_module = lora_a_dict[adapter_name]

        if not hasattr(lora_b_module, 'weight') or not hasattr(lora_a_module, 'weight'):
            continue

        A_local = lora_a_module.weight.detach().cpu().clone()
        B_local = lora_b_module.weight.detach().cpu().clone()

        scaling = module.scaling.get(adapter_name, 1.0) if isinstance(module.scaling, dict) else module.scaling

        snapshot['layers'][name] = {
            'adapter_name': adapter_name,
            'A_local': A_local,
            'B_local': B_local,
            'scaling': scaling,
        }

    logger.info(
        f"FedSA-BA(v3) directions snapshotted: {len(snapshot['layers'])} layers, "
        f"client {client_id}, round {epoch}"
    )

    return snapshot


def finalize_cache_fedsa_ba(
    local_dirs: Dict,
    global_lora_state: Dict,
    client_id: int,
    epoch: int,
    run_root: str,
    args,
) -> Dict:
    """Phase 2: SVD on ΔA = A_local - A_global, build dilution cache.

    For FedSA-LoRA, the true dilution (per-client) is:
        Dilution_k = B_k × (A_k - A_global) = B_k × ΔA

    We do SVD on ΔA directly (NOT on BA), select tail directions, and store
    the bypass building blocks. Because B_k is private, we also persist
    B_local in the cache so that at next round the bypass can be rebuilt as
        C = scaling * (B_local @ U_sel @ diag(δ) @ Vh_sel).
    """
    pack = {
        'client_id': client_id,
        'round': epoch,
        'selector': getattr(args, 'fedrecall_selector', 'tail_restricted_fragility'),
        'version': FEDSA_BA_PLUGIN_VERSION,
        'eta': getattr(args, 'fedrecall_eta', -1.0),
        'layers': {},
        'selected_direction_count_total': 0,
        'delta_norm_total': 0.0,
        'delta_A_norm_total': 0.0,
    }

    q = getattr(args, 'fedrecall_tail_start_quantile', 0.6)

    for name, layer_dirs in local_dirs['layers'].items():
        adapter_name = layer_dirs['adapter_name']
        A_local = layer_dirs['A_local'].float()  # (r, d_in)
        B_local = layer_dirs['B_local'].float()  # (d_out, r)
        scaling = layer_dirs['scaling']

        a_key = f"{name}.lora_A.{adapter_name}.weight"

        if a_key not in global_lora_state:
            logger.warning(f"Global A not found for {name}")
            continue

        A_global = global_lora_state[a_key].detach().float().cpu()  # (r, d_in)


        delta_A = A_local - A_global  # (r, d_in)

        # Quick check: if ΔA is essentially zero, skip
        delta_A_norm = float(delta_A.norm().item())
        if delta_A_norm < 1e-10:
            logger.debug(f"ΔA too small for {name}: {delta_A_norm}")
            continue

        try:
            # delta_A is (r, d_in) where r is small (typically 16/32) and d_in large.
            # Effective rank of ΔA is at most r, so do truncated SVD with q=r.
            r_dim = min(delta_A.shape[0], delta_A.shape[1])
            U_dA, S_dA, V_dA = torch.svd_lowrank(delta_A, q=r_dim, niter=2)
            # svd_lowrank returns V (not Vh). Reshape:
            # delta_A ≈ U_dA @ diag(S_dA) @ V_dA.T
            # so Vh_dA = V_dA.T  with shape (q, d_in)
            Vh_dA = V_dA.T  # (r, d_in)
        except RuntimeError as e:
            logger.warning(f"SVD on ΔA failed for {name}: {e}")
            continue

        # Select tail directions of ΔA
        tail_start_idx = int(q * len(S_dA))
        tail_indices = list(range(tail_start_idx, len(S_dA)))

        if not tail_indices:
            continue

        # δ for ΔA: use singular values of ΔA directly (the dilution magnitude
        # in each direction). No need to subtract α because ΔA already encodes
        # the deviation A_local - A_global; tail singular values are the per-
        # direction dilution magnitudes by construction.
        delta = S_dA[tail_indices].clone()  # (k,)

        delta_sum = float(delta.sum().item())
        if delta_sum < 1e-8:
            logger.debug(f"ΔA tail singular values too small for {name}: {delta_sum}")
            continue
        delta_norm = float(delta.norm().item())

        # Cache:
        #   U_sel: U_dA columns (r, k)  - left singular vectors of ΔA
        #   delta: tail singular values (k,)
        #   Vh_sel: Vh_dA rows (k, d_in) - right singular vectors of ΔA
        #   B_local: (d_out, r) - needed at bypass time to lift to output space
        # Bypass at next round (in output space):
        #   C = scaling * B_local @ U_sel @ diag(delta) @ Vh_sel  shape (d_out, d_in)
        pack['layers'][name] = {
            'layer_name': name,
            'adapter_name': adapter_name,
            'U_sel': U_dA[:, tail_indices].cpu().contiguous(),    # (r, k)
            'delta': delta.cpu().contiguous(),                     # (k,)
            'Vh_sel': Vh_dA[tail_indices, :].cpu().contiguous(),  # (k, d_in)
            'B_local': B_local.cpu().contiguous(),                 # (d_out, r) - private B
            'scaling': scaling,
            'selected_direction_count': len(tail_indices),
            'delta_sum': delta_sum,
            'delta_norm': delta_norm,
            'delta_mean': float(delta.mean().item()),
            'delta_max': float(delta.max().item()),
            'delta_A_norm': delta_A_norm,  # diagnostic: how much A drifted
            'a_shape': tuple(A_local.shape),
            'b_shape': tuple(B_local.shape),
        }
        pack['selected_direction_count_total'] += len(tail_indices)
        pack['delta_norm_total'] = float(
            (pack['delta_norm_total'] ** 2 + delta_norm ** 2) ** 0.5
        )
        pack['delta_A_norm_total'] = float(
            (pack['delta_A_norm_total'] ** 2 + delta_A_norm ** 2) ** 0.5
        )

    cache_dir = os.path.join(run_root, str(client_id))
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, 'fedrecall_fedsa_ba_cache_latest.pt')
    torch.save(pack, cache_path)

    logger.info(
        f"FedSA-BA(v3) cache finalized: {len(pack['layers'])} layers, "
        f"{pack['selected_direction_count_total']} total directions, "
        f"client {client_id}, round {epoch}"
    )

    return pack


def load_client_cache_fedsa_ba(run_root: str, client_id: int) -> Optional[Dict]:
    """Load FedSA-LoRA BA cache for a client."""
    cache_path = os.path.join(run_root, str(client_id), 'fedrecall_fedsa_ba_cache_latest.pt')
    if not os.path.exists(cache_path):
        logger.debug(f"No FedSA BA cache found for client {client_id}")
        return None
    try:
        cache = torch.load(cache_path, map_location='cpu')
        version = str(cache.get('version', ''))
        if version != FEDSA_BA_PLUGIN_VERSION:
            logger.warning(
                f"Ignoring incompatible FedSA BA cache for client {client_id}: "
                f"version={version!r}, expected={FEDSA_BA_PLUGIN_VERSION!r}"
            )
            return None
        logger.debug(
            f"Loaded FedSA BA cache for client {client_id}: "
            f"{len(cache.get('layers', {}))} layers"
        )
        return cache
    except Exception as e:
        logger.warning(f"Failed to load FedSA BA cache for client {client_id}: {e}")
        return None


def register_bypass_fedsa_ba(
    model,
    cache: Dict,
    eta: float,
    args,
) -> Dict:
    """Inject ΔA-based bypass at output level for FedSA-LoRA.

    Bypass construction:
        C_dA = U_sel @ diag(delta) @ Vh_sel              # (r, d_in) - tail of ΔA
        C    = B_local @ C_dA                            # (d_out, d_in) - lifted to output
    Forward hook adds scaling * (lambda_eff * C) to module output.

    The lambda_eff η-calibration scales bypass to ‖λC‖_F = η · ‖scaling·BA_current‖_F
    so that bypass strength is comparable to LoRA's own update. For FedSA the
    sensible reference is the *current* BA, computed from the model's live
    weights.
    """
    if not cache or 'layers' not in cache:
        return {'enabled': False, 'hooks': [], 'reason': 'no_cache'}

    hooks = []
    bypass_diagnostics = {}
    total_bypass_norm = 0.0
    total_ba_norm = 0.0
    total_scaled_bypass_norm = 0.0
    total_effective_ba_norm = 0.0

    for name, module in model.named_modules():
        if name not in cache['layers']:
            continue

        layer_cache = cache['layers'][name]
        adapter_name = layer_cache.get('adapter_name', 'default')

        lora_b_dict = getattr(module, 'lora_B', None)
        lora_a_dict = getattr(module, 'lora_A', None)
        if lora_b_dict is None or lora_a_dict is None:
            continue
        if adapter_name not in lora_b_dict or adapter_name not in lora_a_dict:
            continue

        lora_b_module = lora_b_dict[adapter_name]
        lora_a_module = lora_a_dict[adapter_name]
        device = lora_b_module.weight.device
        dtype = lora_b_module.weight.dtype

        # Build bypass on device
        U = layer_cache['U_sel'].to(device=device, dtype=torch.float32)        # (r, k)
        delta = layer_cache['delta'].to(device=device, dtype=torch.float32)    # (k,)
        Vh = layer_cache['Vh_sel'].to(device=device, dtype=torch.float32)      # (k, d_in)
        B_priv = layer_cache['B_local'].to(device=device, dtype=torch.float32) # (d_out, r)

        # C_dA = U @ diag(delta) @ Vh -> (r, d_in)
        C_dA = U @ torch.diag(delta) @ Vh
        # Lift to output space: C = B_priv @ C_dA -> (d_out, d_in)
        C = B_priv @ C_dA

        # η-calibration vs *current* BA in the live model
        with torch.no_grad():
            BA_now = lora_b_module.weight.detach().to(torch.float32) @ \
                     lora_a_module.weight.detach().to(torch.float32)
            BA_norm = float(torch.norm(BA_now, 'fro').item())
        C_norm = float(torch.norm(C, 'fro').item())

        if C_norm < 1e-8:
            logger.debug(f"Bypass norm too small for {name}: {C_norm}")
            continue

        if BA_norm < 1e-12:
            # Degenerate: BA is essentially zero (e.g. round 0), skip.
            continue

        lambda_eff = eta * BA_norm / C_norm
        C_scaled = (lambda_eff * C).to(dtype=dtype)
        scaling_f = float(layer_cache.get('scaling', 1.0))

        scaled_bypass_norm = float(torch.norm(C_scaled.to(torch.float32), 'fro').item()) * abs(scaling_f)
        effective_ba_norm = BA_norm * abs(scaling_f)

        bypass_diagnostics[name] = {
            'bypass_norm': C_norm,
            'ba_norm': BA_norm,
            'lambda_eff': lambda_eff,
            'scaled_bypass_norm': scaled_bypass_norm,
            'effective_ba_norm': effective_ba_norm,
            'bypass_norm_ratio': scaled_bypass_norm / (effective_ba_norm + 1e-12),
            'delta_sum': layer_cache['delta_sum'],
            'selected_count': layer_cache['selected_direction_count'],
            'delta_A_norm': layer_cache.get('delta_A_norm', 0.0),
        }
        total_bypass_norm += C_norm
        total_ba_norm += BA_norm
        total_scaled_bypass_norm += scaled_bypass_norm
        total_effective_ba_norm += effective_ba_norm

        # Forward hook: add scaling * C_scaled @ x to output
        def make_hook(C_bypass, scaling):
            def hook(module, input, output):
                x_in = input[0]
                # x_in is (batch, seq, d_in). We need x_in @ C_bypass.T -> (batch, seq, d_out)
                output_bypass = F.linear(x_in, C_bypass)
                return output + output_bypass * scaling
            return hook

        handle = module.register_forward_hook(make_hook(C_scaled, scaling_f))
        hooks.append(handle)

    logger.info(
        f"FedSA-BA(v3) bypass registered: {len(hooks)} hooks, "
        f"total bypass norm: {total_bypass_norm:.4f}, "
        f"total BA norm: {total_ba_norm:.4f}"
    )

    return {
        'enabled': True,
        'hooks': hooks,
        'diagnostics': bypass_diagnostics,
        'num_layers': len(hooks),
        'total_bypass_norm': total_bypass_norm,
        'total_ba_norm': total_ba_norm,
        'total_scaled_bypass_norm': total_scaled_bypass_norm,
        'total_effective_ba_norm': total_effective_ba_norm,
        'raw_cache_norm_ratio': total_bypass_norm / (total_ba_norm + 1e-12),
        'bypass_norm_ratio': total_scaled_bypass_norm / (total_effective_ba_norm + 1e-12),
    }


def remove_bypass_hooks(bypass_ctx: Dict):
    """Remove all bypass hooks."""
    if not bypass_ctx or not bypass_ctx.get('enabled'):
        return
    for handle in bypass_ctx.get('hooks', []):
        handle.remove()
    logger.debug(f"Removed {len(bypass_ctx.get('hooks', []))} bypass hooks")


def evaluate_gate_fedsa_ba(
    model,
    cache: Dict,
    tokenizer,
    client,
    eta: float,
    args,
) -> Dict:
    """Evaluate whether to inject bypass."""
    if not cache:
        return {'evaluated': False, 'passed': False, 'reason': 'no_cache'}

    if not bool(getattr(args, 'fedrecall_gate_enabled', True)):
        return {'evaluated': False, 'passed': True, 'reason': 'gate_disabled'}

    gate_batch_size = getattr(args, 'fedrecall_gate_batch_size', 0)
    if gate_batch_size <= 0:
        gate_batch_size = getattr(args, 'local_micro_batch_size', 2)

    batch = _build_gate_batch(client, tokenizer, gate_batch_size)
    if batch is None:
        return {'evaluated': False, 'passed': True, 'reason': 'no_batch'}

    model.eval()
    device = next(model.parameters()).device
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    with torch.no_grad():
        try:
            outputs_global = model(**batch)
            loss_global = outputs_global.loss.item()
        except Exception as e:
            logger.warning(f"Failed to compute loss_global: {e}")
            return {'evaluated': False, 'passed': True, 'reason': 'eval_error'}

    bypass_ctx = register_bypass_fedsa_ba(model, cache, eta, args)

    with torch.no_grad():
        try:
            outputs_bypass = model(**batch)
            loss_bypass = outputs_bypass.loss.item()
        except Exception as e:
            logger.warning(f"Failed to compute loss_bypass: {e}")
            remove_bypass_hooks(bypass_ctx)
            return {'evaluated': False, 'passed': True, 'reason': 'eval_error'}

    remove_bypass_hooks(bypass_ctx)

    passed = loss_bypass < loss_global

    logger.info(
        f"Gate evaluation (FedSA-BA v3): loss_global={loss_global:.4f}, "
        f"loss_bypass={loss_bypass:.4f}, "
        f"delta={loss_global - loss_bypass:.4f}, "
        f"passed={passed}"
    )

    return {
        'evaluated': True,
        'passed': passed,
        'loss_global': loss_global,
        'loss_bypass': loss_bypass,
        'loss_delta': loss_global - loss_bypass,
        'num_layers': bypass_ctx.get('num_layers', 0),
    }


def _build_gate_batch(client, tokenizer, batch_size: int):
    """Build a small batch for gate evaluation."""
    try:
        if not hasattr(client, 'local_eval_dataset') or client.local_eval_dataset is None:
            logger.debug("Client has no local_eval_dataset")
            return None

        eval_data = client.local_eval_dataset
        if len(eval_data) == 0:
            logger.debug("Eval dataset is empty")
            return None

        indices = random.sample(range(len(eval_data)), min(batch_size, len(eval_data)))
        samples = [eval_data[i] for i in indices]

        if hasattr(client, 'build_data_collator'):
            collator = client.build_data_collator(tokenizer)
        else:
            from transformers import DataCollatorForSeq2Seq
            collator = DataCollatorForSeq2Seq(
                tokenizer,
                pad_to_multiple_of=8,
                return_tensors="pt",
                padding=True
            )
        batch = collator(samples)

        return batch
    except Exception as e:
        logger.warning(f"Failed to build gate batch: {e}")
        return None
