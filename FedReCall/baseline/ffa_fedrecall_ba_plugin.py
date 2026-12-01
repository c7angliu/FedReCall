import logging
import os
import random
import torch
import torch.nn.functional as F
from typing import Dict, Optional

logger = logging.getLogger(__name__)


def collect_local_directions_ffa_ba(
    model,
    client_id: int,
    epoch: int,
    args,
) -> Dict:
    """Phase 1: SVD on client's local BA. Returns directions only (no delta).

    Called during the client loop while the model has client's trained weights.
    Delta computation requires the post-aggregation global model
    and is done in finalize_cache_ffa_ba().
    """
    directions = {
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

        A = lora_a_module.weight.detach()
        B = lora_b_module.weight.detach()
        BA = B @ A

        try:
            r = min(B.shape[1], A.shape[0])
            U, S, V = torch.svd_lowrank(BA, q=r, niter=2)
            Vh = V.T
        except RuntimeError as e:
            logger.warning(f"SVD failed for {name}: {e}")
            continue

        scaling = module.scaling.get(adapter_name, 1.0) if isinstance(module.scaling, dict) else module.scaling

        directions['layers'][name] = {
            'adapter_name': adapter_name,
            'U': U.cpu(),
            'S': S.cpu(),
            'Vh': Vh.cpu(),
            'scaling': scaling,
            'ba_shape': tuple(BA.shape),
        }

    logger.info(
        f"FFA-BA directions collected: {len(directions['layers'])} layers, "
        f"client {client_id}, round {epoch}"
    )

    return directions


def finalize_cache_ffa_ba(
    local_dirs: Dict,
    global_lora_state: Dict,
    client_id: int,
    epoch: int,
    run_root: str,
    args,
) -> Dict:
    """Phase 2: Compute observed α using post-aggregation global model, then δ.

    Must be called AFTER FedAvg. Uses actual global B and A to compute:
        α_i = u_i^T (B_glob @ A_glob) v_i  (observed global retention, METHOD §4)
        δ_i = max(0, σ_i - max(α_i, 0))    (dilution gap)
    """
    pack = {
        'client_id': client_id,
        'round': epoch,
        'selector': getattr(args, 'fedrecall_selector', 'tail_restricted_fragility'),
        'version': 'ffa_lora_ba_plugin_v2',
        'eta': getattr(args, 'fedrecall_eta', -1.0),
        'layers': {},
        'selected_direction_count_total': 0,
    }

    q = getattr(args, 'fedrecall_tail_start_quantile', 0.6)

    for name, layer_dirs in local_dirs['layers'].items():
        adapter_name = layer_dirs['adapter_name']
        U = layer_dirs['U']
        S = layer_dirs['S']
        Vh = layer_dirs['Vh']
        scaling = layer_dirs['scaling']

        b_key = f"{name}.lora_B.{adapter_name}.weight"
        a_key = f"{name}.lora_A.{adapter_name}.weight"

        if b_key not in global_lora_state or a_key not in global_lora_state:
            logger.warning(f"Global weights not found for {name}")
            continue

        B_glob = global_lora_state[b_key].float()
        A_glob = global_lora_state[a_key].float()

        # α_i = u_i^T (B_glob @ A_glob) v_i, avoiding full (d_out, d_in) materialization
        # AVt = A_glob @ Vh^T → (r_lora, n_dirs)
        # BAVt = B_glob @ AVt → (d_out, n_dirs)
        # alpha = colwise_dot(U, BAVt) → (n_dirs,)
        AVt = A_glob @ Vh.float().T
        BAVt = B_glob @ AVt
        alpha = torch.sum(U.float() * BAVt, dim=0)

        alpha_plus = torch.clamp(alpha, min=0)

        tail_start_idx = int(q * len(S))
        tail_indices = list(range(tail_start_idx, len(S)))

        if not tail_indices:
            continue

        delta = torch.clamp(S[tail_indices] - alpha_plus[tail_indices], min=0)

        delta_sum = delta.sum().item()
        if delta_sum < 1e-8:
            logger.debug(f"Delta too small for {name}: {delta_sum}")
            continue

        pack['layers'][name] = {
            'layer_name': name,
            'adapter_name': adapter_name,
            'U_sel': U[:, tail_indices],
            'delta': delta,
            'Vh_sel': Vh[tail_indices, :],
            'scaling': scaling,
            'selected_direction_count': len(tail_indices),
            'delta_sum': delta_sum,
            'delta_mean': delta.mean().item(),
            'delta_max': delta.max().item(),
            'ba_shape': layer_dirs['ba_shape'],
        }
        pack['selected_direction_count_total'] += len(tail_indices)

    cache_dir = os.path.join(run_root, str(client_id))
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, 'fedrecall_ba_cache_latest.pt')
    torch.save(pack, cache_path)

    logger.info(
        f"FFA-BA cache finalized: {len(pack['layers'])} layers, "
        f"{pack['selected_direction_count_total']} total directions, "
        f"client {client_id}, round {epoch}"
    )

    return pack


def load_client_cache_ffa_ba(run_root: str, client_id: int) -> Optional[Dict]:
    """Load FFA-LoRA BA cache for a client."""
    cache_path = os.path.join(run_root, str(client_id), 'fedrecall_ba_cache_latest.pt')
    if not os.path.exists(cache_path):
        logger.debug(f"No BA cache found for client {client_id}")
        return None
    try:
        cache = torch.load(cache_path, map_location='cpu')
        logger.debug(f"Loaded BA cache for client {client_id}: {len(cache.get('layers', {}))} layers")
        return cache
    except Exception as e:
        logger.warning(f"Failed to load BA cache for client {client_id}: {e}")
        return None


def register_bypass_ffa_ba(
    model,
    cache: Dict,
    eta: float,
    args,
) -> Dict:
    """Inject bypass at output level for FFA-LoRA.

    KEY DIFFERENCE: Bypass is C_BA (d_out, d_in), injected at output level.

    Forward hook modifies the output:
        original: y = x @ (BA)^T
        with bypass: y = x @ (BA)^T + x @ C_BA^T
                   = x @ (BA + C_BA)^T

    where C_BA is the tail bypass for the full ΔW = BA.

    Args:
        model: The model
        cache: Cache dict
        eta: Bypass strength
        args: Arguments

    Returns:
        Context dict with hooks and diagnostics
    """
    if not cache or 'layers' not in cache:
        return {'enabled': False, 'hooks': [], 'reason': 'no_cache'}

    hooks = []
    bypass_diagnostics = {}
    total_bypass_norm = 0.0
    total_ba_norm = 0.0

    for name, module in model.named_modules():
        if name not in cache['layers']:
            continue

        layer_cache = cache['layers'][name]
        adapter_name = layer_cache.get('adapter_name', 'default')

        # Get lora modules
        lora_b_dict = getattr(module, 'lora_B', None)
        lora_a_dict = getattr(module, 'lora_A', None)
        if lora_b_dict is None or lora_a_dict is None:
            continue

        if adapter_name not in lora_b_dict or adapter_name not in lora_a_dict:
            continue

        lora_b_module = lora_b_dict[adapter_name]
        lora_a_module = lora_a_dict[adapter_name]

        # Build bypass: C_BA = U @ diag(delta) @ Vh
        device = lora_b_module.weight.device
        U = layer_cache['U_sel'].to(device)      # (d_out, k)
        delta = layer_cache['delta'].to(device)  # (k,)
        Vh = layer_cache['Vh_sel'].to(device)    # (k, d_in)

        C_BA = U @ torch.diag(delta) @ Vh  # (d_out, d_in) - full bypass matrix

        # Compute bypass strength
        BA = lora_b_module.weight @ lora_a_module.weight  # (d_out, d_in)
        BA_norm = torch.norm(BA, 'fro').item()
        C_norm = torch.norm(C_BA, 'fro').item()

        if C_norm < 1e-8:
            logger.debug(f"Bypass norm too small for {name}: {C_norm}")
            continue

        lambda_eff = eta * BA_norm / C_norm
        base_layer = getattr(module, "base_layer", None)
        base_weight = getattr(base_layer, "weight", None)
        runtime_dtype = base_weight.dtype if base_weight is not None else lora_b_module.weight.dtype
        C_BA_scaled = (lambda_eff * C_BA).to(device=device, dtype=runtime_dtype)

        # Diagnostics
        bypass_diagnostics[name] = {
            'bypass_norm': C_norm,
            'ba_norm': BA_norm,
            'lambda_eff': lambda_eff,
            'delta_sum': layer_cache['delta_sum'],
            'selected_count': layer_cache['selected_direction_count'],
        }
        total_bypass_norm += C_norm
        total_ba_norm += BA_norm

        # Forward hook: inject at output level
        def make_hook(C_bypass, scaling):
            def hook(module, input, output):
                # Get input
                x_in = input[0]  # (batch, seq, d_in)

                # Compute bypass output: x @ C_BA^T
                runtime_bypass = C_bypass
                if runtime_bypass.device != x_in.device or runtime_bypass.dtype != x_in.dtype:
                    runtime_bypass = runtime_bypass.to(device=x_in.device, dtype=x_in.dtype)
                output_bypass = F.linear(x_in, runtime_bypass)  # (batch, seq, d_out)

                # Add to original output
                return output + output_bypass.to(dtype=output.dtype) * scaling
            return hook

        handle = module.register_forward_hook(make_hook(C_BA_scaled, layer_cache['scaling']))
        hooks.append(handle)

    logger.info(
        f"FFA-BA bypass registered: {len(hooks)} hooks, "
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
    }


def remove_bypass_hooks(bypass_ctx: Dict):
    """Remove all bypass hooks."""
    if not bypass_ctx or not bypass_ctx.get('enabled'):
        return
    for handle in bypass_ctx.get('hooks', []):
        handle.remove()
    logger.debug(f"Removed {len(bypass_ctx.get('hooks', []))} bypass hooks")


def evaluate_gate_ffa_ba(
    model,
    cache: Dict,
    tokenizer,
    client,
    eta: float,
    args,
) -> Dict:
    """Evaluate whether to inject bypass.

    Args:
        model: The model
        cache: Cache dict
        tokenizer: Tokenizer
        client: GeneralClient instance
        eta: Bypass strength
        args: Arguments

    Returns:
        Gate result dict
    """
    if not cache:
        return {'evaluated': False, 'passed': False, 'reason': 'no_cache'}

    # Build gate batch
    gate_batch_size = getattr(args, 'fedrecall_gate_batch_size', 0)
    if gate_batch_size <= 0:
        gate_batch_size = getattr(args, 'local_micro_batch_size', 2)

    batch = _build_gate_batch(client, tokenizer, gate_batch_size)
    if batch is None:
        return {'evaluated': False, 'passed': True, 'reason': 'no_batch'}

    model.eval()
    device = next(model.parameters()).device
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    # Compute loss_global (no bypass)
    with torch.no_grad():
        try:
            outputs_global = model(**batch)
            loss_global = outputs_global.loss.item()
        except Exception as e:
            logger.warning(f"Failed to compute loss_global: {e}")
            return {'evaluated': False, 'passed': True, 'reason': 'eval_error'}

    # Inject bypass
    bypass_ctx = register_bypass_ffa_ba(model, cache, eta, args)

    # Compute loss_bypass
    with torch.no_grad():
        try:
            outputs_bypass = model(**batch)
            loss_bypass = outputs_bypass.loss.item()
        except Exception as e:
            logger.warning(f"Failed to compute loss_bypass: {e}")
            remove_bypass_hooks(bypass_ctx)
            return {'evaluated': False, 'passed': True, 'reason': 'eval_error'}

    # Remove bypass
    remove_bypass_hooks(bypass_ctx)

    # Judge
    passed = loss_bypass < loss_global

    logger.info(
        f"Gate evaluation (BA): loss_global={loss_global:.4f}, "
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
    """Build the same local-training gate batch used by the main path."""
    try:
        if batch_size <= 0 or not hasattr(client, 'local_train_dataset'):
            logger.debug("Client has no local_train_dataset")
            return None

        train_data = client.local_train_dataset
        if len(train_data) == 0:
            logger.debug("Local training dataset is empty")
            return None

        sample_count = min(int(batch_size), int(len(train_data)))
        gate_dataset = train_data.select(range(sample_count))
        collator = client.build_data_collator(tokenizer)
        allowed_keys = {"input_ids", "attention_mask", "token_type_ids", "labels"}
        features = [
            {
                key: value
                for key, value in dict(gate_dataset[index]).items()
                if key in allowed_keys
            }
            for index in range(sample_count)
        ]
        return collator(features)
    except Exception as e:
        logger.warning(f"Failed to build gate batch: {e}")
        return None
