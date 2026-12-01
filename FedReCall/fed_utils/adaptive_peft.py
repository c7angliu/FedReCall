import random
import numpy as np
import os
import torch
import peft
from tqdm import tqdm

def seed_torch(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False

def tokenize(tokenizer, prompt, cutoff_len=512, add_eos_token=True):
    result = tokenizer(
        prompt,
        truncation=True,
        max_length=cutoff_len,
        padding=False,
        return_tensors=None,
    )
    if (
            result["input_ids"][-1] != tokenizer.eos_token_id
            and len(result["input_ids"]) < cutoff_len
            and add_eos_token
    ):
        result["input_ids"].append(tokenizer.eos_token_id)
        result["attention_mask"].append(1)

    result["labels"] = result["input_ids"].copy()

    return result

def load_weight_local(weighted_single_weights, model):
    weight_dict = {}
    found_count = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            rank = min(param.shape[0], param.shape[1])
            lookup_key = name + '.' + str(rank)
            if lookup_key in weighted_single_weights.keys():
                weight_dict[name] = weighted_single_weights[lookup_key]
                found_count += 1
    
    total_params = sum(1 for _, p in model.named_parameters() if p.requires_grad)
    if found_count == 0:
        sample_src = list(weighted_single_weights.keys())[:2]
        sample_dst = [n for n, p in model.named_parameters() if p.requires_grad][:2]
        print(f"[load_weight_local] No matching weights found (0/{total_params}).")
        print(f"  Example global parameter keys: {sample_src}")
        print(f"  Example model parameter names: {sample_dst}")
    else:
        print(f"[load_weight_local] Matched {found_count}/{total_params} parameter tensors.")
    
    return weight_dict


def distribute_weight(weighted_single_weights, model):

    weight_dict = {}
    for key in tqdm(weighted_single_weights.keys()):
        # _, target, target_name = peft.utils.other._get_submodules(model, key + '_A.local')
        rank = 2048
        merge_rate = 16 / rank
        u, s, v = torch.svd(weighted_single_weights[key]/merge_rate)
        u = u[:, :rank]
        s = s[:rank]
        v = v.T[:rank, :]
        lora_B = u @ torch.diag(s)
        lora_A = v
        weight_dict[key + '_A.local.weight'] = lora_A
        weight_dict[key + '_B.local.weight'] = lora_B
        # print(key + '_A.local.weight', lora_A.shape)
        # print(key + '_B.local.weight', lora_B.shape)
    return weight_dict


def distribute_weight_fast(weighted_single_weights, config_local):
    # mode is local model, model needs to load local weights first
    weight_dict = {}
    rank_dict = {}
    alpha = config_local['alpha']
    for client, val in config_local.items():
        if 'Client' in client:
            for key in val.keys():
                if key in rank_dict.keys():
                    rank_dict[key].append(val[key])
                else:
                    rank_dict[key] = [val[key]]

    for key in tqdm(weighted_single_weights.keys()):
        u, s, v = torch.svd(weighted_single_weights[key])
        for layer, rank_lst in rank_dict.items():
            if layer in key:
                break
        for rank in rank_lst:
            if rank != 0:
                U = u[:, :rank]
                S = s[:rank]
                V = v.T[:rank, :]
                lora_B = U @ torch.diag(S)
                lora_A = V
                # merge_rate = 2
                merge_rate = alpha/rank
                weight_dict[key + '_A.local.weight.' + str(rank)] = lora_A
                weight_dict[key + '_B.local.weight.' + str(rank)] = lora_B/ merge_rate
    return weight_dict


def modify_adapter(peft_model, adapter_name, modify_module_rank ={},layer_dict = [], lora_alpha = 16, lora_dropout = 0.05, init_lora_weights = True):
    for name, module in peft_model.named_modules():
        #if any(['.' + str(layer) + '.' in name for layer in layer_dict]):
        if True:
            for key, r in modify_module_rank.items():
                if lora_alpha == 0:
                    alpha = r
                else:
                    alpha = lora_alpha
                if key in name and isinstance(module, peft.tuners.lora.Linear):
                    module.update_layer(adapter_name, r, alpha, lora_dropout, init_lora_weights,use_rslora=False)
                
                #if key in name and isinstance(module, peft.tuners.lora.Linear8bitLt):
                #    module.update_layer(adapter_name, r, alpha, lora_dropout, init_lora_weights,use_rslora=False)

