from tqdm import tqdm
from scipy.stats import norm
import transformers
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
from peft import (
    LoraConfig,
    get_peft_model,
)
from fed_utils import FedAvg, client_selection, seed_torch, GeneralClient, FlexLoRA, \
    load_weight_local, distribute_weight_fast, modify_adapter
from fed_utils.fedrecall import (
    collect_local_pack,
    empty_bypass_result,
    evaluate_fedrecall_bypass_gate,
    load_client_cache,
    register_fedrecall_bypass_hooks,
    remove_fedrecall_bypass_hooks,
    save_client_cache,
    save_local_pack,
    select_round_caches,
    summarize_bypass_diagnostics,
    update_run_summary,
    write_round_summary,
    write_selection_metrics_csv,
)
from fed_utils.client import GLUE_TASK_INFO
from baseline.baseline_utils import (
    resolve_selected_clients,
    ensure_round_dir,
    write_client_metrics_csv,
    summarize_client_metrics,
    update_main_run_summary,
    finalize_main_run_summary,
)

import datasets
from datasets import load_dataset
from utils.prompter import Prompter
import shutil
datasets.utils.logging.set_verbosity_error()

import numpy as np
import random
import os
import torch
import logging
import argparse
import time
from collections import Counter
from distutils.util import strtobool
os.environ["WANDB_MODE"]="disabled"


DEFAULT_LORA_TARGET_MODULES = [
    'q_proj', 'v_proj', 'k_proj', 'o_proj',
    'gate_proj', 'down_proj', 'up_proj'
]



V8_SUPERNI_PAD_BASELINES = {'fedavg'}

def read_options():
    parser = argparse.ArgumentParser()

    parser.add_argument('--global_model', default='datajuicer/LLaMA-1B-dj-refine-150B', type=str, help='ifle path to the LLaMA model')
    parser.add_argument('--data_path', default='./data', type=str,
                        help='file path to data')
    parser.add_argument('--cache_dir', default=None, type=str,
                        help='file path for caching data')
    parser.add_argument('--pad_token_id_override', default=None, type=int,
                        help='Explicit tokenizer/model pad token ID. If omitted, retain the baseline-specific policy.')
    parser.add_argument(
        '--model_torch_dtype',
        default='default',
        choices=['default', 'auto', 'float16', 'bfloat16', 'float32'],
        help='Optional dtype passed to from_pretrained. "default" preserves the checkpoint loading policy.',
    )
    parser.add_argument('--output_dir', default=None, type=str,
                        help='output directory to store model and experiment result')
    parser.add_argument('--session_name', default='test', type=str,
                        help='name for your experiment')
    parser.add_argument('--seed', default=42, type=int,
                        help='random seed')
    parser.add_argument('--client_selection_seed', default=None, type=int,
                        help='seed used only for client sampling; defaults to --seed')
    parser.add_argument('--fixed_client_selection', default=False, type=lambda x: bool(strtobool(str(x))),
                        help='if True, sample participating clients once and reuse the same set every communication round')
    parser.add_argument('--fixed_client_ids', nargs='*', type=int, default=None,
                        help='explicit client ids to use every communication round; overrides client_selection_frac')

    ## FL parameters
    parser.add_argument('--aggregation', default='homo', type=str,
                        help='aggregation method', choices=['homo','random','heavy_tail','heavy_tail_strong','normal'])
    parser.add_argument('--baseline', default='fedavg', type=str,
                        help='type of FL baselines to choose',
                        choices=['fedavg', 'fedrecall',
                                 'local_only_lora', 'ditto_lora', 'ffa_lora', 'fedsa_lora',
                                 'flora', 'fedex_lora', 'feddpa_lora', 'fdlora'])
    parser.add_argument('--client_selection_frac', default=0.05, type=float,
                        help='ratio of how many clients participate in each round')
    parser.add_argument('--num_clients', default=511, type=int,
                        help='total number of clients')
    parser.add_argument('--num_communication_rounds', default=50, type=int,
                        help='total number of communication rounds')
    parser.add_argument('--early_stop', default=True, type=lambda x: bool(strtobool(str(x))),
                        help='Early stop for FL training. If True, will apply early stop.')
    parser.add_argument('--patience', default=3, type=int,
                        help='Early stop patience.')
    parser.add_argument('--resume_epoch', default=None, type=int,
                        help='continue training from an existing experiment, specifying which comm round to resume')
    parser.add_argument('--local_batch_size', default=4, type=int,
                        help='local_batch_size')
    parser.add_argument('--local_micro_batch_size', default=2, type=int,
                        help='local_micro_batch_size')
    parser.add_argument('--local_num_epochs', default=1, type=int,
                        help='local epochs for local client training')
    parser.add_argument('--local_max_steps', default=-1, type=int,
                        help='optional cap on local optimizer steps per client; <=0 keeps full local epochs')
    parser.add_argument('--local_learning_rate', default=2e-3, type=float,
                        help='local training rate for local client training') 
    parser.add_argument('--local_optim', default='auto', choices=['auto', 'sgd', 'adamw_torch'], type=str,
                        help='Local optimizer. auto keeps the existing baseline-specific default.')
    parser.add_argument('--cutoff_len', default=512, type=int,
                        help='cut off len for tokenizing text')
    parser.add_argument('--warmup', default=0, type=int,
                        help='warm up steps for local training')
    parser.add_argument('--lr_decay', default=True, type=lambda x: bool(strtobool(str(x))),
                        help='Learning rate decay. If true, will divide learning rate by 2 after 15-th comm round')
    parser.add_argument('--train_on_inputs', default=True, type=bool,
                        help='Whether training on input text')
    parser.add_argument('--group_by_length', default=False, type=bool,
                        help='')
    parser.add_argument('--prompt_template_name', default='alpaca', type=str,
                        help='template to generate prompt')
    parser.add_argument('--task_type', default='causal_lm', type=str, choices=['causal_lm', 'seq_cls'],
                        help='Task family. causal_lm keeps the original SuperNI path; seq_cls enables GLUE/RoBERTa classification.')
    parser.add_argument('--glue_task', default=None, type=str,
                        help='GLUE task name for seq_cls mode, e.g. sst2/qnli/mnli/qqp/rte.')



    ## LoRA Parameters
    parser.add_argument('--lora_r', default=8, type=int,
                        help='LoRA rank')
    parser.add_argument('--lora_alpha', default=16, type=int,
                        help='LoRA alpha')
    parser.add_argument('--lora_dropout', default=0.05, type=float,
                        help='LoRA dropout')
    parser.add_argument('--lora_target_modules', default=DEFAULT_LORA_TARGET_MODULES, type=list,
                        help='lora_target_modules')
    
    parser.add_argument('--save_round_postagg_checkpoints', default=False, type=lambda x: bool(strtobool(str(x))),
                        help='If True, save round_{t}/global_postagg.pt after each aggregation step for later analysis.')
    parser.add_argument('--round_postagg_checkpoint_rounds', nargs='*', default=None, type=int,
                        help='Optional zero-based round indices whose post-aggregation checkpoints should be saved.')
    parser.add_argument('--local_checkpoint_retention_rounds', default=2, type=int,
                        help='How many most recent local pre-aggregation rounds to retain on disk. Use -1 to keep all.')
    parser.add_argument('--eval_unseen_each_round', default=True, type=lambda x: bool(strtobool(str(x))),
                        help='If True, run zero-shot evaluation on data/unseen_10 after every aggregation round.')
    parser.add_argument('--fedrecall_rho_max', default=0.10, type=float,
                        help='FedReCall maximum total correction energy budget per client-round.')
    parser.add_argument('--fedrecall_lambda', default=1.0, type=float,
                        help='')
    parser.add_argument('--fedrecall_eta', default=-1.0, type=float,
                        help=' ')
    parser.add_argument('--fedrecall_selector', default='tail_restricted_fragility', type=str,
                        choices=['fragility', 'tail_restricted_fragility', 'random', 'score'],
                        help=' ')
    parser.add_argument('--fedrecall_tail_start_quantile', default=0.6, type=float,
                        help=' ')
    parser.add_argument('--fedrecall_gate_enabled', default=True, type=lambda x: bool(strtobool(str(x))),
                        help='')
    parser.add_argument('--fedrecall_gate_batch_size', default=0, type=int,
                        help='')
    parser.add_argument('--fedrecall_ablation_mode', default='none', type=str,
                        choices=['none', 'no_delta', 'cache_only', 'head_middle', 'clean_cache'],
                        help='')
    parser.add_argument('--ditto_mu', default=0.1, type=float,
                        help='Ditto-LoRA proximal regularization strength mu.')
    parser.add_argument('--ffa_freeze_target', default='A', type=str, choices=['A', 'B'],
                        help='')
    parser.add_argument('--feddpa_alpha', default=0.5, type=float,
                        help='')
    parser.add_argument('--feddpa_local_init', default='global', type=str,
                        choices=['global', 'zero_b'],
                        help='')
    parser.add_argument('--feddpa_phase1_steps_ratio', default=1.0, type=float,
                        help='')
    parser.add_argument('--feddpa_phase2_steps_ratio', default=1.0, type=float,
                        help='')
    parser.add_argument('--fdlora_sync_freq', default=1, type=int,
                        help='')
    parser.add_argument('--fdlora_w1', default=0.5, type=float,
                        help='')
    parser.add_argument('--fdlora_w2', default=0.5, type=float,
                        help='')
    parser.add_argument('--fdlora_stage1_enabled', default=False, type=lambda x: bool(strtobool(str(x))),
                        help='')
    parser.add_argument('--fdlora_stage1_epochs', default=1, type=int,
                        help='')
    parser.add_argument('--fdlora_stage1_max_steps', default=-1, type=int,
                        help='')
    parser.add_argument('--fdlora_stage1_learning_rate', default=-1.0, type=float,
                        help='')
    parser.add_argument('--fedrecall_enabled', default=False, type=lambda x: bool(strtobool(str(x))),
                        help='')
    parser.add_argument('--fedrecall_use_ba', default=False, type=lambda x: bool(strtobool(str(x))),
                        help='')

    args = parser.parse_args()
    if args.local_checkpoint_retention_rounds == 0 or args.local_checkpoint_retention_rounds < -1:
        raise ValueError('--local_checkpoint_retention_rounds must be -1 or a positive integer.')
    if args.task_type == 'seq_cls':
        if not args.glue_task:
            raise ValueError('--glue_task is required when --task_type seq_cls.')
        args.glue_task = str(args.glue_task).lower()
        if args.glue_task not in GLUE_TASK_INFO:
            raise ValueError(f"Unsupported GLUE task: {args.glue_task}. Choices: {sorted(GLUE_TASK_INFO.keys())}")
    return args


def resolve_task_name(args):
    if args.task_type == 'seq_cls':
        return str(args.glue_task)
    return "superni"


def resolve_monitor_name(args):
    return "accuracy" if args.task_type == 'seq_cls' else "rougeL"


def resolve_lora_target_modules(args):
    target_modules = list(args.lora_target_modules)
    if args.task_type == 'seq_cls' and target_modules == DEFAULT_LORA_TARGET_MODULES:
        return ['query', 'value']
    return target_modules


def resolve_pad_token_id(tokenizer, task_type='causal_lm', baseline='fedavg', override=None):
    if override is not None:
        return int(override)
    if task_type == 'causal_lm' and baseline in V8_SUPERNI_PAD_BASELINES:
        return 0
    if tokenizer.pad_token_id is not None:
        return tokenizer.pad_token_id
    return tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0


def model_and_tokenizer(
    global_model,
    task_type='causal_lm',
    glue_task=None,
    baseline='fedavg',
    device_map='auto',
    pad_token_id_override=None,
    model_torch_dtype='default',
):
    """
    setting up model and tokenizer
    """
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
        'auto': 'auto',
        'float16': torch.float16,
        'bfloat16': torch.bfloat16,
        'float32': torch.float32,
    }
    model_load_kwargs = {
        'device_map': device_map,
        'trust_remote_code': True,
    }
    if model_torch_dtype != 'default':
        model_load_kwargs['torch_dtype'] = dtype_map[model_torch_dtype]

    if task_type == 'seq_cls':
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
            attn_implementation="eager",
            **model_load_kwargs,
        )
        tokenizer.padding_side = "left"
        model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer

def get_peft(config_types, num_clients, strategy=None):
    """
    get each client's unique LoRA configuration based on the "aggregation" parameter
    """
    if strategy == 'homo':
        return
    else:
        # random select lora type for clients
        if strategy == 'random':
            config_local = {'alpha':16, 'lora_dropout':0.05}
            for i in range(num_clients):
                type = 'Type_' + str(np.random.randint(0, 4))
                config_local['Client_' + str(i)] = config_types[type]
        elif strategy == 'heavy_tail':
            config_local = {'alpha':16, 'lora_dropout':0.05}
            for i in range(num_clients):
                rand_num = random.random() 
                if rand_num < 0.80:
                    type = 'Type_0'
                elif rand_num < 0.90:
                    type = 'Type_1'
                elif rand_num < 0.95:
                    type = 'Type_2'
                else:
                    type = 'Type_3'
                config_local['Client_' + str(i)] = config_types[type]
        elif strategy == 'heavy_tail_strong':
            config_local = {'alpha':16, 'lora_dropout':0.05}
            for i in range(num_clients):
                rand_num = random.random()  
                if rand_num < 0.80:
                    type = 'Type_1'
                elif rand_num < 0.90:
                    type = 'Type_2'
                elif rand_num < 0.95:
                    type = 'Type_3'
                else:
                    type = 'Type_0'
                config_local['Client_' + str(i)] = config_types[type]
        elif strategy == 'normal':
            config_local = {'alpha': 16, 'lora_dropout': 0.05}
            positions = np.array([0, 3, 2, 1])
            mu = 1.5
            sigma = 0.7
            probabilities = norm.pdf(positions, mu, sigma)
            probabilities /= probabilities.sum()
            for i in range(num_clients):
                selected_var = np.random.choice(positions, p=probabilities)
                type = 'Type_' + str(selected_var)
                config_local['Client_' + str(i)] = config_types[type]

        return config_local


def local_client_load_weight(args, model, epoch, global_params=None):
    if args.aggregation == 'homo':
        _ = model.load_state_dict(global_params, strict=False)
    else:
        local_weight = load_weight_local(global_params, model)
        _ = model.load_state_dict(local_weight, strict=False)


def local_client_modify_layer(args, epoch, config_local, model, client_id):
    """
    Modify local client's LoRA layers based on local config
    """
    if args.aggregation != 'homo':
        local_lora_config = config_local['Client_' + str(client_id)]
        modify_adapter(model, 'local', modify_module_rank=local_lora_config,
                       lora_alpha=config_local['alpha'], lora_dropout=config_local['lora_dropout'],
                       init_lora_weights=True)


def resume(args, data_path, output_dir, config_local):
    """
    resume experiment from an existing study
    """
    selection_seed = args.seed if args.client_selection_seed is None else args.client_selection_seed
    selected_clients_set = resolve_selected_clients(args, selection_seed, args.resume_epoch - 1)
    local_dataset_len_dict = {}
    for client_id in tqdm(selected_clients_set):
        train_path = data_path + '/local_training_' + str(client_id) + '.json'
        train_data = load_dataset("json", data_files=train_path, cache_dir=args.cache_dir)
        local_dataset_len_dict[client_id] = len(train_data['train'])
    if args.baseline == 'fedavg' or args.baseline == 'fedrecall':
        if args.aggregation == 'homo':
            global_params = FedAvg(selected_clients_set,
                                   output_dir,
                                   local_dataset_len_dict,
                                   args.resume_epoch-1,
                                   )
        else:
            global_params = FlexLoRA(selected_clients_set,
                                     output_dir,
                                     local_dataset_len_dict,
                                     args.resume_epoch-1,
                                     )
            global_params = distribute_weight_fast(global_params, config_local)

    return global_params

def get_client_rank_distribution(selected_clients_set, config_local):
    if config_local is None:
        return {}
    
    rank_counter = Counter()
    for client_id in selected_clients_set:
        client_key = f'Client_{client_id}'
        if client_key in config_local and isinstance(config_local[client_key], dict):
            
            rank = config_local[client_key].get('q_proj', 0)
            rank_counter[rank] += 1
    return dict(rank_counter)

def maybe_save_round_postagg_checkpoint(output_dir, epoch, global_params, enabled, selected_rounds=None):
    selected_rounds = set(int(value) for value in (selected_rounds or []))
    if not enabled and int(epoch) not in selected_rounds:
        return None
    round_dir = os.path.join(output_dir, f"round_{epoch}")
    os.makedirs(round_dir, exist_ok=True)
    checkpoint_path = os.path.join(round_dir, "global_postagg.pt")
    torch.save(global_params, checkpoint_path)
    return checkpoint_path


def resolve_local_optimizer(args):
    if args.local_optim != 'auto':
        return args.local_optim
    if args.task_type == 'seq_cls':
        return 'adamw_torch'
    return 'sgd' if args.baseline in {
        'fedavg', 'fedrecall', 'local_only_lora', 'ditto_lora', 'ffa_lora', 'fedsa_lora',
        'feddpa_lora', 'fdlora',
    } else 'adamw_torch'


def log_trainable_parameter_summary(model, max_entries=200):
    total_param_count = 0
    trainable_param_count = 0
    trainable_entries = []
    for name, param in model.named_parameters():
        numel = int(param.numel())
        total_param_count += numel
        if param.requires_grad:
            trainable_param_count += numel
            trainable_entries.append((name, tuple(param.shape), numel))
    trainable_ratio = (100.0 * trainable_param_count / total_param_count) if total_param_count > 0 else 0.0
    logging.info(
        "Trainable parameter summary: trainable=%d total=%d ratio=%.6f%% tensors=%d",
        trainable_param_count,
        total_param_count,
        trainable_ratio,
        len(trainable_entries),
    )
    for name, shape, numel in trainable_entries[:max_entries]:
        logging.info("Trainable tensor: %s shape=%s numel=%d", name, shape, numel)
    remaining = len(trainable_entries) - min(len(trainable_entries), max_entries)
    if remaining > 0:
        logging.info("Trainable tensor list truncated: %d additional tensors omitted", remaining)


def build_fedrecall_gate_batch(client, tokenizer, gate_batch_size):
    if gate_batch_size <= 0 or not hasattr(client, "local_train_dataset") or len(client.local_train_dataset) == 0:
        return None
    sample_count = min(int(gate_batch_size), int(len(client.local_train_dataset)))
    gate_dataset = client.local_train_dataset.select(range(sample_count))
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
    batch = collator(features)
    try:
        device = next(client.model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    return {
        key: value.to(device)
        for key, value in batch.items()
        if torch.is_tensor(value)
    }



def FL_training(model, tokenizer, prompter, data_path, output_dir, args, config_local, config=None, config_types=None):
    selection_seed = args.seed if args.client_selection_seed is None else args.client_selection_seed
    fedrecall_enabled = args.baseline == 'fedrecall'
    if fedrecall_enabled and args.aggregation != 'homo':
        raise ValueError("FedReCall ΔW runtime currently supports only aggregation='homo'.")
    
    logging.info("The process of federated training has started..")
    previously_selected_clients_set = set()
    output_dir = os.path.join(output_dir, str(args.num_clients))
    monitor_name = resolve_monitor_name(args)

    if args.fixed_client_ids is not None and len(args.fixed_client_ids) > 0:
        logging.info("Using explicit fixed clients every round: %s", sorted(set(args.fixed_client_ids)))
    elif args.fixed_client_selection:
        fixed_clients = sorted(resolve_selected_clients(args, selection_seed, 0))
        logging.info("Using a fixed sampled client set every round: %s", fixed_clients)

    local_dataset_len_dict = dict()
    best_monitor_value = float("-inf")
    patience = args.patience
    current_count = 0
    last_epoch = -1
    global_params = None
    stop_training = False


    def run_unseen_zero_shot(global_params, log_step):

        if args.task_type != 'causal_lm':
            logging.info("Unseen eval skipped: task_type=%s", args.task_type)
            return
        unseen_path = os.path.join(args.data_path, "unseen_10")
        if not os.path.exists(unseen_path):
            logging.info("Unseen eval skipped: path %s not found", unseen_path)
            return
        if global_params is None:
            logging.info("Unseen eval skipped: global_params is None")
            return

        local_client_load_weight(args, model, log_step, global_params=global_params)
        unseen_output_dir = os.path.join(output_dir, "unseen_eval")
        os.makedirs(unseen_output_dir, exist_ok=True)

        unseen_client_ids = list(range(10))  
        sum_loss = sum_r1 = sum_r2 = sum_rl = sum_rlsum = 0.0

        for client_id in unseen_client_ids:
            client = GeneralClient(client_id, model, tokenizer, prompter, unseen_path,
                                   unseen_output_dir, cache_dir=args.cache_dir,
                                   hetero_lora=False, optim='adamw_torch',
                                   task_type=args.task_type, glue_task=args.glue_task)
            client.preprare_local_dataset()
            eval_res = client.test(log_step, args.local_micro_batch_size)
            sum_loss += float(eval_res.get('eval_loss', 0.0))
            sum_r1 += float(eval_res.get('eval_rouge1', 0.0))
            sum_r2 += float(eval_res.get('eval_rouge2', 0.0))
            sum_rl += float(eval_res.get('eval_rougeL', 0.0))
            sum_rlsum += float(eval_res.get('eval_rougeLsum', 0.0))
            del client

        denom = len(unseen_client_ids)
        avg_loss = sum_loss / denom
        avg_r1 = sum_r1 / denom
        avg_r2 = sum_r2 / denom
        avg_rl = sum_rl / denom
        avg_rlsum = sum_rlsum / denom

        logging.info(f"Unseen eval (step {log_step}): loss={avg_loss:.4f}, rouge1={avg_r1:.4f}, rougeL={avg_rl:.4f}")    

    if args.resume_epoch:
        global_params = resume(args, data_path, output_dir, config_local)
        start_epoch = args.resume_epoch
    else:
        start_epoch = 0

    optim = resolve_local_optimizer(args)
    
    for epoch in tqdm(range(start_epoch, args.num_communication_rounds)):
        local_train_results = 0
        local_eval_results = 0
        local_eval_rouge_1 = 0
        local_eval_rouge_L = 0
        local_eval_accuracy = 0
        local_train_accuracy = 0
        total_data_num = 0
        round_client_rows = []
        local_packs = {}
        previous_caches = {}
        bypass_results = []
        pack_overhead_seconds = 0.0
        pack_profile_totals = Counter()
        logging.info("In Epoch " + str(epoch))
        logging.info("\nConducting the client selection")

    
        selected_clients_set = resolve_selected_clients(args, selection_seed, epoch)
        selected_client_ids = sorted(selected_clients_set)
        if epoch == 15 and args.lr_decay == True:
            args.local_learning_rate=args.local_learning_rate/2

        for k, client_id in enumerate(selected_client_ids):
            train_path = data_path + '/local_training_' + str(client_id) + '.json'
            train_data = load_dataset("json", data_files=train_path, cache_dir=args.cache_dir)
            local_dataset_len_dict[client_id] = len(train_data['train'])

            total_data_num += local_dataset_len_dict[client_id]

            if args.aggregation != 'homo':
                 local_client_modify_layer(args, epoch, config_local, model, client_id)

            if epoch > 0:
                local_client_load_weight(args, model, epoch, global_params=global_params)
            client = GeneralClient(
                client_id,
                model,
                tokenizer,
                prompter,
                data_path,
                output_dir,
                cache_dir=args.cache_dir,
                hetero_lora=False,
                optim=optim,
                task_type=args.task_type,
                glue_task=args.glue_task,
            )

            logging.info("\nPreparing the local dataset and trainer for Client_{}".format(client_id))
            client.preprare_local_dataset()

            previous_cache = None
            bypass_result = empty_bypass_result()
            if fedrecall_enabled:
                previous_cache = load_client_cache(output_dir, client_id)
                previous_caches[int(client_id)] = previous_cache
                gate_result = {
                    "evaluated": False,
                    "passed": False,
                    "loss_global": 0.0,
                    "loss_bypass": 0.0,
                    "loss_delta": 0.0,
                    "seconds": 0.0,
                }
                ablation_mode = str(getattr(args, 'fedrecall_ablation_mode', 'none'))
                if ablation_mode == "cache_only":
                    gate_result["skipped_reason"] = "cache_only_ablation"
                elif epoch > 0 and previous_cache:
                    if bool(args.fedrecall_gate_enabled):
                        gate_batch_size = int(args.fedrecall_gate_batch_size) if int(args.fedrecall_gate_batch_size) > 0 else int(args.local_micro_batch_size)
                        gate_batch = build_fedrecall_gate_batch(client, tokenizer, gate_batch_size)
                        gate_result = evaluate_fedrecall_bypass_gate(
                            model,
                            previous_cache,
                            gate_batch,
                            eta_value=float(getattr(args, 'fedrecall_eta', -1.0)),
                        )
                        bypass_enabled = bool(gate_result.get("passed"))
                    else:
                        bypass_enabled = True
                    bypass_result = register_fedrecall_bypass_hooks(
                        model,
                        previous_cache,
                        enabled=bool(bypass_enabled),
                        gate_result=gate_result,
                        eta_value=float(getattr(args, 'fedrecall_eta', -1.0)),
                    )
                bypass_result["client_id"] = int(client_id)
            clean_eval_result = None
            bypass_was_enabled = bool(bypass_result.get("enabled"))
            gate_result_for_row = dict(bypass_result.get("gate", {}))
            if fedrecall_enabled and bypass_was_enabled:
                remove_fedrecall_bypass_hooks(bypass_result)
                clean_eval_result = client.test(epoch, args.local_micro_batch_size)
                bypass_result = register_fedrecall_bypass_hooks(
                    model,
                    previous_cache,
                    enabled=True,
                    gate_result=gate_result_for_row,
                    eta_value=float(getattr(args, 'fedrecall_eta', -1.0)),
                )
                bypass_result["client_id"] = int(client_id)
            local_eval_result = client.test(epoch,args.local_micro_batch_size)
            if clean_eval_result is None:
                clean_eval_result = local_eval_result
            if fedrecall_enabled:
                bypass_results.append(bypass_result)
            local_eval_results += float(local_eval_result['eval_loss']) * local_dataset_len_dict[client_id]
            local_eval_rouge_1 += float(local_eval_result.get('eval_rouge1', 0.0)) * local_dataset_len_dict[client_id]
            local_eval_rouge_L += float(local_eval_result.get('eval_rougeL', 0.0)) * local_dataset_len_dict[client_id]
            local_eval_accuracy += float(local_eval_result.get('eval_accuracy', 0.0)) * local_dataset_len_dict[client_id]

            logging.info("Initiating the local training of Client_{}".format(client_id))

            client.build_local_trainer(tokenizer,
                                       args.local_micro_batch_size,
                                       args.local_batch_size // args.local_micro_batch_size,
                                       args.local_num_epochs,
                                       args.local_learning_rate,
                                       args.group_by_length,
                                       args.warmup,
                                       local_max_steps=args.local_max_steps,
                                       lr_decay=args.lr_decay)
            client.initiate_local_training()

            logging.info("Local training starts ... ")
            local_train_result = client.train()
            local_train_results += float(local_train_result['eval_loss']) * local_dataset_len_dict[client_id]
            local_train_accuracy += float(local_train_result.get('eval_accuracy', 0.0)) * local_dataset_len_dict[client_id]
            round_client_rows.append(
                {
                    "round": int(epoch),
                    "client_id": int(client_id),
                    "train_samples": int(local_dataset_len_dict[client_id]),
                    "pre_local_eval_loss": float(local_eval_result.get('eval_loss', 0.0)),
                    "clean_pre_local_eval_loss": float(clean_eval_result.get('eval_loss', 0.0)),
                    "bypass_pre_local_eval_loss": float(local_eval_result.get('eval_loss', 0.0)) if bypass_was_enabled else "",
                    "post_local_eval_loss": float(local_train_result.get('eval_loss', 0.0)),
                    "local_gain": float(local_eval_result.get('eval_loss', 0.0) - local_train_result.get('eval_loss', 0.0)),
                    "feddgc_bypass_enabled": int(bypass_was_enabled),
                    "feddgc_gate_passed": int(bool(gate_result_for_row.get("passed", False))),
                    "feddgc_gate_loss_global": float(gate_result_for_row.get("loss_global", 0.0)),
                    "feddgc_gate_loss_bypass": float(gate_result_for_row.get("loss_bypass", 0.0)),
                    "feddgc_gate_loss_delta": float(gate_result_for_row.get("loss_delta", 0.0)),
                    "pre_local_eval_rouge1": float(local_eval_result.get('eval_rouge1', 0.0)),
                    "post_local_eval_rouge1": float(local_train_result.get('eval_rouge1', 0.0)),
                    "pre_local_eval_rougeL": float(local_eval_result.get('eval_rougeL', 0.0)),
                    "post_local_eval_rougeL": float(local_train_result.get('eval_rougeL', 0.0)),
                    "pre_local_eval_accuracy": float(local_eval_result.get('eval_accuracy', 0.0)),
                    "post_local_eval_accuracy": float(local_train_result.get('eval_accuracy', 0.0)),
                }
            )

            if fedrecall_enabled:
                pack_start_time = time.perf_counter()
                local_pack = collect_local_pack(
                    model,
                    client.local_eval_dataset,
                    tokenizer,
                    client_id=int(client_id),
                    epoch=int(epoch),
                    probe_batch_size=int(args.local_micro_batch_size),
                    compute_proxy=False,
                    
                    active_cache_payload=None,
                    include_active_cache=False,
                )
                pack_collect_seconds = time.perf_counter() - pack_start_time
                pack_save_start = time.perf_counter()
                save_local_pack(output_dir, client_id, epoch, local_pack)
                pack_save_seconds = time.perf_counter() - pack_save_start
                local_packs[int(client_id)] = local_pack
                pack_overhead_seconds += float(pack_collect_seconds + pack_save_seconds)
                pack_profile_totals["local_pack_collect_total_seconds"] += float(local_pack.get("profiling", {}).get("collect_total_seconds", 0.0))
                pack_profile_totals["local_pack_lora_copy_seconds"] += float(local_pack.get("profiling", {}).get("lora_copy_seconds", 0.0))
                pack_profile_totals["local_pack_qr_seconds"] += float(local_pack.get("profiling", {}).get("qr_seconds", 0.0))
                pack_profile_totals["local_pack_svd_seconds"] += float(local_pack.get("profiling", {}).get("svd_seconds", 0.0))
                pack_profile_totals["local_pack_layer_count"] += int(local_pack.get("profiling", {}).get("layer_count", 0))
                pack_profile_totals["local_pack_direction_count"] += int(local_pack.get("profiling", {}).get("direction_count", 0))
                pack_profile_totals["probe_batch_build_seconds"] += float(local_pack.get("probe_meta", {}).get("probe_batch_build_seconds", 0.0))
                pack_profile_totals["probe_batch_move_seconds"] += float(local_pack.get("probe_meta", {}).get("probe_batch_move_seconds", 0.0))
                pack_profile_totals["probe_forward_backward_seconds"] += float(local_pack.get("probe_meta", {}).get("probe_forward_backward_seconds", 0.0))
                pack_profile_totals["probe_grad_extract_seconds"] += float(local_pack.get("probe_meta", {}).get("probe_grad_extract_seconds", 0.0))
                pack_profile_totals["probe_total_seconds"] += float(local_pack.get("probe_meta", {}).get("probe_total_seconds", 0.0))
                pack_profile_totals["probe_batch_size_total"] += int(local_pack.get("probe_meta", {}).get("probe_batch_size", 0))
                pack_profile_totals["local_pack_save_seconds"] += float(pack_save_seconds)
                pack_profile_totals["local_pack_count"] += 1

            if fedrecall_enabled:
                remove_fedrecall_bypass_hooks(bypass_result)

            logging.info("\nTerminating the local training of Client_{}".format(client_id))
            model, local_dataset_len_dict, previously_selected_clients_set, last_client_id = client.terminate_local_training(
                epoch, local_dataset_len_dict, previously_selected_clients_set)
            del client

            logging.info("Collecting the weights of clients and performing aggregation")

        client_metrics_csv = write_client_metrics_csv(output_dir, epoch, round_client_rows)
        client_metric_summary = summarize_client_metrics(round_client_rows)
        
        
        global_postagg_state = None

        if args.aggregation == 'homo':
            global_params = FedAvg(selected_client_ids,
                                   output_dir,
                                   local_dataset_len_dict,
                                   epoch,
                                   )
            global_postagg_state = global_params
            torch.save(global_params, os.path.join(output_dir, "adapter_model.bin"))
        else:
            global_params = FlexLoRA(selected_client_ids,
                                   output_dir,
                                   local_dataset_len_dict,
                                   epoch,
                                   )
            global_postagg_state = global_params
            torch.save(global_params, os.path.join(output_dir, "adapter_model.bin"))
            global_params = distribute_weight_fast(global_params, config_local)
        maybe_save_round_postagg_checkpoint(
            output_dir,
            epoch,
            global_postagg_state,
            args.save_round_postagg_checkpoints,
            selected_rounds=args.round_postagg_checkpoint_rounds,
        )
        fedrecall_round_summary = None
        if fedrecall_enabled:
            selected_weight_denom = float(sum(local_dataset_len_dict[int(client_id)] for client_id in selected_client_ids))
            client_weights = (
                {
                    int(client_id): float(local_dataset_len_dict[int(client_id)] / selected_weight_denom)
                    for client_id in selected_client_ids
                }
                if selected_weight_denom > 0
                else {int(client_id): 0.0 for client_id in selected_client_ids}
            )
            selected_caches, selection_rows, fedrecall_round_summary = select_round_caches(
                epoch=epoch,
                selected_client_ids=selected_client_ids,
                global_postagg_state=global_postagg_state,
                local_packs=local_packs,
                previous_caches=previous_caches,
                client_weights=client_weights,
                rho_max=float(args.fedrecall_rho_max),
                lambda_inject=float(args.fedrecall_lambda),
                eta_inject=float(getattr(args, 'fedrecall_eta', -1.0)),
                selector=args.fedrecall_selector,
                seed=int(args.seed),
                pre_local_eval_mean=float(local_eval_results / total_data_num) if total_data_num > 0 else 0.0,
                post_local_eval_mean=float(local_train_results / total_data_num) if total_data_num > 0 else 0.0,
                pack_overhead_seconds=float(pack_overhead_seconds),
                tail_start_quantile=float(getattr(args, 'fedrecall_tail_start_quantile', 0.0)),
                ablation_mode=str(getattr(args, 'fedrecall_ablation_mode', 'none')),
            )
            profiling = fedrecall_round_summary.setdefault("profiling", {})
            profiling.update({
                "local_pack_collect_total_seconds": float(pack_profile_totals.get("local_pack_collect_total_seconds", 0.0)),
                "local_pack_lora_copy_seconds": float(pack_profile_totals.get("local_pack_lora_copy_seconds", 0.0)),
                "local_pack_qr_seconds": float(pack_profile_totals.get("local_pack_qr_seconds", 0.0)),
                "local_pack_svd_seconds": float(pack_profile_totals.get("local_pack_svd_seconds", 0.0)),
                "probe_batch_build_seconds": float(pack_profile_totals.get("probe_batch_build_seconds", 0.0)),
                "probe_batch_move_seconds": float(pack_profile_totals.get("probe_batch_move_seconds", 0.0)),
                "probe_forward_backward_seconds": float(pack_profile_totals.get("probe_forward_backward_seconds", 0.0)),
                "probe_grad_extract_seconds": float(pack_profile_totals.get("probe_grad_extract_seconds", 0.0)),
                "probe_total_seconds": float(pack_profile_totals.get("probe_total_seconds", 0.0)),
                "probe_batch_size_total": int(pack_profile_totals.get("probe_batch_size_total", 0)),
                "local_pack_save_seconds": float(pack_profile_totals.get("local_pack_save_seconds", 0.0)),
                "local_pack_count": int(pack_profile_totals.get("local_pack_count", 0)),
                "local_pack_layer_count": int(pack_profile_totals.get("local_pack_layer_count", 0)),
                "local_pack_direction_count": int(pack_profile_totals.get("local_pack_direction_count", 0)),
            })
            fedrecall_round_summary["bypass_diagnostics"] = summarize_bypass_diagnostics(bypass_results)
            gate_seconds_total = float(fedrecall_round_summary["bypass_diagnostics"].get("gate_forward_seconds_total", 0.0))
            fedrecall_round_summary["feddgc_overhead_seconds"] = float(fedrecall_round_summary["feddgc_overhead_seconds"] + gate_seconds_total)
            cache_save_start = time.perf_counter()
            for selected_client_id, cache_payload in selected_caches.items():
                save_client_cache(output_dir, int(selected_client_id), cache_payload)
            cache_save_seconds = time.perf_counter() - cache_save_start
            metrics_write_start = time.perf_counter()
            write_selection_metrics_csv(output_dir, epoch, selection_rows)
            metrics_write_seconds = time.perf_counter() - metrics_write_start
            profiling["cache_save_seconds"] = float(cache_save_seconds)
            profiling["selection_metrics_write_seconds"] = float(metrics_write_seconds)
            fedrecall_round_summary["feddgc_total_runtime_seconds"] = float(
                fedrecall_round_summary["feddgc_overhead_seconds"] + cache_save_seconds + metrics_write_seconds
            )
            write_round_summary(output_dir, epoch, fedrecall_round_summary)
            update_run_summary(output_dir, args=args, round_summary=fedrecall_round_summary)
        last_epoch = epoch

        if args.local_checkpoint_retention_rounds != -1 and epoch >= args.local_checkpoint_retention_rounds:
            old_epoch = epoch - args.local_checkpoint_retention_rounds
            for client_id in range(args.num_clients):
                old_dir = os.path.join(output_dir, str(client_id),
                                       f"local_output_epoch_{old_epoch}")
                if os.path.exists(old_dir):
                    shutil.rmtree(old_dir)


        
      
        if args.eval_unseen_each_round:
            run_unseen_zero_shot(global_params, epoch)

        global_pre_train_loss = local_eval_results / total_data_num      
        global_post_train_loss = local_train_results / total_data_num    
        global_pre_train_rouge_L = local_eval_rouge_L / total_data_num   
        global_pre_train_rouge_1 = local_eval_rouge_1 / total_data_num   
        
        global_pre_train_accuracy = local_eval_accuracy / total_data_num if total_data_num > 0 else 0.0
        global_post_train_accuracy = local_train_accuracy / total_data_num if total_data_num > 0 else 0.0
        macro_avg_init_loss = float(client_metric_summary["mean_pre"])
        macro_avg_personalized_loss = float(client_metric_summary["mean_post"])
        macro_avg_local_gain = float(client_metric_summary["mean_gain"])
        weighted_avg_init_loss = float(global_pre_train_loss)
        weighted_avg_personalized_loss = float(global_post_train_loss)
        weighted_local_gain = float(global_pre_train_loss - global_post_train_loss)

        round_summary_main = {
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
        if args.task_type == 'seq_cls':
            round_summary_main.update({
                "weighted_avg_init_accuracy": float(global_pre_train_accuracy),
                "weighted_avg_personalized_accuracy": float(global_post_train_accuracy),
            })
        update_main_run_summary(output_dir, args, round_summary_main)
        
        if args.task_type == 'seq_cls':
            logging.info(
                f"Epoch {epoch}: pre_loss={global_pre_train_loss:.4f}, post_loss={global_post_train_loss:.4f}, "
                f"pre_acc={global_pre_train_accuracy:.4f}, post_acc={global_post_train_accuracy:.4f}"
            )
        else:
            logging.info(f"Epoch {epoch}: pre_loss={global_pre_train_loss:.4f}, post_loss={global_post_train_loss:.4f}, rouge_L={global_pre_train_rouge_L:.4f}")

        if args.early_stop:
            current_monitor_value = global_pre_train_accuracy if args.task_type == 'seq_cls' else global_pre_train_rouge_L
            if best_monitor_value < current_monitor_value:
                best_monitor_value = current_monitor_value
                best_round = epoch
                current_count = 0
            else:
                current_count += 1
            if current_count > patience:
                logging.info(f"Best round is {best_round} with pre_train_{monitor_name} {best_monitor_value}")
                stop_training = True
                break

    finalize_main_run_summary(output_dir)

def main():
    args = read_options()
    if args.baseline in ('fedavg', 'fedrecall') and args.task_type == 'causal_lm':
        from baseline.fedit_entry import run_fedit

        return run_fedit(globals(), _run_main, args)
    return _run_main(args)


def _run_main(args):
    if args.baseline == 'fedsa_lora' and args.resume_epoch:
        raise NotImplementedError(
            "Start a new run without --resume_epoch."
        )
    seed_torch(args.seed)
    if not os.path.exists(args.session_name):
        os.makedirs(args.session_name)
    if args.output_dir:
        if not os.path.exists(os.path.join(args.output_dir, args.session_name)):
            os.makedirs(os.path.join(args.output_dir, args.session_name))
        logging.basicConfig(filename=os.path.join(args.output_dir, args.session_name, '../result.log'),
                            level=logging.INFO,
                            format='%(message)s')
    else:
        logging.basicConfig(filename=os.path.join(args.session_name, '../result.log'),
                            level=logging.INFO,
                            format='%(message)s')
    logging.info("Initial training parameters %s", args)
    print(args)
    
  



    data_path = os.path.join(args.data_path, str(args.num_clients))
    if args.output_dir:
        output_dir = os.path.join(args.output_dir, args.session_name, args.aggregation)
    else:
        output_dir = os.path.join(args.session_name, args.aggregation)

    if args.baseline == 'local_only_lora':
        from baseline.local_only_lora import run_local_only_lora

        run_local_only_lora(args, data_path=data_path, output_dir=output_dir)
        return
    if args.baseline == 'ditto_lora':
        from baseline.ditto_lora import run_ditto_lora

        run_ditto_lora(args, data_path=data_path, output_dir=output_dir)
        return
    if args.baseline == 'ffa_lora':
        from baseline.ffa_lora import run_ffa_lora

        run_ffa_lora(args, data_path=data_path, output_dir=output_dir)
        return
    if args.baseline == 'fedsa_lora':
        from baseline.fedsa_lora import run_fedsa_lora

        run_fedsa_lora(args, data_path=data_path, output_dir=output_dir)
        return
    if args.baseline == 'flora':
        from baseline.flora import run_flora

        run_flora(args, data_path=data_path, output_dir=output_dir)
        return
    if args.baseline == 'fedex_lora':
        from baseline.fedex_lora import run_fedex_lora

        run_fedex_lora(args, data_path=data_path, output_dir=output_dir)
        return
    if args.baseline == 'feddpa_lora':
        from baseline.feddpa_lora import run_feddpa_lora

        run_feddpa_lora(args, data_path=data_path, output_dir=output_dir)
        return
    if args.baseline == 'fdlora':
        from baseline.fdlora import run_fdlora

        run_fdlora(args, data_path=data_path, output_dir=output_dir)
        return

    # set up the global model & toknizer
    model, tokenizer = model_and_tokenizer(
        global_model=args.global_model,
        task_type=args.task_type,
        glue_task=args.glue_task,
        baseline=args.baseline,
        device_map='auto',
        pad_token_id_override=args.pad_token_id_override,
        model_torch_dtype=args.model_torch_dtype,
    )
    target_modules = resolve_lora_target_modules(args)

    prompter = Prompter(args.prompt_template_name)

    config_types = {
        'Type_0': {'q_proj': 8, 'v_proj': 8, 'k_proj': 8, 'o_proj': 8, 'gate_proj': 8, 'down_proj': 8, 'up_proj': 8},
        'Type_1': {'q_proj': 128, 'v_proj': 128, 'k_proj': 128, 'o_proj': 128, 'gate_proj': 128, 'down_proj': 128,
                   'up_proj': 128},
        'Type_2': {'q_proj': 30, 'v_proj': 30, 'k_proj': 30, 'o_proj': 30, 'gate_proj': 128, 'down_proj': 128,
                   'up_proj': 128},
        'Type_3': {'q_proj': 30, 'v_proj': 30, 'k_proj': 30, 'o_proj': 30, 'gate_proj': 30, 'down_proj': 30,
                   'up_proj': 30}, }
    config_local = get_peft(config_types, num_clients=args.num_clients, strategy=args.aggregation)

    logging.info(config_local)

    logging.info("Resolved LoRA target modules: %s", target_modules)
    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="SEQ_CLS" if args.task_type == 'seq_cls' else "CAUSAL_LM",
    )
    model = get_peft_model(model, config, adapter_name = 'local')
    log_trainable_parameter_summary(model)
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    FL_training(model, tokenizer, prompter, data_path, output_dir, args, config_local=config_local, config=config, config_types=config_types)


if __name__ == "__main__":
    main()
