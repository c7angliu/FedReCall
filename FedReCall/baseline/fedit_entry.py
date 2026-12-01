"""FedIT entry adapters for the Transformers 4.31 runtime."""

import copy
from importlib.metadata import version
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PRE_LOCAL_REFERENCE_PADDING_ID = 1829


def make_client_class(base_client):
    class FedITClient(base_client):
        def test(self, *args, **kwargs):
            previous = getattr(self, '_fedit_pre_local_eval', False)
            self._fedit_pre_local_eval = True
            try:
                return super().test(*args, **kwargs)
            finally:
                self._fedit_pre_local_eval = previous

        def build_compute_metrics(self):
            compute_metrics = super().build_compute_metrics()
            if self.task_type != 'causal_lm' or not getattr(self, '_fedit_pre_local_eval', False):
                return compute_metrics

            def pre_local_metrics(prediction):
                adjusted = copy.copy(prediction)
                adjusted.label_ids = np.array(prediction.label_ids, copy=True)
                adjusted.label_ids[adjusted.label_ids == -100] = PRE_LOCAL_REFERENCE_PADDING_ID
                return compute_metrics(adjusted)

            return pre_local_metrics

    return FedITClient


def make_model_builder(base_builder, resolve_pad_token_id):
    def model_and_tokenizer(
        global_model,
        task_type='causal_lm',
        glue_task=None,
        baseline='fedavg',
        device_map='auto',
        pad_token_id_override=None,
        model_torch_dtype='default',
    ):
        if task_type != 'causal_lm':
            return base_builder(
                global_model=global_model, task_type=task_type, glue_task=glue_task,
                baseline=baseline, device_map=device_map,
                pad_token_id_override=pad_token_id_override, model_torch_dtype=model_torch_dtype,
            )

        if int(os.environ.get('WORLD_SIZE', 1)) != 1:
            device_map = {'': int(os.environ.get('LOCAL_RANK') or 0)}
        tokenizer = AutoTokenizer.from_pretrained(global_model)
        tokenizer.pad_token_id = resolve_pad_token_id(
            tokenizer, task_type=task_type, baseline=baseline, override=pad_token_id_override,
        )
        dtype_map = {
            'auto': 'auto', 'float16': torch.float16,
            'bfloat16': torch.bfloat16, 'float32': torch.float32,
        }
        model_load_kwargs = {'device_map': device_map, 'trust_remote_code': True}
        if model_torch_dtype != 'default':
            model_load_kwargs['torch_dtype'] = dtype_map[model_torch_dtype]
        model = AutoModelForCausalLM.from_pretrained(global_model, **model_load_kwargs)
        tokenizer.padding_side = 'left'
        model.config.pad_token_id = tokenizer.pad_token_id
        return model, tokenizer

    return model_and_tokenizer


def run_fedit(namespace, entry, args):
    if args.baseline not in ('fedavg', 'fedrecall') or args.task_type != 'causal_lm':
        raise ValueError('The FedIT entry supports causal_lm with fedavg or fedrecall.')
    required = {'transformers': '4.31.0', 'tokenizers': '0.13.3'}
    for package, expected in required.items():
        actual = version(package)
        if actual != expected:
            raise RuntimeError(f'FedIT requires {package}=={expected}; found {actual}.')

    original_client = namespace['GeneralClient']
    original_builder = namespace['model_and_tokenizer']
    namespace['GeneralClient'] = make_client_class(original_client)
    namespace['model_and_tokenizer'] = make_model_builder(original_builder, namespace['resolve_pad_token_id'])
    try:
        return entry(args)
    finally:
        namespace['GeneralClient'] = original_client
        namespace['model_and_tokenizer'] = original_builder
