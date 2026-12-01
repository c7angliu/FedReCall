import transformers
import os
from datasets import load_dataset
import copy
import math
from collections import OrderedDict
import torch
from peft import (
    get_peft_model_state_dict,
)
from .adaptive_peft import tokenize
import logging
import evaluate
import numpy as np

GLUE_TASK_INFO = {
    "sst2":  {"text_cols": ["sentence"],                "num_labels": 2},
    "qnli":  {"text_cols": ["question", "sentence"],    "num_labels": 2},
    "mnli":  {"text_cols": ["premise", "hypothesis"],   "num_labels": 3},
    "qqp":   {"text_cols": ["question1", "question2"],  "num_labels": 2},
    "rte":   {"text_cols": ["sentence1", "sentence2"],  "num_labels": 2},
}


class GeneralClient:
    def __init__(self, client_id, model, tokenizer, prompter, data_path, output_dir, cutoff_len=512, train_on_inputs=True,
                 cache_dir = None, hetero_lora = False, optim = 'adamw_torch',
                 task_type='causal_lm', glue_task=None):
        self.client_id = client_id
        self.model = model
        self.tokenizer = tokenizer
        self.prompter = prompter
        self.task_type = task_type
        self.glue_task = glue_task
        self.local_data_path = os.path.join(data_path, "local_training_{}.json".format(self.client_id))
        self.eval_data_path = os.path.join(data_path, "local_eval_{}.json".format(self.client_id))
        self.test_data_path = os.path.join(data_path, "local_test_{}.json".format(self.client_id))
        self.local_data = load_dataset("json", data_files=self.local_data_path, cache_dir = cache_dir)
        self.eval_data = load_dataset("json", data_files=self.eval_data_path, cache_dir = cache_dir)
        self.test_data = load_dataset("json", data_files=self.test_data_path, cache_dir=cache_dir)
        self.output_dir = output_dir
        self.local_output_dir = os.path.join(self.output_dir, "trainer_saved", "local_output_{}".format(self.client_id))
        self.train_on_inputs = train_on_inputs
        self.cutoff_len = cutoff_len
        self.hetero_lora = hetero_lora
        self.optim = optim

    def build_data_collator(self, tokenizer=None):
        tokenizer = tokenizer or self.tokenizer
        if self.task_type == 'seq_cls':
            return transformers.DataCollatorWithPadding(tokenizer, return_tensors="pt")
        return transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        )

    def build_compute_metrics(self):
        if self.task_type == 'seq_cls':
            def compute_metrics(pred):
                preds = np.argmax(pred.predictions, axis=-1)
                acc = float((preds == pred.label_ids).mean())
                return {'accuracy': round(acc, 4)}

            return compute_metrics

        def compute_metrics(pred):
            labels_ids = pred.label_ids
            labels_ids[labels_ids == -100] = self.tokenizer.pad_token_id
            predictions = pred.predictions
            if isinstance(predictions, (tuple, list)):
                predictions = predictions[0]
            if predictions.ndim == labels_ids.ndim + 1:
                pred_ids = np.argmax(predictions, axis=-1)
            else:
                # Trainer pads variable-length prediction batches with -100.
                # Full padded logits previously produced token 0 under argmax,
                # so map the compressed padding to 0 to preserve that behavior.
                pred_ids = np.where(predictions < 0, 0, predictions)
            pred_str = self.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
            label_str = self.tokenizer.batch_decode(labels_ids, skip_special_tokens=True)
            rouge = evaluate.load('../evaluate/metrics/rouge/rouge.py')
            rouge_output = rouge.compute(predictions=pred_str, references=label_str, use_aggregator=True)
            return {
                'rouge1': round(rouge_output["rouge1"], 4),
                'rouge2': round(rouge_output["rouge2"], 4),
                'rougeL': round(rouge_output["rougeL"], 4),
                'rougeLsum': round(rouge_output["rougeLsum"], 4)
            }

        return compute_metrics

    def build_preprocess_logits_for_metrics(self):
        if self.task_type == 'seq_cls':
            return None

        def preprocess_logits_for_metrics(logits, labels):
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            return logits.argmax(dim=-1)

        return preprocess_logits_for_metrics
    
    def _tokenize_classification(self, data_point):
        text_a = str(data_point.get("text_a", ""))
        text_b = data_point.get("text_b", None)
        if text_b is not None:
            text_b = str(text_b)
        encoded = self.tokenizer(
            text_a, text_b,
            max_length=self.cutoff_len,
            truncation=True,
        )
        encoded["labels"] = int(data_point["label"])
        return encoded

    def generate_and_tokenize_prompt(self, data_point):
        if self.task_type == 'seq_cls':
            return self._tokenize_classification(data_point)
        full_prompt = self.prompter.generate_prompt(
            data_point["instruction"],
            data_point["input"],
            data_point["output"],
        )
        tokenized_full_prompt = tokenize(self.tokenizer, full_prompt, cutoff_len=self.cutoff_len, add_eos_token=True)
        if not self.train_on_inputs:
            user_prompt = self.prompter.generate_prompt(
                data_point["instruction"], data_point["input"]
            )
            tokenized_user_prompt = self.tokenize(user_prompt, add_eos_token=False)
            user_prompt_len = len(tokenized_user_prompt["input_ids"])

            tokenized_full_prompt["labels"] = [
                                                  -100
                                              ] * user_prompt_len + tokenized_full_prompt["labels"][
                                                                    user_prompt_len:
                                                                    ]  
        return tokenized_full_prompt

    def preprare_local_dataset(self, local_val_set_size=0):
        if local_val_set_size > 0:
            local_train_val = self.local_data["train"].train_test_split(
                test_size=local_val_set_size, shuffle=True, seed=42
            )
            train_remove_columns = local_train_val["train"].column_names
            eval_remove_columns = local_train_val["test"].column_names
            self.local_train_dataset = (
                local_train_val["train"].shuffle().map(
                    self.generate_and_tokenize_prompt,
                    remove_columns=train_remove_columns,
                )
            )
            self.local_eval_dataset = (
                local_train_val["test"].shuffle().map(
                    self.generate_and_tokenize_prompt,
                    remove_columns=eval_remove_columns,
                )
            )
        else:
            train_remove_columns = self.local_data["train"].column_names
            eval_remove_columns = self.eval_data["train"].column_names
            test_remove_columns = self.test_data["train"].column_names
            self.local_train_dataset = self.local_data["train"].shuffle().map(
                self.generate_and_tokenize_prompt,
                remove_columns=train_remove_columns,
            )
            self.local_eval_dataset = self.eval_data["train"].shuffle().map(
                self.generate_and_tokenize_prompt,
                remove_columns=eval_remove_columns,
            )
            self.local_test_dataset = self.test_data["train"].shuffle().map(
                self.generate_and_tokenize_prompt,
                remove_columns=test_remove_columns,
            )
        self.local_val_set_size = len(self.local_eval_dataset)

    def build_local_trainer(self,
                            tokenizer,
                            local_micro_batch_size,
                            gradient_accumulation_steps,
                            local_num_epochs,
                            local_learning_rate,
                            group_by_length,
                            warmup=0,
                            lambd=None,
                            reg = None,
                            local_max_steps=-1,
                            lr_decay=True):
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        ddp = world_size != 1

        class reg_Trainer(transformers.Trainer):
            def compute_loss(self, model, inputs, return_outputs=False):
                outputs = model(**inputs)
                loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
                regularizer = 0
                count = 0
                for name, param in self.model.named_parameters():
                    if param.requires_grad:
                        rank = min(param.data.shape[0], param.data.shape[1])
                        prune_rank = round(0.99 * rank)
                        if 'lora_A' in name:
                            prune_norm_A = torch.norm(param.data[prune_rank:, :])
                        else:
                            prune_norm_B = torch.norm(param.data[:, prune_rank:])
                        if count != 2:
                            count += 1
                        if count == 2:
                            regularizer += prune_norm_A.to('cpu') * prune_norm_B.to('cpu')
                            count = 0

                loss += lambd * regularizer
                return (loss, outputs) if return_outputs else loss
       
        compute_metrics = self.build_compute_metrics()
        data_collator = self.build_data_collator(tokenizer)
        if ddp:
            gradient_accumulation_steps = gradient_accumulation_steps // world_size
        num_train_batches = math.ceil(len(self.local_train_dataset) / max(1, local_micro_batch_size))
        epoch_update_steps = math.ceil(num_train_batches / max(1, gradient_accumulation_steps))
        requested_steps = max(1, int(local_num_epochs)) * epoch_update_steps
        effective_max_steps = -1
        evaluation_strategy = "epoch"
        eval_steps = None
        if local_max_steps is not None and int(local_max_steps) > 0 and requested_steps > int(local_max_steps):
            effective_max_steps = int(local_max_steps)
            evaluation_strategy = "steps"
            eval_steps = effective_max_steps
        self.train_args = transformers.TrainingArguments(
            per_device_train_batch_size=local_micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=warmup,
            num_train_epochs=local_num_epochs,
            max_steps=effective_max_steps,
            learning_rate=local_learning_rate,
            lr_scheduler_type="linear" if bool(lr_decay) else "constant",
            do_train=True,
            do_eval=True,
            # fp16=True,
            logging_steps=1,
            optim=self.optim,
            # optim="adamw_torch",
            evaluation_strategy=evaluation_strategy,
            eval_steps=eval_steps,
            save_strategy="no",
            output_dir=self.local_output_dir,
            # save_total_limit=1,
            # load_best_model_at_end=True,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            dataloader_drop_last=False,
            report_to="none",
        )
        trainer_cls = reg_Trainer if self.hetero_lora else transformers.Trainer
        trainer_kwargs = dict(
            model=self.model,
            train_dataset=self.local_train_dataset,
            eval_dataset=self.local_eval_dataset,
            args=self.train_args,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            preprocess_logits_for_metrics=self.build_preprocess_logits_for_metrics(),
        )
        self.local_trainer = trainer_cls(**trainer_kwargs)

    def initiate_local_training(self):
        self.model.config.use_cache = False
        self.params_dict_old = copy.deepcopy(
            OrderedDict((name, param.detach()) for name, param in self.model.named_parameters() if
                        param.requires_grad))
        self.params_dict_new = OrderedDict(
            (name, param.detach()) for name, param in self.model.named_parameters() if
            param.requires_grad)
        self.model.state_dict = (
            lambda instance, *_, **__: get_peft_model_state_dict(
                instance, self.params_dict_new, "lora"
            )
        ).__get__(self.model, type(self.model))

    def train(self):
        result = self.local_trainer.train()
        logging.info(self.local_trainer.state.log_history[-2])
        logging.info(self.local_trainer.state.log_history[-1])
        logging.info(result.metrics)

        return self.local_trainer.state.log_history[-2]

    def test(self, epoch, local_micro_batch_size):
        test_args = transformers.TrainingArguments(
            output_dir=self.output_dir,
            do_train=False,
            do_eval=True,
            per_device_eval_batch_size=local_micro_batch_size,
            dataloader_drop_last=False,
            eval_accumulation_steps=4,
            report_to="none",
        )

        compute_metrics = self.build_compute_metrics()
        data_collator = self.build_data_collator(self.tokenizer)

        tester = transformers.Trainer(
            model=self.model,
            args=test_args,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            preprocess_logits_for_metrics=self.build_preprocess_logits_for_metrics(),
        )
        eval_dataset = self.local_eval_dataset
        eval_results = tester.evaluate(eval_dataset)
        logging.info('For client ' + str(self.client_id) + ', the eval result is:')
        logging.info(eval_results)
        return eval_results
 

    def terminate_local_training(self, epoch, local_dataset_len_dict, previously_selected_clients_set):
       
        local_dataset_len_dict[self.client_id] = len(self.local_train_dataset)
        # new_adapter_weight = self.model.state_dict()
        lora_params = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                lora_params[name] = param.detach().clone()

        single_output_dir = os.path.join(self.output_dir, str(self.client_id), "local_output_epoch_{}".format(epoch))
        os.makedirs(single_output_dir, exist_ok=True)
        torch.save(lora_params, single_output_dir + "/pytorch_model.bin")

        # older_adapter_weight = get_peft_model_state_dict(self.model, self.params_dict_old, "global")
        # set_peft_model_state_dict(self.model, older_adapter_weight, "global")
        #回滚
        _ = self.model.load_state_dict(self.params_dict_old, strict=False)
        previously_selected_clients_set = previously_selected_clients_set | set({self.client_id})
        last_client_id = self.client_id

        return self.model, local_dataset_len_dict, previously_selected_clients_set, last_client_id

