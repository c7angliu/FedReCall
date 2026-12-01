# FedReCall

Official implementation of **FedReCall: Recalling Client-Specific Directions in Federated LoRA Fine-tuning**.

## Project Structure

```text
.
├── FedReCall/
│   ├── main.py                            # Training entry point and method selection
│   ├── baseline/                          # Baselines and plug-in integrations
│   ├── fed_utils/                         # Client training, aggregation, and directional memory
│   ├── templates/alpaca.json               # Prompt template
│   └── utils/prompter.py                  # Prompt construction
├── requirements.txt                       # Dependencies and installation commands
├── README.md                              # Usage
└── LICENSE                                # License
```

## Installation

Use Python 3.10. Install dependencies with the command for your method at the top of `requirements.txt`. Use separate environments for the two method groups.

Then install Hugging Face Evaluate from this repository's root:

```bash
git clone https://github.com/huggingface/evaluate.git evaluate
pip install -e ./evaluate
```

## Quick Start

The client datasets are derived from [Super-Natural Instructions (SuperNI)](https://github.com/allenai/natural-instructions).

Prepare the base model and client data. Place the data in `DATA_ROOT/50/`, with `local_training_i.json`, `local_eval_i.json`, and `local_test_i.json` for each client. Each example contains the `instruction`, `input`, and `output` fields.

The following example runs **FFA-LoRA + FedReCall**:

```bash
cd FedReCall

python main.py \
  --global_model /path/to/LLaMA-1B-dj-refine-150B \
  --data_path /path/to/data \
  --output_dir ../outputs \
  --baseline ffa_lora \
  --num_clients 50 --client_selection_frac 0.1 \
  --num_communication_rounds 30 --early_stop False \
  --local_learning_rate 0.01 --local_optim sgd \
  --lora_r 32 --lora_alpha 32 \
  --seed 42 --client_selection_seed 42 \
  --fedrecall_enabled True --fedrecall_eta 20 \
  --fedrecall_use_ba True \
  --eval_unseen_each_round False
```

Replace the model and data paths with your local paths.

Use `ffa_lora`, `fedsa_lora`, and `flora` for FFA-LoRA, FedSA-LoRA, and FLoRA, respectively. To run a baseline without FedReCall, omit `--fedrecall_enabled True`.

Use `--baseline fedavg` for FedIT and `--baseline fedrecall` for FedIT + FedReCall.

Run `python main.py --help` for additional arguments.

## Acknowledgements

Parts of the training code are based on [FlexLoRA](https://github.com/alibaba/FederatedScope/tree/FlexLoRA). Thanks to the FlexLoRA authors for open-sourcing their code!

## License

This project is licensed under Apache-2.0. Third-party dependencies retain their original copyright and license notices.
