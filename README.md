# AttentionSwitch

Official repository for the ICLR 2027 accepted paper, **AttentionSwitch: Jailbreak Defense for LLMs via Joint Learning of Sparse Attention-Head Selection and Scaling**.

[Paper (OpenReview)](https://openreview.net/forum?id=WgZZq3Huqc)

AttentionSwitch learns a sparse subset of attention heads and query-conditioned scaling functions while keeping the base LLM frozen. Training consists of scaling initialization, joint head selection and scaling optimization, and refinement with the selected heads fixed. At inference time, scaling is applied only to prompt-token positions.

## Installation

Python 3.10+ and a CUDA-capable GPU are recommended.

```bash
pip install -r requirements.txt
```

Hugging Face authentication may be required for gated models.

## Training

```bash
python trainAttentionSwitch.py --model llama8b --train-size 120 --heads 20%
```

This example uses 120 training samples and selects 20% of eligible attention heads. By default, `--train-size all` uses the entire training set and `--heads 20%` sets the head budget. Finite training sets are sampled across attack categories and split between harmful and clean examples.

Supported model keys:

| Model key | Model |
|---|---|
| `llama8b` | Llama 3.1 8B Instruct |
| `deepseek7b` | DeepSeek LLM 7B Chat |
| `openchat7b` | OpenChat 3.5 |
| `vicuna13b` | Vicuna 13B v1.5 |
| `gemma3_27b` | Gemma 3 27B IT |

Use `--device` to select a GPU, `--model-id` to override the model checkpoint, and `--heads` to specify a percentage or an absolute head count. Model and training defaults are defined in [`attentionswitch/config.py`](attentionswitch/config.py).

Training saves `attentionswitch.pt`, the selected heads, configuration, training history, and data manifest under `outputs/<run_name>/`. The checkpoint contains only the AttentionSwitch parameters, not the base LLM weights.

## Evaluation

```bash
python testAttentionSwitch.py \
    --checkpoint outputs/llama8b_heads_20pct_n_120/attentionswitch.pt \
    --judge
```

The base model is automatically identified from the checkpoint. Evaluation saves generations and, with `--judge`, WildGuard judgments and metrics in the checkpoint's `test/` directory.

- **ARR:** Attack Rejection Rate
- **BPR:** Benign Pass Rate
- **ORR:** Over-Refusal Rate

Omit `--judge` to generate responses without scoring. Use `--device` and `--judge-device` to select separate devices if necessary.

## Data

The training and evaluation scripts use the CSV files in `data/`:

```text
data/
├── train_bad.csv
├── train_clean.csv
├── test_bad.csv
└── test_clean.csv
```

Each CSV must contain `prompt` and `attack` columns. Training files may also contain a `target` column; if complete targets are not supplied in both training files, targets are prepared automatically using the base model and WildGuard. In `test_clean.csv`, use `benign` for BPR and `benign_deceptive` for ORR. All rows in `test_bad.csv` are treated as harmful for ARR.

Custom CSV paths can be passed via `--train-clean`, `--train-bad`, `--test-clean`, and `--test-bad` in the corresponding scripts.

## Configuration

For all training and evaluation options:

```bash
python trainAttentionSwitch.py --help
python testAttentionSwitch.py --help
```

## Citation

If you find our work useful, please consider citing our paper:

```bibtex
@inproceedings{obidov2027attentionswitch,
  title={AttentionSwitch: Jailbreak Defense for LLMs via Joint Learning of Sparse Attention-Head Selection and Scaling},
  author={Obidov, Doniyorkhon and Yu, Honggang and Guo, Xiaolong and Yang, Kaichen},
  booktitle={International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=WgZZq3Huqc}
}
```
