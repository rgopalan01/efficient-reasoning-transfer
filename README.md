# Efficient Reasoning and Cognitive Flexibility

This course project asks whether rewarding a language model for shorter answers changes its
ability to transfer logical reasoning across controlled puzzle variants. We trained three
independently initialized LoRA adapters for `Qwen/Qwen3-1.7B` with Group Relative Policy
Optimization (GRPO):

- accuracy reward only (`gamma = 0`),
- accuracy minus a moderate length cost (`gamma = 0.4`), and
- accuracy minus a stronger length cost (`gamma = 0.6`).

The reward was

```text
R = exact_accuracy - gamma * completion_tokens / 4096
```

The experiment used procedurally generated Knights-and-Knaves puzzles and an exact Boolean
verifier. Each held-out family contained an original puzzle, a surface-renamed version with the
same solution, and a changed-premise version with a different solution. This separates surface
invariance from adaptation to a meaningful structural change.

## Main finding

On 36 held-out instances from 12 puzzle families, the accuracy-only adapter reached 97.2%
accuracy and averaged 1,639 completion tokens. The `gamma = 0.4` and `gamma = 0.6` adapters each
reached 94.4% accuracy and averaged 1,662 and 1,605 tokens, respectively. Family-clustered 95%
bootstrap intervals for both token differences included zero. All three conditions solved every
changed-premise puzzle and never reused the obsolete original assignment.

The study therefore found clear adaptation to changed premises, but it did not establish that the
tested length penalties reliably shortened responses. This is a small, single-seed course study;
completion length is only a proxy for externalized reasoning cost, not a direct measure of human
or model-internal cognitive effort.

## Repository guide

```text
README.md                  project overview and reproduction instructions
experiments.md             concise final protocol, results, and implementation decisions
configs/                   1.7B/T4 pilot and main experiment configurations
notebooks/colab.ipynb      complete Colab workflow, from setup through analysis
src/effreason/data.py      puzzle generation, transformations, exact oracle, and audits
src/effreason/scoring.py   strict answer parser and token-normalized reward
src/effreason/modeling.py  pinned model/tokenizer loading and LoRA attachment
src/effreason/train.py     resumable GRPO training
src/effreason/evaluate.py  resumable held-out evaluation
src/effreason/calibrate.py development-only budget and gamma utilities
src/effreason/analyze.py   metrics, family bootstrap intervals, and diagnostic figures
tests/                     CPU tests plus a GPU-marked trainer integration test
results/                   final summary tables and report figures
```

Generated datasets, model checkpoints, adapters, raw predictions, and analysis caches are not
stored in Git because they are reproducible and/or large. They are written to `data/generated/`,
`runs/`, and `analysis/`, which are ignored by Git. The compact final measurements and figures
used in the report are retained in `results/`.

For a quick review, read this file, [experiments.md](experiments.md), the two
`configs/t4_main_*.yaml` files, and [results/README.md](results/README.md). The Colab notebook
shows the exact execution order.

## Setup

Python 3.11 or newer is required. CPU-only setup is sufficient for data generation, tests, and
analysis:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'

ruff check .
pytest -m 'not gpu'
```

GPU training additionally requires:

```bash
python -m pip install -e '.[train,dev]'
```

The completed experiment used FP16 on a Colab T4 GPU. The model is pinned to revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.

## Recommended execution: Colab

Open the [Colab notebook](https://colab.research.google.com/github/rgopalan01/efficient-reasoning-transfer/blob/main/notebooks/colab.ipynb), select a GPU runtime, and run the cells in order. The notebook:

1. clones or updates the repository and installs dependencies;
2. builds and audits deterministic puzzle data;
3. verifies the model and answer format;
4. records the development-only budget evidence;
5. freezes the main dataset before test access;
6. trains the matched `gamma = 0`, `0.4`, and `0.6` adapters for 20 GRPO steps;
7. evaluates the frozen main and harder test sets; and
8. computes metrics, family-clustered intervals, figures, and backups.

Evaluation writes each prediction atomically and resumes an identical command automatically.
Training saves a checkpoint after every optimization step; every notebook training command uses
`--resume auto`.

## Core command-line workflow

The notebook is authoritative, but the main commands are shown here for clarity.

Build, audit, and freeze the main dataset:

```bash
python -m effreason.data build --config configs/t4_main_accuracy.yaml --allow-main
python -m effreason.data audit \
  --manifest data/generated/qwen3_1_7b_t4_main_v1/manifest.json
python -m effreason.data freeze \
  --manifest data/generated/qwen3_1_7b_t4_main_v1/manifest.json
```

Training follows this pattern (use separate output directories and set `--gamma` to `0.4` or
`0.6` for the two efficiency conditions):

```bash
python -m effreason.train \
  --config configs/t4_main_accuracy.yaml \
  --phase main --allow-main --completion-budget 4096 \
  --seed 11 --max-steps 20 \
  --output runs/main/accuracy_seed11_steps20 \
  --resume auto
```

Evaluation follows this pattern:

```bash
python -m effreason.evaluate \
  --config configs/t4_main_accuracy.yaml --allow-main \
  --adapter runs/main/accuracy_seed11_steps20/adapter \
  --condition accuracy_main --gamma 0 --completion-budget 4096 \
  --samples-per-example 1 --split test \
  --output runs/main/accuracy_seed11_steps20_test
```

Analyze matched saved prediction directories:

```bash
python -m effreason.analyze \
  --run-dirs \
    runs/main/accuracy_seed11_steps20_test \
    runs/main/efficiency_g04_seed11_steps20_test \
    runs/main/efficiency_g06_seed11_steps20_test \
  --output analysis/main_test
```

Run `python -m effreason.<module> --help` for all options. Main data construction and training
require `--allow-main` to prevent accidental test-set creation or access during development.

## Methodological safeguards

- The local oracle enumerates assignments and accepts only puzzles with one exact solution.
- Surface variants preserve the logical structure and solution; premise variants must change the
  solution while remaining uniquely solvable.
- Structurally related records remain in one split to reduce leakage.
- The parser requires one final `<answer>...</answer>` JSON object containing every visible name.
- Completion length comes from generated token IDs and excludes the prompt and padding.
- Main comparisons share the model revision, data, prompt, decoding settings, training steps,
  seed, LoRA rank, and evaluation procedure; only the reward coefficient changes.
- Uncertainty intervals resample complete puzzle families rather than treating related variants
  as independent observations.

No human participants, personal data, or sensitive data were used.

## Upstream software

- [Reasoning Gym](https://github.com/open-thought/reasoning-gym)
- [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)
- [Hugging Face TRL](https://huggingface.co/docs/trl/grpo_trainer)
- [Hugging Face PEFT](https://huggingface.co/docs/peft/developer_guides/lora)

The repository is released under the [MIT License](LICENSE).
