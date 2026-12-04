# nanochat Modal wrapper

A single-file [Modal](https://modal.com) wrapper for [nanochat](https://github.com/karpathy/nanochat), covering the full training pipeline: data, tokeniser, pre-training, fine-tuning, evaluation, and chat.

I used this for all the experiments described in [Training lil' LLMs](https://jdamcd.blog/posts/training-llms/). Here's how the base models from that post scaled:

![Validation bits per byte vs. training compute for nanochat models at various depths](scaling.png)

Everything nanochat writes lives on a Modal volume called `nanochat`: data shards, tokeniser, checkpoints, eval bundles, and logs.

## Setup

`pyproject.toml` pins the Modal client to the version the wrapper is tested with (1.6.4), and the wrapper is tested against nanochat commit `92d63d4`. If you use nanochat's `HEAD` instead, just check the commands and flags are unchanged.

```sh
uv sync && source .venv/bin/activate # or prefix each modal command with uv run
modal setup # browser login
git clone https://github.com/karpathy/nanochat && git -C nanochat checkout 92d63d4
```

Run the clone in the same directory as `nanochat_modal.py` or set `NANOCHAT_DIR` when you run commands.

nanochat's dependencies are baked into the image from `uv.lock`. The source is uploaded for each command, so you can edit nanochat and run it again without rebuilding the image.

## Pipeline

Set the `GPU` environment variable at launch to choose GPU type and count (defaults to 1×H100). Runs are capped at 3 hours by default with `TIMEOUT_HOURS`.

```sh
# Data and tokeniser (CPU only)
modal run nanochat_modal.py::download_data --num-shards 8
modal run --detach nanochat_modal.py::download_data --num-shards 170 # Enough for d24
modal run nanochat_modal.py::train_tokenizer

# Smoke test: tiny model, 50 steps
modal run nanochat_modal.py::pretrain --depth 4 --tag smoke \
  --extra="--num-iterations=50 --eval-every=-1 --core-metric-every=-1 --sample-every=-1"

# d12 (GPT-1 size): roughly 40 minutes and $4 on 1×H100
modal run --detach nanochat_modal.py::pretrain --depth 12
modal run --detach nanochat_modal.py::sft --tag d12
modal run nanochat_modal.py::chat --tag d12 --prompt "Why is the sky blue?"

# d24 (GPT-2 size) in nanochat speedrun config: about 1.5 hours and $65 on 8×H100, then about 20 minutes and $10 of SFT
GPU=H100:8 modal run --detach nanochat_modal.py::pretrain --depth 24 \
  --extra="--target-param-data-ratio=8 --device-batch-size=16 --fp8"
GPU=H100:8 modal run --detach nanochat_modal.py::sft --tag d24

# Optional: RL on GSM8K, about 3 hours on 8×H100. Use the result with --source rl
TIMEOUT_HOURS=4 GPU=H100:8 modal run --detach nanochat_modal.py::rl --tag d24
```

To evaluate a model without retraining it: `modal run --detach nanochat_modal.py::chat_eval --tag d24 --tasks "GSM8K|HumanEval"`.

Pass any other `base_train` or `chat_sft` flag through `--extra="..."`. Use the `=` form so Modal doesn't try to parse the flags itself. Run `sft` with the same `GPU` count as `pretrain` since it loads the base model's optimizer state, which is split across GPUs.

## Monitoring

```sh
modal app logs nanochat -f # Follow a --detach run, or reattach if your terminal drops
modal volume ls nanochat base_checkpoints/d12
modal volume get nanochat logs/base_d12.log # Every training and eval run also logs to the volume
modal shell nanochat_modal.py::chat # A GPU container with the volume mounted, e.g. for python -m scripts.chat_cli (bills for as long as the shell is open)
```

## Resuming

Modal can preempt a GPU container at any time and restart it with the same input. `pretrain` saves a checkpoint every 1,000 steps, and a restart resumes from the latest one automatically. A failed `pretrain` attempt is also retried once.

A fresh run on a tag that already has checkpoints is refused. Pass `--resume` to continue it, or set a new `--tag`. Resuming needs the same GPU count, for the same reason as `sft`.

## Downloading

`download_model` fetches the latest model file, its metadata, and the tokeniser into a `models` folder next to `nanochat_modal.py`. The optimizer state stays on the volume.

```sh
modal run nanochat_modal.py::download_model --tag d24
cd nanochat && uv sync --extra cpu --frozen # --frozen stops uv rewriting nanochat's uv.lock
NANOCHAT_BASE_DIR=../models NANOCHAT_DTYPE=bfloat16 .venv/bin/python -m scripts.chat_cli -g d24
```

The d24 download is ~4 GB and the model uses ~8 GB of memory at run time.

## Experiments

Since each run uploads your checkout, experimental changes can just be edits to nanochat and a new `--tag`.

`sft --output-tag` saves a chat model under a new name, so one base model can have multiple fine-tunes. Without it, SFT saves under the base model's tag and replaces any earlier fine-tune.

## Gotchas

- GPU functions need a payment method on file even if you're using credits, but you can set a spending cap in the console.
- Cheaper L4 GPUs for inference sometimes queue. The `chat` command takes the first free GPU of L4, A10, L40S, and H100. This config usually starts in <30 seconds.
- `torch.compile` takes ~5 minutes for d24 on 8 GPUs before the first training step.
- The image uses Python 3.12 because Modal's 2026.10 image builder doesn't support 3.10 (which nanochat allows).
