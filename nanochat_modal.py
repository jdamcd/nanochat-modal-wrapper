"""Run the nanochat training pipeline on Modal GPUs.

A nanochat checkout is expected in this directory (or set NANOCHAT_DIR):

    git clone https://github.com/karpathy/nanochat && git -C nanochat checkout 92d63d4

Run each step in order:

    modal run nanochat_modal.py::download_data --num-shards 8
    modal run nanochat_modal.py::train_tokenizer
    modal run --detach nanochat_modal.py::pretrain --depth 12
    modal run --detach nanochat_modal.py::sft --tag d12
    modal run nanochat_modal.py::chat --tag d12 --prompt "Why is the sky blue?"
    modal run nanochat_modal.py::download_model --tag d12  # to chat on your own machine

Each function is a thin wrapper around nanochat's scripts. Everything lives on
the Modal Volume "nanochat", so each step picks up where the last left off.
"""

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

CONTAINER_REPO = "/root/nanochat"
VOLUME_DIR = "/data"

# Set these in the shell on launch (or get defaults in the container).
# e.g. GPU=H100:8 modal run --detach nanochat_modal.py::pretrain --depth 12
# TIMEOUT_HOURS only needs raising for runs longer than 3 hours.
GPU = os.environ.get("GPU", "H100")
TIMEOUT = int(float(os.environ.get("TIMEOUT_HOURS", "3")) * 3600)


def nanochat_checkout() -> Path:
    # Modal imports this file again inside the container. Source is at CONTAINER_REPO.
    if not modal.is_local():
        return Path(CONTAINER_REPO)
    default = Path(__file__).resolve().parent / "nanochat"
    checkout = Path(os.environ.get("NANOCHAT_DIR") or default).expanduser()
    if not (checkout / "pyproject.toml").exists():
        sys.exit(
            f"No nanochat checkout at {checkout}. Clone it there or update NANOCHAT_DIR:\n"
            f"git clone https://github.com/karpathy/nanochat {checkout} && "
            f"git -C {checkout} checkout 92d63d4"
        )
    return checkout


CHECKOUT = nanochat_checkout()

# Dependencies are baked into the image from nanochat's uv.lock. The source is added
# at container start instead, so editing nanochat doesn't trigger an image rebuild.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential")
    .uv_sync(str(CHECKOUT), extras=["gpu"])
    .env({"NANOCHAT_BASE_DIR": VOLUME_DIR, "HF_HOME": f"{VOLUME_DIR}/hf", "OMP_NUM_THREADS": "1"})
    .workdir(CONTAINER_REPO)
    .add_local_dir(
        CHECKOUT, CONTAINER_REPO, ignore=[".git", ".venv", "**/__pycache__", "dev", ".claude"]
    )
)

volume = modal.Volume.from_name("nanochat", create_if_missing=True, version=2)
app = modal.App("nanochat", image=image, volumes={VOLUME_DIR: volume})


def sh(*args: str, log: Path | None = None, env: dict[str, str] | None = None):
    """Run a command from the nanochat directory, with `env` added to its environment.

    If `log` is set, output is printed and appended to that file.
    """
    print("$", shlex.join(args), flush=True)
    env = {**os.environ, **(env or {})}
    if log is None:
        subprocess.run(args, cwd=CONTAINER_REPO, env=env, check=True)
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    env["PYTHONUNBUFFERED"] = "1"
    with (
        subprocess.Popen(
            args,
            cwd=CONTAINER_REPO,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as proc,
        log.open("a", buffering=1) as f,
    ):
        for line in proc.stdout:
            sys.stdout.write(line)
            f.write(line)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, args)


def torchrun(module: str, args: list[str], log: Path, env: dict[str, str] | None = None):
    """Run one of nanochat's scripts with a process per GPU."""
    import torch

    gpus = torch.cuda.device_count()
    launcher = ["python", "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}"]
    sh(*launcher, "-m", module, "--", *args, log=log, env=env)


def sft_base_dir(tag: str, output_tag: str) -> Path:
    """Make a nanochat base dir where the chat model for `tag` is saved as `output_tag`.

    nanochat's chat_sft always saves under the base model's tag. Everything in this dir
    links back to the volume, except that tag's chat folder, which links to the output tag's.
    """
    base_dir = Path(tempfile.mkdtemp())
    for entry in Path(VOLUME_DIR).iterdir():
        if entry.name != "chatsft_checkpoints":
            (base_dir / entry.name).symlink_to(entry)
    output_dir = Path(VOLUME_DIR, "chatsft_checkpoints", output_tag)
    output_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "chatsft_checkpoints").mkdir()
    (base_dir / "chatsft_checkpoints" / tag).symlink_to(output_dir)
    return base_dir


def log_path(name: str) -> Path:
    return Path(VOLUME_DIR, "logs", f"{name}.log")


def last_saved_step(ckpt_dir: Path) -> int | None:
    # nanochat writes a meta_<step>.json alongside each checkpoint.
    steps = (int(p.stem.split("_")[1]) for p in ckpt_dir.glob("meta_*.json"))
    return max(steps, default=None)


@app.function(cpu=4, timeout=2 * 3600)
def download_data(num_shards: int = 170):
    """Download training data shards to the volume.

    8 shards is enough for the tokeniser; 170 for d24.
    """
    sh("python", "-m", "nanochat.dataset", "-n", str(num_shards), "-w", "8")


@app.function(cpu=8, memory=32768, timeout=3600)
def train_tokenizer():
    """Train the tokeniser on the downloaded shards and report how well it compresses."""
    sh("python", "-m", "scripts.tok_train")
    sh("python", "-m", "scripts.tok_eval")


# Modal can preempt a GPU container at any time and rerun calls from the start.
# A failed attempt is also rerun once. Single-use containers give each rerun a fresh container.
@app.function(
    gpu=GPU,
    timeout=TIMEOUT,
    retries=modal.Retries(max_retries=1, initial_delay=0.0),
    single_use_containers=True,
)
def pretrain(depth: int = 12, tag: str = "", resume: bool = False, extra: str = ""):
    """Pre-train a base model. --tag defaults to d<depth>. --extra passes flags to base_train.

    A tag that already has checkpoints is refused unless you pass --resume, which needs
    the same GPU count as before since the optimizer state is saved per GPU.
    """
    tag = tag or f"d{depth}"
    ckpt_dir = Path(VOLUME_DIR, "base_checkpoints", tag)
    log = log_path(f"base_{tag}")

    # The marker holds the id of the call that last trained this tag. Modal reruns keep their
    # call id, so a match means this is a rerun. Anything else is a new launch reusing the tag.
    marker = ckpt_dir / ".call_id"
    call_id = modal.current_function_call_id()
    is_restart = marker.exists() and marker.read_text() == call_id

    args = [f"--depth={depth}", f"--model-tag={tag}", "--save-every=1000", *shlex.split(extra)]
    step = last_saved_step(ckpt_dir)
    if step is None:
        # A restart before the first checkpoint trains from scratch,
        # and keeps the failed attempt's log.
        if not is_restart:
            log.unlink(missing_ok=True)
    elif is_restart or resume:
        print(f"Resuming {tag} from step {step}", flush=True)
        args.append(f"--resume-from-step={step}")
    else:
        raise RuntimeError(
            f"{tag} already has checkpoints up to step {step}: pass --resume or a new --tag"
        )

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(call_id)
    volume.commit()
    torchrun("scripts.base_train", args, log=log)


@app.function(gpu=GPU, timeout=TIMEOUT)
def sft(tag: str, output_tag: str = "", evaluate: bool = True, extra: str = ""):
    """Fine-tune base model --tag into a chat model, then evaluate it.

    --extra passes flags to chat_sft. Nanochat saves the chat model under the base model's tag,
    replacing any earlier fine-tune. --output-tag saves it under another name instead.
    """
    saved_as = output_tag or tag
    log = log_path(f"sft_{saved_as}")
    log.unlink(missing_ok=True)
    args = [f"--model-tag={tag}", *shlex.split(extra)]
    env = {"NANOCHAT_BASE_DIR": str(sft_base_dir(tag, output_tag))} if output_tag else None
    torchrun("scripts.chat_sft", args, log=log, env=env)
    if evaluate:
        torchrun("scripts.chat_eval", ["--source=sft", f"--model-tag={saved_as}"], log=log)


@app.function(gpu=GPU, timeout=TIMEOUT)
def rl(tag: str, evaluate: bool = True, extra: str = ""):
    """Train chat model --tag on GSM8K by reinforcement learning, replacing any earlier RL model.

    --extra passes flags to chat_rl. The GPU count must divide 16.
    """
    # nanochat loads the highest step, so a leftover checkpoint could be used instead.
    ckpt_dir = Path(VOLUME_DIR, "chatrl_checkpoints", tag)
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    log = log_path(f"rl_{tag}")
    log.unlink(missing_ok=True)
    torchrun("scripts.chat_rl", [f"--model-tag={tag}", *shlex.split(extra)], log=log)
    if evaluate:
        args = ["--source=rl", f"--model-tag={tag}", "--task-name=GSM8K"]
        torchrun("scripts.chat_eval", args, log=log)


@app.function(gpu=GPU, timeout=TIMEOUT)
def chat_eval(tag: str, tasks: str = "", source: str = "sft"):
    """Evaluate a chat model.

    --tasks is separated by |, e.g. "GSM8K|HumanEval". The default is all of them.
    """
    log = log_path(f"eval_{source}_{tag}")
    log.unlink(missing_ok=True)
    args = [f"--source={source}", f"--model-tag={tag}"]
    if tasks:
        args.append(f"--task-name={tasks}")
    torchrun("scripts.chat_eval", args, log=log)


# L4s are cheapest but can queue for minutes, so take the first GPU available in order.
@app.function(gpu=["L4", "A10", "L40S", "H100"], timeout=600)
def chat(prompt: str, tag: str, source: str = "sft"):
    """Ask a chat model one question."""
    sh(
        "python",
        "-m",
        "scripts.chat_cli",
        f"--source={source}",
        f"--model-tag={tag}",
        f"--prompt={prompt}",
    )


@app.local_entrypoint()
def download_model(tag: str, source: str = "sft", dest: str = ""):
    """Download a model and its tokeniser to your machine.

    Takes the latest checkpoint for --tag and leaves the optimizer state on the volume.
    --dest defaults to a `models` folder next to this file. Point NANOCHAT_BASE_DIR at it
    to chat with the model locally.
    """
    dest_dir = Path(dest).expanduser() if dest else Path(__file__).resolve().parent / "models"
    dirs = {"base": "base_checkpoints", "sft": "chatsft_checkpoints", "rl": "chatrl_checkpoints"}
    if source not in dirs:
        sys.exit(f"--source must be one of: {', '.join(dirs)}")
    ckpt_dir = f"{dirs[source]}/{tag}"
    try:
        entries = volume.listdir(ckpt_dir)
    except modal.exception.NotFoundError:
        entries = []
    metas = [Path(e.path) for e in entries if Path(e.path).match("meta_*.json")]
    if not metas:
        sys.exit(f"No checkpoints in {ckpt_dir} on the volume")
    step = max((m.stem.split("_")[1] for m in metas), key=int)
    files = [
        "tokenizer/tokenizer.pkl",
        "tokenizer/token_bytes.pt",
        f"{ckpt_dir}/meta_{step}.json",
        f"{ckpt_dir}/model_{step}.pt",
    ]
    for name in files:
        out = dest_dir / name
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"{name} -> {out}", flush=True)
        with out.open("wb") as f:
            for chunk in volume.read_file(name):
                f.write(chunk)
