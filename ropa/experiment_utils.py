"""Shared utilities for the four-GPU research protocols (no training on import)."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def plan(path):
    p = read(path)
    for key in ("world_size", "sequence_length", "micro_batch_size", "gradient_accumulation",
                "source_steps", "continuation_steps", "target_scratch_steps", "validation_sequences",
                "eval_every", "save_every", "keep_resume_checkpoints", "shuffle_buffer"):
        if not isinstance(p[key], int) or p[key] < 1:
            raise ValueError(f"Invalid positive integer: {key}")
    if p["world_size"] != 4 or p["target_head_dim"] not in (128, 212, 224):
        raise ValueError("Require four GPUs and a validated target head dimension (128, 212, 224).")
    if p["sequence_length"] < 2 or p["validation_sequences"] % p["world_size"]:
        raise ValueError("Sequence length must exceed one; validation count must be divisible by four.")
    if any(not isinstance(s, int) or s < 1 for s in p["export_steps"]):
        raise ValueError("Export steps must be positive integers.")
    if p["target_scratch_steps"] != p["source_steps"] + p["continuation_steps"]:
        raise ValueError("Target-scratch steps must equal source plus continuation for the token-budget comparison.")
    data_steps = p.get("data_steps", p["target_scratch_steps"])
    if not isinstance(data_steps, int) or data_steps < p["target_scratch_steps"]:
        raise ValueError("Prepared data must cover the entire target-scratch budget.")
    if any(s > p["continuation_steps"] for s in p["export_steps"]):
        raise ValueError("Export milestones must lie within continuation training.")
    if "report_steps" in p and (len(p["report_steps"]) != 2 or
            not set(p["report_steps"]) <= set(p["export_steps"]) or
            p["report_steps"] != [3*p["continuation_steps"]//5, p["continuation_steps"]]):
        raise ValueError("Report milestones must be exported at 60% and 100% of continuation.")
    if not 0 <= p["warmup_fraction"] < 1 or not 0 < p["minimum_lr_fraction"] <= 1:
        raise ValueError("Invalid schedule fractions.")
    for key in ("source_lr", "continuation_lr", "target_scratch_lr"):
        if p[key] <= 0:
            raise ValueError(f"Invalid learning rate: {key}")
    return p


def global_batch(p):
    return p["world_size"] * p["micro_batch_size"] * p["gradient_accumulation"]


def protected_exports(p, stage):
    if stage == "target":
        return {p["source_steps"]+s for s in p["export_steps"] if s <= p["continuation_steps"]}
    return set(p["export_steps"]) if stage != "source" else set()


def stage_spec(p, stage):
    gb = global_batch(p)
    if stage == "source":
        return dict(steps=p["source_steps"], lr=p["source_lr"], offset_sequences=0, init="random")
    if stage == "target":
        return dict(steps=p["target_scratch_steps"], lr=p["target_scratch_lr"], offset_sequences=0, init="random")
    if stage not in ("cloning", "zero_padding", "ropa"):
        raise ValueError(stage)
    return dict(steps=p["continuation_steps"], lr=p["continuation_lr"],
                offset_sequences=p["source_steps"] * gb, init="pretrained")


def parameter_count(cfg):
    h, f, n = cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers
    d = h // cfg.num_attention_heads
    kv = cfg.num_key_value_heads * d
    embedding_copies = 1 if getattr(cfg, "tie_word_embeddings", False) else 2
    biases = h + 2*kv if getattr(cfg, "model_type", "llama") == "qwen2" else 0
    return embedding_copies * cfg.vocab_size * h + n * (2*h*h + 2*h*kv + 3*h*f + 2*h + biases) + h


def baseline(p):
    return "cloning" if p["target_head_dim"] == 128 else "zero_padding"


def same_source_plan(a, b):
    """Target-only budgets may differ; source training and prepared token stream may not."""
    ignore = {"target_head_dim", "ropa_length", "ropa_alpha", "ropa_radius",
              "continuation_steps", "target_scratch_steps", "continuation_lr", "target_scratch_lr",
              "export_steps", "report_steps"}
    return {k:v for k,v in a.items() if k not in ignore} == {k:v for k,v in b.items() if k not in ignore}


def target_config(cfg, p):
    import copy
    target = copy.deepcopy(cfg)
    ds = cfg.hidden_size // cfg.num_attention_heads
    dt = p["target_head_dim"]
    if ds != 64 or cfg.hidden_size * dt % ds or cfg.intermediate_size * dt % ds:
        raise ValueError("Protocol requires head dimension 64 and integral expanded dimensions.")
    target.hidden_size = cfg.hidden_size * dt // ds
    target.intermediate_size = cfg.intermediate_size * dt // ds
    if dt != 2 * ds:
        target.rms_norm_eps = cfg.rms_norm_eps / (dt / ds)
    target.tie_word_embeddings = False
    if hasattr(target, "head_dim"):
        target.head_dim = dt
    return target


def checkpoint_files(folder):
    folder = Path(folder)
    index = folder / "model.safetensors.index.json"
    names = sorted(set(read(index)["weight_map"].values())) if index.exists() else ["model.safetensors"]
    files = [folder / "config.json"] + [folder / name for name in names]
    if not all(f.is_file() and f.stat().st_size for f in files):
        raise ValueError(f"Incomplete model checkpoint: {folder}")
    return files


def execute(command, log):
    command = list(map(str, command))
    print(shlex.join(command), flush=True)
    started = time.monotonic()
    with Path(log).open("a") as f:
        child = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in child.stdout:
                print(line, end="", flush=True)
                f.write(line)
                f.flush()
            code = child.wait()
        except BaseException:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            raise
    if code:
        raise RuntimeError(f"Command exited {code}; see {log}")
    return time.monotonic() - started
