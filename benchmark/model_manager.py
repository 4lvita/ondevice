import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
import yaml
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=False)
MODELS = yaml.safe_load((ROOT / "configs/models.yaml").read_text())


def manifest_path(alias):
    return ROOT / "data/raw/models" / (alias + ".json")


def download(alias, dry_run=False):
    model = MODELS[alias]
    if model.get("source") == "modelscope":
        raise ValueError(f"{alias} is a ModelScope MobiInfer checkpoint. See README for its runtime status.")
    path = manifest_path(alias)
    previous = json.loads(path.read_text()) if path.exists() else {}
    if previous and previous["repo_id"] != model["id"]:
        raise ValueError(f"{alias}: pinned repository differs from registry")
    revision = previous.get("revision", model["revision"])
    info = HfApi().model_info(model["id"], revision=revision, files_metadata=True)
    size = sum(f.size for f in info.siblings)
    record = dict(repo_id=model["id"], revision=info.sha, expected_bytes=size)
    print(json.dumps(record), flush=True)
    if dry_run:
        return
    snapshot = Path(snapshot_download(model["id"], revision=info.sha))
    record.update(snapshot=str(snapshot), actual_bytes=sum((snapshot / f.rfilename).stat().st_size for f in info.siblings))
    if record["actual_bytes"] != size:
        raise ValueError(f"{alias}: snapshot size mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, indent=2))
    tmp.replace(path)


def server_command(alias):
    model = MODELS[alias]
    record = json.loads(manifest_path(alias).read_text())
    snapshot = Path(record["snapshot"])
    if record["repo_id"] != model["id"] or not re.fullmatch("[a-f0-9]{40}", record["revision"]) or snapshot.name != record["revision"] or not snapshot.is_dir():
        raise ValueError("Invalid pinned snapshot")
    executable = str(ROOT / ".venv-vllm/bin/vllm")
    return [executable, "serve", str(snapshot), "--host", "127.0.0.1",
             "--port", str(model["port"]), "--served-model-name", alias,
             "--dtype", model["dtype"], "--tensor-parallel-size", "1",
             "--gpu-memory-utilization", str(model["gpu_memory"]), "--max-model-len", os.environ.get("GUI_BENCH_CONTEXT","8192"),
             "--max-num-seqs", "4", "--limit-mm-per-prompt", '{"image":1,"video":0}', "--enforce-eager"]


def serve(alias):
    command = server_command(alias)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.execv(command[0], command)
