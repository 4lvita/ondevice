"""GUI VLM benchmark command line."""
import argparse
import os
from pathlib import Path
import shutil
import socket
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def check(label, command):
    print(f"\n[{label}]", flush=True)
    try:
        return subprocess.run(command, cwd=ROOT, timeout=120, check=False).returncode == 0
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(exc, file=sys.stderr)
        return False


def doctor():
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    server_env = ROOT / ".venv-vllm/bin"
    python = server_env / "python"
    results = [
        check("Python", [python, "-VV"]),
        check("Dependencies", ["uv", "pip", "check", "--python", python]),
    ]
    results.append(check("vLLM CLI", [server_env / "vllm", "--version"]))
    results.append(check("GPU memory", ["nvidia-smi",
        "--query-gpu=index,memory.total,memory.used,memory.free,driver_version", "--format=csv"]))
    results.append(check("CUDA BF16", [server_env / "python", "-c", """
import torch
import transformers
print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'transformers', transformers.__version__)
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
a = torch.ones((8, 8), device='cuda', dtype=torch.bfloat16)
result = a @ a
assert result.dtype == torch.bfloat16 and (result == 8).all().item()
print('BF16 matrix multiplication passed')
"""]))
    print(f"Disk free {shutil.disk_usage(ROOT).free / 2**30:.1f} GiB")
    for port in (8001, 8002, 8003):
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", port))
            print(f"Port {port} available")
        except OSError as exc:
            print(f"Port {port}: {exc}", file=sys.stderr)
            results.append(False)
    return 0 if all(results) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")
    downloads = commands.add_parser("download-models")
    downloads.add_argument("--models", required=True)
    downloads.add_argument("--dry-run", action="store_true")
    server = commands.add_parser("serve")
    server.add_argument("alias", choices=["qwen08", "qwen2", "owl2", "mobibf2"])
    dataset = commands.add_parser("prepare-dataset")
    dataset.add_argument("--dataset", choices=["screenspot-v2","venusbench-gd","androidcontrol-star"], required=True)
    dataset.add_argument("--platform", choices=["mobile"], default="mobile")
    dataset.add_argument("--limit", type=int, default=100)
    dataset.add_argument("--seed", type=int, default=42)
    dataset.add_argument("--dry-run", action="store_true")
    run_cmd = commands.add_parser("run")
    run_cmd.add_argument("--models", default="qwen08")
    run_cmd.add_argument("--limit", type=int, default=100)
    run_cmd.add_argument("--dataset", choices=["screenspot-mobile","venusbench-gd","androidcontrol-star"], default="screenspot-mobile")
    run_cmd.add_argument("--concurrency", type=int, default=4)
    run_cmd.add_argument("--parallel-models", type=int, default=1)
    run_cmd.add_argument("--track", choices=["smoke","evaluation"], default="evaluation")
    run_cmd.add_argument("--resume")
    run_cmd.add_argument("--dry-run", action="store_true")
    report_cmd = commands.add_parser("report")
    report_cmd.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if getattr(args, "resume", None):
        allowed = {"--resume", "--dry-run"}
        if any(token.split("=")[0] not in allowed for token in sys.argv[2:] if token.startswith("--")):
            parser.error("--resume uses the options recorded in the original manifest")
    if args.command in ("run","report"):
        from .runner import run, report, run_dir
        if args.command == "run":
            def interrupted(signum, frame):
                raise KeyboardInterrupt
            signal.signal(signal.SIGTERM, interrupted)
            run(args)
        else:
            report(run_dir(args.run_id))
        sys.exit(0)
    if args.command == "prepare-dataset":
        if args.dataset != "screenspot-v2":
            from .mobile_data import prepare
            prepare(args.dataset,args.limit,args.seed,args.dry_run)
            sys.exit(0)
        from .dataset_manager import prepare
        prepare(args.limit, args.seed, args.dry_run)
        sys.exit(0)
    if args.command == "doctor":
        sys.exit(doctor())
    from .model_manager import MODELS, download, serve
    if args.command == "serve":
        serve(args.alias)
    else:
        aliases = args.models.split(",")
        if set(aliases) - MODELS.keys():
            parser.error("unknown model alias")
        for alias in aliases:
            download(alias, args.dry_run)
