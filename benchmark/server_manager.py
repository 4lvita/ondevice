import json
import os
import signal
import socket
import subprocess
import time
from contextlib import contextmanager

import requests

from .grounding import payload
from .model_manager import MODELS, ROOT


def gpu():
    return subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.total,memory.used,memory.free",
                                    "--format=csv,noheader,nounits"], text=True).strip()


def stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=45)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        proc.wait()


@contextmanager
def server(alias, directory, sample, track, log_event):
    config = MODELS[alias]
    port = config["port"]
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", 0 if alias == "mobi2" else port))
        if alias == "mobi2":
            port = probe.getsockname()[1]
        probe.listen(1)
    url = f"http://127.0.0.1:{port}"
    script = ROOT / "scripts" / (config["id"].split("/")[-1] + "_BF16.sh")
    if alias == "mobibf2":
        script = ROOT / "scripts/MobiMind-1.5-2B_BF16.sh"
    if alias == "mobi2":
        script = ROOT / "scripts/MobiMind-1.5-2B_W8A8.sh"
    memory = gpu if alias != "mobi2" else lambda: None
    before = memory()
    with (directory / (alias + ".log")).open("a") as log:
        env = os.environ.copy()
        if alias == "mobi2":
            env["GUI_MOBI_PORT"] = str(port)
        proc = subprocess.Popen([script], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            log_event(dict(event="start", alias=alias, pid=proc.pid, command=str(script), port=port, gpu=before))
            deadline = time.monotonic()+360
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"{alias}: server exited with {proc.returncode}")
                try:
                    if alias == "mobi2" or requests.get(url+"/health", timeout=2).ok:
                        models = requests.get(url+"/v1/models", timeout=5).json()
                        if (alias == "mobi2" and models.get("data")) or any(m["id"] == alias for m in models["data"]):
                            break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f"{alias}: startup timeout")
            warm = requests.post(url+"/v1/chat/completions", json=payload(alias,sample,track), timeout=120)
            warm.raise_for_status()
            if not warm.json()["choices"]:
                raise RuntimeError("Empty warm-up response")
            log_event(dict(event="ready", alias=alias, gpu=memory()))
            yield url
        finally:
            stop(proc)
            log_event(dict(event="stopped", alias=alias, gpu=memory()))
