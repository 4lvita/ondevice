"""Fetch release artifacts into the project, verifying SHA-256 before use."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / ".runtimes/mobimind"
MODEL_ID = "fengerhu1/MobiMind-1.5-2B-W8A8-0717"
MODEL_REVISION = "f02848b6b7796988ea95df8f78a7b38bd71e2a90"
API = "https://modelscope.cn/api/v1/models/" + MODEL_ID + "/repo"
APP_HASH = "abb6cabbae02a116af7f56ebbb4aed69846c9ca0e42dac72f836860fe7b1414c"


def fetch(url, path, expected, params=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == expected:
                return
    tmp = path.with_suffix(path.suffix + ".part")
    with requests.get(url, params=params, stream=True, timeout=(30,180)) as response:
        response.raise_for_status()
        checksum = hashlib.sha256()
        with tmp.open("wb") as stream:
            for block in response.iter_content(1024*1024):
                checksum.update(block)
                stream.write(block)
        if checksum.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
    tmp.replace(path)
    print(path.name, path.stat().st_size, flush=True)


def model_file(info):
    fetch(API, DEST/"model"/info["Name"], info["Sha256"],
          {"Revision":info["Revision"],"FilePath":info["Name"]})


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["runtime"]:
        url = "https://github.com/IPADS-SAI/ClawMate/releases/download/v0.2.0/ClawMate-desktop-linux-x64.AppImage"
        app = DEST/"ClawMate.AppImage"
        fetch(url,app,APP_HASH)
        app.chmod(0o755)
    elif sys.argv[1:] == ["model"]:
        response = requests.get(API+"/files",params={"Recursive":"true","Revision":MODEL_REVISION},timeout=30)
        response.raise_for_status()
        files = [f for f in response.json()["Data"]["Files"] if not f["Name"].startswith(".")]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(model_file,files))
        (DEST/"model-files.json").write_text(json.dumps(files,indent=2))
    else:
        raise SystemExit("Expected runtime or model")
