"""Fetch the ClawMate catalog's full precision MobiMind model at a pinned revision."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from scripts.prepare_mobi_runtime import ROOT, fetch

REPO = "YYDH21/mobi0402_2B_halfimage_rl"
SHA = "02bd014300496e99cedc74d47de6708a76dba22d"
API = "https://modelscope.cn/api/v1/models/" + REPO + "/repo"
DEST = ROOT/"data/raw/models/mobibf2"/SHA


def weights(f):
    size = f["Size"]
    path = DEST/f["Name"]
    if path.exists():
        with path.open("rb") as source:
            if hashlib.file_digest(source,"sha256").hexdigest() == f["Sha256"]:
                return
    temp = path.with_suffix(".part")
    with temp.open("wb") as out:
        out.truncate(size)
        def chunk(start):
            end = min(size,start+32*1024*1024)-1
            params = dict(FilePath=f["Name"],Revision=SHA,part=start)
            with requests.get(API, params=params, headers={"Range":f"bytes={start}-{end}"},
                              stream=True,timeout=120) as response:
                response.raise_for_status()
                if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise ValueError("Unexpected range for weight shard")
                offset = start
                for buf in response.iter_content(1024*1024):
                    if os.pwrite(out.fileno(),buf,offset)!=len(buf):
                        raise IOError("Short write")
                    offset += len(buf)
                if offset != end+1:
                    raise IOError("Short read")
        with ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(chunk,range(0,size,32*1024*1024)))
    with temp.open("rb") as source:
        if hashlib.file_digest(source,"sha256").hexdigest()!=f["Sha256"]:
            raise ValueError("Weights hash mismatch")
    temp.replace(path)


if __name__=="__main__":
    DEST.mkdir(parents=True,exist_ok=True)
    r=requests.get(API+"/files",params={"Recursive":"true","Revision":SHA},timeout=30)
    r.raise_for_status()
    files=[f for f in r.json()["Data"]["Files"] if not f["Name"].startswith(".")]
    for f in files:
        if f["Name"]=="model.safetensors":
            weights(f)
        else:
            fetch(API,DEST/f["Name"],f["Sha256"],dict(FilePath=f["Name"],Revision=SHA))
    size=sum(f["Size"] for f in files)
    (ROOT/"data/raw/models/mobibf2.json").write_text(json.dumps(dict(repo_id=REPO,revision=SHA,snapshot=str(DEST),
        expected_bytes=size,actual_bytes=sum((DEST/f["Name"]).stat().st_size for f in files)),indent=2))
