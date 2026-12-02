import hashlib
import io
import json
import math
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import requests
import yaml
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/screenspot-mobile"


def sample_mobile(rows, limit, seed):
    eligible = [r for r in rows if r["row"]["data_source"] in {"android", "ios"}]
    if not 0 < limit <= len(eligible):
        raise ValueError(f"Requested {limit} rows from {len(eligible)} mobile examples")
    return random.Random(seed).sample(eligible, limit)


def prepare(limit, seed, dry_run):
    cfg = yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())["screenspot-v2"]
    if dry_run:
        print(cfg, "mobile", limit, seed)
        return
    rows = []
    with requests.Session() as client:
        while True:
            response = client.get("https://datasets-server.huggingface.co/rows", params={
                "dataset": cfg["repo"], "config": cfg["config"], "split": cfg["split"],
                "offset": len(rows), "length": 100}, timeout=90)
            response.raise_for_status()
            if response.headers.get("x-revision") != cfg["revision"]:
                raise ValueError("Dataset viewer revision mismatch")
            page = response.json()
            if not page["rows"]:
                raise ValueError("Missing rows")
            rows.extend(page["rows"])
            if len(rows) >= page["num_rows_total"]:
                break
    if [r["row_idx"] for r in rows] != list(range(page["num_rows_total"])):
        raise ValueError("Incomplete dataset index")
    selected = sample_mobile(rows, limit, seed)
    def source(filename):
        return hf_hub_download(cfg["source"], filename, repo_type="dataset", revision=cfg["source_revision"])
    annotations = defaultdict(list)
    for record in json.loads(Path(source(cfg["annotations"])).read_text()):
        annotations[(record["img_filename"], record["instruction"], record["data_source"])].append(record["bbox"])
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    samples = []
    with zipfile.ZipFile(source(cfg["images"])) as archive:
        by_name = {Path(name).name: name for name in archive.namelist() if "__MACOSX" not in name}
        for item in selected:
            row = item["row"]
            name = row["file_name"]
            data = archive.read(by_name[name])
            with Image.open(io.BytesIO(data)) as img:
                w, h = img.size
                img.verify()
            bbox = row["bbox"]
            refs = annotations[(name, row["instruction"], row["data_source"])]
            equivalents = [[x/w, y/h, (x+width)/w, (y+height)/h] for x,y,width,height in refs]
            if not any(len(bbox) == 4 and all(math.isclose(a,b,abs_tol=1e-7) for a,b in zip(bbox, ref)) for ref in equivalents):
                raise ValueError(f"Source annotation mismatch: {name}")
            if not (0 <= bbox[0] <= bbox[2] <= 1 and 0 <= bbox[1] <= bbox[3] <= 1):
                raise ValueError(f"Invalid target: {name}")
            digest = hashlib.sha256(data).hexdigest()
            path = OUT / "images" / digest
            path.write_bytes(data)
            samples.append(dict(sample_id=f"ss-{item['row_idx']}", image=str(path.relative_to(ROOT)),
                image_sha256=digest, original_name=name, width=w, height=h, instruction=row["instruction"],
                bbox_xyxy_norm=bbox, language="en", platform=row["data_source"], task_type="grounding",
                dataset="screenspot-v2", revision=cfg["revision"]))
    manifest = dict(**cfg, seed=seed, features=page["features"], sample_ids=[r["sample_id"] for r in samples],
        platform_counts=Counter(r["row"]["data_source"] for r in rows), samples=samples)
    path = OUT / "manifest.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, indent=2))
    temp.replace(path)
    print(path, len(samples))
