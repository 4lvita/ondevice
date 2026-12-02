"""Pinned mobile subsets for grounding and goal-conditioned next action."""
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download
from PIL import Image

from .model_manager import ROOT


def normalize(box, width, height):
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid pixel box {box} on {width}x{height}")
    return [x1/width, y1/height, x2/width, y2/height]


def prepare(name, limit, seed, dry_run):
    cfg = yaml.safe_load((ROOT/"configs/datasets.yaml").read_text())[name]
    if dry_run:
        print(cfg, limit, seed)
        return
    def fetch(filename):
        return Path(hf_hub_download(cfg["repo"], filename, repo_type="dataset", revision=cfg["revision"]))
    output = ROOT/"data/processed"/name
    rows = []
    if name == "venusbench-gd":
        metadata = {r["img_filename"]: r for r in json.loads(fetch("meta.json").read_text())}
        for idx, r in enumerate(json.loads(fetch("instruction/element_grounding.json").read_text())):
            meta = metadata[r["img_filename"]]
            if meta["platform"] == "mobile" and r["data_type"] == "bbox" and len(r["bbox"]) == 4:
                rows.append(dict(sample_id=f"venus-element-{idx}", source_image="images/"+r["img_filename"],
                    instruction=r["instruction"], pixels=r["bbox"], platform="mobile", screen_language=meta["language"]))
    else:
        for line in fetch("steps.jsonl").read_text().splitlines():
            r = json.loads(line)
            box = (r["grounding"] or {}).get("target_bbox")
            if r["action"]["action_type"] in ("click","long_press") and not box:
                continue
            rows.append(dict(sample_id=f"acs-{r['episode_id']}-{r['step_idx']}", source_image=r["screenshot"],
                task_id=r["episode_id"], step_id=r["step_idx"], instruction=r["goal"], reference_action=r["action"],
                pixels=box, platform="android", declared_size=[r["screenshot_width"],r["screenshot_height"]]))
    selected = random.Random(seed).sample(rows, limit)
    def materialize(row):
        img = fetch(row["source_image"])
        with Image.open(img) as source:
            w,h = source.size
            source.verify()
        if row.get("declared_size",[w,h]) != [w,h]:
            raise ValueError("Screenshot dimensions differ from annotation")
        box = row.pop("pixels")
        return dict(**row, image=str(img), image_sha256=hashlib.sha256(img.read_bytes()).hexdigest(),
                    width=w,height=h, bbox_xyxy_norm=normalize(box,w,h) if box else None,
                    task_type=cfg["task_type"], language="en")
    with ThreadPoolExecutor(max_workers=6) as pool:
        samples = list(pool.map(materialize, selected))
    output.mkdir(exist_ok=True, parents=True)
    tmp = output/"manifest.tmp"
    tmp.write_text(json.dumps(dict(**cfg,seed=seed,eligible=len(rows),samples=samples),indent=2))
    tmp.replace(output/"manifest.json")
    print(output,len(samples))
