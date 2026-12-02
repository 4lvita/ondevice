import csv
import hashlib
import json
import os
import re
import sys
import time
import subprocess
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import requests
from filelock import FileLock

from .mobimind import action_type, next_action, PHONE_PROMPT, PHONE_SUFFIX
from .navigation import evaluate, parse, PROMPT
from .dataset_manager import OUT
from .grounding import OWL_SYSTEM, QWEN, SMOKE, inside, payload, point
from .model_manager import ROOT, MODELS, manifest_path, server_command
from .server_manager import server


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def append(path, obj):
    with path.open("a") as stream:
        stream.write(json.dumps(obj)+"\n")


def history(directory):
    path = directory / "predictions.jsonl"
    if not path.exists():
        return []
    # Only discard a torn final record after interruption.
    with path.open("rb+") as stream:
        records = []
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell()-len(line))
                break
            records.append(json.loads(line))
    return records


def request(alias, url, row, track, attempt, revision):
    body = payload(alias,row,track)
    start = time.monotonic()
    result = dict(sample_id=row["sample_id"], model=alias, revision=revision, track=track, attempt=attempt,
                  platform=row["platform"], language=row["language"], bbox=row["bbox_xyxy_norm"], correct=False,
                  request={k:v for k,v in body.items() if k!="messages"}, instruction=row["instruction"])
    if "reference_action" in row:
        result["reference_action"] = row["reference_action"]
    try:
        response = requests.post(url+"/v1/chat/completions", json=body, timeout=120)
        result["raw"] = response.text
        response.raise_for_status()
        parsed = response.json()
        choice = parsed["choices"][0]
        result["usage"] = parsed.get("usage")
        if choice["finish_reason"] == "length":
            result["status"] = "length"
        elif row.get("task_type") == "next_action":
            if alias not in ("mobi2","mobibf2"):
                result["type_correct"] = parse(choice["message"]["content"])["action_type"] == row["reference_action"]["action_type"]
            else:
                result["type_correct"] = action_type(choice["message"]["content"]) == row["reference_action"]["action_type"]
            scorer = next_action if alias in ("mobi2","mobibf2") else evaluate
            result.update(status="valid", **scorer(choice["message"]["content"],row))
        else:
            pred = point(choice["message"]["content"], alias, track)
            result.update(status="valid", point=pred, correct=inside(pred,result["bbox"]))
    except requests.Timeout as exc:
        result.update(status="timeout", reason=str(exc))
    except requests.RequestException as exc:
        result.update(status="server_error", reason=str(exc))
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        result.update(status="invalid_output", reason=str(exc))
    result["elapsed"] = time.monotonic()-start
    return result


def run_dir(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+",name):
        raise ValueError("Invalid run id")
    return ROOT / "results" / name


def run(args):
    directory = run_dir(args.resume or (datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:6]))
    previous = json.loads((directory/"manifest.json").read_text()) if args.resume else {}
    config = previous.get("config") or dict(dataset=getattr(args,"dataset","screenspot-mobile"), models=args.models.split(","), limit=args.limit, track=args.track,
                                           concurrency=args.concurrency, parallel_models=args.parallel_models)
    aliases = config["models"]
    if len(set(aliases)) != len(aliases) or set(aliases)-{"qwen08","qwen2","owl2","mobi2","mobibf2"}:
        raise ValueError("Expected distinct MVP aliases")
    parallel, workers = config["parallel_models"], config["concurrency"]
    if "mobi2" in aliases and (len(aliases) != 1 or workers != 1):
        raise ValueError("Use MobiMind in its own W8A8 run with --concurrency 1")
    if not (1 <= parallel <= 3 and 1 <= workers <= 4 and parallel*workers <= 12):
        raise ValueError("Invalid concurrency")
    name = config.get("dataset","screenspot-mobile")
    os.environ["GUI_BENCH_CONTEXT"] = "12288" if name == "venusbench-gd" else "8192"
    location = OUT if name == "screenspot-mobile" else ROOT/"data/processed"/name
    dataset = json.loads((location/"manifest.json").read_text())
    samples = dataset["samples"][:config["limit"]]
    if config["limit"] < 1 or not samples or len(samples)!=config["limit"]:
        raise ValueError("Invalid sample limit")
    models = {}
    for alias in aliases:
        if alias == "mobi2":
            from .mobimind import metadata
            models[alias] = metadata()
            continue
        entry = json.loads(manifest_path(alias).read_text())
        snapshot = Path(entry["snapshot"])
        models[alias] = dict(**entry, runtime=MODELS[alias], argv=server_command(alias), processor=json.loads((snapshot/"preprocessor_config.json").read_text()))
    sample_groups = {r["sample_id"]:[r["platform"],r["language"]] for r in samples}
    commit = subprocess.run(["git","rev-parse","HEAD"], cwd=ROOT, capture_output=True, text=True)
    reference = dict(git_commit=commit.stdout.strip() or None, groups=sample_groups, cuda=version("nvidia-cuda-runtime"),config=config, models=models, dataset_sha=dataset["revision"], seed=dataset["seed"],
        sample_ids=[r["sample_id"] for r in samples], sample_hash=digest(json.dumps(samples).encode()),
        prompt=dict(mobi=PHONE_PROMPT,mobi_suffix=PHONE_SUFFIX,navigation=PROMPT,smoke=SMOKE,qwen=QWEN,owl=OWL_SYSTEM), generation=(dict(sampler_type="greedy",max_new_tokens=128) if aliases==["mobi2"] else dict(temperature=0,max_tokens=128)),
        software={p:version(p) for p in ["torch","vllm","transformers"]}, python=sys.version,
        code={p.name:digest(p.read_bytes()) for p in sorted((ROOT/"benchmark").glob("*.py"))})
    fingerprint = digest(json.dumps(reference,sort_keys=True).encode())
    if previous and previous["hash"] != fingerprint:
        raise ValueError("Resume configuration mismatch")
    if args.dry_run:
        print(config, len(samples)*len(aliases))
        return
    directory.mkdir(exist_ok=bool(previous))
    with FileLock(directory/".lock",timeout=0):
        manifest = previous or dict(**reference, hash=fingerprint, started=now(), events=[], batches=[])
        def event(record):
            manifest["events"].append(dict(at=now(), **record))
            save(directory/"manifest.json",manifest)
        event(dict(event="run"))
        print(directory.name,flush=True)
        old = history(directory)
        counts = Counter((r["model"],r["sample_id"]) for r in old)
        done = {(r["model"],r["sample_id"]) for r in old if r["status"] not in ("server_error","timeout")}
        remaining = [a for a in aliases if any((a,r["sample_id"]) not in done for r in samples)]
        while remaining:
            batch = remaining[:parallel]
            try:
                with ExitStack() as stack:
                    urls = {a:stack.enter_context(server(a,directory,samples[0],config["track"],event)) for a in batch}
                    start = time.monotonic()
                    jobs = {}
                    pools = {}
                    retries = []
                    for a in batch:
                        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
                        pools[a] = pool
                        for row in samples:
                            key = (a,row["sample_id"])
                            if key not in done:
                                jobs[pool.submit(request,a,urls[a],row,config["track"],counts[key]+1,models[a]["revision"])]=(a,row)
                    for future in as_completed(jobs):
                        result = future.result()
                        append(directory/"predictions.jsonl",result)
                        if result["status"] in ("timeout","server_error"):
                            time.sleep(0.5)
                            a,row = jobs[future]
                            retries.append(pools[a].submit(request,a,urls[a],row,config["track"],result["attempt"]+1,models[a]["revision"]))
                    for retry in as_completed(retries):
                        append(directory/"predictions.jsonl",retry.result())
                    manifest["batches"].append(dict(models=batch, seconds=time.monotonic()-start))
            except (RuntimeError,requests.RequestException,OSError) as exc:
                event(dict(event="startup_failure", models=batch, reason=str(exc)))
                if len(batch)==1:
                    report(directory)
                    raise
                parallel = len(batch)-1
                continue
            remaining = remaining[len(batch):]
        manifest["ended"]=now()
        save(directory/"manifest.json",manifest)
        report(directory)


def report(directory):
    manifest=json.loads((directory/"manifest.json").read_text())
    latest={(r["model"],r["sample_id"]):r for r in history(directory)}
    output=[]
    chosen = manifest.get("groups")
    if chosen is None:
        samples = json.loads((OUT/"manifest.json").read_text())["samples"]
        chosen = {r["sample_id"]: [r["platform"],r["language"]] for r in samples if r["sample_id"] in manifest["sample_ids"]}
    for alias in manifest["models"]:
        for group in ["all"]+sorted({v for values in chosen.values() for v in values}):
            ids=[i for i,r in chosen.items() if group=="all" or group in r]
            rows=[latest[alias,i] for i in ids if (alias,i) in latest]
            n=Counter(r["status"] for r in rows)
            correct=sum(r["correct"] for r in rows)
            seconds=sum(b["seconds"] for b in manifest["batches"] if alias in b["models"])
            output.append(dict(model=alias,group=group,planned=len(ids),completed=len(rows),correct=correct,
                type_correct=sum(r.get("type_correct",False) for r in rows) if manifest["config"].get("dataset")=="androidcontrol-star" else None, valid=n["valid"],invalid_output=n["invalid_output"],length=n["length"],server_error=n["server_error"],
                timeout=n["timeout"],correct_planned=correct/len(ids),correct_valid=correct/n["valid"] if n["valid"] else None,
                completed_per_s=len(rows)/seconds if seconds and group=="all" else None,
                success_per_s=n["valid"]/seconds if seconds and group=="all" else None))
    with (directory/"metrics.csv").open("w") as f:
        writer=csv.DictWriter(f, fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    with (directory/"errors.jsonl").open("w") as f:
        for row in latest.values():
            if not row["correct"]:
                f.write(json.dumps(row)+"\n")
    from tabulate import tabulate
    (directory/"report.md").write_text("# "+manifest["config"].get("dataset","screenspot-mobile")+"\n\n"+tabulate(output,headers="keys",tablefmt="github")+
        "\n\nTrack: "+manifest["config"]["track"]+". Incomplete if completed < planned. Throughput is PC-only. Mobile deployment untested.\n")
