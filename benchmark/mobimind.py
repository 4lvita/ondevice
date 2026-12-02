"""Linux MobiInfer runtime for the official W8A8 export."""
import hashlib
import json
import os
from PIL import Image
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/".runtimes/mobimind"
BINARY = DEST/"squashfs-root/resources/mobiinfer/mnncli"
PORT = 8010


def settings():
    return dict(json.loads((DEST/"model/config.json").read_text()), sampler_type="greedy", max_new_tokens=128)


def command():
    return [str(BINARY),"serve","--config",str(DEST/"model/benchmark-config.json"),
            "--host","127.0.0.1","--port",os.environ.get("GUI_MOBI_PORT",str(PORT))]


def metadata():
    files = (DEST/"model-files.json").read_bytes()
    return dict(revision=hashlib.sha256(files).hexdigest(), source_files=json.loads(files),
                runtime="ClawMate v0.2.0 / MobiInfer Linux x64 CPU", dtype="W8A8", argv=command(),
                processor=json.loads((DEST/"model/llm_config.json").read_text()), settings=settings(), screenshot_resize=dict(scale=0.25,filter="LANCZOS",format="JPEG"))


def serve():
    import os
    (DEST/"model/benchmark-config.json").write_text(json.dumps(settings()))
    args = command()
    os.execv(args[0], args)

PHONE_PROMPT = (ROOT/"configs/mobi-e2e_v2_agent_prefix_noreason.md").read_text().removeprefix("<|im_start|>user ").strip()
PHONE_SUFFIX = (ROOT/"configs/mobi-e2e_v2_agent_variable_noreason.md").read_text().split("<|im_end|>")[0].strip()


def decode(raw):
    import re
    raw = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```",raw,re.S)
    def keys(pairs):
        obj = {}
        for key,value in pairs:
            key = key.strip()
            if key in obj:
                raise ValueError("Ambiguous MobiMind JSON key")
            obj[key] = value
        return obj
    action = json.loads(fence[1] if fence else raw,object_pairs_hook=keys)
    return action["action"], action["parameters"]


def target(params):
    box = params["bbox"]
    if not isinstance(box,list) or len(box)!=4 or not all(type(v) in (int,float) and 0<=v<=1000 for v in box):
        raise ValueError("Invalid MobiMind bbox")
    x1,y1,x2,y2 = box
    if x1>x2 or y1>y2:
        raise ValueError("Inverted MobiMind bbox")
    return [(x1+x2)/2000,(y1+y2)/2000]


def grounding_point(raw):
    action, params = decode(raw)
    if action != "click":
        raise ValueError("Expected click for a grounding request")
    return target(params)


def next_action(raw, row):
    from .navigation import evaluate
    action,params = decode(raw)
    if action == "click":
        mapped = dict(action_type="click",point=[v*1000 for v in target(params)])
    elif action == "swipe":
        mapped = dict(action_type="scroll",direction={"up":"down","down":"up","left":"right","right":"left"}[params["direction"].lower()])
    elif action == "input":
        mapped = dict(action_type="input_text",text=params["text"])
    elif action == "open_app":
        mapped = dict(action_type=action,app_name=params["app_name"])
    elif action in ("press_back","press_home","wait"):
        mapped = dict(action_type={"press_back":"navigate_back","press_home":"navigate_home","wait":"wait"}[action])
    else:
        raise ValueError(f"Unsupported AndroidControl action: {action}")
    return evaluate(json.dumps(mapped),row)


def screenshot(sample):
    path = (ROOT / sample["image"]).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != sample["image_sha256"]:
        raise ValueError("MobiMind screenshot hash mismatch")
    cache = DEST/"inputs"
    cache.mkdir(parents=True,exist_ok=True)
    target = cache/(sample["image_sha256"]+".jpg")
    if not target.exists():
        with Image.open(path) as image:
            image = image.convert("RGB").resize((max(1,image.width//4),max(1,image.height//4)),Image.Resampling.LANCZOS)
            tmp = target.with_suffix(f".{os.getpid()}.tmp")
            image.save(tmp,format="JPEG")
            tmp.replace(target)
    return target


def action_type(raw):
    kind, _ = decode(raw)
    return {"click":"click","swipe":"scroll","input":"input_text","open_app":"open_app",
            "press_back":"navigate_back","press_home":"navigate_home","wait":"wait"}.get(kind)
