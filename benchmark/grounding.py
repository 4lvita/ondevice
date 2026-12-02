import base64
import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OWL_SYSTEM = (ROOT / "configs/owl-grounding.txt").read_text().strip()
SMOKE = "Return only a clickable point [x,y] normalized to 0..1, origin at top left."
QWEN = 'Point to the UI element for this instruction. Output one JSON object {"point_2d":[x,y]} using coordinates normalized to 0..1000 from the top left.'


@lru_cache(maxsize=12)
def image_url(path, digest):
    data = (ROOT / path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Image hash mismatch")
    with Image.open(ROOT / path) as img:
        mime = Image.MIME[img.format]
    return f"data:{mime};base64," + base64.b64encode(data).decode()


def payload(alias, sample, track):
    messages = []
    text = sample["instruction"]
    if sample.get("task_type") == "next_action":
        from .navigation import PROMPT
        text = PROMPT + text
    elif track == "smoke":
        text += "\n" + SMOKE
    elif alias == "owl2":
        messages.append({"role": "system", "content": OWL_SYSTEM})
    else:
        text += "\n" + QWEN
    if alias in ("mobi2","mobibf2"):
        if track != "smoke":
            from .mobimind import PHONE_PROMPT, PHONE_SUFFIX
            task = sample["instruction"]
            if sample.get("task_type") != "next_action":
                task = "Click the specified UI element: " + task
            prefix,suffix = PHONE_SUFFIX.replace("{history}","[]").split("<image_placeholder>")
            text = PHONE_PROMPT.replace("{task}",task) + "\n" + prefix.strip()
        from .mobimind import screenshot
        path = screenshot(sample)
        body = {"model": alias, "stream": False, "messages": [{"role": "user", "content": [
            {"type":"text","text":text},
            {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(path.read_bytes()).decode()}}
        ]}]}
        if track != "smoke":
            body["messages"][0]["content"].append({"type":"text","text":suffix.strip()})
        if alias == "mobibf2":
            body.update(temperature=0,max_tokens=128)
        return body
    messages.append({"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": image_url(sample["image"], sample["image_sha256"])}},
        {"type": "text", "text": text}]})
    body = dict(model=alias, messages=messages, temperature=0, max_tokens=128)
    if alias != "owl2":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return body


def point(raw, alias, track):
    if alias in ("mobi2","mobibf2") and track != "smoke":
        from .mobimind import grounding_point
        return grounding_point(raw)
    raw = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.S)
    if fence:
        raw = fence[1]
    if alias == "owl2" and track != "smoke":
        calls = re.findall(r"<tool_call>(.*?)</tool_call>", raw, re.S)
        if len(calls) != 1:
            raise ValueError("Expected one tool call")
        call = json.loads(calls[0])
        if call["name"] != "computer_use" or call["arguments"]["action"] not in ("left_click", "mouse_move"):
            raise ValueError("Unexpected tool or action")
        coords = call["arguments"]["coordinate"]
    else:
        coords = json.loads(raw)
        if track != "smoke":
            if isinstance(coords, list) and len(coords) == 1:
                coords = coords[0]
            coords = coords["point_2d"]
    scale = 1 if track == "smoke" else 1000
    if not isinstance(coords, list) or len(coords) != 2 or not all(
        type(n) in (float, int) and 0 <= n <= scale and math.isfinite(n) for n in coords
    ):
        raise ValueError("Expected one in-range point")
    return [n/scale for n in coords]


def inside(point, bbox):
    x,y = point
    return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]
