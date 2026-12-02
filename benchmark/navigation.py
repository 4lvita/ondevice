"""Goal-only static navigation track with the same output contract for each model."""
import json
import re

PROMPT = """Given the current screenshot and user goal, choose exactly one next action.
Return one JSON object with action_type and the applicable fields:
click or long_press: point [x,y] normalized to 0..1000, origin top left.
scroll: direction (up, down, left, right). input_text: text. open_app: app_name.
navigate_back, navigate_home, wait: no other fields.
User goal:
"""
ACTIONS = {"click","long_press","scroll","input_text","open_app","navigate_back","navigate_home","wait"}


def parse(raw):
    raw = raw.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.S)
    action = json.loads(match[1] if match else raw)
    kind = action["action_type"]
    if kind not in ACTIONS:
        raise ValueError("Unknown action type")
    return action


def evaluate(raw, row):
    action = parse(raw)
    kind = action["action_type"]
    ref = row["reference_action"]
    same = kind == ref["action_type"]
    result = dict(action=action, type_correct=same, correct=same)
    if kind in ("click","long_press"):
        xy = action["point"]
        if not isinstance(xy,list) or len(xy)!=2 or not all(type(v) in (int,float) and 0<=v<=1000 for v in xy):
            raise ValueError("Invalid action point")
        x,y = [v/1000 for v in xy]
        result["point"] = [x,y]
        if same:
            left,top,right,bottom = row["bbox_xyxy_norm"]
            result["correct"] = left <= x <= right and top <= y <= bottom
    elif kind in ("open_app","input_text","scroll"):
        key = {"scroll":"direction","input_text":"text","open_app":"app_name"}[kind]
        value = action[key]
        if not isinstance(value,str) or (kind=="scroll" and value not in ("up","down","left","right")):
            raise ValueError("Invalid action argument")
        result["correct"] = same and value == ref.get(key)
    return result
