"""Reproduce the report's conservative post-hoc breakdown from frozen predictions."""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.grounding import inside, point
from benchmark.mobimind import next_action
from benchmark.navigation import evaluate

# Target names checked against the original screenshot, step and annotated element.
# These are guidance-only, never assigned a coordinate or an executable hit.
NAMED = {
    ("qwen08","acs-10688-6"): 'click on the "To" field',
    ("qwen08","acs-983-4"): 'click on the Gmail icon',
    ("qwen08","acs-13981-4"): 'click on the send button',
    ("qwen08","acs-5455-5"): 'click on the send button',
    ("qwen2","acs-13218-6"): '{"action_type":"click","fields":{"date":"October 5"}}',
    ("qwen2","acs-14283-0"): '{"action_type":"click","text":"Meditations"}',
}
MOBI = {"mobi2","mobibf2"}


def unique(pairs):
    obj = {}
    for k,v in pairs:
        if k in obj:
            raise ValueError("duplicate key")
        obj[k] = v
    return obj


def strip_wrapper(content):
    s = content.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, re.S)
    return fence[1].strip() if fence else s


def decode_form(s, alias, navigation):
    """Use only the response, model contract and task. No gold labels here."""
    if alias in MOBI:
        try:
            obj, end = json.JSONDecoder(object_pairs_hook=unique).raw_decode(s)
        except json.JSONDecodeError:
            # Only a single click with a single bbox. Ignore the description's
            # unescaped quotation marks, retaining every coordinate verbatim.
            match = re.fullmatch(r'\{\s*"action"\s*:\s*"click"\s*,\s*"parameters"\s*:\s*\{\s*"target_element"\s*:\s*"[^{}\[\]\n]*"\s*,\s*"bbox"\s*:\s*(\[[\d\s.,-]+\])\s*\}\s*\}[\s}\])]*',s)
            if match and s.count('"bbox"')==1 and s.count('"action"')==1:
                return json.dumps({"action":"click","parameters":{"bbox":json.loads(match[1])}}), "quoted_description"
            raise
        if isinstance(obj,dict) and end==len(s) and set(obj)=={"action","app_name"} and obj["action"]=="open_app":
            return json.dumps({"action":"open_app","parameters":{"app_name":obj["app_name"]}}), "app_name_field"
        if not isinstance(obj,dict) or not re.fullmatch(r"[}\])\s]+",s[end:]) or not s[end:].strip():
            raise ValueError("no supported MobiMind repair")
        return json.dumps(obj), "trailing_delimiters"
    if not navigation:
        if alias == "owl2":
            raise ValueError("no supported tool-call repair")
        if s.startswith("<points "):
            xml = ElementTree.fromstring(s)
            if xml.tag!="points" or len(xml) or set(xml.attrib)-{"x1","y1","alt"}:
                raise ValueError("ambiguous XML")
            coords = [float(xml.attrib[k]) for k in ("x1","y1")]
            return json.dumps({"point_2d":coords}), "xml_point"
        if re.fullmatch(r'\{\s*"point_2d"\s*:\s*\[\s*\d+\s*,\s*\d+\s*\]\s*\]\s*\}',s):
            return re.sub(r"\]\s*\]\s*\}$","]}",s), "extra_square_bracket"
        pair=json.loads(s,object_pairs_hook=unique)
        if isinstance(pair,list) and len(pair)==2:
            return json.dumps({"point_2d":pair}), "bare_point"
        raise ValueError("no supported grounding repair")
    direction = re.fullmatch(r"scroll\s*:?\s*(?:direction\s*[:,]?\s*)?\(?(up|down|left|right)\)?\.?",s,re.I)
    if direction:
        return json.dumps({"action_type":"scroll","direction":direction[1].lower()}), "plain_scroll"
    click = re.fullmatch(r"click\s*:?\s*(\[\s*\d+\s*,\s*\d+\s*\])",s,re.I)
    if click:
        return json.dumps({"action_type":"click","point":json.loads(click[1])}), "plain_click"
    if s.startswith("json_output:"):
        return s.removeprefix("json_output:").strip(), "json_prefix"
    named_app = re.fullmatch(r'action_type:\s*open_app\s*\n(?:fields:\s*)?app_name:\s*"?([\w -]+)"?',s)
    if named_app:
        return json.dumps({"action_type":"open_app","app_name":named_app[1]}), "plain_app"
    click_pair = re.fullmatch(r'action_type:\s*click(?: on [^\n]+)?\nclicks?\s*:?\s*(\[\s*\d+\s*,\s*\d+\s*\])',s,re.I)
    if click_pair:
        return json.dumps({"action_type":"click","point":json.loads(click_pair[1])}), "plain_click_fields"
    commented = re.fullmatch(r'\{\s*"action_type"\s*:\s*"click"\s*,\s*"(?:point|click|clicks)"\s*:\s*(\[\s*\d+\s*,\s*\d+\s*\])\s*(?:#|//)[^\n{}]+\n\s*\}',s)
    if commented:
        return json.dumps({"action_type":"click","point":json.loads(commented[1])}), "commented_click"
    obj = json.loads(s,object_pairs_hook=unique)
    if obj.get("action_type")=="click":
        keys = set(obj) - {"action_type"}
        if len(keys)==1 and keys <= {"click","clicks","coordinate","coordinates"}:
            return json.dumps({"action_type":"click","point":obj[keys.pop()]}), "coordinate_key"
        if keys=={"fields"} and isinstance(obj["fields"],dict) and set(obj["fields"])=={"x","y"}:
            return json.dumps({"action_type":"click","point":[obj["fields"]["x"],obj["fields"]["y"]]}), "xy_fields"
    if obj.get("action_type") in ("type","input_text") and set(obj)=={"action_type","input_text"}:
        return json.dumps({"action_type":"input_text","text":obj["input_text"]}), "text_input_key"
    raise ValueError("no supported navigation repair")


def adjudicate(r, dataset, ref):
    if r["status"] == "valid":
        return ("strict_correct" if r["correct"] else "valid_wrong"), "", ""
    if r["status"] != "invalid_output":
        return r["status"], "", ""
    alias = r["model"]
    s = strip_wrapper(json.loads(r["raw"])["choices"][0]["message"]["content"])
    expected = NAMED.get((alias,r["sample_id"])) if dataset=="androidcontrol-star" else None
    if expected:
        compact = json.dumps(json.loads(s),separators=(",",":")) if expected.startswith("{") else s
        assert compact==expected and ref["reference_action"]["action_type"]=="click"
        return "named_target_only","manual_target_match",compact
    try:
        nav = dataset=="androidcontrol-star"
        repaired,rule = decode_form(s,alias,nav)
        if nav:
            evaluator = next_action if alias in MOBI else evaluate
            correct = evaluator(repaired,ref)["correct"]
        else:
            correct = inside(point(repaired,alias,"evaluation"),ref["bbox_xyxy_norm"])
        return ("format_correct" if correct else "format_decoded_wrong"),rule,repaired
    except (ValueError,KeyError,TypeError,AttributeError,IndexError,ElementTree.ParseError):
        return "unresolved_format","",""


def write_csv(name, rows):
    with (OUT/name).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    source = ROOT/"results"
    audit, metrics = [], []
    for m in csv.DictReader((source/"mobile-comparison-20261203.csv").open()):
        name,alias,run = m["dataset"],m["model"],m["run_id"]
        manifest = json.loads((ROOT/"data/processed"/name/"manifest.json").read_text())
        refs = {r["sample_id"]:r for r in manifest["samples"]}
        counts,seen = Counter(),set()
        for line in (source/run/"predictions.jsonl").read_text().splitlines():
            r=json.loads(line)
            if r["model"]!=alias:
                continue
            i=r["sample_id"]
            assert i not in seen
            seen.add(i)
            label,rule,decoded = adjudicate(r,name,refs[i])
            counts[label]+=1
            audit.append(dict(dataset=name,model=alias,run_id=run,sample_id=i,status=r["status"],classification=label,rule=rule,decoded=decoded))
        assert seen==set(refs) and len(seen)==int(m["completed"])==100
        assert counts["strict_correct"]==int(m["correct"])
        assert counts["strict_correct"]+counts["valid_wrong"]==int(m["valid"])
        assert sum(counts[k] for k in ("format_correct","format_decoded_wrong","named_target_only","unresolved_format"))==int(m["invalid_output"])
        metrics.append(dict(dataset=name,model=alias,planned=len(seen),valid=int(m["valid"]),type_correct=m["type_correct"],
                            **{k:counts[k] for k in ("strict_correct","format_correct","named_target_only","valid_wrong","format_decoded_wrong","unresolved_format","length","server_error","timeout")}))
    assert len(audit)==len({(r["dataset"],r["model"],r["sample_id"]) for r in audit})==1500
    write_csv("response-audit.csv",audit)
    write_csv("sample-verdicts.csv", [{k: v for k, v in row.items() if k != "decoded"} for row in audit])
    write_csv("performance.csv",metrics)


if __name__=="__main__":
    main()
