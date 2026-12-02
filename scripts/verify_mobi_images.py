"""Change only the image to verify the MobiInfer visual input path."""
import hashlib
import json
import tempfile
from pathlib import Path

import requests
from PIL import Image, ImageDraw

from benchmark.grounding import payload
from benchmark.mobimind import grounding_point
from benchmark.server_manager import server

root = Path(__file__).resolve().parents[1]
directory = Path(tempfile.mkdtemp(prefix="mobi-image-control-",dir=root/"results"))
rows = []
for i in range(2):
    image = Image.new("RGB",(1024,640),"white")
    draw = ImageDraw.Draw(image)
    for side in range(2):
        x = 80+side*560
        draw.rounded_rectangle((x,160,x+280,420), radius=30,fill="red" if i==side else "blue")
    path = directory/f"control-{i}.png"
    image.save(path)
    rows.append(dict(image=str(path),image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     instruction="the red button",task_type="grounding"))
log = []
with server("mobi2",directory,rows[0],"evaluation",log.append) as url:
    for i,row in enumerate(rows):
        resp = requests.post(url+"/v1/chat/completions",json=payload("mobi2",row,"evaluation"),timeout=120)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        try:
            x,y = grounding_point(content)
            correct = (80+560*i)/1024 <= x <= (360+560*i)/1024 and .25 <= y <= 420/640
        except (KeyError,TypeError,ValueError):
            correct = False
        log.append(dict(image=row['image'],raw=content,correct=correct))
        print(i,content,correct,flush=True)
(directory/"verification.json").write_text(json.dumps(log,indent=2))
if sum(event.get("correct", False) for event in log) != len(rows):
    raise SystemExit("MobiInfer did not locate the red button in both control images")
