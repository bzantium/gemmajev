"""Render a side-by-side video of one maze asked two ways, from two saved rollouts.

Left: the open/blocked rollout from examples/maze_mlx.py (or examples/maze.py).
Right: the movement rollout from examples/navigate.py. Both must use the same map.
Every frame is drawn from the recorded steps; nothing is re-run or smoothed.

Needs PyAV, Pillow and NumPy (pip install av pillow numpy).

    python tools/render_question_comparison.py \
      --before runs/mlx-three-mazes --after runs/three-mazes-movement --maze 1 \
      --output question-comparison.mp4
"""
import argparse
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--before", required=True, help="Open/blocked rollout directory (maze-N.json)")
parser.add_argument("--after", required=True, help="Movement rollout directory (maze-N.json)")
parser.add_argument("--maze", type=int, default=1, help="Which of the three mazes (1-3)")
parser.add_argument("--output", required=True)
parser.add_argument("--font", default="/System/Library/Fonts/SFNS.ttf", help="A variable TrueType font")
args = parser.parse_args()
before = json.loads((Path(args.before) / f"maze-{args.maze}.json").read_text())["episodes"][0]
after = json.loads((Path(args.after) / f"maze-{args.maze}.json").read_text())
out = args.output
st = before["initial_state"]
if before["id"] != after["case"]["id"] or st != after["case"]["initial_state"]:
    raise ValueError(f"Different mazes: {before['id']} vs {after['case']['id']}; pass matching --maze files")
N = st["size"]; walls = {tuple(w) for w in st["walls"]}
start, goal = tuple(st["position"]), tuple(st["goal"])

def path(steps):
    return [(tuple(s["next_position"]), bool(s["collision"])) for s in steps]
B, A = path(before["steps"]), path(after["steps"])

W, H, FPS = 1600, 1000, 30
SF = args.font
def font(size, bold=False):
    try:
        f = ImageFont.truetype(SF, size)
    except OSError:
        return ImageFont.load_default(size)  # Pillow >= 10.1
    if bold:
        try:
            f.set_variation_by_name("Bold")
        except (OSError, ValueError):
            pass  # static font: use it as is
    return f


f_title = font(52, True)
f_num = font(56, True)
f_lab = font(28)
f_foot = font(28)
INK=(32,33,36); MUTED=(95,99,104); WALL=(201,205,214); BG=(255,255,255)
RED=(217,48,37); GREEN=(30,142,62); BLUE=(26,115,232); GOAL=(249,171,0)
TRAIL_B=(240,170,165); TRAIL_A=(150,205,165)

PW = W // 2 - 100
cell = min(11, (PW - 40) // N); mpx = cell * N
panels = [dict(short="Before: 4 questions", x=80, tint=(252,232,230), edge=RED, trail=TRAIL_B, steps=B),
          dict(short="After: 1 question", x=W//2+20, tint=(230,244,234), edge=GREEN, trail=TRAIL_A, steps=A)]
MY = 180

def base():
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    for p in panels:
        d.rounded_rectangle([p["x"]+40, 50, p["x"]+PW-40, 140], 16, fill=p["tint"], outline=p["edge"], width=3)
        d.text((p["x"]+PW//2, 95), p["short"], font=f_title, fill=INK, anchor="mm")
        mx = p["x"] + (PW-mpx)//2
        p["mx"] = mx
        d.rectangle([mx-2, MY-2, mx+mpx+1, MY+mpx+1], outline=WALL, width=2)
        for (r,c) in walls:
            d.rectangle([mx+c*cell, MY+r*cell, mx+c*cell+cell-1, MY+r*cell+cell-1], fill=WALL)
    d.text((W//2, H-30), "Same trained model, same maze. Replayed; not inference speed.", font=f_foot, fill=MUTED, anchor="mm")
    return im

# Both sides advance together until the shorter run finishes; then the longer one fast-forwards.
slow_rate = 45 / FPS  # attempts per frame
lens = [len(B), len(A)]
short, long_ = min(lens), max(lens)
slow_frames = int(np.ceil(short / slow_rate))
ff_frames = 6 * FPS if long_ > short else 0
hold = 2 * FPS
counts = [min(long_, int((f + 1) * slow_rate)) for f in range(slow_frames)]
ff_rate = (long_ - short) / ff_frames if ff_frames else 0
counts += [min(long_, short + int((f + 1) * ff_rate)) for f in range(ff_frames)]
counts[-1] = long_
counts += [long_] * hold
ff_side = 0 if len(B) >= len(A) else 1

bg = base()
layer = [Image.new("RGBA", (W, H), (0,0,0,0)) for _ in panels]
drawn = [0, 0]; hits = [0, 0]; lastpos = [start, start]; flash = [0, 0]
container = av.open(out, "w"); stream = container.add_stream("libx264", rate=FPS)
stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"; stream.options = {"crf": "18", "preset": "slow"}

for f, nb in enumerate(counts):
    targets = [min(nb, len(B)), min(nb, len(A))]
    for i, p in enumerate(panels):
        dl = ImageDraw.Draw(layer[i])
        while drawn[i] < targets[i]:
            pos, col = p["steps"][drawn[i]]
            if col: hits[i] += 1; flash[i] = 4
            else:
                r, c = pos
                dl.rectangle([p["mx"]+c*cell+2, MY+r*cell+2, p["mx"]+c*cell+cell-3, MY+r*cell+cell-3], fill=p["trail"]+(255,))
            lastpos[i] = pos; drawn[i] += 1
    im = bg.copy()
    for i, p in enumerate(panels):
        im.paste(layer[i], (0, 0), layer[i])
    d = ImageDraw.Draw(im)
    for i, p in enumerate(panels):
        mx = p["mx"]
        gr, gc = goal; d.rectangle([mx+gc*cell, MY+gr*cell, mx+gc*cell+cell-1, MY+gr*cell+cell-1], fill=GOAL)
        r, c = lastpos[i]; cx, cy = mx+c*cell+cell/2, MY+r*cell+cell/2
        d.ellipse([cx-7, cy-7, cx+7, cy+7], fill=(RED if flash[i] else BLUE), outline=BG, width=2)
        flash[i] = max(0, flash[i]-1)
        done = drawn[i] == len(p["steps"])
        y = MY + mpx + 16
        d.text((mx, y), f"{drawn[i]:,}", font=f_num, fill=INK)
        d.text((mx, y+64), "attempts", font=f_lab, fill=MUTED)
        hx = mx + 240
        d.text((hx, y), f"{hits[i]:,}", font=f_num, fill=(RED if hits[i] else INK))
        d.text((hx, y+64), "wall hits", font=f_lab, fill=MUTED)
        if done:
            d.rounded_rectangle([mx+mpx-140, y+6, mx+mpx, y+58], 26, fill=p["edge"])
            d.text((mx+mpx-70, y+32), "Goal", font=f_lab, fill=BG, anchor="mm")
    if slow_frames <= f < slow_frames + ff_frames:
        fx = panels[ff_side]["mx"] + mpx // 2; d.rounded_rectangle([fx-100, MY+mpx//2-24, fx+100, MY+mpx//2+24], 24, fill=(241,243,244)); d.text((fx, MY+mpx//2), "fast-forward", font=f_lab, fill=INK, anchor="mm")
    frame = av.VideoFrame.from_ndarray(np.asarray(im), format="rgb24")
    for pkt in stream.encode(frame): container.mux(pkt)
for pkt in stream.encode(): container.mux(pkt)
container.close()
print("frames", len(counts), "seconds", len(counts) / FPS, "before", len(B), hits[0], "after", len(A), hits[1])
