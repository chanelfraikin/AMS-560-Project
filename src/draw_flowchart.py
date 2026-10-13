"""Draw the system flow chart to docs/system_flowchart.png (matplotlib only).
Grid layout, orthogonal arrows, request/response pairs drawn as parallel arrows."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BLUE, PINK, GREEN = "#AED6F1", "#F5B7B1", "#ABEBC6"
EDGE = {BLUE: "#2E86C1", PINK: "#CB4335", GREEN: "#239B56"}
W, H = 3.7, 1.65                      # box size
L, M, R = 0.6, 6.4, 12.2              # column x (left edge)
R1, R2, R3, R4 = 8.6, 6.2, 3.6, 0.9   # row y (bottom edge)

boxes = {
    "gen":   (L, R1, BLUE,  "01  Event Stream Generator",   "tweets / news / feed text with\ninjected errors: single, duplicated,\nstale, contradictory"),
    "ing":   (R, R1, PINK,  "03  Event Ingestor +\n     Event State Predictor", "claims -> belief: P(location),\nP(end_time), P(magnitude), P(exists)\nverify(attr) on request"),
    "pred":  (M, R2, PINK,  "04  Demand Predictor",         "baseline[weekday, slot, zone]\n+ event effect(location, end_time,\nmagnitude)"),
    "opt":   (L, R3, GREEN, "06  Optimizer",                "transportation LP over 66 zones\nsolve / evaluate / solve_batch"),
    "ctrl":  (M, R3, GREEN, "07  Fleet + Verification\n     Controller", "re-solve top-K alternatives\n-> R / D / VOI per attribute;\npolicy picks what to verify"),
    "harn":  (L, R4, BLUE,  "02  Experiment Harness",       "scenario, error spec, seed, policy\nregret = true cost - oracle cost"),
    "sim":   (M, R4, PINK,  "05  Fleet + Scenario Simulator", "holds the TRUE event; 15-min steps,\nreplay + event; realized cost,\nnext fleet state"),
}

fig, ax = plt.subplots(figsize=(17.5, 11.8))
ax.set_xlim(-1.1, 16.5); ax.set_ylim(-0.5, 11.2); ax.axis("off")
TEXTS = []   # (text artist, owning box key or None) for the overlap check

for key, (x, y, col, title, sub) in boxes.items():
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.02,rounding_size=0.15",
                                facecolor=col, edgecolor=EDGE[col], linewidth=1.8))
    TEXTS.append((ax.text(x + 0.15, y + H - 0.12, title, ha="left", va="top", fontsize=10.5, fontweight="bold"), key))
    TEXTS.append((ax.text(x + 0.15, y + 0.1, sub, ha="left", va="bottom", fontsize=8.2, color="#333333"), key))

AR = dict(arrowstyle="-|>", color="#444444", lw=1.4, shrinkA=0, shrinkB=0, mutation_scale=15)

def label(x, y, text, ha="center", va="center", rot=0):
    TEXTS.append((ax.text(x, y, text, ha=ha, va=va, fontsize=8, rotation=rot, color="#222222",
                          bbox=dict(facecolor="white", edgecolor="none", pad=1.2)), None))

def straight(p0, p1, text=None, lx=0, ly=0, ha="center", va="center"):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=AR)
    if text:
        label((p0[0] + p1[0]) / 2 + lx, (p0[1] + p1[1]) / 2 + ly, text, ha, va)

def elbow(points, text=None, at=None, rot=0, ha="center", va="center"):
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color="#444444", lw=1.4, solid_capstyle="round")
    ax.annotate("", xy=points[-1], xytext=points[-2], arrowprops=AR)
    if text:
        label(at[0], at[1], text, ha, va, rot)

# --- top row: generator -> ingestor
straight((L + W, R1 + H / 2), (R, R1 + H / 2), "report stream (text, source, timestamp)", ly=0.28)

# --- harness -> generator, along the far-left edge (inner line)
elbow([(L, R4 + 0.45), (-0.25, R4 + 0.45), (-0.25, R1 + 0.45), (L, R1 + 0.45)],
      "error spec + seed", at=(-0.08, (R4 + R1) / 2 + 0.45), rot=90)

# --- simulator -> generator: the simulator holds the true event (outer line, under the harness)
elbow([(M + W / 2 + 1.2, R4), (M + W / 2 + 1.2, R4 - 0.3), (-0.6, R4 - 0.3), (-0.6, R1 + 1.0), (L, R1 + 1.0)],
      "true event state", at=(-0.78, (R4 + R1) / 2 + 0.45), rot=90)

# --- ingestor -> predictor (belief MAP), via the gap between rows 1 and 2
elbow([(R + 0.9, R1), (R + 0.9, R2 + H / 2), (M + W, R2 + H / 2)],
      "belief: MAP values + P(exists)", at=((M + W + R + 0.9) / 2, R2 + H / 2 + 0.28))

# --- ingestor <-> controller (full belief down, verify request up), right column
xb, xv = R + 2.3, R + 2.9
elbow([(xb, R1), (xb, R3 + H / 2 + 0.25), (M + W, R3 + H / 2 + 0.25)],
      "belief (full distributions)", at=(xb - 0.15, R3 + H + 1.2), rot=90, ha="right")
elbow([(M + W, R3 + H / 2 - 0.25), (xv, R3 + H / 2 - 0.25), (xv, R1)],
      "verify_request(attr)", at=(xv + 0.15, R3 + H + 1.2), rot=90, ha="left")

# --- controller <-> predictor (vertical pair)
xc = M + W / 2
straight((xc - 0.35, R3 + H), (xc - 0.35, R2), "counterfactual\nevent values", lx=-0.5, ha="right")
straight((xc + 0.35, R2), (xc + 0.35, R3 + H), "demand by zone", lx=0.5, ha="left")

# --- controller <-> optimizer (horizontal pair)
yc = R3 + H / 2
straight((M, yc + 0.25), (L + W, yc + 0.25), "fleet n, demand d", ly=0.28)
straight((L + W, yc - 0.25), (M, yc - 0.25), "plan x, predicted cost", ly=-0.3)

# --- controller <-> simulator (vertical pair)
straight((xc - 0.35, R3), (xc - 0.35, R4 + H), "plan x_ij", lx=-0.45, ha="right")
straight((xc + 0.35, R4 + H), (xc + 0.35, R3), "sim_state: time step,\nfleet per zone, travel times", lx=0.45, ha="left")

# --- harness <-> simulator (horizontal pair, bottom row)
ys = R4 + H / 2
straight((L + W, ys + 0.25), (M, ys + 0.25), "scenario:\nwindow, true event", ly=0.42)
straight((M, ys - 0.25), (L + W, ys - 0.25), "true cumulative cost", ly=-0.3)

# --- optimizer -> harness (predicted cost)
straight((L + W / 2, R3), (L + W / 2, R4 + H), "predicted cumulative cost", lx=0.3, ha="left")

# --- legend (bottom right) and step order (below the boxes)
for i, (col, txt) in enumerate([(BLUE, "experiment side"), (PINK, "system we build"),
                                (GREEN, "novel part: decision-aware verification")]):
    ax.add_patch(FancyBboxPatch((R, R4 + 1.05 - i * 0.45), 0.35, 0.28, boxstyle="round,pad=0.01",
                                facecolor=col, edgecolor=EDGE[col]))
    ax.text(R + 0.5, R4 + 1.19 - i * 0.45, txt, va="center", fontsize=9)
ax.text(L, 0.3, "One 15-minute step:   1  ingest reports -> belief      2  controller: plan + sensitivities + verify request\n"
                 "                      3  ingestor verifies -> controller re-plans      4  simulator applies the plan -> realized cost",
        va="top", fontsize=9, color="#222222")
ax.text(8.0, 10.85, "Reliable LLM Event Interpretation for Dynamic Fleet Optimization  -  system flow (AMS 560 Group 8)",
        ha="center", va="center", fontsize=12.5, fontweight="bold")

# --- overlap check: every text must stay inside its own box and outside every other box
fig.canvas.draw()
inv = ax.transData.inverted()
problems = 0
for t, owner in TEXTS:
    bb = t.get_window_extent(fig.canvas.get_renderer()).transformed(inv)
    for key, (x, y, *_rest) in boxes.items():
        inside = bb.x0 >= x - 0.02 and bb.x1 <= x + W + 0.02 and bb.y0 >= y - 0.02 and bb.y1 <= y + H + 0.02
        overlaps = bb.x1 > x and bb.x0 < x + W and bb.y1 > y and bb.y0 < y + H
        if (owner == key and not inside) or (owner != key and overlaps):
            problems += 1
            print(f"OVERLAP: '{t.get_text()[:40]}' vs box {key}")
print("overlap check:", "clean" if problems == 0 else f"{problems} problem(s)")

out = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "docs", "system_flowchart.png")
fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
print("written", out)
