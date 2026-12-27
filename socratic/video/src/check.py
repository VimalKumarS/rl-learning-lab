"""Checks the lecture against the notebook: every code line shown must exist in it, and every worked number is recomputed.
Run: python3 check.py"""
import json, math, os, re
os.chdir(os.path.dirname(os.path.abspath(__file__)))
nb = json.load(open("../../Socratic_Tutor_PPO.ipynb"))
src = {re.sub(r"\s+", "", re.sub(r"\s+#.*$", "", l)) for c in nb["cells"] if c["cell_type"] == "code" for l in "".join(c["source"]).splitlines()}
html = open("scenes.html").read(); n = bad = 0
arrays = re.findall(r'code\([^\[]*?"Part[^"]*",(\[(?:"(?:[^"\\]|\\.)*",?)+\])', html) + re.findall(r'\["Part 5 · training loop",(\[(?:"(?:[^"\\]|\\.)*",?)+\])', html)
for a in arrays:
    for l in json.loads(a):
        n += 1
        if re.sub(r"\s+", "", l) not in src: bad += 1; print("NOT IN NOTEBOOK:", l)
print(f"{len(arrays)} code panels, {n} lines, {bad} not found"); assert len(arrays) == html.count('"Part ') and not bad
eq = lambda a, b: (_ for _ in ()).throw(AssertionError((a, b))) if abs(a - b) > .005001 else None
sg = lambda x: 1 / (1 + math.exp(-x)); L = math.log
for gap, P, l in [(-.4, .40, .91), (1.5, .82, .20)]: eq(sg(gap), P); eq(-L(sg(gap)), l)
for P, l in [(.95, .05), (.5, .69), (.05, 3.0)]: eq(-L(P), l)
pi, rf, V = [.5, .45, .6, .85], [.5, .3, .55, .5], [1.5, 1.6, 1.85, 1.95]
kl = [-.2 * L(a / b) for a, b in zip(pi, rf)]; R = kl[:3] + [kl[3] + 2]
for a, b in zip(kl, [0, -.08, -.02, -.11]): eq(a, b)
for a, b in zip(R, [0, -.08, -.02, 1.89]): eq(a, b)
d = [r + n_ - v for r, n_, v in zip(R, V[1:] + [0], V)]
for a, b in zip(d, [.10, .17, .08, -.06]): eq(a, b)
for lam, exp in [(1, [.30, .20, .03, -.06]), (.95, [.29, .20, .03, -.06]), (0, [.10, .17, .08, -.06])]:
    A, l = [0] * 4, 0
    for t in (3, 2, 1, 0): l = d[t] + lam * l; A[t] = l
    for a, b in zip(A, exp): eq(a, b)
    if lam == 1:
        for a, b in zip([x + v for x, v in zip(A, V)], [1.80, 1.80, 1.88, 1.89]): eq(a, b)
        eq(.5 * A[0] ** 2, .04); assert round(A[0], 3) == .295 and round(.5 * .295 ** 2, 2) == .04
clip = lambda r: min(max(r, .8), 1.2); pl = [max(-a * r, -a * clip(r)) for r, a in [(1.5, 1), (.5, -1), (1.1, 1)]]
for a, b in zip(pl + [sum(pl) / 3, max(-.5, -.8)], [-1.2, .8, -1.1, -.5, -.5]): eq(a, b)
P = [json.loads(x) for x in open("../../socratic_data/prefs.jsonl")]; c = [len(p["chosen"][0]["content"]) for p in P]; r = [len(p["rejected"][0]["content"]) for p in P]
assert (len(P), max(c), min(c), min(r), max(r)) == (1220, 528, 117, 641, 2451); assert abs(8799104 / 502832768 - .0175) < 1e-4
md = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown").replace("−", "-")
for s in ["+2.2", "+1.4", "+1.2", "+0.3", "| Leak rate | 0.43 | 0.27 |", "| Asks a question | 0.23 | **0.00** |", "| Length (characters) | 1,286 | 514 |", "| RM score | -1.5 | +0.7 |", "**41.1**", "35.9", "**73.6**", "| 2.5 |", "38.1", "I'm confused! What would you like me to explain?", "155 SocraticBench"]: assert s in md, s
print("all worked numbers and quoted results match")
