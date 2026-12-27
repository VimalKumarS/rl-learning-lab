"""Checks the lecture against the notebook: every code line shown must exist in it, every worked number is recomputed,
and every quoted result must appear in the notebook's text. Run: python3 check.py"""
import ast, json, math, os, re
os.chdir(os.path.dirname(os.path.abspath(__file__)))
nb = json.load(open("../../Reasoning_Model_GRPO.ipynb"))
norm = lambda l: re.sub(r"\s+", "", re.sub(r"\s+#.*$", "", l))
src = {norm(l) for c in nb["cells"] if c["cell_type"] == "code" for l in "".join(c["source"]).splitlines()}
html = open("scenes.html").read(); q = r"(?:\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*')"
arrays = [ast.literal_eval(a) for a in re.findall(r'code\([^\[]*?"Part[^"]*",(\[(?:' + q + r",?)+\])", html)]
bad = [l for a in arrays for l in a if norm(l) not in src]
print(len(arrays), "code panels,", sum(map(len, arrays)), "lines, not found:", bad); assert not bad and len(arrays) == html.count('"Part ')
n = 0
def eq(a, b, t=.005001):
    global n; n += 1; assert abs(a - b) <= t, (a, b)
# the group
for k, avg, good, wrong in [(1, .125, 2.65, -.38), (2, .25, 1.73, -.58), (4, .5, 1, -1)]:
    r = [1] * k + [0] * (8 - k); m = sum(r) / 8; sd = math.sqrt(sum((x - m) ** 2 for x in r) / 8)
    eq(m, avg); eq((1 - m) / sd, good); eq((0 - m) / sd, wrong)  # by hand, without the tiny epsilon
eq(2 * .75 ** 2, 1.125, 1e-9); eq(6 * .25 ** 2, .375, 1e-9); eq(1.5 / 8, .1875, 1e-9); eq(math.sqrt(.1875), .433, .0005); eq(2 * 1.7320508, 3.464, .0005); eq(6 * .5773503, 3.464, .0005)
eq(.94 ** 8, .61); eq(3 / 8, .38)
# one token
sm = lambda z: [math.exp(x) / sum(map(math.exp, z)) for x in z]
z = [2, 1, 0]; P = sm(z); [eq(a, b, .0005001) for a, b in zip(P, [.665, .245, .090])]; eq(sum(map(math.exp, z)), 11.11); eq(math.exp(2), 7.39)
for pick, A, Z, Q in [(1, 1.73, [1.42, 1.65, -.08], [.403, .507, .090]), (0, -.58, [1.90, 1.07, .03], [.630, .274, .096])]:
    new = [x + .5 * A * ((j == pick) - p) for j, (x, p) in enumerate(zip(z, P))]
    [eq(a, b) for a, b in zip(new, Z)]; [eq(a, b, .00051) for a, b in zip(sm(new), Q)]
# logs, loss, clip
for a, b in [(.5, -.69), (.4, -.92), (.9, -.11), (.1, -2.30), (.01, -4.61), (.18, -1.71)]: eq(math.log(a), b)
eq(.5 * .4 * .9, .18); eq(.6 / .4, 1.5)
g = lambda r, A: min(r * A, min(max(r, .8), 1.2) * A)
eq(1.5 * 1.73, 2.60); eq(1.2 * 1.73, 2.08); eq((g(1.5, 1.73) + g(1, 1.73)) / 2, 1.90); eq(1.5 * -.58, -.87); eq(1.2 * -.58, -.70); eq((g(1.5, -.58) + 2 * g(1, -.58)) / 3, -.68)
eq(.58 / 40, .0145, 1e-9); eq(.58 / 400, .00145, 1e-9)
md = "".join("".join(c["source"]) for c in nb["cells"]).replace("−", "-")
Q = ["**6%**", "one guess in 12 words", "`4 * (15 - 16)`", "264 words", "59% of the tries ran out of room", "Oops, let's try another approach", "`16 * 4 + 15 = 79`", "peaked at **62%**", "seed 0 at **43%**",
     "**51.0** and **38.0**", "| Nothing (defaults), seed 1 | 56% |", "| `oversample = 2`, seed 1 | 23% | Climbed fast, then collapsed", "52 ms against 82 ms", "steps=150", "lr=1e-4", "epochs=1", "clip=0.2", "puzzles_per_step=8", "group_size=8", "push 10 times smaller"]
for s in Q: assert s in md, s
print(n, "worked numbers and", len(Q), "quoted facts match")
