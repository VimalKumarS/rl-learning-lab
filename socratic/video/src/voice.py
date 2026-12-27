"""python3 voice.py -> narration, timings and captions.
To use your own voice, save recordings as voice/<scene id>_<line number>.wav or .m4a, then rerun this and render.mjs."""
import json, subprocess, os, wave, array, re
from concurrent.futures import ThreadPoolExecutor
SR = 48000
os.chdir(os.path.dirname(os.path.abspath(__file__))); B = "build"; os.makedirs(B, exist_ok=True)
script = json.load(open("script.json")); pcm = array.array("h"); caps = []
def make(k):
    src = next(f for f in (f"voice/{k}.wav", f"voice/{k}.m4a", f"ai_voice/{k}.wav") if os.path.exists(f))  # your voice first
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", f"{B}/{k}.wav"], check=True)
with ThreadPoolExecutor(6) as ex: list(ex.map(make, [f"{s['id']}_{i}" for s in script for i in range(1, len(s["beats"]) + 1)]))
sil = lambda s: pcm.extend([0] * int(s * SR)); now = lambda: len(pcm) / SR
for s in script:
    s["start"] = now(); s["at"] = []; sil(.9)
    for i, b in enumerate(s["beats"], 1):
        a = now(); s["at"].append(a - s["start"]); pcm.frombytes(wave.open(f"{B}/{s['id']}_{i}.wav").readframes(10**9)); e = now()
        parts = re.split(r"(?<=[.?!]) ", b); n = sum(map(len, parts)); c = a
        for q in parts: d = (e - a) * len(q) / n; caps.append((c, c + d, q)); c += d
        sil(.7)
    sil(.6 if s is not script[-1] else 3); s["dur"] = now() - s["start"]
o = wave.open(f"{B}/narration.wav", "wb"); o.setparams((1, 2, SR, 0, "NONE", "")); o.writeframes(pcm.tobytes()); o.close()
open(f"{B}/timeline.js", "w").write("window.TL=" + json.dumps(script) + ";window.TOTAL=" + str(now()))
def ts(x): x = round(x * 1000); return "%02d:%02d:%02d,%03d" % (x // 3600000, x % 3600000 // 60000, x % 60000 // 1000, x % 1000)
open("../socratic_tutor_captions.srt", "w").write("".join(f"{i}\n{ts(a)} --> {ts(b)}\n{q}\n\n" for i, (a, b, q) in enumerate(caps, 1)))
print("total %d:%04.1f" % (now() // 60, now() % 60)); [print("%d:%02d %s" % (s["start"] // 60, s["start"] % 60, s["title"])) for s in script]
