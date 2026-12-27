"""Makes the AI narration with the open Kokoro voice (Apache-2.0). Only needed if script.json changes.
Setup: pip install kokoro-onnx soundfile, and download kokoro-v1.0.onnx and voices-v1.0.bin from
https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0
Run:   python3 make_ai_voice.py <folder with the two model files> [scene ids...]"""
import json, os, re, sys, soundfile as sf
from kokoro_onnx import Kokoro
M = sys.argv[1]; only = sys.argv[2:]
src = os.path.dirname(os.path.abspath(__file__)); out = src + "/ai_voice"; os.makedirs(out, exist_ok=True)
k = Kokoro(M + "/kokoro-v1.0.onnx", M + "/voices-v1.0.bin")
SAY = [("GRPO", "G R P O"), ("DAPO", "Dappo"), ("Dr.", "Doctor"), ("Qwen", "Kwen"), ("GAE", "G, A, E,"), ("PPO", "P P O"), ("LoRA", "Laura"), ("1,220", "twelve hundred and twenty")]  # how to pronounce things
tot = 0
for s in json.load(open(src + "/script.json")):
    if only and s["id"] not in only: continue
    for i, b in enumerate(s["beats"], 1):
        for x, y in SAY: b = b.replace(x, y)
        a, sr = k.create(b.replace(",,", ","), voice="af_heart", speed=0.95, lang="en-us")
        sf.write(f"{out}/{s['id']}_{i}.wav", a, sr); tot += len(a) / sr
print("speech %.1f min" % (tot / 60))
