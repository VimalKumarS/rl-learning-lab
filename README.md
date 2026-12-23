# RL learning lab

Notes and interactive guides from learning reinforcement learning, from a small gridworld to RLHF (training a language model from human preferences). Everything is explained in plain language, with worked examples and real results.

## Start here

| Step | File | What it covers |
|---|---|---|
| 1 | `index.html` | The basics: states, rewards, policies and Q-learning, with a live gridworld and a quiz |
| 2 | `01_q_learning.py` | The same gridworld in about 80 lines of plain Python |
| 3 | `L3_visual_guide.html` | Policy gradients: REINFORCE, baselines and actor-critic, with networks you can train step by step |
| 4 | `LAB_GUIDE.md` | A cell-by-cell companion to the course's Archer notebook |
| 5 | `rlhf/L5_visual_guide.html` | RLHF: reward models, token rewards, reward hacking and the value head |

GitHub shows HTML files as source code. Clone or download the repo, then open them in a browser. They need no installation or internet connection.

## Run the code

`01_q_learning.py` needs only Python 3:

```bash
python3 01_q_learning.py
```

The course notebooks need more. These versions were tested with Python 3.11 on an Apple M4 Pro:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Credit

The guides follow labs from Vizuara AI Labs' [RL in Production Bootcamp](https://github.com/VizuaraAI/RL-in-Production-Bootcamp-Resources), and include short code excerpts from them. The notebooks are not included here; get the originals from that repo.

The preference data discussed in the RLHF guide is Anthropic's [HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf) dataset.
