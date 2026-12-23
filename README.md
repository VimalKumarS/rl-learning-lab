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

The notebooks need more. These versions were tested with Python 3.11 on an Apple M4 Pro:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

## Notebooks

The TODOs are filled in and explained, and the saved results are included.

| Notebook | Topic |
|---|---|
| `L3_Build_the_Archer.ipynb` | REINFORCE, baseline and actor-critic |
| `rlhf/L5_Lab_A_Reward_Model.ipynb` | Learn a reward model from human preferences |
| `rlhf/L5_Lab_B_Token_Rewards.ipynb` | Turn one score into token advantages |
| `rlhf/L5_Lab_C_Reward_Hacking.ipynb` | Find replies that fool the reward model |
| `rlhf/L5_Lab_D_Value_Head.ipynb` | Train the critic |
| `rlhf/L5_Flagship_Align_Tiny_Assistant.ipynb` | Full RLHF with PPO (not run yet) |

Run Lab A first and save its model to `rlhf/rm`, because the other RLHF labs load it. The model isn't in this repo because it is about 500 MB. Lab A took roughly 30 minutes on the Mac.

Some conversations in the preference dataset are offensive or upsetting.

## Credit

The notebooks are from Vizuara AI Labs' [RL in Production Bootcamp](https://github.com/VizuaraAI/RL-in-Production-Bootcamp-Resources) and remain their work. This copy adds solutions, explanations, extra data-review cells and Mac GPU support. The guides follow the same labs.

The preference data is Anthropic's [HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf) dataset.
