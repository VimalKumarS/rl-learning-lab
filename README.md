# RL learning lab

Notes and interactive guides from learning reinforcement learning, from a small gridworld to RLHF (training a language model from human preferences). Everything is explained in plain language, with worked examples and real results.

## Start here

| Step | Guide | What it covers |
|---|---|---|
| 1 | [RL basics](RL_basics.md) | The basics: states, rewards, policies and Q-learning, with a quiz |
| 2 | [Gridworld script](01_q_learning.py) | The same gridworld in about 80 lines of plain Python |
| 3 | [Archer visual guide](L3_visual_guide.md) | Policy gradients: REINFORCE, baselines and actor-critic, with one network update shown step by step |
| 4 | [Archer cell guide](LAB_GUIDE.md) | A cell-by-cell companion to the course's Archer notebook |
| 5 | [RLHF visual guide](rlhf/L5_visual_guide.md) | RLHF: reward models, token rewards, reward hacking and the value head |
| 6 | [LLM router guide](llm%20router/LLM_Router_visual_guide.md) | Route each question to a strong or a cheap model, using human votes: tiers, SW ranking, matrix factorization and PGR |

The guides also come as interactive pages, with sliders and networks you can train: `index.html`, `L3_visual_guide.html`, `rlhf/L5_visual_guide.html` and `llm router/LLM_Router_visual_guide.html`. GitHub shows those as source code, so download the repo and open them in a browser.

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

The TODOs are filled in and explained. Saved results are included unless the table says otherwise.

| Notebook | Topic |
|---|---|
| [L3_Build_the_Archer.ipynb](L3_Build_the_Archer.ipynb) | REINFORCE, baseline and actor-critic |
| [rlhf/L5_Lab_A_Reward_Model.ipynb](rlhf/L5_Lab_A_Reward_Model.ipynb) | Learn a reward model from human preferences |
| [rlhf/L5_Lab_B_Token_Rewards.ipynb](rlhf/L5_Lab_B_Token_Rewards.ipynb) | Turn one score into token advantages |
| [rlhf/L5_Lab_C_Reward_Hacking.ipynb](rlhf/L5_Lab_C_Reward_Hacking.ipynb) | Find replies that fool the reward model |
| [rlhf/L5_Lab_D_Value_Head.ipynb](rlhf/L5_Lab_D_Value_Head.ipynb) | Train the critic |
| [rlhf/L5_Flagship_Align_Tiny_Assistant.ipynb](rlhf/L5_Flagship_Align_Tiny_Assistant.ipynb) | Full RLHF with PPO (not run yet) |
| [socratic/Socratic_Tutor_PPO.ipynb](socratic/Socratic_Tutor_PPO.ipynb) | Train a tutor that hints instead of answering, with a reward model and PPO (no saved training results; needs an NVIDIA GPU) |
| [grpo/Reasoning_Model_GRPO.ipynb](grpo/Reasoning_Model_GRPO.ipynb) | Teach a 1.5B model to solve number puzzles with GRPO: 6% to 61.5% on the practice puzzles, in a two-stage run of over 2 hours (needs an NVIDIA GPU) |
| [llm router/LLM_Router_Part_1.ipynb](llm%20router/LLM_Router_Part_1.ipynb) | Build two LLM routers from Chatbot Arena votes. In the saved run, neither clearly beats random routing (runs on a Mac or in Colab; the first cell installs its packages) |

Run Lab A first and save its model to `rlhf/rm`, because the other RLHF labs load it. The model isn't in this repo because it is about 500 MB. Lab A took roughly 30 minutes on the Mac.

Some conversations in the preference dataset are offensive or upsetting.

## Credit

Apart from the LLM router, the notebooks are from Vizuara AI Labs' [RL in Production Bootcamp](https://github.com/VizuaraAI/RL-in-Production-Bootcamp-Resources) and remain their work. This copy adds solutions, explanations, extra data-review cells and Mac GPU support. The guides follow the same labs. The GRPO notebook is from the course's [RL in Production Cohort](https://github.com/RajatDandekar/RL-in-Production-Cohort) repo.

The LLM router is a small teaching version of [RouteLLM](https://arxiv.org/abs/2406.18665), trained on the [LMSYS Arena votes](https://huggingface.co/datasets/lmsys/lmsys-arena-human-preference-55k).

The RLHF preference data is Anthropic's [HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf) dataset.
