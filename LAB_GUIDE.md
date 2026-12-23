# Build the Archer: a cell-by-cell guide

Read each section here, then run the matching cell. The solutions are already filled in. Cells are numbered from 0, counting text cells too.

**The whole lab in one line:** try actions, make the ones that worked more likely, and find less noisy ways to decide what "worked" means.

## Set up

```bash
cd RL   # the folder containing this file
source .venv/bin/activate
jupyter lab L3_Build_the_Archer.ipynb
```

In VS Code: open the notebook, choose **Select Kernel → Python Environments → .venv**.

To rebuild from scratch: `python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt`

Run cells from top to bottom with Shift+Enter. A `...` you haven't filled in causes an error in a later cell, often `'ellipsis' object has no attribute ...`.

## Words you need first

| Word | Meaning | In this lab |
|---|---|---|
| State | What the agent sees | Distance to the target |
| Action | What it can do | Step closer, step back, shoot |
| Reward | Score for one step | −0.2 per step, up to +10 for a shot |
| Episode | One full try | From the start until the shot |
| Policy, π | The chance of picking each action | A small neural network |
| Return, G | Reward from now to the end, with later rewards shrunk | Worked out in TODO 3 |
| Value, V(s) | The return you expect from state s | A second small network, the critic |
| Advantage | How much better things went than expected | G − V(s) |
| Variance | How much the learning signal jumps around by luck | Measured in cell 20 |

## Part 0: the world and the networks

**Cell 0, introduction.** Names the three methods you will build. Each one keeps the same idea and reduces the noise.

**Cell 1, setup.** Loads the libraries and seeds PyTorch and NumPy. The archer's starting distances are *not* seeded, so results still change each time you run Part B. `GAMMA = 0.95` means a reward one step later counts for 95% as much.

**Cell 3, two worlds.**
- `ArcherBandit`: one shot, nine angles, and the middle one is best. Nothing you do affects a later step. RL calls this a *bandit*.
- `ArcherMDP`: the archer can walk before shooting, so an action now changes what is possible later. RL calls this an *MDP*.

Shooting pays 10 at 10m, 7.2 at 20m, 4.4 at 30m, 1.6 at 40m and −1.2 at 50m. A step costs only 0.2, so the best plan is to walk to 10m and then shoot.

- Always shooting straight away averages **4.4**.
- Always walking in first averages **9.6**.

Remember those two numbers. They tell you what each method learned.

**Cell 4, two networks.** `Policy` is the *actor*: it scores each action. The raw scores are called *logits*, and softmax turns them into probabilities. `Value` is the *critic*: it outputs one number, the return it expects from this state.

**Cells 5 and 6, TODO 1: choose an action.** Three ideas:
- **Sample.** Pick at random according to the probabilities. Always taking the top action would mean never trying the others.
- **Log-probability.** The handle for learning. Its gradient says how to change the network to make this action more likely.
- **Entropy.** How undecided the policy is. It is highest when all actions are equally likely and 0 when the policy is certain.

**Cell 7, one episode.** The RL loop: look, act, get a reward, repeat until done. It records everything so we can learn from it afterwards.

## Part A: one shot (bandit)

**Cells 8 to 10, TODO 2: REINFORCE.** After each shot, make that angle more likely, in proportion to its reward.
- *Why the minus sign?* Optimizers make a loss smaller. We want more reward, so we minimise its negative.
- *Why the entropy bonus?* It pays the policy a little for staying undecided, so it doesn't commit too early.

**Cell 11, plots.** The left plot is reward over time. The right plot is the final probability of each angle.

> **Look closely at the right plot.** In my run the policy put 99.7% on angle 4, but the bullseye is angle 5. Every reward here is positive, so *every* angle tried gets a push, even a mediocre one. A good angle found early can win before the best one is tried enough. This is the problem a baseline is meant to help with.

## Part B: walk, then shoot (MDP)

**Cells 13 and 14, TODO 3: returns.** A step closer earns −0.2, which looks bad on its own. It is only good because of the shot that follows. The return gives earlier actions credit for later rewards.

Work backwards, because each return needs the one after it. For rewards `[-0.2, -0.2, 10]`:

```
G2 = 10
G1 = -0.2 + 0.95 * 10   = 9.3
G0 = -0.2 + 0.95 * 9.3  = 8.635
```

**Cells 15 and 16, TODOs 4 and 5: REINFORCE, then a baseline.**
- **TODO 4** weights each action by its return: "the episode went well, so do all of that again."
- **TODO 5** first subtracts what the critic expected: "did it go *better than usual*?" Say a shot pays 4.4 where you expected 9. Plain REINFORCE encourages it. With a baseline the weight is −4.6, so it is discouraged.

A baseline that depends only on the state does not change the average direction of learning. It only removes noise.

`.detach()` means "treat this as a plain number". The actor's loss should not change the critic, which has its own loss.

**Cells 17 and 18, TODO 6: actor-critic.** Instead of waiting to see the whole episode, judge each step by itself:

```
advantage = reward + GAMMA * V(next state) - V(this state)
```

This is the TD error from lesson 1. Using the critic's guess in place of the real future is called *bootstrapping*.
- **Gain:** usually less noise than the raw return, because only one step of luck is involved.
- **Cost:** if the critic is wrong, the signal is wrong too. The 150-episode warm-up lets the critic learn first.
- `(1 - dn)` removes the future value once the shot is taken, because nothing comes after it.

**Cell 19, learning curves.** Trains all three methods. Compare where each line levels off with 4.4 and 9.6.

**Cell 20, measuring the noise.** Holds one policy fixed, plays 400 episodes per method, and measures how much the gradient varies. The policy is fixed so that only the weighting differs. If the printed values are all about 0, the measured policy got stuck and became almost certain of its action. There is almost no gradient left to measure, so rerun cells 19 to 21.

The axis is logarithmic, so each gridline step is a multiple, not an addition.

**Cell 21, greedy test.** Turns off random sampling and always takes the top action. This shows what the policy really learned.

## Part C: written answers (cells 22 and 23)

Write your own answers before opening the results below.

- **Q1:** divide one bar by another. Use the printed numbers, not the log-scale plot.
- **Q2:** think about cell 11. What happens when nearly every weight is positive?
- **Q3:** compare the greedy returns with 4.4 and 9.6.
- **Q4:** change one setting at a time and try several seeds. One run proves little in RL.
- **Q5:** the network outputs a mean and a spread, and you sample a real-valued angle from that bell curve.

<details>
<summary>My results from a solved copy (spoilers)</summary>

I trained all three methods 40 times with different seeds:

| Method | Learned to walk in (greedy return above 9) |
|---|---|
| REINFORCE | 2 of 40 |
| + baseline | 33 of 40 |
| Actor-critic | 40 of 40 |

- When REINFORCE fails, it mostly shoots straight away and scores about 4 to 5.
- The baseline helps a lot but can still get stuck. The run saved in the notebook is one of those: it scored 4.55, and its variances round to 0.0.
- **Variance:** in runs where the baseline worked, it usually cut the variance by tens of times compared with REINFORCE. The critic's variance was often about the same as the baseline's, not clearly lower. Actor-critic's clearest advantage here was reliability.
- Removing the entropy bonus, or the warm-up, made no visible difference to actor-critic on these 4 seeds (all between 9.57 and 9.63). This task is easy enough to manage without them. That is a valid finding, so report what you see.
- The bandit with `lr = 0.2` locked onto one angle almost at once. Over 4 seeds it chose angles 5, 2, 6 and 8, so it found the bullseye only once.

Your numbers may differ a little.
</details>
