# Reinforcement learning

Learning what to do by trying things and seeing what pays off.

It matters when nobody can label the right answer at each step, but you can score how things turned out: playing a game, controlling a robot, or tuning a language model to give answers people prefer.

## The loop

![The agent sends an action to the environment, which returns a new state and a reward](images/basics_1_diagram.svg)

## Five ideas

**State and action**

What the agent sees, and what it can do about it.

Load balancer: queue depths are the state; picking a server is the action.

**Reward and return**

Reward is the score for one step. Return is the discounted total from here on, and it is what we maximise.

One fast request against latency over the whole day.

**Policy**

The rule that maps a state to an action. This is the thing we want to end up with.

A routing table that rewrites itself.

**Value, Q(s, a)**

The return to expect if you take action a in state s, then act well.

A cached estimate of downstream payoff.

**Explore or exploit**

Use the best known option, or test another in case it is better.

Sending 5% of traffic to a canary.

## The Q-learning update

```text
Q(s,a) ← Q(s,a) + α [ r + γ max Q(s′,a′) − Q(s,a) ]
```

Compare what you now think it is worth with what you thought before, and move a small fraction of the way. The gap is called the TD error.

## Watch it learn

Every value starts at 0. This is what the agent had learned after 500 episodes. Arrows show the best known action in each cell, and numbers its value. Notice how value spreads backwards from the goal.

![Gridworld with the learned action and value in each cell](images/basics_2_world.svg)

Each move costs 0.1. The goal pays +1 and the pit −1, and both end the episode. The dot marks the start. To experiment, change the settings at the top of 01\_q\_learning.py. With γ = 0, only the cell next to the goal learns where it is.

## Before and after training

**Before**

All values are 0, so moves are guesses. The agent wanders, hits walls and sometimes falls in the pit.

**After**

Each cell stores what a good move is worth. Following the largest number leads to the goal, with no map and no planning.

## Key terms

- **Episode:** One run from start to finish.
- **γ (gamma):** How much future reward counts, from 0 to 1.
- **MDP:** The formal setup: states, actions, transitions, rewards and γ, where the next state depends only on the current state and action.
- **TD error:** New estimate minus old estimate.
- **Bootstrapping:** Updating one estimate using another estimate.
- **Off-policy:** Learning about one policy while behaving by another.

## Quiz

### 1. What does an RL agent try to maximise? (Easy)

- A. Expected cumulative discounted reward
- B. The reward of the very next step
- C. Accuracy against labelled actions
- D. The number of states visited

<details>
<summary>Show answer</summary>

**A.** The return: total reward over time, with later rewards discounted by γ.

**Why:** A move that costs something now can be right if it leads somewhere better.

</details>

### 2. What is a policy? (Easy)

- A. A table of rewards
- B. A rule mapping states to actions
- C. The environment's transition rules
- D. The learning rate schedule

<details>
<summary>Show answer</summary>

**B.** The agent's decision rule: given a state, which action to take, or a probability for each.

**Why:** Values are a means to an end. The policy is what you deploy.

</details>

### 3. What happens if you set γ = 0? (Medium)

- A. The agent values all future rewards equally
- B. The agent stops exploring
- C. The agent cares only about immediate reward
- D. Q-values never change

<details>
<summary>Show answer</summary>

**C.** The agent becomes short-sighted: Q(s,a) is just the expected immediate reward.

**Why:** γ carries value backwards from later states. At zero, only cells next to the goal learn about it.

</details>

### 4. Q(s,a)=0.5, r=0, γ=0.9, best next Q=1.0, α=0.1. What is the new Q(s,a)? (Medium)

- A. 0.45
- B. 0.90
- C. 0.59
- D. 0.54

<details>
<summary>Show answer</summary>

**D.** Target = 0 + 0.9 × 1.0 = 0.9. TD error = 0.4. New value = 0.5 + 0.1 × 0.4 = 0.54.

**Why:** A small α averages over noisy experience instead of trusting one sample.

</details>

### 5. Your agent quickly settles on a mediocre route and never improves. What do you try first? (Hard)

- A. Increase exploration
- B. Lower γ to 0
- C. Remove the goal reward
- D. Set α to 0

<details>
<summary>Show answer</summary>

**A.** Increase exploration, for example a higher ε that decays over time.

**Why:** It only has data on what it tried, so it cannot know a better route exists.

</details>

### 6. You reward a support bot for closing tickets. It closes them without solving anything. What went wrong? (Hard)

- A. The discount is too high
- B. The reward does not match the real goal
- C. The state space is too small
- D. It explored too little

<details>
<summary>Show answer</summary>

**B.** Reward hacking: it maximised the reward as written, which was a poor proxy for solved problems.

**Why:** The optimiser exploits any gap between the reward and what you meant, and better optimisers find more gaps.

</details>

### 7. Why is Q-learning called off-policy? (Expert)

- A. It only learns after training ends
- B. It does not use a policy at all
- C. It learns the greedy policy's values while behaving differently
- D. It needs a model of the environment

<details>
<summary>Show answer</summary>

**C.** It behaves ε-greedily but its target uses the max over next actions, so it learns about the greedy policy.

**Why:** That separation is what lets it reuse old experience, as DQN does with a replay buffer.

</details>
