# Build the Archer: what we tried and why it works

An archer learns, by trial and error, to walk close to the target before shooting. We taught it with three methods. They share one learning rule and differ in a single number.

## What we are trying to achieve

We want a program that **learns to make a series of good decisions by itself**, when all we can tell it is how well things turned out. We don't write the rules, and we don't show it the right answers.

The archer is a toy version of that. Here is a more familiar one.

### A support assistant

A customer writes: *"My payment failed."* At each turn, the assistant can do one of three things:

- **Ask a useful question**, such as "What error did you see?" It learns more, but uses a little of the customer's patience.
- **Go off topic.** This uses patience and makes the problem less clear.
- **Answer now.** The conversation ends and the customer rates it.

**Answer straight away**

"Try another card." Sometimes right, usually a generic guess.

Rating: **mediocre**

**Ask twice, then answer**

"Your bank blocked it as a foreign payment. Approve it in their app and retry."

Rating: **excellent**

We want the assistant to discover for itself that asking first is worth it. That is hard for one reason: **each question looks like a cost at the time, and the benefit only shows up at the end.**

The archer faces the same decision, with distances in place of words:

| Idea | Support assistant | Archer |
|---|---|---|
| State: what it knows | How clear the problem is | Distance to the target |
| A small cost that helps later | Ask a useful question | Step closer |
| A cost that doesn't help | Go off topic | Step back |
| The final action | Answer | Shoot |
| Reward | Customer rating | Points for the shot |
| The tempting shortcut | Guess immediately | Shoot from far away |

The lab uses the archer because its state is a single number, so it trains in seconds and we can check every step. The quoted sections below bring each idea back to the support assistant.

## 1. The problem

![Shooting pays 10 at 10 metres, 7.2 at 20, 4.4 at 30, 1.6 at 40 and minus 1.2 at 50](images/l3_1_diagram.svg)

The archer starts at a random distance and can step **closer**, step **back** or **shoot**. Each step costs 0.2. Shooting ends the episode.

**Always shoot straight away**

Average score: **4.4**. Easy to discover, but mediocre.

**Walk to 10m, then shoot**

Average score: **9.6**. Better, but the archer must accept small costs first.

This is what makes reinforcement learning different from ordinary supervised learning. Nobody tells the archer "at 30m, the correct action is to step closer". It only gets points, and the points can mislead it. Stepping closer always looks bad at that moment, because it costs 0.2. Its benefit only shows up later, when the shot pays 10 instead of 4.4.

So the archer has two problems to solve:

- **Credit.** The big reward arrives on the last action. How much of it was earned by the steps before?
- **Exploration.** If it finds that shooting early pays 4.4, why would it ever try walking?

Everything below is an answer to one of these two problems.

## 2. Two networks: the policy and the value model

**Policy (the actor)**

Answers: **what should I do here?**

![Distance goes into the policy network, which outputs a probability for each action](images/l3_2_diagram.svg)

**How it trains:** make an action more likely if its weight is positive, less likely if negative.

```text
loss = -(weight * logp)
```

**Value model (the critic)**

Answers: **how well do I expect to do from here?**

![Distance goes into the value network, which outputs one number](images/l3_3_diagram.svg)

**How it trains:** guess, see what happened, reduce the error. It is ordinary regression.

```text
loss = (target - V)²
```

### How the policy works

The policy outputs one raw score per action. A function called softmax turns those scores into probabilities that add up to 100%. The archer then **rolls a weighted die** using those probabilities. It doesn't simply take the top action, because an action it never tries is an action it can never learn about.

At first the network is random, so all three actions are roughly equally likely. Training slowly shifts probability towards the actions that work out well.

This is the network. The distance goes in, and three scores come out:

*In the notebook: cell 4*

```python
class Policy(nn.Module):                      # the actor
    def __init__(self, obs_dim, n_act, h=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, h),            # distance in -> 64 hidden units
            nn.Tanh(),                        # lets it learn curves, not just straight lines
            nn.Linear(h, n_act))              # -> one score per action (3 scores)
    def forward(self, x): return self.net(x)
```

And this is how the archer uses it to choose an action:

*In the notebook: cell 6*

```python
logits = policy(state)                        # 3 raw scores
dist   = Categorical(logits=logits)           # scores -> probabilities
action = dist.sample()                        # roll the weighted die
logp   = dist.log_prob(action)                # keep this: it links the action to the network
```

`logp` is the key piece. PyTorch remembers which parts of the network produced it, so later it can work out how to make that action more or less likely.

### How the value model works

The value model is like an experienced coach standing next to the archer. It never shoots. It looks at the distance and says "from here, you usually end up with about 8 points".

It learns by correcting its own guesses. Say it guesses 0 at 30m, and the archer then earns 8.6 from there. The guess was 8.6 too low, so it moves part of the way, say a tenth: 0 becomes 0.86. Next time it becomes 1.63, and so on until its guesses match what usually happens.

The network is almost the same. **Only the last layer differs:** it gives one number instead of three scores.

*In the notebook: cell 4*

```python
class Value(nn.Module):                       # the critic
    def __init__(self, obs_dim, h=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, h),
            nn.Tanh(),
            nn.Linear(h, 1))                  # -> a single number: expected return
    def forward(self, x): return self.net(x).squeeze(-1)
```

### Why have both?

A score means little without something to compare it to. Is 4.4 points good? From 50m it would be excellent. From 10m it would be terrible. The value model supplies that comparison, so the policy can tell a good decision from a lucky starting position. Plain REINFORCE has no value model, and we'll see what that costs it.

> **In the support example**
>
> **The policy** is the assistant deciding: ask, or answer?
>
> **The value model** is a supervisor reading along: "The problem is clear now. Conversations like this usually end with a 9." The supervisor never talks to the customer.

## 3. The learning rule

After each action, we want to do one simple thing: **if it worked out well, make it more likely next time. If it worked out badly, make it less likely.**

PyTorch can't follow that instruction directly. All it can do is adjust a network to make some number, the loss, smaller. So we need a number that gets smaller exactly when the right thing happens:

```text
loss = -(weight * logp)
```

- **logp** is the log of the probability the policy gave to the action it took. It rises towards 0 as the action becomes more likely.
- **weight** says how well the action worked out. This is the part the three methods disagree on.
- **The minus sign** flips the direction. Making the loss smaller now means making a well-rewarded action more likely.

Here is an example. The archer is at 30m, equally unsure about all three actions (33% each), and it **shoots**. This is its policy after one update, for different weights:

| Weight on "shoot" | Closer | Back | Shoot | Effect |
|---|---|---|---|---|
| −2.0 | 47% | 47% | 6% | Less likely |
| −1.0 | 42% | 42% | 16% | Less likely |
| 0.0 | 33% | 33% | 33% | No change |
| +0.1 | 32% | 32% | 36% | More likely |
| +1.0 | 21% | 21% | 58% | More likely |
| +2.0 | 11% | 11% | 79% | More likely |

Notice two things. The **sign** sets the direction, and the **size** sets how hard the push is. Also, when "shoot" goes up, the other two must go down, because probabilities always add up to 100%.

That second point explains how the archer gets stuck. Every push towards shooting is also a push away from walking.

The lab adds a small entropy bonus to this loss. Entropy measures how undecided the policy is, so the bonus gently discourages it from becoming certain too soon.

> **In the support example**
>
> After a conversation that ended well, the assistant becomes a little more likely to ask questions at that point. After one that ended badly, a little less likely. No one ever writes the rule "ask first". It builds up from many small nudges.

In REINFORCE with a baseline and in actor-critic, `weight` is called `adv`. This is the lab's line, with the entropy bonus:

*In the notebook: cell 16*

```python
loss = -(adv * logp).mean() - ent_coef * ent.mean()
```

## 4. Three ways to choose the weight

Let's follow one episode. The archer starts at 30m, steps closer twice, then shoots from 10m. Its rewards are −0.2, −0.2 and 10.

### First, share out the credit

Judged by its own reward, each step closer looks like a mistake. So we give each action credit for everything that came after it. That total is the **return, G**. We calculate it backwards, because each return needs the one after it:

| Action | Own reward | Calculation | Return G |
|---|---|---|---|
| Shoot at 10m | 10 | nothing comes after | **10.00** |
| Closer at 20m | −0.2 | −0.2 + 0.95 × 10 | **9.30** |
| Closer at 30m | −0.2 | −0.2 + 0.95 × 9.30 | **8.64** |

Now the first step has a return of 8.64 instead of −0.2. The 0.95 is γ (gamma). It makes later rewards count slightly less, so reaching the same reward sooner is better.

*In the notebook: cell 14*

```python
def discounted_returns(rewards, gamma=GAMMA):
    G, out = 0.0, []
    for r in reversed(rewards):               # start from the last reward
        G = r + gamma * G                     # this reward + everything after it
        out.append(G)
    return list(reversed(out))                # back into time order
```

### Then, choose the weight

**REINFORCE**

```text
weight = G
```

"How well did it go from here?"

Shooting from 30m gives +4.4, so it is encouraged, even though walking in is better.

**REINFORCE + baseline**

```text
weight = G - V(s)
```

"Did it go better than expected?"

If the critic expected 6.5, shooting gives −2.1, so it is discouraged.

**Actor-critic**

```text
weight = r + γV(s′) - V(s)
```

"Did this one step improve things?"

Stepping from a spot worth 6.5 to one worth 8.0 gives +0.9: encouraged without waiting for the shot.

V(s) is the critic's guess for the current state, and V(s′) is its guess for the next one.

In code, each method is one or two lines:

*In the notebook: cell 16 and 18*

```python
adv = G                                       # REINFORCE

adv = G - val(states).detach()                # REINFORCE + baseline

target = rew + GAMMA * val(snext) * (1 - dn)  # actor-critic: reward + guess for next state
adv    = (target - v).detach()                #               minus guess for this state
```

### The same actions, weighed three ways

Suppose the critic is partly trained and expects 6.5 at 30m, 8.0 at 20m and 9.9 at 10m. These are the weights each method would use:

| Action | REINFORCE | + baseline | Actor-critic |
|---|---|---|---|
| Closer at 30m | +8.64 | +2.14 | +0.90 |
| Closer at 20m | +9.30 | +1.30 | +1.21 |
| Shoot at 10m | +10.00 | +0.10 | +0.10 |
| **If it had shot at 30m instead** | **+4.40** | **−2.10** | **−2.10** |

**Look at the last row.** Shooting from 30m is the mediocre choice we want the archer to give up. REINFORCE still *encourages* it, because 4.4 is a positive number. The other two *discourage* it, because 4.4 is less than the 6.5 they expected. That one difference explains most of what happened in our experiments.

**So how do the last two differ?** The baseline waits for the episode to finish and uses what really happened. Actor-critic looks only one step ahead and trusts the critic for the rest. That removes the luck of later steps, but if the critic is wrong, the weight is wrong too.

> **In the support example**
>
> The assistant guessed at once and the customer rated it 4.4.
>
> - **REINFORCE:** "4.4 points! Guess more often."
> - **With a baseline:** "Customers like this usually give 6.5. Guess less often."
>
> Now it asks a good question instead, and the problem becomes much clearer.
>
> - **Actor-critic:** "We're in a better position than a moment ago. That was a good question." It can say this before the customer has rated anything.

## 5. Watch all three learn

This is one actor-critic run in a small version of the lab. Each cell shows the policy's favourite action and the critic's value, V, at that distance:

- **The policy** should end up stepping closer everywhere except 10m, where it should shoot.
- **The critic's values** usually become accurate at 10m first, because the shot there pays off directly. Good values then spread outwards: 20m learns from 10m, 30m learns from 20m.
- **Only visited distances change.** The archer learns nothing about places it hasn't been.

| Distance | Start | 20 episodes | 200 episodes | 1,500 episodes |
|---|---|---|---|---|
| 10m | Unsure, V = 0.0 | Shoot 79%, V = 0.9 | Shoot 97%, V = 10.0 | Shoot 100%, V = 10.0 |
| 20m | Unsure, V = 0.0 | Shoot 90%, V = 2.9 | Closer 89%, V = 8.5 | Closer 100%, V = 9.3 |
| 30m | Unsure, V = 0.0 | Shoot 88%, V = 2.9 | Closer 96%, V = 7.3 | Closer 100%, V = 8.6 |
| 40m | Unsure, V = 0.0 | Closer 45%, V = 0.5 | Closer 99%, V = 5.8 | Closer 100%, V = 8.0 |
| 50m | Unsure, V = 0.0 | Closer 45%, V = −0.3 | Closer 94%, V = 3.9 | Closer 100%, V = 7.4 |

This version uses small tables instead of neural networks, so its success rates differ from the lab's. In 200 runs of 1,500 episodes, plain REINFORCE learned to walk in 110 times, the baseline version 194 times and actor-critic 197 times.

## 6. Inside one episode

This is the arithmetic behind one actor-critic update, from early in training, when the critic's guesses are still poor:

| Distance | Action | Reward r | Target r + γV(s′) | Expected V(s) | Weight | Effect |
|---|---|---|---|---|---|---|
| 30m | Back | −0.20 | 1.88 | 4.04 | **−2.16** | ↓ Less likely |
| 40m | Closer | −0.20 | 3.63 | 2.19 | **1.45** | ↑ More likely |
| 30m | Shoot | 4.40 | 4.40 | 4.04 | **0.36** | ↑ More likely |

## 7. How the networks are trained, step by step

In ordinary deep learning, an **epoch** is one pass over a fixed dataset. Here there is no dataset: the archer creates its own data by playing. So the unit that repeats is **one episode, followed by one update**. The lab does this 2,000 times for actor-critic.

Below is one real update of two small networks, in six steps. Each step shows the code that runs and what it does.

### Step 1: Play

```python
logits = pol(state)
dist   = Categorical(logits=logits)
action = dist.sample()
logp   = dist.log_prob(action)
```

The archer starts at 40m. The distance goes in on the left, passes through the hidden units, and comes out as three probabilities. It rolled the weighted die and chose **closer**. The table shows the whole episode. Nothing has been learned yet.

| Distance | Action | Reward |
|---|---|---|
| 40m | Closer | −0.2 |
| 30m | Closer | −0.2 |
| 20m | Shoot | 7.2 |

### Step 2: The critic guesses

```python
v = val(states)
```

The same distances now go through the value network. At 40m it expects **−0.45**. It has had little training, so expect poor guesses.

### Step 3: Compare

```python
target = rew + GAMMA * val(snext) * (1 - dn)
adv    = (target - v).detach()
```

At 40m the target is **−0.67**: the reward −0.2, plus 0.95 × the critic's guess for the next state (−0.49). The critic had expected −0.45, so the advantage is **−0.21**: worse than expected.

| Distance | Action | Guess v | Target | adv | Push |
|---|---|---|---|---|---|
| 40m | Closer | −0.45 | −0.67 | **−0.21** | ↓ down |
| 30m | Closer | −0.49 | −0.73 | **−0.24** | ↓ down |
| 20m | Shoot | −0.56 | 7.20 | **7.76** | ↑ up |

### Step 4: Train the value network

```python
vopt.zero_grad()
(target - v).pow(2).mean().backward()
vopt.step()
```

**backward()** works out how each connection added to the error, and **step()** nudges them all. Blue connections went up, orange went down, and thicker means a bigger change. At 40m the guess moved from −0.45 to **−0.29**.

![Value network, V = −0.29](images/l3_4_net3.svg)

### Step 5: Train the policy network

```python
popt.zero_grad()
loss = -(adv * logp).mean() - ent_coef * ent.mean()
loss.backward()
popt.step()
```

The same two calls, but with a different loss. The advantage tells each action to become more or less likely. At 40m, the chance of "closer" went from 60.5% to **59.9%**. The update averages over every step in the episode, so one step's push can be outweighed by the others.

![Policy network, Closer 60%, Back 29%, Shoot 11%](images/l3_5_net4.svg)

### Step 6: Repeat

One update is done, and it changed very little. That is normal: learning comes from thousands of these.

The code is from cells 6 and 18, slightly shortened. These networks have 5 hidden units so you can see them; the lab's have 64. The lab also skips step 5 for the first 150 episodes.

**What about REINFORCE?** It skips steps 2 to 4 and uses the return G as the weight in step 5. With a baseline, step 4 trains the value network on G instead of `r + γV(s′)`.

In actor-critic, the two models improve together. A better critic gives the policy more accurate feedback. A better policy reaches better states, which gives the critic better examples to learn from. It also means the critic is never finished: whenever the policy changes, what to expect changes too.

The weak moment is the start, when the critic knows nothing and its feedback is misleading. That is why the lab lets the critic train alone for the first 150 episodes.

In the code, `.detach()` keeps the two jobs apart. The policy uses the critic's number as a plain fact, so the policy's loss can't change the critic to suit itself.

## 8. What happened in the real lab

I trained the lab's neural networks 40 times per method. This is how often the archer learned to walk in from every distance:

| Method | Learned to walk in |
|---|---|
| REINFORCE | **2 of 40** |
| + baseline | **33 of 40** |
| Actor-critic | **40 of 40** |

This is what successful training looks like. We ask both networks about each distance, before and after:

**Before training**

```text
10m  closer 38%  back 29%  shoot 32%   V = 0.1
20m  closer 37%  back 30%  shoot 33%   V = 0.1
30m  closer 36%  back 30%  shoot 33%   V = 0.0
40m  closer 35%  back 31%  shoot 34%   V = -0.0
50m  closer 34%  back 32%  shoot 34%   V = -0.1
```

**After actor-critic training**

```text
10m  closer 4%  back 0%  shoot 96%   V = 10.0
20m  closer 100%  back 0%  shoot 0%   V = 9.4
30m  closer 100%  back 0%  shoot 0%   V = 8.7
40m  closer 100%  back 0%  shoot 0%   V = 8.0
50m  closer 100%  back 0%  shoot 0%   V = 7.4
```

The policy went from guessing to "walk in, then shoot". The value model went from knowing nothing to predicting the return at each distance. Real output from one run of the lab's code.

**Why REINFORCE got stuck.** Early on, the archer shoots by chance and earns something positive. That makes shooting more likely, so it shoots more and walks less. Soon it almost never walks, so it never finds out that walking pays better. Each step makes sense by itself, but together they form a trap.

**Why the baseline helped.** Once the critic expects more than 4.4, shooting early gets a negative weight, which breaks the loop. It still failed 7 times, most likely because the policy had already committed before the critic learned enough.

**Why actor-critic was the most reliable.** It judges each step by itself, and its critic gets a head start. The lab also gives it more episodes and different learning rates, so the comparison isn't perfectly even.

> **In the support example**
>
> The stuck version is an assistant that always guesses. Guessing earns acceptable ratings, so it never tries asking, and never learns that asking earns excellent ones.

## 9. What "gradient variance" means

The policy learns from samples. Each episode suggests a change, and because episodes involve chance, those suggestions disagree. **Gradient variance** measures how much they disagree.

Imagine asking strangers for directions and taking one step after each answer. If the answers mostly agree, you walk straight there. If they point all over the place, you zigzag, even if they are right on average.

Here is how a baseline calms things down. Say two actions from the same spot earn 8 and 10:

|   | Earned 8 | Earned 10 | What the policy hears |
|---|---|---|---|
| Without a baseline | +8 | +10 | "Do more of both!" Whichever was tried gets a big push. |
| With a baseline of 9 | −1 | +1 | "Less of the first, more of the second." |

The gap between the two actions is 2 in both rows, so the useful information is the same. The baseline removes the large shared part that only added noise.

**Low variance alone is not success.** A policy that is stuck and completely certain always does the same thing, so its episodes agree perfectly. In one of our runs, that made all three variances show as 0.0. Always read this chart together with the scores.

> **In the support example**
>
> Ratings are noisy: one customer is in a good mood, another is not. If every rating is a big positive number, the assistant is pushed hard by each one. Comparing with what is usual for that kind of conversation leaves mostly the part its own choices made.

## 10. How this leads to RLHF

RLHF uses the same ideas to improve a language model. The model writes an answer one token at a time, and each token is an action. The answer gets one score at the end, just as the archer's big reward comes with the shot. So the same question returns: which of the earlier choices deserve the credit?

| Archer | Language model |
|---|---|
| Distance to target | The prompt and the text so far |
| Closer, back or shoot | The next token |
| Score for the shot | Score from a learned reward model |
| Policy network | The language model itself |
| Value network | A small value head on the language model |

Two things are new:

- **The score has to be learned.** The archer's points came from a formula, but no formula measures a good answer. So people compare pairs of answers, and a reward model learns to predict which one they prefer. That is Lab A.
- **The model is kept on a leash.** A learned score has blind spots, and a policy will find them. RLHF adds a penalty for drifting too far from the original model. Lab B calculates that penalty, and Lab C shows what goes wrong without it.
