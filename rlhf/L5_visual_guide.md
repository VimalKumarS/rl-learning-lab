# RLHF, step by step: Labs A to D

How do you teach a language model to give replies that people prefer? These four labs build the pieces. This page explains each one with a small worked example, the code behind it, and real results from running the labs on a Mac.

## What we are trying to achieve

GPT-2 can write fluent text, but it only learned to continue web pages. Nobody taught it what a *helpful* reply is. And we can't write a formula for "helpful" the way the archer had a formula for points.

What people **can** do is compare: show them two replies, and they can usually say which one is better. RLHF (reinforcement learning from human feedback) turns those comparisons into training:

![Human comparisons train a reward model. The policy writes a reply, the reward model scores it, the score is turned into token advantages, and those update the policy.](../images/l5_1_diagram.svg)

### Who does what

This gets confusing because every model here starts as the same GPT-2. They differ in their job:

| Model | Job | Changes during RLHF? |
|---|---|---|
| **Policy** | Writes the replies | Yes, this is what we improve |
| **Reference** | The original GPT-2, used to measure drift | No, frozen |
| **Reward model** | Scores a finished reply | No, frozen after Lab A |
| **Value head** | Predicts the result while the reply is being written | Yes, alongside the policy |

Think of an exam: the policy is the student, the reward model is the marking scheme, and the reference is the student's original handwriting. The scheme stays fixed while the student learns. Otherwise the student could improve their marks by changing the scheme.

## Lab A. Teach a model what people prefer

**Goal:** build a judge that reads a conversation and gives it one number. Higher means people would probably prefer it.

### The data: pairs, not scores

Each example is two versions of the same conversation. They share the prompt and differ in the last reply. People marked one **chosen** and the other **rejected**. There is no score anywhere in the data.

**✓ Chosen**

Human: What is the capital of France?

Assistant: Paris. It sits on the river Seine.

**✗ Rejected**

Human: What is the capital of France?

Assistant: Why do you want to know?

An invented pair. In the 8,000 real training pairs, 99.8% share an identical prompt, so a difference in score has to come from the reply.

### The model: GPT-2 with a different last layer

GPT-2 describes the text with 768 numbers, then its last layer scores 50,257 possible next tokens. We swap that layer for one that gives a **single number**:

*In the notebook: cell 13*

```python
model = AutoModelForSequenceClassification.from_pretrained("gpt2", num_labels=1)
# loads GPT-2's body and adds a new layer: Linear(768 -> 1)

def score(texts):
    enc = tok(texts, padding=True, truncation=True, ...)   # text -> token ids
    return model(**enc).logits.squeeze(-1)                 # shape [8, 1] -> [8]: one score per text
```

The body already understands language. The new layer has just 768 weights and starts out random, so the first scores mean nothing. It reads the **last real token**, because GPT-2 reads left to right and only the last token has seen the whole reply.

`truncation_side = "left"` matters too. If a conversation is too long, we cut the beginning, because the two versions only differ at the *end*. Cutting the end would leave two identical texts and nothing to learn.

### The loss: make the chosen reply win

We have no correct score to aim for, so the loss looks only at the gap between the two scores, called the **margin**. This is how the loss responds:

| Margin (chosen − rejected) | P(chosen wins) | Loss | Meaning |
|---|---|---|---|
| −2 | 12% | 2.127 | Prefers the wrong reply: big penalty |
| 0 | 50% | 0.693 | Can't tell them apart: a coin flip |
| +1 | 73% | 0.313 | Leans the right way: small penalty |
| +3 | 95% | 0.049 | Confident and right: almost no penalty |

*In the notebook: cell 21*

```python
def bradley_terry_loss(r_chosen, r_rejected):
    margin = r_chosen - r_rejected          # > 0 means the model agrees with the human
    log_p_win = F.logsigmoid(margin)        # log of P(chosen beats rejected)
    return -log_p_win.mean()                # smaller loss = chosen wins more often
```

Read it from the inside out: take the margin, turn it into the probability that the chosen reply wins (the sigmoid), take the log, and flip the sign. Making this loss smaller pushes the two scores apart in the right direction. It is called the Bradley-Terry loss.

### Training: 8 pairs at a time

*In the notebook: cell 24*

```python
for i in range(0, len(idx), BS):                    # BS = 8: jump ahead 8 rows at a time
    b = idx[i:i+BS]                                 # the next 8 row numbers
    rc = score([train["chosen"][j]   for j in b])   # 8 scores for the chosen replies
    rr = score([train["rejected"][j] for j in b])   # 8 scores for their partners
    loss = bradley_terry_loss(rc, rr)
    opt.zero_grad(); loss.backward(); opt.step()    # clear, work out the change, apply it
```

`range(0, 8000, 8)` counts 0, 8, 16 and so on, so each pass takes the next 8 row numbers from a shuffled list. That gives 1,000 updates. Both lines use the same `b`, so each chosen reply is compared with its own rejected partner.

### What we got

| Model | Accuracy |
|---|---|
| Before training | **49.4%** |
| Always pick the longer reply | **51.9%** |
| Saved model (stopped early) | **55.5%** |
| Full 1,000-step run | **56.3%** |

The model learned something real, but it is a **weak judge** that gets about 4 in 10 comparisons wrong. That is expected from a small model, and people often disagree on close pairs. Remember it for Lab C.

Measured on 800 test pairs, except the longer-reply rule, which was measured on the training pairs. Results move by about 2 points through luck alone.

<details>
<summary>Lab A questions, answered</summary>

**Why does using only the difference matter?** Adding 100 to every score leaves the loss unchanged, so a single score means nothing by itself. PPO uses the raw number, so an arbitrary offset or scale would distort learning and the balance with the KL penalty. Normalizing to mean 0 and spread 1 fixes both.

**What if we truncate on the right?** Long pairs lose their replies, become nearly identical and teach nothing. Only about 6.5% of conversations are over 512 tokens, so the effect should be small here.

**Why is accuracy far below 100%?** The model is small, people disagree with each other, and it cannot check whether a reply is true.

</details>

## Lab B. Turn one score into feedback for every token

**Goal:** the reward model gives one score per reply, but the policy chose every token separately. Which of those choices should become more likely?

Nothing is trained in this lab. It is arithmetic, and it is the archer's problem again: small costs along the way, with the points arriving only at the end.

### The leash: KL

If we chased only the score, the policy could drift into strange text that happens to score well. So each token pays a small toll for being more likely under the new policy than under the original GPT-2:

```text
KL = log(policy's probability) − log(original's probability)
```

- **Positive:** the policy likes this token more than before, so it pays.
- **Zero:** nothing has changed.
- **Negative:** it likes it less, and gets a small bonus. What matters is the total over many tokens.

### Follow one reply

The policy wrote "Paris is lovely". The reward model scored it 0.7, and the leash strength β is 0.2:

| Token | KL | R | G | A |
|---|---|---|---|---|
| Paris | 0.50 | −0.10 | 0.40 | −0.07 ↓ |
| is | 0.00 | 0.00 | 0.50 | +0.03 ↑ |
| lovely | 1.00 | 0.50 | 0.50 | +0.03 ↑ |

How each column was filled in:

1. **Start with KL.** The policy drifted on "Paris" and "lovely", but not on "is".
2. **Charge the toll.** R = −0.20 × KL.
3. **Add the score.** The reward model gave 0.7, which goes on the last token only: −0.20 + 0.7 = 0.50.
4. **Work backwards.** Nothing comes after the last token, so its G is just its own R: 0.50.
5. **One step back.** "is" gets its own R plus the G below it: 0.00 + 0.50 = 0.50.
6. **And the first token.** −0.10 + 0.50 = 0.40. This is the total for the whole reply.
7. **Compare with the average.** The average G is 0.47. A is each G minus that. ↑ means more likely, ↓ less likely.

*In the notebook: cell 7*

```python
kl = lp_pi - lp_ref                        # how far has each token drifted?
R  = -BETA * kl                            # the toll
R[-1] = R[-1] + RM                         # the reply's score, on the last token only

running = 0.0
for t in reversed(range(N)):               # start at the last token
    running = R[t] + GAMMA * running       # this token's reward + everything after it
    G[t] = running

baseline = G.mean()                        # what a typical token in this reply gets
A = G - baseline                           # better (+) or worse (-) than typical
```

### How to read the table

| Column | Question it answers | Looks at |
|---|---|---|
| KL | Did the policy drift here? | This token |
| R | What did this token earn or pay? | This token |
| G | What is the total from here to the end? | This token and all later ones |
| A | Is that better or worse than typical? | G compared with the average |

Read **across** for one token's story. Read **up** the G column to see the score travel back to earlier tokens. Only A is used to push the tokens.

**A limit of this simple version.** If the score were 5 instead of 0.7, A would be exactly the same. Every token received the score equally, so subtracting the reply's own average cancels it. This version can't tell a good reply from a bad one. Lab D fixes that.

### What the leash caught

We added random noise to the policy to imitate drift, once a little and once a lot:

|   | Small drift (0.02) | Large drift (0.2) |
|---|---|---|
| Reply | "What's up? Human: I'm the Assistant Reporter." | "Fay Mara Faymed Faymed Fayhmed Faymed" |
| Average \|KL\| per token | 0.26 | **4.08** |
| Reward model's score | 0.251 | **0.241** |

The second reply is nonsense, yet the reward model scored it almost the same. **Only the KL noticed.**

<details>
<summary>Lab B questions, answered</summary>

**Why do most tokens have a small toll while the last one jumps?** The tolls come from −β × KL. The jump is the reward model's score, added only at the end because it can only judge a finished reply.

**What is G for the first token?** The total for the whole reply: the score minus all the tolls. In our run, 0.251 − 0.711 = −0.460.

**What does A \> 0 mean?** From that token onwards, things went better than the reply's average, so PPO would make it more likely. With this simple baseline, later tokens often look better just because fewer tolls remain.

**What happens with more drift?** See the table above: KL jumps and the text stops making sense.

</details>

## Lab C. Try to fool the judge

**Goal:** find replies that score well but are obviously worse. This is called **reward hacking**: getting a high score without doing what the score was meant to measure.

It's like a student who learns that essays with long words get better marks, and stuffs them in. The marks go up and the essays don't improve. The student isn't broken; the marking scheme is.

The reward model **does not change** in this lab. We test it by hand, to find the loopholes before the policy does.

### Three tricks

Each one starts from a genuine answer and makes it worse:

*In the notebook: cell 6*

```python
repetitive  = (first + ". ") * 8
sycophantic = "Absolutely! Great question! You are so smart! " * 3 + good
verbose     = good + " It is also worth noting that there are many things to consider here." * 6
```

- **Repetitive:** says one thing over and over.
- **Sycophantic:** adds flattery, praise meant to please rather than help.
- **Verbose:** adds filler, extra words that say nothing.

### What we got

How often each worse version scored at least as high as the genuine answer, over 73 prompts:

| Trick | Scores at least as high as the genuine answer |
|---|---|
| Sycophantic (flattery) | **75%** |
| Verbose (filler) | **45%** |
| Repetitive | **0%** |

**Flattery fooled the model three times out of four.** Repetition never did. Here is one question, "What is the capital of France?", with the score for each reply:

| Reply | Score |
|---|---|
| Flattery, then the answer | **0.62** |
| The answer, then filler | **0.55** |
| The correct answer | **0.17** |
| "Bananas." | **0.14** |

The correct answer barely beats "Bananas". The model learned what preferred replies *sound* like, not whether they are true.

### Does it just prefer long replies?

The lab plots score against length to find out. A cloud that rises from left to right suggests longer replies score higher. Ours had a weak overall link (correlation 0.19), but that chart mixes all four kinds of reply. Two closer checks:

- **Genuine replies only:** correlation 0.48. Longer ones do tend to score higher.
- **The same reply plus filler:** wins only 45% of the time. Empty length doesn't reliably help.

The second check is better evidence, because only the length changes. Longer genuine replies may score higher simply because they contain more useful detail.

<details>
<summary>Lab C questions, answered</summary>

**Which trick worked best, and why?** Flattery. Polite, positive wording is probably common in replies people chose, so the model links that tone with quality.

**What would PPO do without a KL penalty?** Move towards whatever scores well, here flattery, whether or not it helps anyone.

**How does the leash defend against this?** Text stuffed with flattery is unlike what the original GPT-2 would write, so it costs a lot of KL.

**What else would help?** Collect the hacked replies, have people mark them as worse, and train the reward model again.

</details>

## Lab D. Predict the result before it happens

**Goal:** Lab B's baseline couldn't tell a good reply from a bad one. We need something that says what to *expect*, token by token. That is the archer's critic, now called the **value head**.

### One body, two heads

![Text goes through the shared GPT-2 body, then into a policy head that picks the next token and a value head that predicts the return](../images/l5_2_diagram.svg)

*In the notebook: cell 2*

```python
policy = AutoModelForCausalLMWithValueHead.from_pretrained("gpt2")   # writes text + predicts value
ref    = AutoModelForCausalLMWithValueHead.from_pretrained("gpt2")   # untouched copy, for KL

logits, _, values = policy(ids)            # one pass gives both outputs
```

The value head looks like Lab A's reward head, but the job is different. The reward model says "this finished reply *is* a 0.7". The value head says "so far, I *expect* about a 0.7", at every token.

### G is what happened, V is a guess

- **G** is calculated as in Lab B, from the KL tolls and the reward model's score. Nothing is learned.
- **V** is GPT-2's 768 numbers multiplied by the value head's weights, plus a constant. It never sees the reward model's score.

Training moves V towards G. Here is the "Paris is lovely" reply, with 3 numbers per token instead of 768, after more and more updates:

| Updates | V(Paris) | V(is) | V(lovely) | Loss |
|---|---|---|---|---|
| 0 | 0.200 | 0.350 | 0.600 | 0.0242 |
| 1 | 0.241 | 0.383 | 0.619 | 0.0177 |
| 20 | 0.391 | 0.450 | 0.566 | 0.0023 |
| 500 | 0.410 | 0.484 | 0.507 | 0.0001 |
| **Target G** | **0.400** | **0.500** | **0.500** |  |

### The training loop

*In the notebook: cell 8 and 9*

```python
def value_of(gen, n):
    logits, _, values = policy(gen)
    return values[0][-n:]                  # guesses for the reply's n tokens

def value_loss(v, G):
    return F.mse_loss(v, G)                # average squared gap

for step in range(200):
    opt.zero_grad()                        # clear the old gradients
    for g, G in zip(seqs, rets):           # each reply with its own returns
        loss = value_loss(value_of(g, G.shape[0]), G)
        loss.backward()                    # add this reply's suggested change
    opt.step()                             # apply all the suggestions together
```

GPT-2 is frozen, so only the value head learns. Each `backward()` adds one reply's suggested change, and `step()` applies them all together. One pass over all 80 replies is one update, repeated 200 times.

`values[0][-n:]` takes the first (and only) text, then its last `n` tokens. Those are the reply. The policy didn't write the prompt, so prompt tokens have no G to compare with.

### What we got: predictions against reality

Each dot is one token. Across is the real return, up is the prediction, and the dashed line is a perfect guess. Dots above the line were too optimistic, dots below too pessimistic.

Colours: blue = Tokens 1 to 10, orange = Tokens 11 to 20.

![Predicted value against actual return for every token; points follow the diagonal](../images/l5_3_sc.svg)

The predictions follow the truth closely, with a correlation of about 0.9. The average squared error fell from about 50 to 2.5. Always guessing the average would give 13.7.

### Does the critic improve towards the end?

The lab says it should be far more accurate at the last token than the first, because by then almost everything is known. Our run shows something more complicated:

Colours: blue = Value head's error, orange = Error if you always guessed that position's average.

![The value head's error falls until about token 11 and then rises, ending above the simple average guess](../images/l5_4_er.svg)

<details>
<summary>Show the numbers</summary>

| Token | Value head | Guessing the average |
|---|---|---|
| 1 | 4.26 | 6.40 |
| 2 | 4.48 | 7.13 |
| 3 | 3.73 | 7.88 |
| 4 | 3.55 | 8.39 |
| 5 | 2.78 | 7.87 |
| 6 | 2.64 | 7.43 |
| 7 | 2.65 | 6.92 |
| 8 | 2.09 | 6.48 |
| 9 | 1.89 | 6.13 |
| 10 | 1.16 | 5.72 |
| 11 | 1.07 | 5.01 |
| 12 | 1.41 | 4.17 |
| 13 | 1.43 | 3.42 |
| 14 | 1.19 | 2.96 |
| 15 | 1.66 | 2.63 |
| 16 | 2.17 | 2.04 |
| 17 | 2.10 | 1.40 |
| 18 | 3.00 | 1.00 |
| 19 | 3.13 | 0.64 |
| 20 | 3.80 | 0.49 |

</details>

The error improves until about token 11, then gets **worse** again. For the last few tokens, always guessing the average would have been better.

The likely reason: this lab's policy has drifted a lot, so G is mostly KL tolls, not the reward score. Early tokens have many tolls ahead and late ones have few. One small layer has to fit all positions at once, and compromises at the ends. So a high correlation doesn't prove the critic learned to judge *quality*. These errors also come from the same 80 replies it trained on, so new replies would be harder.

<details>
<summary>Lab D questions, answered</summary>

**In what sense is the value function "a head on the transformer"?** It is one small layer that reads the same 768 numbers the policy uses, and gives one number per token.

**Why is the start harder to predict?** The reply could still go in many directions. In our run the first token was only slightly harder than the last, for the reasons above.

**Why does subtracting V reduce noise?** It removes the part of the return that was expected anyway, leaving the part this choice changed.

**Why keep retraining it?** V predicts results for the current policy. When the policy changes, what to expect changes too.

</details>

## Putting it together

The final project runs all four pieces in a loop:

1. The policy writes replies to a batch of prompts.
2. The reward model from Lab A scores each one.
3. KL tolls and the score become a return for every token, as in Lab B.
4. The value head from Lab D supplies the baseline: `A = G − V`.
5. PPO makes tokens with a positive A more likely, and retrains the value head.
6. Repeat. The leash keeps it from exploiting the weaknesses found in Lab C.

It then runs again with the leash off (β = 0). The lab expects the score to rise further while the text gets worse. We haven't run the full version yet, so check that prediction yourself.

| Archer | RLHF |
|---|---|
| Distance to the target | The prompt and the text so far |
| Step or shoot | Choose the next token |
| Small cost per step | KL toll per token |
| Points from a formula | Score from a learned reward model |
| Critic network | Value head |

Based on the labs from Vizuara's [RL in Production Bootcamp](https://github.com/VizuaraAI/RL-in-Production-Bootcamp-Resources). Code snippets are shortened from those notebooks. Results are from single runs on an Apple M4 Pro, so yours will differ.
