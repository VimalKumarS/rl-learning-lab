# LLM router, step by step: Part 1

A strong model gives better answers but costs far more. A router looks at each question and decides whether it needs the strong model or whether the cheap one is good enough. This guide explains how to build two routers from human votes, with worked examples and the real results of running [the notebook](LLM_Router_Part_1.ipynb).

![Human votes become tiers and labels, which train the router. A new query is embedded, scored by the router, and sent to the strong or weak model.](../images/router_1_diagram.svg)

**The result first:** in this run, neither router clearly beat random routing. The steps work, but Arena votes alone are not enough here. [Section 6](#6-measure-it-pgr) shows the numbers and [section 8](#8-what-to-try-next) says what to try next.

For an interactive version, download the repo and open `LLM_Router_visual_guide.html` in a browser.

| | |
|---|---|
| Strong model | `gpt-4-1106-preview`, about $24.70 per million tokens (paper's estimate) |
| Weak model | `mixtral-8x7b-instruct-v0.1`, about $0.24 per million tokens (paper's estimate) |
| What we train | only the router |
| The question it answers | how likely is the strong model to beat the weak one on this query? |

## 1. Load the human votes

The votes are part of the dataset. On Chatbot Arena, a person asks a question, sees two anonymous answers and votes. The model names appear only after the vote.

| Column | Meaning | Source |
|---|---|---|
| `model_a`, `model_b` | which model gave each answer | dataset |
| `query` | the question | cleaned from the dataset's `prompt` |
| `y` | the result from A's side | calculated by the notebook |

```python
raw["y"] = raw["winner_model_a"] + 0.5 * raw["winner_tie"]
```

| Vote | `y` |
|---|---|
| A is better | 1 |
| B is better | 0 |
| Tie | 0.5 |

- **"A" and "B" are only positions.** The stronger model can be in either one.
- **One vote proves little.** It says one person preferred one answer to one question. The router looks for patterns across all 57,477.

## 2. Turn models into tiers, and tiers into labels

We want to route between two exact models, but only **378** votes compare them directly. So we borrow votes from similar models. That gives **11,643**.

### Where the tiers come from

They are copied from Appendix A of the paper. The authors took each model's Arena leaderboard score and split the models into 10 groups, keeping the scores inside each group as close as possible.

- Tiers 0 and 1 are **strong**
- Tier 2 is **weak**
- Tiers 3 to 9 are neither

### `ta` and `tb`: which tier is each model in?

This is a dictionary lookup on the model's name. The votes are not used.

```python
tier_of = {m: t for t, names in TIERS.items() for m in names.split()}
df["ta"] = df.model_a.str.lower().map(tier_of)
df["tb"] = df.model_b.str.lower().map(tier_of)
```

### `is_sw`: is this strong against weak?

```python
is_sw = ((df.ta <= 1) & (df.tb == 2)) | ((df.tb <= 1) & (df.ta == 2))
```

### `strong_won`: did the strong side win?

`y` is always A's result. If A is the strong side, keep it. If not, flip it.

```python
df["strong_won"] = np.where(df.ta <= 1, df.y, 1 - df.y)
```

| `ta` | `tb` | `y` | What happened | `is_sw` | `strong_won` |
|---|---|---|---|---|---|
| 0 | 2 | 1 | A is strong, A won | True | **1** |
| 0 | 2 | 0 | A is strong, B won | True | **0** |
| 2 | 1 | 1 | B is strong, A won | True | **0** |
| 2 | 1 | 0 | B is strong, B won | True | **1** |
| 2 | 1 | 0.5 | tie | True | **0.5** |
| 4 | 7 | 1 | no strong side | False | ignored |

### Split the data

| Split | Used for | Battles |
|---|---|---|
| train | teaching the routers | 46,061, all tiers |
| calib | choosing the threshold | 1,095, strong against weak only |
| test | the final score | 1,133, strong against weak only |

All copies of the same question go into the same split, so the router can't memorise test answers.

<details>
<summary><b>Questions about tiers</b></summary>

**Why not compare tiers 3 to 9 as well?** The label has to mean "does this question need the strong model, or is Mixtral enough?" GPT-4 beating a very small model doesn't show that Mixtral would have failed. Those battles still help in training: SW ranking rates all 10 tiers on one scale, and matrix factorization learns from every battle.

**What if I want to route between tier 2 and tier 7?** The method stays the same. Change the pair, then change the label, because its tier numbers are hardcoded:

```python
STRONG, WEAK = "mixtral-8x7b-instruct-v0.1", "chatglm-6b"

S, W = tier_of[STRONG], tier_of[WEAK]      # 2 and 7
is_sw = ((df.ta == S) & (df.tb == W)) | ((df.tb == S) & (df.ta == W))
df["strong_won"] = np.where(df.ta == S, df.y, 1 - df.y)
```

Watch the number of votes. This dataset has no battles between those two exact models and only 320 between tiers 2 and 7, before splitting. That is too few for a reliable test. Counting tiers 6 to 8 as weak gives 1,348.

</details>

## 3. Turn each question into numbers

An embedding model turns a question into 384 numbers. Questions with similar meaning get similar numbers. **Cosine similarity** compares two of these lists: near 1 means similar, near 0 means unrelated.

| Pair | Cosine |
|---|---|
| "Prove sqrt(2) is irrational" and "Show that sqrt(3) is irrational" | 0.75 |
| "Prove sqrt(2) is irrational" and "Say hello in French" | -0.03 |

### How was the embedding model trained?

Not by us. `all-MiniLM-L6-v2` arrives ready to use and stays frozen. Its authors started from a small language model and fine-tuned it on over 1 billion text pairs that belong together, such as a question and its answer.

This is **contrastive learning**. For each text, the model must pick its true partner out of a batch. True partners are pulled together and the others are pushed apart.

So it knows what a question is **about**, but not how **hard** it is. The routers have to learn that from the votes.

**A limit:** it reads only the first 256 word pieces, so long prompts are cut without a warning.

## 4. Router 1: SW ranking

**Idea:** ask past voters for advice, and listen more to those who voted on a question like yours. There is no training.

### Follow one query

The new query is "Prove sqrt(2) is irrational". Imagine only four past votes:

| Past question | Winner | Cosine | `S` = cosine / 0.95 | Weight = 10^(1+S) |
|---|---|---|---|---|
| Show sqrt(3) is irrational | strong | 0.95 | 1.00 | **100** |
| Prove there are infinitely many primes | strong | 0.70 | 0.74 | **54.6** |
| Write a poem | weak | 0.10 | 0.11 | **12.7** |
| Say hello in French | weak | 0.05 | 0.05 | **11.3** |

1. **Cosine:** how similar is this past question to mine? The query is compared with every past question.
2. **`S`:** the same number, rescaled so that the closest one is 1.
3. **Weight:** how much this vote counts.
4. **Add up each side:** strong has 154.6, weak has 24.0.
5. **Strong's share:** 154.6 / 178.6 = **0.865**.

Without weights it would be two votes each, or 0.5. Similarity made the difference.

### Bradley-Terry: when there are 10 tiers

With two sides, the weighted share is the answer. With 10 tiers playing each other, we need one **rating** per tier that explains all the results together. Only the gap between ratings matters:

```text
P(i beats j) = sigmoid(rating_i − rating_j)
```

| Rating gap | P(i wins) |
|---|---|
| 0 | 50% |
| 1 | 73% |
| 2 | 88% |

A made-up example with three tiers:

| Battle | Weighted wins | Share |
|---|---|---|
| tier 0 against tier 2 | 30 to 10 | 75% |
| tier 2 against tier 4 | 75 to 25 | 75% |
| tier 0 against tier 4 | 90 to 10 | 90% |

Ratings of 1.1, 0 and −1.1 explain all three: sigmoid(1.1) = 75% and sigmoid(2.2) = 90%. This is how battles with tier 4 help to place tiers 0 and 2.

### What `fit_bt` does

It finds those ratings by guessing and correcting:

1. **Start** with every rating at 0, so every battle is a coin flip.
2. **Predict** how many wins each tier should have.
3. **Compare** with its actual wins. More than predicted: raise the rating. Fewer: lower it.
4. **Repeat** 25 times.

| Code | Meaning |
|---|---|
| `W[i, j]` | weighted wins of tier i over tier j |
| `N = W + W.T` | weighted battles between each pair |
| `P` | predicted chance that i beats j |
| `W - N * P` | actual wins minus predicted wins |
| `ridge` | stops a tier with few votes from getting an extreme rating |
| `np.linalg.solve` | chooses how far to move (Newton's method) |

Elo uses the same idea, but updates after each game. Bradley-Terry fits all the votes at once.

### What happened in the real run

The scores barely moved. Across the whole test set they ran from **0.685 to 0.704**:

| Query | P(strong wins) |
|---|---|
| Prove that sqrt(2) is irrational | 0.692 |
| Say hello in French | 0.692 |
| Design a distributed lock service... | 0.694 |

The closest vote has weight 100, but a typical unrelated one still has about 10, and there are 46,061 votes. The unrelated ones drown out the similar ones. The router can still rank queries, but only by tiny differences.

## 5. Router 2: matrix factorization

**Idea:** picture a table with models as rows and questions as columns, where each cell says how well that model does. Nearly every cell is empty. Matrix factorization fills the gaps, much as a film recommender predicts your rating of a film you haven't seen.

It learns a list of **skills** for each model and a list of **needs** for each question. A made-up example with two numbers:

| | maths | chat |
|---|---|---|
| **GPT-4's skills** | 3 | 2 |
| **Mixtral's skills** | 1 | 2 |
| "Prove sqrt(2) is irrational" needs | 1 | 0 |
| "Say hello in French" needs | 0 | 1 |

Multiply the matching numbers and add them up:

| Question | GPT-4 | Mixtral | Gap | P = sigmoid(gap) |
|---|---|---|---|---|
| Prove sqrt(2) is irrational | 3 | 1 | 2 | **88%**: use strong |
| Say hello in French | 2 | 2 | 0 | **50%**: weak is enough |

The real model uses 128 numbers. Nobody names them; it finds whatever predicts the votes best.

```text
score(model, q) = w2 · ( v_model × (W1 v_q + b) )
P(a beats b)    = sigmoid( score(a, q) − score(b, q) )
```

| Part | Meaning | Learned? |
|---|---|---|
| `v_model` | the model's skills | yes |
| `v_q` | the question's embedding | no |
| `W1`, `b` | turn the embedding into needs | yes |
| `w2` | how much each number matters | yes |

### How it learns

1. Start with random numbers.
2. Take some past battles and predict who won.
3. Compare with the real votes.
4. Nudge the numbers to make the predictions a little better.
5. Go through all the training battles 10 times.

### What happened in the real run

![Training loss falls for all ten epochs, while loss on unseen votes is lowest at epoch 4 and then rises.](../images/router_3_loss.svg)

The notebook prints only the training loss, which falls every time. A separate check on battles kept out of training tells a different story: the loss was lowest after epoch 4 (0.653) and rose to 0.667 by epoch 10. A coin flip is 0.693. After epoch 4 the model was memorising votes, not learning.

### The two routers side by side

| | SW ranking | Matrix factorization |
|---|---|---|
| Idea | look up similar past votes | learn skills and needs |
| Training | none | yes, once |
| New votes | add them to the list | train again |
| Time per query here, after embedding | about 1.2 ms | about 0.4 ms |

## 6. Measure it: PGR

**PGR** (performance gap recovered) asks how much of the strong model's advantage we keep while using it for only some queries. Always weak scores 0, and always strong scores 1.

```text
PGR = (router's score − weak's score) / (strong's score − weak's score)
```

### Follow 10 questions

Strong won 6 and weak won 4. We earn a point when the side we picked won that vote.

| Policy | Points | Score |
|---|---|---|
| Always weak | 4 of 10 | 0.4 |
| Always strong | 6 of 10 | 0.6 |
| Router, 3 sent to strong | 5 of 10 | 0.5 |

The router's three strong picks won 2 points, and the seven weak ones won 3. So PGR = (0.5 − 0.4) / (0.6 − 0.4) = **0.5**. Random routing with the same budget would get about 0.3.

**APGR** is the average PGR over budgets of 10%, 20% ... 100%. Random gets about 0.55 on this grid, so that is the number to beat.

PGR can go above 1. The weak model wins some questions, so a good mix can beat always using the strong one.

### The real results

![PGR curves. SW ranking is a little above the random line, and matrix factorization stays close to it.](../images/router_2_pgr.svg)

| Router | APGR | 95% range |
|---|---|---|
| Random | 0.546 | |
| SW ranking | 0.602 | 0.534 to 0.685 |
| Matrix factorization | 0.560 | 0.495 to 0.624 |

**Neither router clearly beats random.** Both ranges include 0.546, so the difference could be luck. SW ranking looks slightly better, but 1,133 noisy votes can't settle it.

Routing is still worth trying: in the test votes, strong won 511, weak won 281 and 341 were ties. So the weak side did at least as well in 55% of battles. The hard part is knowing which ones in advance.

This measures which answer people preferred, not whether it was correct. Don't compare these numbers with the paper's tables, which use other tests.

## 7. Make the choice

| | Chat app | Offline batch |
|---|---|---|
| You see | one query at a time | all queries at once |
| So you | fix a cutoff α in advance | sort by score and take the top 30% |
| Budget | about right | exact |

For 30% strong calls, α is the score that 30% of the calib queries are above. That gave **α = 0.770**, and 30% of the unseen test queries went to strong.

| Budget | α |
|---|---|
| 10% | 0.839 |
| 30% | 0.770 |
| 50% | 0.712 |

### Does it make sensible choices?

Not yet. With matrix factorization and a 30% budget:

| Query | P(strong wins) | Sent to |
|---|---|---|
| Say hello in French | 0.769 | weak |
| Prove that sqrt(2) is irrational | 0.710 | weak |
| Design a distributed lock service... | 0.702 | weak |

We would expect the easy greeting to score lowest. It scored highest. Always read a few real decisions as well as the average score.

## 8. What to try next

1. **Stop training earlier.** Hold back part of `train` and keep the epoch with the lowest loss on it. Don't use calib for this, because it sets the threshold.
2. **Trust similar votes more.** Raising `gamma` from 10 to 100 moved SW ranking's APGR from 0.602 to 0.609, which is well inside the noise. Tune it on held-back data, not on test.
3. **Get more labels.** In the paper, adding votes from an LLM judge raised matrix factorization from 0.580 to 0.802 on MT Bench. That is Part 2.
4. **Use your own traffic.** Collect votes on the questions your app really gets.

## Run it

In [Colab](https://colab.research.google.com/github/VimalKumarS/rl-learning-lab/blob/main/llm%20router/LLM_Router_Part_1.ipynb), choose *Runtime > Change runtime type > T4 GPU* and run the cells in order. It also runs on a Mac, where it took about a minute and a half. The first cell installs what it needs.

The saved results are from the Mac run. Yours will differ slightly.

## Credit

The method and the tier list come from RouteLLM ([Ong et al., arXiv 2406.18665](https://arxiv.org/abs/2406.18665)). This is a small teaching version, not the official code. The votes are the [LMSYS Arena human preference dataset](https://huggingface.co/datasets/lmsys/lmsys-arena-human-preference-55k) (Apache 2.0).
