"""Lesson 1: tabular Q-learning on a gridworld. Standard library only.

Run:  python3 01_q_learning.py
Try:  change GAMMA, ALPHA, EPSILON or STEP_REWARD and predict the result first.
"""
import random

# S = start, G = goal, X = pit, # = wall
GRID = ["...G",
        ".#.X",
        "S..."]
ROWS, COLS = len(GRID), len(GRID[0])
ACTIONS = {"^": (-1, 0), "v": (1, 0), "<": (0, -1), ">": (0, 1)}
START = (2, 0)

ALPHA = 0.1          # learning rate: how far each update moves the estimate
GAMMA = 0.9          # discount: how much future reward counts
EPSILON = 0.1        # exploration: how often we act at random
STEP_REWARD = -0.1   # small cost per move, so shorter paths are better


def step(state, action):
    """The environment. The agent never sees inside this function."""
    dr, dc = ACTIONS[action]
    r, c = state[0] + dr, state[1] + dc
    if not (0 <= r < ROWS and 0 <= c < COLS) or GRID[r][c] == "#":
        r, c = state                      # bumped into something: stay put
    cell = GRID[r][c]
    if cell == "G":
        return (r, c), 1.0, True
    if cell == "X":
        return (r, c), -1.0, True
    return (r, c), STEP_REWARD, False


def greedy(Q, state, rng):
    best = max(Q[state].values())
    return rng.choice([a for a, q in Q[state].items() if q == best])


def train(episodes=2000, alpha=ALPHA, gamma=GAMMA, epsilon=EPSILON, seed=0):
    rng = random.Random(seed)
    Q = {(r, c): {a: 0.0 for a in ACTIONS} for r in range(ROWS) for c in range(COLS)}
    returns = []
    for _ in range(episodes):
        state, done, total = START, False, 0.0
        while not done:
            # 1. choose: usually the best known action, sometimes a random one
            if rng.random() < epsilon:
                action = rng.choice(list(ACTIONS))
            else:
                action = greedy(Q, state, rng)
            # 2. act
            nxt, reward, done = step(state, action)
            # 3. learn: nudge Q towards reward + discounted best next value
            target = reward if done else reward + gamma * max(Q[nxt].values())
            Q[state][action] += alpha * (target - Q[state][action])
            state, total = nxt, total + reward
        returns.append(total)
    return Q, returns


def show(Q):
    for r in range(ROWS):
        cells = []
        for c in range(COLS):
            if GRID[r][c] in "GX#":
                cells.append(f"   {GRID[r][c]}   ")
            else:
                a = max(Q[(r, c)], key=Q[(r, c)].get)
                cells.append(f"{a} {Q[(r, c)][a]:+.2f}")
        print(" | ".join(cells))


if __name__ == "__main__":
    Q, returns = train()
    print("Learned policy and value of the best action in each cell:\n")
    show(Q)
    print("\nAverage return per episode:")
    for lo, hi in [(0, 10), (10, 100), (100, 500), (1500, 2000)]:
        print(f"  episodes {lo:>4}-{hi:<4}: {sum(returns[lo:hi]) / (hi - lo):+.2f}")
