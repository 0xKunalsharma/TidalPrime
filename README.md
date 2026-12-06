# Prime Tide 🌊🔢

![Tide Prime](ugly.png)
(Tnx Gimp on arch)

**A stochastic gridworld RL environment built in pure JAX and depression.**

## 📖 Overview

`Prime Tide` is a custom reinforcement learning environment designed to test adaptive spatial reasoning. The agent navigates a 10x10 grid populated with descending numbers (100 to 1). The goal is to collect 35 points by stepping on active prime numbers.

The catch? **The Prime Tide.**

The environment uses a dynamically shifting probability distribution for spawning targets:

- **Even steps:** prime spawn probability is inversely proportional to the prime's value (`P ∝ 1/p`). Small primes (2, 3, 5, 7) flood the bottom-right corner of the grid.
- **Odd steps:** the distribution flips (`P ∝ p`). Large primes (89, 97) dominate the top-left corner.

The agent must learn to anticipate the tide and sprint across the grid to catch the most probable primes before they shift.

## 🚀 Usage

Clone the repository, then import the environment helpers directly — the package `__init__.py` re-exports the public API:

```python
import jax
from TidalPrime import reset, step

state = reset(jax.random.PRNGKey(0))
state, reward, done = step(state, action=1)
```

Actions are `0=left`, `1=right`, `2=up`, and `3=down`.

## 🛠️ Tech Stack

- **Pure JAX / JAX NumPy** — 100% functional state management.
- **Zero mutation** — state is passed via immutable dictionaries.
- **JIT compiled** — `step()`, `reset()` and the reward locator are compiled via `@jax.jit` (aliased as `jp` in source) for speed.
- **RNG splitting** — careful PRNG key threading for parallelization-ready randomness.

## 🧠 The Core Logic

The environment relies on custom mathematical weighting to generate the target primes:

```python
# Small primes favored
weight_small = 1.0 / PRIMES
prob_small = weight_small / jnp.sum(weight_small)

# Large primes favored
weight_large = PRIMES
prob_large = weight_large / jnp.sum(weight_large)
```

## 🎨 Visualizer

Live matplotlib rendering — active primes as gold stars, agent as a red X:

```python
import matplotlib.pyplot as plt
from IPython.display import clear_output
import jax.numpy as jnp

def render(env):
    clear_output(wait=True)

    fig, ax = plt.subplots(figsize=(6, 6))

    # Draw the base grid (100 down to 1)
    ax.imshow(env['grid'], cmap='Blues', alpha=0.5)

    # Draw the ACTIVE PRIMES as gold stars
    active_mask = jnp.isin(env['grid'], env['active_primes'])
    rows, cols = jnp.where(active_mask)
    ax.scatter(cols, rows, color='gold', marker='*', s=300, label='Active Primes', edgecolors='black')

    # Draw the AGENT (pos is [row, col], so scatter uses (col, row))
    agent_r, agent_c = env['pos'][0], env['pos'][1]
    ax.scatter(agent_c, agent_r, color='red', marker='X', s=200, label='Agent')

    ax.set_title(f"Prime Tide | Step: {env['t']} | Score: {env['score']}")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1))

    plt.show()
```
