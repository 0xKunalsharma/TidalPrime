# Prime Tide

![Tide Prime](ugly.png)
(Tnx Gimp on arch)

A stochastic gridworld RL environment in pure JAX and depression. ( ´•̥̥̥ω•̥̥̥` )

## What it is

10x10 grid, numbers descending 100 → 1. The agent collects 35 points by stepping on active primes.

The catch is the tide. Which primes are active follows a distribution that flips every step:

- Even steps: spawn probability favors small primes (`P ∝ 1/p`) — 2, 3, 5, 7 flood the bottom-right corner.
- Odd steps: it flips (`P ∝ p`) — 89, 97 dominate the top-left.

Learn the tide, or collect nothing.

## Usage

Clone the repo, then import the helpers directly (the package `__init__.py` re-exports the API):

```python
import jax
from TidalPrime import reset, step

state = reset(jax.random.PRNGKey(0))
state, reward, done = step(state, action=1)
```

Actions: `0=left`, `1=right`, `2=up`, `3=down`.

## How it ticks

- Pure JAX, functional state, immutable dicts.
- `step()`, `reset()` and the reward locator sit under `@jax.jit` (imported as `jp` in source — don't ask).
- PRNG keys threaded properly, so parallel runs don't share randomness.

## The core weighting

```python
# Small primes favored
weight_small = 1.0 / PRIMES
prob_small = weight_small / jnp.sum(weight_small)

# Large primes favored
weight_large = PRIMES
prob_large = weight_large / jnp.sum(weight_large)
```

## Visualizer

Live matplotlib rendering — active primes as gold stars, agent as a red X:

```python
import matplotlib.pyplot as plt
from IPython.display import clear_output
import jax.numpy as jnp

def render(env):
    clear_output(wait=True)

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.imshow(env['grid'], cmap='Blues', alpha=0.5)

    active_mask = jnp.isin(env['grid'], env['active_primes'])
    rows, cols = jnp.where(active_mask)
    ax.scatter(cols, rows, color='gold', marker='*', s=300, label='Active Primes', edgecolors='black')

    agent_r, agent_c = env['pos'][0], env['pos'][1]
    ax.scatter(agent_c, agent_r, color='red', marker='X', s=200, label='Agent')

    ax.set_title(f"Prime Tide | Step: {env['t']} | Score: {env['score']}")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1))

    plt.show()
```
