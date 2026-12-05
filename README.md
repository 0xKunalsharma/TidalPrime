# Prime Tide 🌊🔢

![Tide Prime](ugly.png)
(Tnx Gimp on arch)

**A stochastic gridworld RL environment built in pure JAX amd depression.**

## 📖 Overview
`Prime Tide` is a custom Reinforcement Learning environment designed to test adaptive spatial reasoning. The agent navigates a 10x10 grid populated with descending numbers (100 to 1). The goal is to collect 35 points by stepping on active prime numbers.

The catch? **The Prime Tide.** 
The environment uses a dynamically shifting probability distribution for spawning targets:
- **Even Steps:** Prime spawn probability is inversely proportional to the prime's value (`P ∝ 1/p`). Small primes (2, 3, 5, 7) flood the bottom-right corner of the grid.
- **Odd Steps:** The distribution flips (`P ∝ p`). Large primes (89, 97) dominate the top-left corner.

The agent must learn to anticipate the "tide" and sprint across the grid to catch the most probable primes before they shift.

## 🚀 Use in Google Colab
Clone the repository, then import the environment helpers directly:

```python
!git clone https://github.com/0xKunalsharma/TidalPrime.git

import jax
from TidalPrime import reset, step

state = reset(jax.random.PRNGKey(0))
state, reward, done = step(state, action=1)
```

Actions are `0=left`, `1=right`, `2=up`, and `3=down`.

## 🛠️ Tech Stack
- **Pure JAX / JAX NumPy:** 100% functional state management.
- **Zero Mutation:** State is passed via immutable dictionaries.
- **JIT Compiled:** The entire `step()` and `reset()` functions are compiled via `@jax.jit` for extreme speed.
- **RNG Splitting:** Careful PRNG key threading for parallelization-ready randomness.

## 🧠 The Core Logic
The environment relies on custom mathematical weighting to generate the target primes:
```python
# Small primes favored
weight_small = 1.0 / PRIMES
prob_small = weight_small / jnp.sum(weight_small)

# Large primes favored
weight_large = PRIMES
prob_large = weight_large / jnp.sum(weight_large)



#------------------------------------------------------------------------------------------

## The Visualizer Code
import matplotlib.pyplot as plt
from IPython.display import clear_output
import time

def render(env):
    # 1. Clear the previous frame
    clear_output(wait=True)
    
    # 2. Setup the figure
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # 3. Draw the base grid (100 down to 1)
    # Numbers descend from 100 to 1
    im = ax.imshow(env['grid'], cmap='Blues', alpha=0.5)
    
    # 4. Find and draw the ACTIVE PRIMES
    # Create a mask where the grid equals any active prime
    active_mask = jnp.isin(env['grid'], env['active_primes'])
    rows, cols = jnp.where(active_mask)
    
    # Plot them as gold stars
    ax.scatter(cols, rows, color='gold', marker='*', s=300, label='Active Primes', edgecolors='black')
    
    # 5. Draw the AGENT
    # pos is [row, col], so scatter uses (col, row)
    agent_r, agent_c = env['pos'][0], env['pos'][1]
    ax.scatter(agent_c, agent_r, color='red', marker='X', s=200, label='Agent')
    
    # 6. Add Labels and Titles
    ax.set_title(f"Prime Tide | Step: {env['t']} | Score: {env['score']}")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
    
    # 7. Show the plot
    plt.show()
