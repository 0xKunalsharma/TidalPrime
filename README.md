# TidalPrimes
Prime Tide is a custom Reinforcement Learning environment designed to test adaptive spatial reasoning. The agent navigates a 10x10 grid populated with descending numbers (100 to 1). The goal is to collect 35 points by stepping on active prime numbers.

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
    # Using a colormap to show the gradient of numbers
    im = ax.imshow(env['grid'], cmap='Blues', alpha=0.5)
    
    # 4. Find and draw the ACTIVE PRIMES
    # Create a mask where the grid equals any active prime
    active_mask = jnp.isin(env['grid'], env['active_primes'])
    rows, cols = jnp.where(active_mask)
    
    # Plot them as gold stars
    ax.scatter(cols, rows, color='gold', marker='*', s=300, label='Active Primes', edgecolors='black')
    
    # 5. Draw the AGENT
    # pos is [row, col], but scatter takes (x, y) which is (col, row)
    agent_r, agent_c = env['pos'][0], env['pos'][1]
    ax.scatter(agent_c, agent_r, color='red', marker='X', s=200, label='Agent')
    
    # 6. Add Labels and Titles
    ax.set_title(f"Prime Tide | Step: {env['t']} | Score: {env['score']}")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
    
    # 7. Show the plot
    plt.show()
