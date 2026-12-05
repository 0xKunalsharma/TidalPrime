{
  "nbformat": 4,
  "nbformat_minor": 0,
  "metadata": {
    "colab": {
      "provenance": [],
      "selectedAiContext": "learn_mode",
      "authorship_tag": "ABX9TyPzkZfX628D8qg+Y/bOdfgm"
    },
    "kernelspec": {
      "name": "python3",
      "display_name": "Python 3"
    },
    "language_info": {
      "name": "python"
    }
  },
  "cells": [
    {
      "cell_type": "code",
      "execution_count": 138,
      "metadata": {
        "id": "db8vg0nB_IXj"
      },
      "outputs": [],
      "source": [
        "import jax as jp\n",
        "import jax.numpy as jnp\n",
        "import matplotlib.pyplot as plt\n",
        "import jax.random as random\n",
        "\n",
        "rng = random.PRNGKey(0)\n",
        "key, subkey = random.split(rng)\n",
        "\n",
        "@jp.jit\n",
        "def reset(key):\n",
        "  grid = jnp.arange(100,0,-1).reshape(10,10)\n",
        "\n",
        "  return {\n",
        "        'grid':      grid,                        # the world\n",
        "        'pos':       jnp.array([0, 0]),           # agent (row, col)\n",
        "        'collected': jnp.zeros((10, 10), bool),   # which cells already gave points\n",
        "        'score':     jnp.float32(0.0),            # running total\n",
        "        't':         jnp.int32(0),                # step counter\n",
        "        'key':       key,                         # RNG state, carried along\n",
        "    }"
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "PRIMES = jnp.array([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43,\n",
        "                    47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97])"
      ],
      "metadata": {
        "id": "etD6lJOyufOL"
      },
      "execution_count": 139,
      "outputs": []
    },
    {
      "cell_type": "code",
      "source": [
        "weight = jnp.divide(1.0, PRIMES)\n",
        "prob = jnp.divide(weight, jnp.sum(weight))\n",
        "\n",
        "# Even steps: favor small primes (bottom-right)\n",
        "weight_small = jnp.divide(1.0, PRIMES)\n",
        "prob_small = jnp.divide(weight_small, jnp.sum(weight_small))\n",
        "\n",
        "# Odd steps: favor large primes (top-left)\n",
        "weight_large = PRIMES.astype(jnp.float32)\n",
        "prob_large = jnp.divide(weight_large, jnp.sum(weight_large))\n",
        "\n",
        "@jp.jit\n",
        "def reward_location(key, current_prob):\n",
        "  key, subkey = random.split(key)\n",
        "  subset = random.choice(subkey, PRIMES, shape=(5,), replace=False, p=current_prob)\n",
        "  return subset, key\n",
        "\n",
        "\n",
        "@jp.jit\n",
        "def reset(key):\n",
        "  grid = jnp.arange(100, 0, -1).reshape(10, 10)\n",
        "  active_primes, key = reward_location(key)\n",
        "\n",
        "  return {\n",
        "      'grid': grid,\n",
        "      'pos': jnp.array([0, 0]),\n",
        "      'active_primes': active_primes,\n",
        "      'score': jnp.float32(0.0),\n",
        "      't': jnp.int32(0),\n",
        "      'key': key,\n",
        "  }\n",
        "\n",
        "\n",
        "@jp.jit\n",
        "def step(state, action):\n",
        "  # 1. Movement\n",
        "  moves = jnp.array([[0, -1], [0, 1], [-1, 0], [1, 0]])\n",
        "  new_pos = jnp.clip(state['pos'] + moves[action], 0, 9)\n",
        "\n",
        "  # 2. Check for reward\n",
        "  r, c = new_pos[0], new_pos[1]\n",
        "  cell_val = state['grid'][r, c]\n",
        "  matches = state['active_primes'] == cell_val\n",
        "  reward = jnp.sum(matches).astype(jnp.float32)\n",
        "\n",
        "  # 3. The Prime Tide!\n",
        "  # If t is even, use prob_small. If t is odd, use prob_large.\n",
        "  # We use jnp.where to dynamically select the array based on t % 2\n",
        "  is_even = (state['t'] % 2) == 0\n",
        "  current_prob = jnp.where(is_even, prob_small, prob_large)\n",
        "\n",
        "  # 4. Respawn (This replaces all 5 primes every step)\n",
        "  new_active_primes, key = reward_location(state['key'], current_prob)\n",
        "\n",
        "  # 5. Update state\n",
        "  new_score = state['score'] + reward\n",
        "  done = new_score >= 35.0\n",
        "\n",
        "  new_state = {\n",
        "      **state,\n",
        "      'pos': new_pos,\n",
        "      'active_primes': new_active_primes,\n",
        "      'score': new_score,\n",
        "      't': state['t'] + 1,\n",
        "      'key': key,\n",
        "  }\n",
        "\n",
        "  return new_state, reward, done"
      ],
      "metadata": {
        "id": "rIym3MAK3UfC"
      },
      "execution_count": 143,
      "outputs": []
    }
  ]
}