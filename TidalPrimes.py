import jax as jp
import jax.numpy as jnp
import jax.random as random

rng = random.PRNGKey(0)

PRIMES = jnp.array([
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43,
    47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
])

# Even steps favor small primes (bottom-right).
weight_small = jnp.divide(1.0, PRIMES)
prob_small = jnp.divide(weight_small, jnp.sum(weight_small))

# Odd steps favor large primes (top-left).
weight_large = PRIMES.astype(jnp.float32)
prob_large = jnp.divide(weight_large, jnp.sum(weight_large))


@jp.jit
def reward_location(key, current_prob):
    key, subkey = random.split(key)
    subset = random.choice(
        subkey,
        PRIMES,
        shape=(5,),
        replace=False,
        p=current_prob,
    )
    return subset, key


@jp.jit
def reset(key):
    grid = jnp.arange(100, 0, -1).reshape(10, 10)
    active_primes, key = reward_location(key, prob_small)

    return {
        "grid": grid,
        "pos": jnp.array([0, 0]),
        "active_primes": active_primes,
        "score": jnp.float32(0.0),
        "t": jnp.int32(0),
        "key": key,
    }


@jp.jit
def step(state, action):
    # Movement: left, right, up, down.
    moves = jnp.array([[0, -1], [0, 1], [-1, 0], [1, 0]])
    new_pos = jnp.clip(state["pos"] + moves[action], 0, 9)

    # Reward for landing on an active prime.
    r, c = new_pos[0], new_pos[1]
    cell_val = state["grid"][r, c]
    matches = state["active_primes"] == cell_val
    reward = jnp.sum(matches).astype(jnp.float32)

    # Alternate the prime-tide probability distribution each step.
    is_even = (state["t"] % 2) == 0
    current_prob = jnp.where(is_even, prob_small, prob_large)

    # Replace all five active primes after every step.
    new_active_primes, key = reward_location(state["key"], current_prob)

    new_score = state["score"] + reward
    done = new_score >= 35.0

    new_state = {
        **state,
        "pos": new_pos,
        "active_primes": new_active_primes,
        "score": new_score,
        "t": state["t"] + 1,
        "key": key,
    }

    return new_state, reward, done
