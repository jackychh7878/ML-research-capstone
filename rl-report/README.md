# Reinforcement learning: planning with a model vs learning from samples

[Back to overview](../README.md)

**Result:** planners with a transition model beat sample-based learners on CartPole, and averages over five seeds hid an important outlier.

## Question

How do value iteration and policy iteration (which plan from a model) compare with SARSA and Q-learning (which learn from experience), on a small card game and a continuous balancing task?

## Exploring the environments

| | Blackjack | CartPole |
|---|---|---|
| State | 280 discrete decision states | 4 continuous values |
| Randomness | Card draws | Starting position only |
| Random-policy score | -0.40 return | 22.1 steps (cap 500) |

CartPole has to be binned before tabular methods can use it. Two grids were compared: **coarse** (648 states) and **fine** (1,440 states). The fine grid adds resolution on cart velocity and pole angle.

A random policy visits only 21% of the coarse states and 15% of the fine ones. Binning also makes a deterministic physics step look random, because different continuous states share a bin.

## Hypotheses

1. Policy iteration needs fewer outer iterations than value iteration, but takes at least as long.
2. On CartPole, the fine grid helps planning but **hurts** sample-based learning, because the same experience is spread over more states.

## Experiment design

- **Models:** Blackjack's is derived from the card rules and checked by Monte Carlo simulation. CartPole's is estimated from 20 sampled steps per state and action.
- **Planner settings:** discount and tolerance swept over 18 combinations.
- **Learners:** ε-greedy, with exploration decaying from 1.0 to 0.05; 50,000 Blackjack episodes, 1,000 CartPole episodes.
- **Evaluation:** a separate run with exploration off, five seeds throughout.
- **Sensitivity:** step size and minimum exploration, changed one at a time.
- **Extension:** DQN and Double DQN on the continuous CartPole state.

## Findings

### Planning

Both planners chose identical actions in every state. The Blackjack policy matches the well-known hit or stick strategy (blue is stick, red is hit, dealer 1 is an ace).

![Blackjack policies from value iteration and policy iteration](figures/blackjack_policy.png)

Policy iteration used far fewer outer steps but more time on CartPole, because each step includes a full policy evaluation: 2.02s vs 0.26s on the coarse grid. The finer grid lifted performance from 223 to 306 steps.

![CartPole episode length for the planners](figures/cartpole_planner_length.png)

Tightening the tolerance added compute without changing a single action. Changing the discount from 0.99 to 0.95 did change CartPole actions.

### Learning from samples

![Learning curves for SARSA and Q-learning](figures/learning_curves.png)

Training curves and final performance measure different things: on coarse CartPole, performance while still exploring was well above the frozen greedy policy.

### Deep Q-networks

![Vanilla and Double DQN training length and loss](figures/dqn_vs_double_dqn.png)

## Results

**Blackjack**, mean return per hand:

| Method | Return |
|---|---|
| Value or policy iteration | **-0.038** |
| SARSA | -0.048 |
| Q-learning | -0.051 |

**CartPole**, mean episode length:

| Method | Grid | Steps | Std across seeds |
|---|---|---|---|
| Value or policy iteration | Fine | **306.5** | 5.5 |
| Value or policy iteration | Coarse | 223.5 | 3.9 |
| Q-learning | Fine | 211.3 | 164.5 |
| Vanilla DQN | Continuous | 138.2 | 37.4 |
| SARSA | Fine | 133.5 | 43.0 |
| SARSA | Coarse | 119.7 | 28.9 |
| Double DQN | Continuous | 115.1 | 13.7 |
| Q-learning | Coarse | 94.5 | 20.0 |

**The 211 is not typical.** One seed reached the 500-step cap in every evaluation episode; the other four averaged 139. The standard deviation shows it, the mean alone would not.

Double DQN was more consistent across seeds than vanilla DQN, but shorter on average.

## Verdict on the hypotheses

| Claim | Outcome |
|---|---|
| Policy iteration uses fewer outer iterations | Held on every model |
| Policy iteration takes at least as long | Held on CartPole; one Blackjack setting reversed, at millisecond scale |
| Fine grid helps planning | Held (306 vs 223) |
| Fine grid hurts sample-based learning | **Missed**: both learners did better on the fine grid |

## Limitations

- The CartPole model is an estimate, so solving it exactly does not solve the continuous task.
- Learners and DQN ran on modest episode budgets and had not clearly converged.
- DQN used half the episodes of the tabular learners, so the two are not an equal-budget comparison.
- One rare Blackjack rule is not visible in the observation and is left out of the model.
