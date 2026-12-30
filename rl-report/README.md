# Reinforcement learning: planning with a model vs learning from samples

[Back to overview](../README.md)

**Result:** planners with a transition model beat sample-based learners on CartPole, and averages over five seeds hid an important outlier.

**Contents:** [Question](#question) · [Environments](#exploring-the-environments) · [Hypotheses](#hypotheses) · [Design](#experiment-design) · [Planning](#1-planning) · [Learning](#2-learning-from-samples) · [Deep Q-networks](#3-deep-q-networks) · [Results](#results) · [Verdict](#verdict-on-the-hypotheses)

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

### 1. Planning

![Convergence of value iteration and policy iteration](figures/fig_p2_bj_cp_convergence_panels.png)

Blackjack converges in 7 value-iteration sweeps or 3 policy-iteration steps. Coarse CartPole needs 708 and 8, because a long balancing return takes many backups to propagate.

| Model | Value iteration | Policy iteration |
|---|---|---|
| Blackjack | 7 sweeps, 0.001s | 3 outer steps, 0.002s |
| CartPole coarse | 708 sweeps, 0.26s | 8 outer steps, 2.02s |
| CartPole fine | 823 sweeps, 1.70s | 7 outer steps, 7.18s |

**Fewer iterations is not less compute.** Each policy-iteration step hides a full policy evaluation.

![Blackjack policies from value iteration and policy iteration](figures/fig_p2_bj_policy_heatmap.png)

Both planners choose identical actions in every state, matching the well-known hit or stick strategy (blue is stick, red is hit, dealer 1 is an ace).

![CartPole episode length for the planners](figures/fig_p2_cp_mean_epsiode_length.png)

The finer grid lifts performance from 223 to 306 steps, against a random floor of 22.

Tightening the tolerance added compute without changing a single action. Changing the discount from 0.99 to 0.95 did change CartPole actions.

### 2. Learning from samples

The dash-dot "sample-efficiency level" in these charts is halfway between the random floor and the planner.

![Training return and length for SARSA and Q-learning](figures/fig_p3_bj_cp_training_return_curves.png)

All learners climb off the random floor and cross the halfway level. None has flattened on Blackjack by the end of the budget.

![Temporal-difference error during training](figures/fig_p3_bj_cp_mean_td_curves.png)

Blackjack error flattens near 0.57 while return is still improving, as expected with random ±1 payoffs. CartPole error rises as episodes lengthen, then falls, but stays well above zero.

![Learned Blackjack policies compared with value iteration](figures/fig_p3_bj_sample_efficiency_policy_heatmap.png)

The learners recover the shape of the optimal policy and disagree mainly along the boundary: SARSA on 36 of 280 states, Q-learning on 31 (seed 202609).

![Final CartPole episode length by seed](figures/fig_p3_cp_greedy_length_comparsion.png)

The dots are individual seeds. **Fine Q-learning's 211 is not typical:** one seed reached the 500-step cap in every episode, and the other four averaged 139.

![Sensitivity to step size and minimum exploration](figures/fig_p3_bj_cp_sensitivity_bars.png)

A larger step size (0.5) moves Blackjack further from the planner. A lower exploration floor (0.01) raises coarse CartPole averages, but partly through episodes that hit the cap.

Training curves and final performance also measure different things: on coarse CartPole, performance while still exploring was well above the frozen greedy policy.

### 3. Deep Q-networks

![Vanilla and Double DQN training length and loss](figures/fig_p4_dqn_curves_comparsion.png)

Vanilla DQN crosses the halfway level and then falls back. Loss keeps rising after the first 50 episodes while length stops improving, which points to unstable learning at this budget. Double DQN was more consistent across seeds but shorter on average.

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
