# DQN audit analysis

- Audit: `checkpoints/audit/training_20261201T062105.528474Z`
- Trend window: up to 500 episodes per scenario, comparing the latest window with the preceding window.
- Plot: [training_diagnostics.png](training_diagnostics.png)

These checks are diagnostic signals, not proof of cause. Scenario rates are randomized within each configured traffic level; confirm suspected issues across repeated deterministic evaluation runs before changing training.

## Learning trends by scenario

| Scenario | Episodes | Latest episode | Queue trend | Wait trend | Reward trend | TD-error trend |
| --- | ---: | ---: | --- | --- | --- | --- |
| high | 4515 | 31335 | no clear change: 24.78 -> 24.52, -1.1% | no clear change: 89.03 -> 87.78, -1.4% | no clear change: -16834.46 -> -16642.47, +1.1% | no clear change: 23.46 -> 23.21, -1.1% |
| low | 4469 | 31334 | no clear change: 5.41 -> 5.44, +0.5% | no clear change: 45.90 -> 46.79, +1.9% | no clear change: -5010.81 -> -5068.73, -1.2% | no clear change: 23.36 -> 23.19, -0.7% |
| medium | 4351 | 31325 | no clear change: 13.79 -> 13.70, -0.7% | no clear change: 73.53 -> 73.52, -0.0% | no clear change: -10574.06 -> -10528.18, +0.4% | no clear change: 23.68 -> 23.07, -2.6% |

## Flags to investigate

- **high:** hidden_layer_1_dormant_neuron_ratio averages 55.1% in the latest 500 episodes; inspect activation patterns before calling neurons permanently dead.
- **low:** hidden_layer_0_dormant_neuron_ratio averages 56.4% in the latest 500 episodes; inspect activation patterns before calling neurons permanently dead.
- **low:** hidden_layer_1_dormant_neuron_ratio averages 70.2% in the latest 500 episodes; inspect activation patterns before calling neurons permanently dead.
- **medium:** hidden_layer_1_dormant_neuron_ratio averages 61.0% in the latest 500 episodes; inspect activation patterns before calling neurons permanently dead.

## Latest network and replay diagnostics

| Scenario | Mean sampled TD error | Highest episode max TD error | Weight drift L2 | Online-target gap L2 | Replay keep/switch/jump |
| --- | ---: | ---: | ---: | ---: | --- |
| high | 23.21 | 1660.18 | 179.44 | 0.49 | 0.710 / 0.100 / 0.190 |
| low | 23.19 | 1672.24 | 180.03 | 0.50 | 0.710 / 0.101 / 0.189 |
| medium | 23.07 | 1655.77 | 179.05 | 0.48 | 0.712 / 0.101 / 0.187 |

## Highest sampled TD-error transitions

| Episode | Action | Absolute TD error | Buffer age | Reward |
| ---: | --- | ---: | ---: | ---: |
| 30617 | keep | 1672.24 | 30855 | -82.60 |
| 30542 | keep | 1660.18 | 22279 | -82.60 |
| 30545 | keep | 1660.06 | 22631 | -82.60 |
| 30463 | keep | 1657.17 | 13357 | -82.60 |
| 30742 | keep | 1655.77 | 45783 | -82.60 |
| 30498 | keep | 1653.50 | 17224 | -82.60 |
| 30520 | keep | 1652.81 | 19736 | -82.60 |
| 30622 | keep | 1650.97 | 31606 | -82.60 |
| 30629 | keep | 1649.02 | 32514 | -82.60 |
| 30553 | keep | 1647.18 | 23496 | -82.60 |

## Evaluation comparison

Parsed summary: `evalutaion_dqn/1.txt`
- Low: DQN queue -56.8%, wait -66.0%, throughput +3.3% versus C-Fixed.
- Low: DQN has higher wait (+15.4%) than Webster. Prioritize this traffic regime for policy diagnostics.
- Medium: DQN queue -52.7%, wait -52.1%, throughput +4.0% versus C-Fixed.
- Medium: DQN has higher queue (+9.1%) and wait (+20.9%) than Webster. Prioritize this traffic regime for policy diagnostics.
- High: DQN queue -55.2%, wait -54.9%, throughput +12.8% versus C-Fixed.
- High: DQN queue -30.0%, wait -30.3%, throughput +2.1% versus Webster.
Evaluation input contains means only; episode-level uncertainty and significance cannot be assessed from that text report.

## Suggested investigation order

1. Check whether queue/wait trends worsen in one traffic regime or across all regimes.
2. For affected episodes, inspect the matching `steps/episode_NNNNNN.csv` and `seconds/episode_NNNNNN.csv` files around the change.
3. Compare TD errors, dormant ratios, target gap, replay action balance, and the worst-transition table; treat correlations as clues, not causes.
4. Re-run evaluation with more episodes and compare the DQN against both baselines before adjusting hyperparameters.
