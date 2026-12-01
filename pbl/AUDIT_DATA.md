# DQN training audit data

Every `train_dqn.py` run writes a unique directory under an `audit/` folder next
to the model checkpoint (by default, `checkpoints/audit/`). Resuming a saved
training batch continues writing to that same audit directory; starting a new
run creates another directory. CSV files are grouped by episode to make large
runs easier to inspect without loading them all at once.

## Artifacts and their purpose

| Artifact | Data captured | Why it is useful |
| --- | --- | --- |
| `manifest.json` | Run ID, UTC creation time, artifact descriptions | Identifies the run and explains the files it contains. |
| `steps/episode_NNNNNN.csv` | Every decision: normalized state and next state, selected/applied action, phase, queues/waits and arrival rates before the action, all online and target Q values, `Q_switch - Q_keep`, chosen-action input-gradient sensitivity, discounted and environment reward, duration, done flag, one-transition TD error, sampled-batch loss/gradient norm/TD-error summary | Reconstructs what the agent saw and chose, highlights which inputs affect the chosen Q estimate, and separates a weak action preference from unstable training updates. |
| `seconds/episode_NNNNNN.csv` | Every simulated second: decision/action, phase, per-direction queues, waits and starvation timers, time in green, throughput, reward | Shows the traffic evolution within multi-second switch actions and helps diagnose phase/timing problems. |
| `episode_metrics.csv` | Episode reward, mean queue/wait, throughput, maximum queue, epsilon, update count, wall-clock time since the previous episode log, cumulative training wall-clock duration, sampled TD-error and replay-age summaries, parameter norms, activation dormancy, mean chosen-action sensitivity per input, replay action counts/fractions and per-feature state means/stds (overall and by action) | Tracks learning, elapsed time, parameter drift, target-network separation, neuron inactivity, feature reliance, and replay-state/action imbalance over time. |
| `top_worst_transitions.csv` | Up to ten sampled transitions per episode with the largest absolute TD error, including state/action/reward, predicted and target Q, duration, done and buffer age | Finds the transitions the learner currently finds most surprising. |
| `replay_snapshots/episode_NNNNNN.csv` | The newest 256 transitions in the replay buffer after each episode | Offers a compact, time-aligned sample of replay contents near metric spikes. |
| `checkpoints/episode_NNNNNN.pt` | Full resumable checkpoint: policy/target weights, Adam state, epsilon, replay buffer, RNG states and training progress | Rewinds the run while preserving optimizer momentum and learning state. Saved every 25 episodes and at the end/pause of a batch. |
| `evaluation_trace.csv` | Greedy, fixed-seed evaluation at every simulated second for configured low traffic (`light`), high traffic (`rush_hour`), and a fixed asymmetric arrival-rate case (`asymmetric_jam`) | Compares checkpoints/runs on repeatable traffic and reveals behavior that aggregate training metrics can hide. |

## Metric interpretation and limitations

The 13 state features are normalized as four queue lengths, four waiting
times, four starvation timers, and time in green. Their ordering is
right/down/left/up. The `replay_*_mean` and `replay_*_std` fields describe those
normalized values across the entire current buffer; action fractions are also
computed from the entire buffer, not only the latest episode.

`buffer_age_transitions` is the transition's age by position in the current
FIFO replay buffer (newest is age 1). The implementation uses uniform replay,
not prioritized replay, so there is no priority score to report. Sampled TD
errors are recorded instead. `transition_td_error` in the step file is signed;
the "worst" file ranks by absolute sampled TD error.

`hidden_layer_N_dormant_neuron_ratio` measures neurons that had no positive
ReLU activation over the observed states in that episode. It is an episode
observation, not proof that a neuron is permanently dead. `weight_drift_l2`
compares current policy parameters to the initial parameters of the run;
`online_target_parameter_gap_l2` compares the two networks' parameter values.
The step file also records target-vs-online Q values for the encountered state.
Chosen-action feature sensitivities are absolute input gradients of that action's
Q estimate; they are local sensitivities, not causal importance scores.

The `asymmetric_jam` case uses fixed arrival rates `[0.10, 0.80, 0.10, 0.10]`
vehicles/second in right/down/left/up order. Evaluation seeds are fixed at 101,
202, and 303, respectively. Evaluation is greedy and does not change training
weights or replay data.

Training audit files can grow substantially for long runs. They are generated
data and should not be committed with source changes.

The console progress line shows time since the previous progress line and
cumulative training time. The legacy `dqn_log.npz` also includes
`log_interval_time_seconds` and `total_training_time_seconds`; the interval
there is measured between per-episode audit rows. Cumulative time is persisted
with resumable checkpoints and continues from the latest saved checkpoint. For
older checkpoints that predate time tracking, historical elapsed time cannot
be recovered; cumulative timing starts when first resumed.
