<p align="center">
 <img height=350px src="./simulation-output.png" alt="Simulation output">
</p>

<h1 align="center">Traffic Intersection Simulation with Stats</h1>

<div align="center">

[![Python version](https://img.shields.io/badge/python-3.1+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

<h4>A Pygame-based traffic management system with a model-selection launcher and a traffic intersection simulation. The C-Fixed Signal model supports configurable Poisson vehicle arrivals; Deep Q-Learning and Webster are marked as coming soon.</h4>

</div>

-----------------------------------------
### Features added:

* `Model selection` - Launch into fullscreen and select C-Fixed Signal, Deep Q-Learning, or Webster, then choose a low, medium, or high traffic scenario and enter a simulation duration. C-Fixed Signal runs the simulation; Deep Q-Learning and Webster show a "Yet to be developed" notice after these selections and return to model selection.
* `Poisson arrivals` - Vehicles arrive independently for each approach using Poisson-distributed counts each second. Scenario rates (cars per second for right, down, left, and up travel directions) are editable in `json/traffic_scenarios.json`.
* `Vehicle counts` - The number of vehicles that have crossed the intersection is displayed adjacent to each traffic signal for each direction.
* `Live statistics` - Click `Show stats` during the simulation to open a side panel with elapsed time, average arrivals per second, average queue length, average wait, throughput, and vehicles passed. Metrics update once per second using running totals rather than retaining a time-series history.
* `Simulation speed` - Drag the speed slider in the upper-left corner to run the simulation from 1x to 30x speed (default 1x). Signal phases, Poisson arrivals, elapsed time, live statistics, and vehicle movement all advance together; rendering remains capped at 60 FPS.
* `Time Elapsed` - The time elapsed since the start of the simulation is displayed at the top right.
* `Simulation duration and results` - Enter a positive duration in simulated seconds before starting. When the run completes, the application stays open on a final-statistics page; close the window or press Esc to exit.
* `Printing timers on Terminal` - The timer values of all signals are printed about once per real-world second, even when the simulation is fast-forwarded.
* `Printing cumulative statistics` - Statistics like direction-wise vehicle counts, total vehicles, and simulation time are printed on the Terminal at the end of the simulation, as shown in the image below.

### Project structure

```text
main.py                 # Application entry point
screens/screens.py      # Launcher, duration prompt, simulation controls, and stats screens
models/fixed_cycle.py   # Shared simulation data and the implemented fixed-cycle model
json/                   # Editable traffic scenarios
images/                 # Pygame assets
simulation.py           # Backward-compatible launcher
```

<p align="center">
 <img height=150px src="./stats.png" alt="Stats">
</p>

Find a step-by-step guide to build this simulation [here](https://towardsdatascience.com/traffic-intersection-simulation-using-pygame-689d6bd7687a).

------------------------------------------
### Demo

The video below shows the final output of the simulation.

<p align="center">
    <img src="./Demo.gif">
</p>

------------------------------------------
### Prerequisites

[Python 3.1+](https://www.python.org/downloads/)

------------------------------------------
### Installation

 * Step I: Clone the Repository
```sh
      $ git clone https://github.com/mihir-m-gandhi/Traffic-Intersection-Simulation-with-Stats
```
  * Step II: Install the required packages
```sh
      # On the terminal, move into Traffic-Intersection-Simulation-with-Stats directory
      $ cd Traffic-Intersection-Simulation-with-Stats
      $ python -m pip install -r requirements.txt
```
* Step III: Run the code to open the model-selection screen
```sh
      # Start the application
      $ python main.py
```

`python simulation.py` remains available as a compatibility way to start the application.

Edit `json/traffic_scenarios.json` to customize per-approach arrival rates. The low, medium, and high presets use the same rates as the Smart Traffic Signal Control project; the C-Fixed Signal's phase timing, vehicle types, lane selection, and turning behavior remain unchanged.

------------------------------------------
### Training and resuming DQN

From the `pbl` directory, start a batch of 500 episodes:

```sh
python train_dqn.py --episodes 500
```

Press `Ctrl+C` to pause. The trainer finishes the current episode, then saves the
model to `checkpoints/dqn.pt`, the resumable training state to
`checkpoints/dqn_training.pt`, and the metrics to `checkpoints/dqn_log.npz`.
It prints progress after each episode and saves a full checkpoint every 10
episodes, so an unexpected shutdown can lose at most the episodes since the
last checkpoint. Use `--log-every N` to print progress every N episodes.
The DQN update accounts for the simulated seconds covered by each action when
discounting rewards and future values.
Each run also creates a unique audit directory beside the model checkpoint
(default: `checkpoints/audit/`) with per-decision and per-second CSV traces,
network/replay diagnostics, worst sampled TD-error transitions, replay slices,
full checkpoints every 25 episodes, and fixed-seed evaluation traces. Resuming
continues the same audit directory. See [AUDIT_DATA.md](./AUDIT_DATA.md) for
field definitions and interpretation notes. Progress output and saved training
logs include elapsed time since the previous log and cumulative training time;
cumulative time continues from the latest resumable checkpoint.

If you pause before the batch finishes, resume it with:

```sh
python train_dqn.py --episodes 500 --resume
```

This finishes the paused batch's original target. After that batch completes,
run the same command again to add another 500 episodes. You can choose a
different batch size each time:

```sh
python train_dqn.py --episodes 250 --resume
```

To fine-tune the current model for low/medium traffic without replacing it,
write a separate candidate checkpoint:

```sh
python train_dqn.py --episodes 500 --new \
  --init-checkpoint checkpoints/dqn.pt \
  --out checkpoints/dqn_candidate.pt
python evaluate.py --episodes 100 \
  --checkpoint checkpoints/dqn_candidate.pt \
  --output checkpoints/model_evaluation_candidate.png
```

Fine-tuning starts from the supplied model weights with a fresh replay buffer
and optimizer. Its low/medium reward emphasizes waiting-time reduction and
vehicles served; the high-traffic reward is unchanged. Training cycles through
low, medium, and high traffic from episode one, with arrival-rate jitter within
each scenario. Compare the candidate against the original before replacing the
production checkpoint.

The training checkpoint preserves the DQN networks, optimizer, exploration
epsilon, replay buffer, random-number-generator states, completed episode
count, current batch target, and logged metrics. Keep the same `--steps` value
when resuming. If a checkpoint exists and you omit `--resume`, the trainer asks
whether to continue it or start fresh; `--new` starts fresh without prompting.

-----------------------------------------
### Evaluating and plotting DQN

Compare C-Fixed, the trained DQN, and Webster over 20 episodes for each
configured traffic scenario (low, medium, and high):

```sh
python evaluate.py --episodes 20
```

The evaluator uses the headless PBL environment, prints mean reward, queue,
waiting time, maximum queue, and throughput for each model and scenario, and
saves a comparison chart to `checkpoints/model_evaluation.png`. The DQN model
must have been trained first. Use `--steps` to change simulated seconds per
episode, or `--checkpoint` and `--output` to select different model and chart
paths. It does not open or modify the simulation screens.

Plot the metrics saved during training:

```sh
python plot_training.py --agent dqn
```

This reads `checkpoints/dqn_log.npz` and saves reward, average queue, average
waiting time, and throughput curves to `checkpoints/dqn_curves.png`. Use
`--log` and `--output` to select different paths.

Analyze the detailed audit after or during a run:

```sh
python analyze_dqn_audit.py \
  --audit checkpoints/audit/training_YYYYMMDDTHHMMSS.ffffffZ \
  --evaluation evalutaion_dqn/1.txt
```

This compares recent and preceding per-scenario windows, charts queue/reward/
wait/TD-error/replay-action/dormancy trends, and writes `analysis_report.md`
and `training_diagnostics.png` under the audit's `analysis/` directory. The
optional evaluation text report compares DQN with C-Fixed and Webster.
`--window N` changes the number of per-scenario episodes in each trend window.
The flags are investigation leads, not automatic proof of a root cause.

------------------------------------------
### Author

Mihir Gandhi - [mihir-m-gandhi](https://github.com/mihir-m-gandhi)

------------------------------------------
### License
This project is licensed under the MIT - see the [LICENSE](./LICENSE) file for details.
