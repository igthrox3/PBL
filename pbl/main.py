import sys

if sys.platform == "win32":
    import ctypes

    user32 = ctypes.windll.user32
    if not user32.IsProcessDPIAware() and not user32.SetProcessDPIAware():
        raise OSError("Windows could not enable process DPI awareness.")

import pygame

from evaluate import DEFAULT_OUTPUT_PATH, evaluate
from models.dqn import DEFAULT_CHECKPOINT_PATH, runDQNSimulation
from models.fixed_cycle import (
    loadTrafficScenarios,
    runSimulation,
)
from models.webster import runWebsterSimulation
from screens.screens import (
    runComparisonSetup,
    runDurationSelection,
    runLauncher,
    showComparisonGraph,
    showModelNotReady,
)


def main():
    pygame.init()
    trafficScenarios = loadTrafficScenarios()
    while True:
        selectedModel, selectedScenario = runLauncher(trafficScenarios)
        if selectedModel is None:
            return
        if selectedModel == "Compare all models":
            comparisonSetup = runComparisonSetup()
            if comparisonSetup is None:
                continue
            selectedDuration, showStatistics, showBarValues = comparisonSetup
            if not DEFAULT_CHECKPOINT_PATH.is_file():
                showModelNotReady(
                    "Deep Q-Learning checkpoint missing",
                    "all traffic levels",
                    selectedDuration,
                )
                continue
            comparisonResults = evaluate(
                n_episodes=1,
                steps_per_episode=selectedDuration,
                checkpoint_path=DEFAULT_CHECKPOINT_PATH,
                output_path=DEFAULT_OUTPUT_PATH,
                show_statistics=showStatistics,
                show_bar_values=showBarValues,
            )
            showComparisonGraph(
                DEFAULT_OUTPUT_PATH,
                comparisonResults,
                showStatistics,
            )
            continue
        selectedDuration = runDurationSelection()
        if selectedDuration is None:
            continue

        while True:
            if selectedModel == "C-Fixed Signal":
                action = runSimulation(selectedScenario, selectedDuration)
            elif selectedModel == "Webster Model":
                action = runWebsterSimulation(selectedScenario, selectedDuration)
            elif selectedModel == "Deep Q-Learning":
                action = runDQNSimulation(selectedScenario, selectedDuration)
            else:
                action = showModelNotReady(
                    selectedModel,
                    selectedScenario,
                    selectedDuration,
                )

            if action in ("launcher", None):
                break
            if action == "exit":
                pygame.quit()
                return
            if action == "rerun":
                continue


if __name__ == "__main__":
    main()
