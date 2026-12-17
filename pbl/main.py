import sys

if sys.platform == "win32":
    import ctypes

    user32 = ctypes.windll.user32
    if not user32.IsProcessDPIAware() and not user32.SetProcessDPIAware():
        raise OSError("Windows could not enable process DPI awareness.")

import pygame

from models.dqn import runDQNSimulation
from models.fixed_cycle import (
    loadTrafficScenarios,
    runSimulation,
)
from models.webster import runWebsterSimulation
from screens.screens import runDurationSelection, runLauncher, showModelNotReady


def main():
    pygame.init()
    trafficScenarios = loadTrafficScenarios()
    while True:
        selectedModel, selectedScenario = runLauncher(trafficScenarios)
        if selectedModel is None:
            return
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
