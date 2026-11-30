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
        if selectedModel == "C-Fixed Signal":
            selectedDuration = runDurationSelection()
            runSimulation(selectedScenario, selectedDuration)
        elif selectedModel == "Webster Model":
            selectedDuration = runDurationSelection()
            runWebsterSimulation(selectedScenario, selectedDuration)
        elif selectedModel == "Deep Q-Learning":
            selectedDuration = runDurationSelection()
            runDQNSimulation(selectedScenario, selectedDuration)
        else:
            selectedDuration = runDurationSelection()
            showModelNotReady(
                selectedModel,
                selectedScenario,
                selectedDuration,
            )


if __name__ == "__main__":
    main()
