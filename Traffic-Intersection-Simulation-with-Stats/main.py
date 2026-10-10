import pygame

from models.fixed_cycle import (
    loadTrafficScenarios,
    runSimulation,
)
from screens.screens import runDurationSelection, runLauncher, showModelNotReady


def main():
    pygame.init()
    trafficScenarios = loadTrafficScenarios()
    while True:
        selectedModel, selectedScenario = runLauncher(trafficScenarios)
        if selectedModel == "C-Fixed Signal":
            selectedDuration = runDurationSelection()
            runSimulation(selectedScenario, selectedDuration)
        else:
            selectedDuration = runDurationSelection()
            showModelNotReady(
                selectedModel,
                selectedScenario,
                selectedDuration,
            )


if __name__ == "__main__":
    main()
