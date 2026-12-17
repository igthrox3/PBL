import sys
from functools import lru_cache

import pygame

def drawLiveStats(
    displaySurface,
    sceneSurface,
    scenarioLabel,
    showStats,
    toggleRect,
    metrics,
    modelLabel="Fixed cycle",
):
    screenWidth, screenHeight = displaySurface.get_size()
    buttonColor = (35, 113, 219)
    buttonHoverColor = (27, 91, 185)
    panelColor = (20, 34, 57)
    mutedColor = (169, 186, 208)
    valueColor = (250, 252, 255)
    accentColor = (79, 157, 255)
    if showStats:
        displaySurface.fill((13, 22, 38))
        sceneWidth = min(1010, screenWidth - 370)
        sceneHeight = int(sceneWidth * sceneSurface.get_height() / sceneSurface.get_width())
        sceneHeight = min(sceneHeight, screenHeight - 150)
        sceneWidth = int(sceneHeight * sceneSurface.get_width() / sceneSurface.get_height())
        sceneX = 24
        sceneY = (screenHeight - sceneHeight) // 2
        scaledScene = pygame.transform.scale(sceneSurface, (sceneWidth, sceneHeight))
        frameRect = pygame.Rect(sceneX - 6, sceneY - 6, sceneWidth + 12, sceneHeight + 12)
        pygame.draw.rect(displaySurface, (52, 70, 96), frameRect, width=1, border_radius=12)
        displaySurface.blit(scaledScene, (sceneX, sceneY))

        panelX = sceneX + sceneWidth + 28
        panelWidth = screenWidth - panelX - 24
        pygame.draw.rect(
            displaySurface,
            panelColor,
            (panelX, 102, panelWidth, screenHeight - 126),
            border_radius=16,
        )
        displaySurface.blit(
            renderUiText("Live statistics", 21, valueColor, True),
            (panelX + 22, 125),
        )
        displaySurface.blit(
            renderUiText(f"{scenarioLabel} traffic  |  {modelLabel}", 14, mutedColor),
            (panelX + 22, 158),
        )

        rowY = 205
        for label, value in metrics:
            displaySurface.blit(
                renderUiText(label, 14, mutedColor),
                (panelX + 22, rowY),
            )
            displaySurface.blit(
                renderUiText(value, 25, accentColor, True),
                (panelX + 22, rowY + 23),
            )
            rowY += 82
    else:
        displaySurface.blit(sceneSurface, (0, 0))

    mousePosition = pygame.mouse.get_pos()
    buttonColor = buttonHoverColor if toggleRect.collidepoint(mousePosition) else buttonColor
    pygame.draw.rect(displaySurface, buttonColor, toggleRect, border_radius=10)
    buttonLabel = "Hide stats" if showStats else "Show stats"
    buttonText = renderUiText(buttonLabel, 16, (255, 255, 255), True)
    displaySurface.blit(buttonText, buttonText.get_rect(center=toggleRect.center))
    drawBrandWatermark(displaySurface)

def drawFinalStats(
    displaySurface,
    metrics,
    scenarioLabel,
    runDurationSeconds,
    modelLabel="Fixed cycle",
    savedReportNote="",
):
    screenWidth, screenHeight = displaySurface.get_size()
    backgroundColor = (13, 22, 38)
    panelColor = (20, 34, 57)
    mutedColor = (169, 186, 208)
    valueColor = (250, 252, 255)
    accentColor = (79, 157, 255)
    displaySurface.fill(backgroundColor)

    title = renderUiText("Simulation complete", 34, valueColor, True)
    displaySurface.blit(title, title.get_rect(center=(screenWidth // 2, 110)))
    subtitle = renderUiText(
        f"{scenarioLabel} traffic  |  {modelLabel}  |  {runDurationSeconds} seconds",
        17,
        mutedColor,
    )
    displaySurface.blit(subtitle, subtitle.get_rect(center=(screenWidth // 2, 155)))
    heading = renderUiText("Final statistics", 22, valueColor, True)
    displaySurface.blit(heading, heading.get_rect(center=(screenWidth // 2, 220)))

    columns = 2
    gapX, gapY = 22, 18
    cardWidth = min(430, (screenWidth - 100 - gapX) // columns)
    cardHeight = min(118, (screenHeight - 330 - gapY * 2) // 3)
    gridWidth = columns * cardWidth + gapX
    startX = (screenWidth - gridWidth) // 2
    startY = 260
    for index, (label, value) in enumerate(metrics):
        column = index % columns
        row = index // columns
        cardRect = pygame.Rect(
            startX + column * (cardWidth + gapX),
            startY + row * (cardHeight + gapY),
            cardWidth,
            cardHeight,
        )
        pygame.draw.rect(displaySurface, panelColor, cardRect, border_radius=16)
        labelText = renderUiText(label, 16, mutedColor)
        displaySurface.blit(labelText, (cardRect.x + 24, cardRect.y + 22))
        valueText = renderUiText(value, 27, accentColor, True)
        displaySurface.blit(valueText, (cardRect.x + 24, cardRect.y + 56))

    if savedReportNote:
        savedText = renderUiText(savedReportNote, 14, (130, 192, 160))
        displaySurface.blit(
            savedText,
            savedText.get_rect(center=(screenWidth // 2, screenHeight - 72)),
        )

    buttonY = screenHeight - 54
    buttonWidth = 190
    buttonGap = 14
    totalWidth = buttonWidth * 3 + buttonGap * 2
    buttonX = (screenWidth - totalWidth) // 2
    backRect = pygame.Rect(buttonX, buttonY, buttonWidth, 44)
    rerunRect = pygame.Rect(buttonX + buttonWidth + buttonGap, buttonY, buttonWidth, 44)
    exitRect = pygame.Rect(buttonX + (buttonWidth + buttonGap) * 2, buttonY, buttonWidth, 44)
    mousePosition = pygame.mouse.get_pos()

    for rect, label, fillColor in (
        (backRect, "Back to setup", (20, 34, 57)),
        (rerunRect, "Run again", accentColor),
        (exitRect, "Exit", (61, 72, 91)),
    ):
        hoverFill = tuple(min(255, value + 12) for value in fillColor)
        pygame.draw.rect(
            displaySurface,
            hoverFill if rect.collidepoint(mousePosition) else fillColor,
            rect,
            width=0 if rect.collidepoint(mousePosition) else 1,
            border_radius=10,
        )
        buttonText = renderUiText(label, 15, (255, 255, 255), True)
        displaySurface.blit(buttonText, buttonText.get_rect(center=rect.center))

    drawBrandWatermark(displaySurface)
    return backRect, rerunRect, exitRect

def speedSliderTrack(panelRect):
    return pygame.Rect(panelRect.x + 18, panelRect.y + 57, panelRect.width - 36, 6)

def updateSpeedFromMouse(mouseX, trackRect):
    position = max(trackRect.left, min(mouseX, trackRect.right))
    fraction = (position - trackRect.left) / max(trackRect.width, 1)
    return round(1 + fraction * 29)

def drawSpeedControl(displaySurface, panelRect, trackRect, speedMultiplier):
    panel = pygame.Surface(panelRect.size, pygame.SRCALPHA)
    panel.fill((20, 34, 57, 225))
    displaySurface.blit(panel, panelRect.topleft)
    displaySurface.blit(
        renderUiText("SIMULATION SPEED", 12, (169, 186, 208), True),
        (panelRect.x + 16, panelRect.y + 9),
    )
    displaySurface.blit(
        renderUiText(f"{speedMultiplier}x", 19, (250, 252, 255), True),
        (panelRect.right - 53, panelRect.y + 5),
    )

    pygame.draw.rect(displaySurface, (74, 91, 115), trackRect, border_radius=4)
    progress = (speedMultiplier - 1) / 29
    knobX = trackRect.left + round(progress * trackRect.width)
    pygame.draw.rect(
        displaySurface,
        (63, 145, 255),
        pygame.Rect(trackRect.left, trackRect.y, knobX - trackRect.left, trackRect.height),
        border_radius=4,
    )
    pygame.draw.circle(displaySurface, (250, 252, 255), (knobX, trackRect.centery), 9)
    pygame.draw.circle(displaySurface, (63, 145, 255), (knobX, trackRect.centery), 5)

@lru_cache(maxsize=8)
def getUiFont(size, bold=False):
    return pygame.font.SysFont("segoeui", size, bold=bold)

@lru_cache(maxsize=128)
def renderUiText(text, size, color, bold=False):
    return getUiFont(size, bold).render(text, True, color)


def drawBrandWatermark(displaySurface):
    watermark = renderUiText("SJEC", 13, (137, 155, 178), True)
    displaySurface.blit(
        watermark,
        watermark.get_rect(
            bottomright=(displaySurface.get_width() - 20, displaySurface.get_height() - 14)
        ),
    )


def parseRunDuration(value):
    if not value or not value.isascii() or not value.isdigit():
        return None
    duration = int(value)
    return duration if duration > 0 else None

def runDurationSelection(titleText="Set simulation duration", maxDurationSeconds=None):
    displaySurface = pygame.display.get_surface()
    clock = pygame.time.Clock()
    durationText = ""
    errorMessage = ""
    backgroundColor = (13, 22, 38)
    ink = (250, 252, 255)
    muted = (169, 186, 208)
    accent = (79, 157, 255)
    card = (20, 34, 57)
    border = (52, 70, 96)
    screenWidth, screenHeight = displaySurface.get_size()
    panelRect = pygame.Rect(0, 0, 600, 400)
    panelRect.center = (screenWidth // 2, screenHeight // 2)
    inputRect = pygame.Rect(panelRect.x + 72, panelRect.y + 156, 456, 62)
    startRect = pygame.Rect(panelRect.x + 155, panelRect.y + 268, 290, 56)
    backRect = pygame.Rect(panelRect.x + 18, panelRect.y + 18, 90, 38)
    subtitleText = (
        f"200 vehicles are preloaded per minute (up to {maxDurationSeconds} seconds)."
        if maxDurationSeconds is not None
        else "How many simulated seconds should this run?"
    )

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return None
                if event.key == pygame.K_BACKSPACE:
                    durationText = durationText[:-1]
                    errorMessage = ""
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    duration = parseRunDuration(durationText)
                    if duration is not None and (
                        maxDurationSeconds is None or duration <= maxDurationSeconds
                    ):
                        return duration
                    errorMessage = durationErrorMessage(maxDurationSeconds)
                elif event.unicode in "0123456789" and len(durationText) < 8:
                    durationText += event.unicode
                    errorMessage = ""
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if startRect.collidepoint(event.pos):
                    duration = parseRunDuration(durationText)
                    if duration is not None and (
                        maxDurationSeconds is None or duration <= maxDurationSeconds
                    ):
                        return duration
                    errorMessage = durationErrorMessage(maxDurationSeconds)
                elif backRect.collidepoint(event.pos):
                    return None

        displaySurface.fill(backgroundColor)
        pygame.draw.rect(displaySurface, (8, 15, 28), panelRect.move(0, 7), border_radius=18)
        pygame.draw.rect(displaySurface, card, panelRect, border_radius=18)
        backColor = (29, 92, 199) if backRect.collidepoint(pygame.mouse.get_pos()) else (38, 56, 83)
        backTextColor = (255, 255, 255)
        pygame.draw.rect(displaySurface, backColor, backRect, border_radius=9)
        backText = renderUiText("Back", 15, backTextColor, True)
        displaySurface.blit(backText, backText.get_rect(center=backRect.center))
        title = renderUiText(titleText, 26 if len(titleText) > 24 else 30, ink, True)
        displaySurface.blit(title, title.get_rect(center=(panelRect.centerx, panelRect.y + 68)))
        subtitle = renderUiText(subtitleText, 15 if maxDurationSeconds is not None else 17, muted)
        displaySurface.blit(subtitle, subtitle.get_rect(center=(panelRect.centerx, panelRect.y + 111)))
        pygame.draw.rect(displaySurface, (13, 22, 38), inputRect, border_radius=10)
        pygame.draw.rect(displaySurface, border, inputRect, width=2, border_radius=10)
        shownText = durationText if durationText else "Enter seconds"
        inputColor = ink if durationText else muted
        inputSurface = renderUiText(shownText, 21, inputColor)
        displaySurface.blit(inputSurface, inputSurface.get_rect(center=inputRect.center))

        buttonColor = (29, 92, 199) if startRect.collidepoint(pygame.mouse.get_pos()) else accent
        pygame.draw.rect(displaySurface, buttonColor, startRect, border_radius=11)
        startLabel = renderUiText("Start simulation", 18, (255, 255, 255), True)
        displaySurface.blit(startLabel, startLabel.get_rect(center=startRect.center))
        if errorMessage:
            errorSurface = renderUiText(errorMessage, 14, (190, 55, 65))
            displaySurface.blit(
                errorSurface,
                errorSurface.get_rect(center=(panelRect.centerx, panelRect.bottom - 23)),
            )
        drawBrandWatermark(displaySurface)
        pygame.display.flip()
        clock.tick(60)


def runComparisonSetup():
    displaySurface = pygame.display.get_surface()
    clock = pygame.time.Clock()
    durationText = ""
    errorMessage = ""
    showStatistics = False
    showBarValues = True
    screenWidth, screenHeight = displaySurface.get_size()
    panelRect = pygame.Rect(0, 0, 1000, 640)
    panelRect.center = (screenWidth // 2, screenHeight // 2)
    inputRect = pygame.Rect(panelRect.centerx - 230, panelRect.y + 355, 460, 58)
    checkboxRect = pygame.Rect(panelRect.centerx - 200, panelRect.y + 480, 24, 24)
    checkboxLabelRect = pygame.Rect(checkboxRect.right + 12, checkboxRect.y - 2, 420, 28)
    barValuesCheckboxRect = pygame.Rect(panelRect.centerx - 200, panelRect.y + 520, 24, 24)
    barValuesLabelRect = pygame.Rect(barValuesCheckboxRect.right + 12, barValuesCheckboxRect.y - 2, 420, 28)
    startRect = pygame.Rect(panelRect.centerx - 190, panelRect.bottom - 72, 180, 48)
    backRect = pygame.Rect(panelRect.centerx + 10, panelRect.bottom - 72, 180, 48)
    models = (
        ("C-Fixed Signal", "Fixed-cycle signal control"),
        ("Deep Q-Learning", "Trained reinforcement learning"),
        ("Webster Model", "Adaptive Webster timing"),
    )
    backgroundColor = (13, 22, 38)
    panelColor = (20, 34, 57)
    inkColor = (250, 252, 255)
    mutedColor = (169, 186, 208)
    accentColor = (79, 157, 255)
    borderColor = (52, 70, 96)

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return None
                if event.key == pygame.K_BACKSPACE:
                    durationText = durationText[:-1]
                    errorMessage = ""
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    duration = parseRunDuration(durationText)
                    if duration is not None:
                        return duration, showStatistics, showBarValues
                    errorMessage = durationErrorMessage(None)
                elif event.unicode in "0123456789" and len(durationText) < 8:
                    durationText += event.unicode
                    errorMessage = ""
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if checkboxRect.collidepoint(event.pos) or checkboxLabelRect.collidepoint(event.pos):
                    showStatistics = not showStatistics
                elif barValuesCheckboxRect.collidepoint(event.pos) or barValuesLabelRect.collidepoint(event.pos):
                    showBarValues = not showBarValues
                elif startRect.collidepoint(event.pos):
                    duration = parseRunDuration(durationText)
                    if duration is not None:
                        return duration, showStatistics, showBarValues
                    errorMessage = durationErrorMessage(None)
                elif backRect.collidepoint(event.pos):
                    return None

        mousePosition = pygame.mouse.get_pos()
        displaySurface.fill(backgroundColor)
        pygame.draw.rect(displaySurface, (8, 15, 28), panelRect.move(0, 7), border_radius=18)
        pygame.draw.rect(displaySurface, panelColor, panelRect, border_radius=18)

        title = renderUiText("Compare all models", 32, inkColor, True)
        displaySurface.blit(title, title.get_rect(center=(panelRect.centerx, panelRect.y + 54)))
        subtitle = renderUiText(
            "Run each model once at Low, Medium, and High; duration applies to each run.",
            16,
            mutedColor,
        )
        displaySurface.blit(subtitle, subtitle.get_rect(center=(panelRect.centerx, panelRect.y + 91)))

        cardWidth = 280
        cardGap = 30
        cardsWidth = len(models) * cardWidth + (len(models) - 1) * cardGap
        cardX = panelRect.centerx - cardsWidth // 2
        cardY = panelRect.y + 125
        for index, (modelName, modelDescription) in enumerate(models):
            modelRect = pygame.Rect(
                cardX + index * (cardWidth + cardGap),
                cardY,
                cardWidth,
                105,
            )
            pygame.draw.rect(displaySurface, (13, 22, 38), modelRect, border_radius=12)
            pygame.draw.rect(displaySurface, borderColor, modelRect, width=1, border_radius=12)
            nameText = renderUiText(modelName, 19, inkColor, True)
            descriptionText = renderUiText(modelDescription, 13, mutedColor)
            displaySurface.blit(nameText, nameText.get_rect(center=(modelRect.centerx, modelRect.y + 39)))
            displaySurface.blit(
                descriptionText,
                descriptionText.get_rect(center=(modelRect.centerx, modelRect.y + 70)),
            )

        durationLabel = renderUiText("Simulation duration (seconds)", 16, inkColor, True)
        displaySurface.blit(
            durationLabel,
            durationLabel.get_rect(center=(inputRect.centerx, inputRect.y - 24)),
        )
        pygame.draw.rect(displaySurface, (13, 22, 38), inputRect, border_radius=10)
        pygame.draw.rect(displaySurface, borderColor, inputRect, width=2, border_radius=10)
        inputLabel = durationText if durationText else "Enter seconds"
        inputColor = inkColor if durationText else mutedColor
        inputSurface = renderUiText(inputLabel, 20, inputColor)
        displaySurface.blit(inputSurface, inputSurface.get_rect(center=inputRect.center))

        pygame.draw.rect(
            displaySurface,
            accentColor if showStatistics else borderColor,
            checkboxRect,
            width=2,
            border_radius=4,
        )
        if showStatistics:
            pygame.draw.lines(
                displaySurface,
                accentColor,
                False,
                (
                    (checkboxRect.x + 5, checkboxRect.y + 12),
                    (checkboxRect.x + 10, checkboxRect.y + 17),
                    (checkboxRect.x + 19, checkboxRect.y + 6),
                ),
                3,
            )
        checkboxTextColor = inkColor if checkboxRect.collidepoint(mousePosition) else mutedColor
        checkboxText = renderUiText("Show detailed statistics below the graph", 15, checkboxTextColor)
        displaySurface.blit(checkboxText, (checkboxLabelRect.x, checkboxLabelRect.y + 4))

        pygame.draw.rect(
            displaySurface,
            accentColor if showBarValues else borderColor,
            barValuesCheckboxRect,
            width=2,
            border_radius=4,
        )
        if showBarValues:
            pygame.draw.lines(
                displaySurface,
                accentColor,
                False,
                (
                    (barValuesCheckboxRect.x + 5, barValuesCheckboxRect.y + 12),
                    (barValuesCheckboxRect.x + 10, barValuesCheckboxRect.y + 17),
                    (barValuesCheckboxRect.x + 19, barValuesCheckboxRect.y + 6),
                ),
                3,
            )
        barValuesTextColor = inkColor if barValuesLabelRect.collidepoint(mousePosition) else mutedColor
        barValuesText = renderUiText("Show numbers above graph columns", 15, barValuesTextColor)
        displaySurface.blit(barValuesText, (barValuesLabelRect.x, barValuesLabelRect.y + 4))

        startColor = (29, 92, 199) if startRect.collidepoint(mousePosition) else accentColor
        backColor = (38, 56, 83) if backRect.collidepoint(mousePosition) else (31, 45, 68)
        pygame.draw.rect(displaySurface, startColor, startRect, border_radius=10)
        pygame.draw.rect(displaySurface, backColor, backRect, border_radius=10)
        startText = renderUiText("Run comparison", 15, (255, 255, 255), True)
        backText = renderUiText("Back", 15, inkColor, True)
        displaySurface.blit(startText, startText.get_rect(center=startRect.center))
        displaySurface.blit(backText, backText.get_rect(center=backRect.center))

        if errorMessage:
            errorSurface = renderUiText(errorMessage, 14, (255, 125, 135))
            displaySurface.blit(
                errorSurface,
                errorSurface.get_rect(center=(panelRect.centerx, inputRect.bottom + 27)),
            )
        drawBrandWatermark(displaySurface)
        pygame.display.flip()
        clock.tick(60)


def showComparisonGraph(graphPath, results, showStatistics):
    displaySurface = pygame.display.get_surface()
    clock = pygame.time.Clock()
    screenWidth, screenHeight = displaySurface.get_size()
    graphImage = pygame.image.load(str(graphPath)).convert()
    graphRect = graphImage.get_rect(center=(screenWidth // 2, 285))
    backRect = pygame.Rect(screenWidth // 2 - 100, screenHeight - 54, 200, 40)
    models = (
        ("fixed_cycle", "C-Fixed Signal"),
        ("dqn", "Deep Q-Learning"),
        ("webster", "Webster Model"),
    )
    statisticsMetrics = (
        ("avg_queue", "Avg queue"),
        ("avg_wait", "Avg wait"),
        ("max_queue", "Max queue"),
        ("throughput", "Throughput"),
    )
    scenarioResults = tuple(results.values())

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return
            if (
                event.type == pygame.MOUSEBUTTONDOWN
                and event.button == 1
                and backRect.collidepoint(event.pos)
            ):
                return

        displaySurface.fill((13, 22, 38))
        displaySurface.blit(graphImage, graphRect)
        if showStatistics:
            columnXs = (540, 720, 880, 1050, 1230)
            displaySurface.blit(
                renderUiText("Model", 13, (169, 186, 208), True),
                (columnXs[0], 540),
            )
            for columnX, (_, metricLabel) in zip(columnXs[1:], statisticsMetrics):
                header = renderUiText(metricLabel, 13, (169, 186, 208), True)
                displaySurface.blit(header, header.get_rect(center=(columnX, 540)))

            for row, (modelKey, modelLabel) in enumerate(models):
                rowY = 572 + row * 28
                modelText = renderUiText(modelLabel, 14, (250, 252, 255), True)
                displaySurface.blit(modelText, (columnXs[0], rowY))
                for columnX, (metricKey, _) in zip(columnXs[1:], statisticsMetrics):
                    values = [
                        value
                        for scenario in scenarioResults
                        for value in scenario[modelKey][metricKey]
                    ]
                    average = sum(values) / len(values)
                    valueText = renderUiText(f"{average:.2f}", 14, (79, 157, 255), True)
                    displaySurface.blit(valueText, valueText.get_rect(center=(columnX, rowY + 9)))

        pygame.draw.rect(
            displaySurface,
            (79, 157, 255) if backRect.collidepoint(pygame.mouse.get_pos()) else (38, 56, 83),
            backRect,
            border_radius=9,
        )
        backText = renderUiText("Back to model selection", 14, (255, 255, 255), True)
        displaySurface.blit(backText, backText.get_rect(center=backRect.center))
        drawBrandWatermark(displaySurface)
        pygame.display.flip()
        clock.tick(60)


def durationErrorMessage(maxDurationSeconds):
    if maxDurationSeconds is not None:
        return f"Enter a whole number from 1 to {maxDurationSeconds} seconds."
    return "Enter a whole number of seconds greater than zero."

def showModelNotReady(modelName, scenarioName, runDurationSeconds):
    displaySurface = pygame.display.get_surface()
    clock = pygame.time.Clock()
    backgroundColor = (13, 22, 38)
    panelColor = (20, 34, 57)
    mutedColor = (169, 186, 208)
    valueColor = (250, 252, 255)
    accentColor = (79, 157, 255)
    panelRect = pygame.Rect(0, 0, 620, 350)
    panelRect.center = displaySurface.get_rect().center
    buttonRect = pygame.Rect(0, 0, 260, 54)
    buttonRect.center = (panelRect.centerx, panelRect.bottom - 64)
    pygame.display.set_caption(f"{modelName} - Yet to be developed")

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return
            if (
                event.type == pygame.MOUSEBUTTONDOWN
                and event.button == 1
                and buttonRect.collidepoint(event.pos)
            ):
                return

        displaySurface.fill(backgroundColor)
        pygame.draw.rect(displaySurface, (8, 15, 28), panelRect.move(0, 7), border_radius=18)
        pygame.draw.rect(displaySurface, panelColor, panelRect, border_radius=18)
        title = renderUiText("Yet to be developed", 32, valueColor, True)
        displaySurface.blit(title, title.get_rect(center=(panelRect.centerx, panelRect.y + 72)))
        modelText = renderUiText(modelName, 22, (79, 157, 255), True)
        displaySurface.blit(modelText, modelText.get_rect(center=(panelRect.centerx, panelRect.y + 132)))
        details = (
            f"{scenarioName.title()} traffic  |  Requested duration: "
            f"{runDurationSeconds} seconds"
        )
        detailText = renderUiText(details, 16, mutedColor)
        displaySurface.blit(detailText, detailText.get_rect(center=(panelRect.centerx, panelRect.y + 180)))
        buttonColor = (
            (29, 92, 199)
            if buttonRect.collidepoint(pygame.mouse.get_pos())
            else accentColor
        )
        pygame.draw.rect(displaySurface, buttonColor, buttonRect, border_radius=11)
        buttonText = renderUiText("Back to model selection", 16, (255, 255, 255), True)
        displaySurface.blit(buttonText, buttonText.get_rect(center=buttonRect.center))
        drawBrandWatermark(displaySurface)
        pygame.display.flip()
        clock.tick(60)

def runLauncher(trafficScenarios):
    displaySurface = pygame.display.set_mode(
        (1400, 800),
        pygame.FULLSCREEN,
    )
    pygame.display.set_caption("Adaptive Traffic Management System")
    offsetX = (displaySurface.get_width() - 1100) // 2
    offsetY = (displaySurface.get_height() - 760) // 2
    screen = displaySurface.subsurface(
        pygame.Rect(offsetX, offsetY, 1100, 760)
    )
    clock = pygame.time.Clock()

    background = (13, 22, 38)
    ink = (250, 252, 255)
    muted = (169, 186, 208)
    accent = (79, 157, 255)
    card = (20, 34, 57)
    border = (52, 70, 96)
    softBlue = (30, 48, 75)
    options = [
        "C-Fixed Signal",
        "Deep Q-Learning",
        "Webster Model",
        "Compare all models",
    ]
    font = pygame.font.SysFont("arial", 18)
    smallFont = pygame.font.SysFont("arial", 15)
    titleFont = pygame.font.SysFont("arial", 35, bold=True)
    headingFont = pygame.font.SysFont("arial", 25, bold=True)
    statusFont = pygame.font.SysFont("arial", 11, bold=True)
    dropdownRect = pygame.Rect(490, 350, 450, 56)
    dropdownOpen = False
    noticeOpen = False
    scenarioSelectionOpen = False
    selectedModel = None
    scenarioKeys = tuple(trafficScenarios)
    scenarioButtonRects = {
        scenarioKey: pygame.Rect(375, 342 + index * 58, 350, 48)
        for index, scenarioKey in enumerate(scenarioKeys)
    }
    scenarioBackRect = pygame.Rect(475, 532, 150, 38)

    def drawText(text, textFont, color, position, centered=False):
        rendered = textFont.render(text, True, color)
        rect = rendered.get_rect()
        if centered:
            rect.center = position
        else:
            rect.topleft = position
        screen.blit(rendered, rect)

    while True:
        mousePosition = pygame.mouse.get_pos()
        mousePosition = (mousePosition[0] - offsetX, mousePosition[1] - offsetY)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                if scenarioSelectionOpen:
                    scenarioSelectionOpen = False
                elif noticeOpen:
                    noticeOpen = False
                elif dropdownOpen:
                    dropdownOpen = False
                else:
                    pygame.quit()
                    sys.exit()
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                eventPosition = (event.pos[0] - offsetX, event.pos[1] - offsetY)
                if scenarioSelectionOpen:
                    for scenarioKey, buttonRect in scenarioButtonRects.items():
                        if buttonRect.collidepoint(eventPosition):
                            scenarioSelectionOpen = False
                            return selectedModel, scenarioKey
                    if scenarioBackRect.collidepoint(eventPosition):
                        scenarioSelectionOpen = False
                elif noticeOpen:
                    noticeOpen = False
                elif dropdownOpen:
                    optionRect = pygame.Rect(dropdownRect.x, dropdownRect.bottom + 7, dropdownRect.width, 43)
                    selectedOption = None
                    for index, option in enumerate(options):
                        row = optionRect.move(0, index * 46)
                        if row.collidepoint(eventPosition):
                            selectedOption = option
                            break
                    dropdownOpen = False
                    if selectedOption is not None:
                        selectedModel = selectedOption
                        if selectedModel == "Compare all models":
                            return selectedModel, None
                        scenarioSelectionOpen = True
                elif dropdownRect.collidepoint(eventPosition):
                    dropdownOpen = True

        displaySurface.fill(background)
        screen.fill(background)

        sidebarRect = pygame.Rect(0, 18, 410, 700)
        pygame.draw.rect(screen, (8, 15, 28), sidebarRect.move(5, 6), border_radius=18)
        pygame.draw.rect(screen, (20, 34, 57), sidebarRect, border_radius=16)
        screen.set_clip(sidebarRect)
        pygame.draw.circle(screen, (31, 53, 86), (360, 73), 132)
        pygame.draw.circle(screen, (25, 45, 75), (30, 690), 152)
        pygame.draw.rect(screen, accent, (45, 39, 40, 40), border_radius=11)
        pygame.draw.circle(screen, (255, 255, 255), (65, 59), 10, width=3)
        pygame.draw.circle(screen, (255, 255, 255), (65, 59), 3)
        drawText("TRAFFIC LAB", smallFont, (213, 226, 246), (98, 50))

        heroRect = pygame.Rect(22, 118, 366, 157)
        pygame.draw.rect(screen, (29, 49, 78), heroRect, border_radius=17)
        pygame.draw.rect(screen, (52, 70, 96), heroRect, width=1, border_radius=17)
        drawText("Smarter signals,", titleFont, (255, 255, 255), (46, 139))
        drawText("smoother streets.", titleFont, (255, 255, 255), (46, 179))
        drawText("Explore strategies for managing", smallFont, (210, 221, 237), (48, 226))
        drawText("traffic at a busy intersection.", smallFont, (210, 221, 237), (48, 248))

        road = pygame.Rect(40, 298, 330, 242)
        pygame.draw.rect(screen, (62, 75, 91), road, border_radius=17)
        pygame.draw.rect(screen, (75, 88, 104), (154, 298, 102, 242))
        pygame.draw.rect(screen, (75, 88, 104), (40, 368, 330, 102))
        for y in (361, 477):
            pygame.draw.line(screen, (223, 229, 234), (52, y), (148, y), 3)
            pygame.draw.line(screen, (223, 229, 234), (262, y), (358, y), 3)
        for x in (148, 262):
            pygame.draw.line(screen, (223, 229, 234), (x, 309), (x, 358), 3)
            pygame.draw.line(screen, (223, 229, 234), (x, 480), (x, 529), 3)
        for stripe in range(6):
            stripeY = 346 + stripe * 5
            pygame.draw.line(screen, (245, 247, 248), (156, stripeY), (254, stripeY), 2)
            stripeX = 143 + stripe * 5
            pygame.draw.line(screen, (245, 247, 248), (stripeX, 370), (stripeX, 468), 2)
        pygame.draw.line(screen, (246, 202, 91), (205, 302), (205, 341), 3)
        pygame.draw.line(screen, (246, 202, 91), (205, 496), (205, 536), 3)
        pygame.draw.line(screen, (246, 202, 91), (44, 420), (133, 420), 3)
        pygame.draw.line(screen, (246, 202, 91), (277, 420), (366, 420), 3)
        for x, y, color in (
            (100, 386, (66, 197, 150)),
            (286, 432, (241, 174, 77)),
            (225, 344, (79, 155, 244)),
        ):
            pygame.draw.rect(screen, color, (x, y, 34, 16), border_radius=6)

        signalPanel = pygame.Rect(62, 554, 74, 103)
        pygame.draw.rect(screen, (38, 56, 83), signalPanel, border_radius=14)
        pygame.draw.rect(screen, (52, 70, 96), signalPanel, width=1, border_radius=14)
        for y, color in ((575, (244, 92, 100)), (605, (249, 194, 76)), (635, (66, 202, 147))):
            pygame.draw.circle(screen, color, (99, y), 8)
        drawText("Live intersection view", smallFont, (250, 252, 255), (154, 573))
        drawText("Choose a model to get started", smallFont, (169, 186, 208), (154, 599))
        drawText("SOFTWARE DEVELOPED BY SJEC STUDENTS", statusFont, (169, 186, 208), (46, 681))
        screen.set_clip(None)

        drawText("MODEL SELECTION", statusFont, accent, (450, 78))
        drawText("Choose your strategy", titleFont, ink, (450, 104))
        drawText("Select a signal-control model for your simulation.", smallFont, muted, (452, 151))

        panelRect = pygame.Rect(440, 195, 540, 475)
        pygame.draw.rect(screen, (8, 15, 28), panelRect.move(0, 7), border_radius=16)
        pygame.draw.rect(screen, card, panelRect, border_radius=16)
        drawText("Select a model", headingFont, ink, (480, 230))
        drawText("Choose a traffic level after selecting a model.", smallFont, muted, (480, 266))

        pygame.draw.rect(screen, (13, 22, 38), dropdownRect, border_radius=12)
        pygame.draw.rect(screen, accent if dropdownOpen else border, dropdownRect, width=2, border_radius=12)
        drawText(selectedModel or "Choose a model", font, ink, (510, 369))
        chevronY = 378 if dropdownOpen else 374
        pygame.draw.lines(
            screen,
            muted,
            False,
            ((910, chevronY), (916, chevronY + 6), (922, chevronY)),
            2,
        )

        if dropdownOpen:
            optionRect = pygame.Rect(dropdownRect.x, dropdownRect.bottom + 7, dropdownRect.width, 43)
            for index, option in enumerate(options):
                row = optionRect.move(0, index * 46)
                hovered = row.collidepoint(mousePosition)
                pygame.draw.rect(screen, softBlue if hovered else card, row, border_radius=9)
                pygame.draw.rect(screen, border, row, width=1, border_radius=8)
                drawText(option, font, ink, (row.x + 18, row.y + 10))
                status = "COMPARE" if option == "Compare all models" else "READY"
                statusColor = accent if option == "Compare all models" else (24, 137, 93)
                drawText(status, statusFont, statusColor, (row.right - 116, row.y + 15))

        if noticeOpen:
            overlay = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
            overlay.fill((18, 30, 48, 105))
            screen.blit(overlay, (0, 0))
            noticeRect = pygame.Rect(350, 285, 400, 190)
            pygame.draw.rect(screen, card, noticeRect, border_radius=16)
            drawText("Yet to be developed", headingFont, ink, noticeRect.center, centered=True)
            drawText("Got it", smallFont, accent, (noticeRect.centerx, noticeRect.bottom - 34), centered=True)

        if scenarioSelectionOpen:
            overlay = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
            overlay.fill((18, 30, 48, 145))
            screen.blit(overlay, (0, 0))
            scenarioPanel = pygame.Rect(335, 232, 430, 370)
            pygame.draw.rect(screen, card, scenarioPanel, border_radius=18)
            drawText("Choose traffic intensity", headingFont, ink, (scenarioPanel.centerx, 270), centered=True)
            drawText("Select a level to continue.", smallFont, muted, (scenarioPanel.centerx, 305), centered=True)
            for scenarioKey, buttonRect in scenarioButtonRects.items():
                hovered = buttonRect.collidepoint(mousePosition)
                pygame.draw.rect(
                    screen,
                    softBlue if hovered else card,
                    buttonRect,
                    border_radius=10,
                )
                pygame.draw.rect(screen, border, buttonRect, width=1, border_radius=10)
                drawText(
                    trafficScenarios[scenarioKey]["label"],
                    font,
                    ink,
                    buttonRect.center,
                    centered=True,
                )
            pygame.draw.rect(screen, (38, 56, 83), scenarioBackRect, border_radius=9)
            drawText("Back", smallFont, ink, scenarioBackRect.center, centered=True)

        drawBrandWatermark(screen)
        pygame.display.flip()
        clock.tick(60)