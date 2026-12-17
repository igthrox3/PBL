import random
import pygame
import sys
import json
import math
from pathlib import Path

from models.live_audit import buildReportPaths, saveLiveSimulationTextAndCsv
from screens.screens import (
    drawFinalStats, drawLiveStats, drawSpeedControl, speedSliderTrack,
    updateSpeedFromMouse,
)

# Default values of signal timers
defaultGreen = {0:30, 1:30, 2:30, 3:30}
defaultRed = 105
defaultYellow = 5

signals = []
noOfSignals = 4
currentGreen = 0   # Indicates which signal is green currently
nextGreen = (currentGreen+1)%noOfSignals    # Indicates which signal will turn green next
currentYellow = 0   # Indicates whether yellow signal is on or off 

speeds = {'car':2.25, 'bus':1.8, 'truck':1.8, 'bike':2.5}  # average speeds of vehicles

# Coordinates of vehicles' start
x = {'right':[0,0,0], 'down':[755,727,697], 'left':[1400,1400,1400], 'up':[602,627,657]}    
y = {'right':[348,370,398], 'down':[0,0,0], 'left':[498,466,436], 'up':[800,800,800]}

vehicles = {'right': {0:[], 1:[], 2:[], 'crossed':0}, 'down': {0:[], 1:[], 2:[], 'crossed':0}, 'left': {0:[], 1:[], 2:[], 'crossed':0}, 'up': {0:[], 1:[], 2:[], 'crossed':0}}
vehicleTypes = {0:'car', 1:'bus', 2:'truck', 3:'bike'}
directionNumbers = {0:'right', 1:'down', 2:'left', 3:'up'}

# Coordinates of signal image, timer, and vehicle count
signalCoods = [(530,230),(810,230),(810,570),(530,570)]
signalTimerCoods = [(530,210),(810,210),(810,550),(530,550)]

# Coordinates of stop lines
stopLines = {'right': 590, 'down': 330, 'left': 800, 'up': 535}
defaultStop = {'right': 580, 'down': 320, 'left': 810, 'up': 545}

# Gap between vehicles
stoppingGap = 25    # stopping gap
movingGap = 25   # moving gap

# set allowed vehicle types here
allowedVehicleTypes = {'car': True, 'bus': True, 'truck': True, 'bike': True}
allowedVehicleTypesList = []
vehiclesTurned = {'right': {1:[], 2:[]}, 'down': {1:[], 2:[]}, 'left': {1:[], 2:[]}, 'up': {1:[], 2:[]}}
vehiclesNotTurned = {'right': {1:[], 2:[]}, 'down': {1:[], 2:[]}, 'left': {1:[], 2:[]}, 'up': {1:[], 2:[]}}
rotationAngle = 3
simulationSpeedMultiplier = 1
BASE_ROTATION_ANGLE = rotationAngle
mid = {'right': {'x':705, 'y':445}, 'down': {'x':695, 'y':450}, 'left': {'x':695, 'y':425}, 'up': {'x':695, 'y':400}}
# set random or default green signal time here 
randomGreenSignalTimer = False
# set random green signal time range here 
randomGreenSignalTimerRange = [10,20]

timeElapsed = 0
simulationTime = 300
timeElapsedCoods = (1100,50)
vehicleCountTexts = ["0", "0", "0", "0"]
vehicleCountCoods = [(480,210),(880,210),(880,550),(480,550)]
vehicleImageCache = {}

pygame.init()
simulation = pygame.sprite.Group()
assetsDirectory = Path(__file__).resolve().parent.parent / "images"
trafficScenariosPath = Path(__file__).resolve().parent.parent / "json" / "traffic_scenarios.json"
arrivalDirections = ("right", "down", "left", "up")


def loadTrafficScenarios():
    with trafficScenariosPath.open(encoding="utf-8") as scenarioFile:
        scenarios = json.load(scenarioFile)

    requiredScenarios = {"low", "medium", "high"}
    if not isinstance(scenarios, dict) or set(scenarios) != requiredScenarios:
        raise ValueError(
            f"{trafficScenariosPath} must define exactly low, medium, and high scenarios"
        )

    for scenarioName, scenario in scenarios.items():
        if not isinstance(scenario, dict) or not isinstance(scenario.get("arrivals_per_second"), dict):
            raise ValueError(
                f"Scenario '{scenarioName}' must contain an arrivals_per_second object"
            )
        rates = scenario["arrivals_per_second"]
        if set(rates) != set(arrivalDirections):
            raise ValueError(
                f"Scenario '{scenarioName}' must define rates for: "
                + ", ".join(arrivalDirections)
            )
        for direction, rate in rates.items():
            if (
                isinstance(rate, bool)
                or not isinstance(rate, (int, float))
                or not math.isfinite(rate)
                or rate < 0
            ):
                raise ValueError(
                    f"Scenario '{scenarioName}' has an invalid arrival rate for '{direction}'"
                )
        if not isinstance(scenario.get("label"), str) or not scenario["label"]:
            raise ValueError(f"Scenario '{scenarioName}' must have a non-empty label")
    return scenarios

def poissonCount(rate):
    if rate == 0:
        return 0

    threshold = math.exp(-rate)
    product = 1.0
    count = 0
    while product > threshold:
        count += 1
        product *= random.random()
    return count - 1

def loadVehicleImage(direction, vehicleClass):
    imageKey = (direction, vehicleClass)
    if imageKey not in vehicleImageCache:
        imagePath = assetsDirectory / direction / (vehicleClass + ".png")
        vehicleImageCache[imageKey] = pygame.image.load(str(imagePath))
    return vehicleImageCache[imageKey]

class TrafficSignal:
    def __init__(self, red, yellow, green):
        self.red = red
        self.yellow = yellow
        self.green = green
        self.signalText = ""

class Vehicle(pygame.sprite.Sprite):
    def __init__(self, lane, vehicleClass, direction_number, direction, will_turn):
        pygame.sprite.Sprite.__init__(self)
        self.lane = lane
        self.vehicleClass = vehicleClass
        self.speed = speeds[vehicleClass]
        self.direction_number = direction_number
        self.direction = direction
        self.x = x[direction][lane]
        self.y = y[direction][lane]
        self.crossed = 0
        self.isWaiting = False
        self.waitingTimeSeconds = 0
        self.waitingStatsRecorded = False
        self.willTurn = will_turn
        self.turned = 0
        self.rotateAngle = 0
        vehicles[direction][lane].append(self)
        self.index = len(vehicles[direction][lane]) - 1
        self.crossedIndex = 0
        self.originalImage = loadVehicleImage(direction, vehicleClass)
        self.image = self.originalImage

        if(len(vehicles[direction][lane])>1 and vehicles[direction][lane][self.index-1].crossed==0):   
            if(direction=='right'):
                self.stop = vehicles[direction][lane][self.index-1].stop 
                - vehicles[direction][lane][self.index-1].image.get_rect().width 
                - stoppingGap         
            elif(direction=='left'):
                self.stop = vehicles[direction][lane][self.index-1].stop 
                + vehicles[direction][lane][self.index-1].image.get_rect().width 
                + stoppingGap
            elif(direction=='down'):
                self.stop = vehicles[direction][lane][self.index-1].stop 
                - vehicles[direction][lane][self.index-1].image.get_rect().height 
                - stoppingGap
            elif(direction=='up'):
                self.stop = vehicles[direction][lane][self.index-1].stop 
                + vehicles[direction][lane][self.index-1].image.get_rect().height 
                + stoppingGap
        else:
            self.stop = defaultStop[direction]
            
        # Set new starting and stopping coordinate
        if(direction=='right'):
            temp = self.image.get_rect().width + stoppingGap    
            x[direction][lane] -= temp
        elif(direction=='left'):
            temp = self.image.get_rect().width + stoppingGap
            x[direction][lane] += temp
        elif(direction=='down'):
            temp = self.image.get_rect().height + stoppingGap
            y[direction][lane] -= temp
        elif(direction=='up'):
            temp = self.image.get_rect().height + stoppingGap
            y[direction][lane] += temp
        simulation.add(self)

    def render(self, screen):
        screen.blit(self.image, (self.x, self.y))

    def move(self):
        steps = max(1, int(simulationSpeedMultiplier))
        blockedSteps = 0
        for _ in range(steps):
            prevX, prevY, prevAngle = self.x, self.y, self.rotateAngle
            self._moveAtNormalSpeed()
            if (
                not self.crossed
                and self.x == prevX
                and self.y == prevY
                and self.rotateAngle == prevAngle
            ):
                blockedSteps += 1
        self.isWaiting = not self.crossed and blockedSteps > (steps // 2)

    def _moveAtNormalSpeed(self):
        if(self.direction=='right'):
            if(self.crossed==0 and self.x+self.image.get_rect().width>stopLines[self.direction]):
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
                if(self.willTurn==0):
                    vehiclesNotTurned[self.direction][self.lane].append(self)
                    self.crossedIndex = len(vehiclesNotTurned[self.direction][self.lane]) - 1
            if(self.willTurn==1):
                if(self.lane == 1):
                    if(self.crossed==0 or self.x+self.image.get_rect().width<stopLines[self.direction]+40):
                        if((self.x+self.image.get_rect().width<=self.stop or (currentGreen==0 and currentYellow==0) or self.crossed==1) and (self.index==0 or self.x+self.image.get_rect().width<(vehicles[self.direction][self.lane][self.index-1].x - movingGap) or vehicles[self.direction][self.lane][self.index-1].turned==1)):               
                            self.x += self.speed
                    else:
                        if(self.turned==0):
                            self.rotateAngle = min(90, self.rotateAngle + rotationAngle)
                            self.image = pygame.transform.rotate(self.originalImage, self.rotateAngle)
                            self.x += 2.4
                            self.y -= 2.8
                            if(self.rotateAngle>=90):
                                self.turned = 1
                                vehiclesTurned[self.direction][self.lane].append(self)
                                self.crossedIndex = len(vehiclesTurned[self.direction][self.lane]) - 1
                        else:
                            if(self.crossedIndex==0 or (self.y>(vehiclesTurned[self.direction][self.lane][self.crossedIndex-1].y + vehiclesTurned[self.direction][self.lane][self.crossedIndex-1].image.get_rect().height + movingGap))):
                                self.y -= self.speed
                elif(self.lane == 2):
                    if(self.crossed==0 or self.x+self.image.get_rect().width<mid[self.direction]['x']):
                        if((self.x+self.image.get_rect().width<=self.stop or (currentGreen==0 and currentYellow==0) or self.crossed==1) and (self.index==0 or self.x+self.image.get_rect().width<(vehicles[self.direction][self.lane][self.index-1].x - movingGap) or vehicles[self.direction][self.lane][self.index-1].turned==1)):                 
                            self.x += self.speed
                    else:
                        if(self.turned==0):
                            self.rotateAngle = min(90, self.rotateAngle + rotationAngle)
                            self.image = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                            self.x += 2
                            self.y += 1.8
                            if(self.rotateAngle>=90):
                                self.turned = 1
                                vehiclesTurned[self.direction][self.lane].append(self)
                                self.crossedIndex = len(vehiclesTurned[self.direction][self.lane]) - 1
                        else:
                            if(self.crossedIndex==0 or ((self.y+self.image.get_rect().height)<(vehiclesTurned[self.direction][self.lane][self.crossedIndex-1].y - movingGap))):
                                self.y += self.speed
            else: 
                if(self.crossed == 0):
                    if((self.x+self.image.get_rect().width<=self.stop or (currentGreen==0 and currentYellow==0)) and (self.index==0 or self.x+self.image.get_rect().width<(vehicles[self.direction][self.lane][self.index-1].x - movingGap))):                
                        self.x += self.speed
                else:
                    if((self.crossedIndex==0) or (self.x+self.image.get_rect().width<(vehiclesNotTurned[self.direction][self.lane][self.crossedIndex-1].x - movingGap))):                 
                        self.x += self.speed
        elif(self.direction=='down'):
            if(self.crossed==0 and self.y+self.image.get_rect().height>stopLines[self.direction]):
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
                if(self.willTurn==0):
                    vehiclesNotTurned[self.direction][self.lane].append(self)
                    self.crossedIndex = len(vehiclesNotTurned[self.direction][self.lane]) - 1
            if(self.willTurn==1):
                if(self.lane == 1):
                    if(self.crossed==0 or self.y+self.image.get_rect().height<stopLines[self.direction]+50):
                        if((self.y+self.image.get_rect().height<=self.stop or (currentGreen==1 and currentYellow==0) or self.crossed==1) and (self.index==0 or self.y+self.image.get_rect().height<(vehicles[self.direction][self.lane][self.index-1].y - movingGap) or vehicles[self.direction][self.lane][self.index-1].turned==1)):                
                            self.y += self.speed
                    else:   
                        if(self.turned==0):
                            self.rotateAngle = min(90, self.rotateAngle + rotationAngle)
                            self.image = pygame.transform.rotate(self.originalImage, self.rotateAngle)
                            self.x += 1.2
                            self.y += 1.8
                            if(self.rotateAngle>=90):
                                self.turned = 1
                                vehiclesTurned[self.direction][self.lane].append(self)
                                self.crossedIndex = len(vehiclesTurned[self.direction][self.lane]) - 1
                        else:
                            if(self.crossedIndex==0 or ((self.x + self.image.get_rect().width) < (vehiclesTurned[self.direction][self.lane][self.crossedIndex-1].x - movingGap))):
                                self.x += self.speed
                elif(self.lane == 2):
                    if(self.crossed==0 or self.y+self.image.get_rect().height<mid[self.direction]['y']):
                        if((self.y+self.image.get_rect().height<=self.stop or (currentGreen==1 and currentYellow==0) or self.crossed==1) and (self.index==0 or self.y+self.image.get_rect().height<(vehicles[self.direction][self.lane][self.index-1].y - movingGap) or vehicles[self.direction][self.lane][self.index-1].turned==1)):                
                            self.y += self.speed
                    else:   
                        if(self.turned==0):
                            self.rotateAngle = min(90, self.rotateAngle + rotationAngle)
                            self.image = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                            self.x -= 2.5
                            self.y += 2
                            if(self.rotateAngle>=90):
                                self.turned = 1
                                vehiclesTurned[self.direction][self.lane].append(self)
                                self.crossedIndex = len(vehiclesTurned[self.direction][self.lane]) - 1
                        else:
                            if(self.crossedIndex==0 or (self.x>(vehiclesTurned[self.direction][self.lane][self.crossedIndex-1].x + vehiclesTurned[self.direction][self.lane][self.crossedIndex-1].image.get_rect().width + movingGap))): 
                                self.x -= self.speed
            else: 
                if(self.crossed == 0):
                    if((self.y+self.image.get_rect().height<=self.stop or (currentGreen==1 and currentYellow==0)) and (self.index==0 or self.y+self.image.get_rect().height<(vehicles[self.direction][self.lane][self.index-1].y - movingGap))):                
                        self.y += self.speed
                else:
                    if((self.crossedIndex==0) or (self.y+self.image.get_rect().height<(vehiclesNotTurned[self.direction][self.lane][self.crossedIndex-1].y - movingGap))):                
                        self.y += self.speed
        elif(self.direction=='left'):
            if(self.crossed==0 and self.x<stopLines[self.direction]):
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
                if(self.willTurn==0):
                    vehiclesNotTurned[self.direction][self.lane].append(self)
                    self.crossedIndex = len(vehiclesNotTurned[self.direction][self.lane]) - 1
            if(self.willTurn==1):
                if(self.lane == 1):
                    if(self.crossed==0 or self.x>stopLines[self.direction]-70):
                        if((self.x>=self.stop or (currentGreen==2 and currentYellow==0) or self.crossed==1) and (self.index==0 or self.x>(vehicles[self.direction][self.lane][self.index-1].x + vehicles[self.direction][self.lane][self.index-1].image.get_rect().width + movingGap) or vehicles[self.direction][self.lane][self.index-1].turned==1)):                
                            self.x -= self.speed
                    else: 
                        if(self.turned==0):
                            self.rotateAngle = min(90, self.rotateAngle + rotationAngle)
                            self.image = pygame.transform.rotate(self.originalImage, self.rotateAngle)
                            self.x -= 1
                            self.y += 1.2
                            if(self.rotateAngle>=90):
                                self.turned = 1
                                vehiclesTurned[self.direction][self.lane].append(self)
                                self.crossedIndex = len(vehiclesTurned[self.direction][self.lane]) - 1
                        else:
                            if(self.crossedIndex==0 or ((self.y + self.image.get_rect().height) <(vehiclesTurned[self.direction][self.lane][self.crossedIndex-1].y  -  movingGap))):
                                self.y += self.speed
                elif(self.lane == 2):
                    if(self.crossed==0 or self.x>mid[self.direction]['x']):
                        if((self.x>=self.stop or (currentGreen==2 and currentYellow==0) or self.crossed==1) and (self.index==0 or self.x>(vehicles[self.direction][self.lane][self.index-1].x + vehicles[self.direction][self.lane][self.index-1].image.get_rect().width + movingGap) or vehicles[self.direction][self.lane][self.index-1].turned==1)):                
                            self.x -= self.speed
                    else:
                        if(self.turned==0):
                            self.rotateAngle = min(90, self.rotateAngle + rotationAngle)
                            self.image = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                            self.x -= 1.8
                            self.y -= 2.5
                            if(self.rotateAngle>=90):
                                self.turned = 1
                                vehiclesTurned[self.direction][self.lane].append(self)
                                self.crossedIndex = len(vehiclesTurned[self.direction][self.lane]) - 1
                        else:
                            if(self.crossedIndex==0 or (self.y>(vehiclesTurned[self.direction][self.lane][self.crossedIndex-1].y + vehiclesTurned[self.direction][self.lane][self.crossedIndex-1].image.get_rect().height +  movingGap))):
                                self.y -= self.speed
            else: 
                if(self.crossed == 0):
                    if((self.x>=self.stop or (currentGreen==2 and currentYellow==0)) and (self.index==0 or self.x>(vehicles[self.direction][self.lane][self.index-1].x + vehicles[self.direction][self.lane][self.index-1].image.get_rect().width + movingGap))):                
                        self.x -= self.speed
                else:
                    if((self.crossedIndex==0) or (self.x>(vehiclesNotTurned[self.direction][self.lane][self.crossedIndex-1].x + vehiclesNotTurned[self.direction][self.lane][self.crossedIndex-1].image.get_rect().width + movingGap))):                
                        self.x -= self.speed
        elif(self.direction=='up'):
            if(self.crossed==0 and self.y<stopLines[self.direction]):
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
                if(self.willTurn==0):
                    vehiclesNotTurned[self.direction][self.lane].append(self)
                    self.crossedIndex = len(vehiclesNotTurned[self.direction][self.lane]) - 1
            if(self.willTurn==1):
                if(self.lane == 1):
                    if(self.crossed==0 or self.y>stopLines[self.direction]-60):
                        if((self.y>=self.stop or (currentGreen==3 and currentYellow==0) or self.crossed == 1) and (self.index==0 or self.y>(vehicles[self.direction][self.lane][self.index-1].y + vehicles[self.direction][self.lane][self.index-1].image.get_rect().height +  movingGap) or vehicles[self.direction][self.lane][self.index-1].turned==1)):
                            self.y -= self.speed
                    else:   
                        if(self.turned==0):
                            self.rotateAngle = min(90, self.rotateAngle + rotationAngle)
                            self.image = pygame.transform.rotate(self.originalImage, self.rotateAngle)
                            self.x -= 2
                            self.y -= 1.2
                            if(self.rotateAngle>=90):
                                self.turned = 1
                                vehiclesTurned[self.direction][self.lane].append(self)
                                self.crossedIndex = len(vehiclesTurned[self.direction][self.lane]) - 1
                        else:
                            if(self.crossedIndex==0 or (self.x>(vehiclesTurned[self.direction][self.lane][self.crossedIndex-1].x + vehiclesTurned[self.direction][self.lane][self.crossedIndex-1].image.get_rect().width + movingGap))):
                                self.x -= self.speed
                elif(self.lane == 2):
                    if(self.crossed==0 or self.y>mid[self.direction]['y']):
                        if((self.y>=self.stop or (currentGreen==3 and currentYellow==0) or self.crossed == 1) and (self.index==0 or self.y>(vehicles[self.direction][self.lane][self.index-1].y + vehicles[self.direction][self.lane][self.index-1].image.get_rect().height +  movingGap) or vehicles[self.direction][self.lane][self.index-1].turned==1)):
                            self.y -= self.speed
                    else:   
                        if(self.turned==0):
                            self.rotateAngle = min(90, self.rotateAngle + rotationAngle)
                            self.image = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                            self.x += 1
                            self.y -= 1
                            if(self.rotateAngle>=90):
                                self.turned = 1
                                vehiclesTurned[self.direction][self.lane].append(self)
                                self.crossedIndex = len(vehiclesTurned[self.direction][self.lane]) - 1
                        else:
                            if(self.crossedIndex==0 or (self.x<(vehiclesTurned[self.direction][self.lane][self.crossedIndex-1].x - vehiclesTurned[self.direction][self.lane][self.crossedIndex-1].image.get_rect().width - movingGap))):
                                self.x += self.speed
            else: 
                if(self.crossed == 0):
                    if((self.y>=self.stop or (currentGreen==3 and currentYellow==0)) and (self.index==0 or self.y>(vehicles[self.direction][self.lane][self.index-1].y + vehicles[self.direction][self.lane][self.index-1].image.get_rect().height + movingGap))):                
                        self.y -= self.speed
                else:
                    if((self.crossedIndex==0) or (self.y>(vehiclesNotTurned[self.direction][self.lane][self.crossedIndex-1].y + vehiclesNotTurned[self.direction][self.lane][self.crossedIndex-1].image.get_rect().height + movingGap))):                
                        self.y -= self.speed

def recalculateSignalRedTimes():
    cumulativeWait = 0
    for offset in range(noOfSignals):
        idx = (currentGreen + offset) % noOfSignals
        if offset == 0:
            signals[idx].red = 0
        else:
            signals[idx].red = cumulativeWait
        cumulativeWait += signals[idx].green + signals[idx].yellow

def initializeSignals(initialGreens=None, yellowSeconds=defaultYellow, isDynamicStep=False):
    minTime = randomGreenSignalTimerRange[0]
    maxTime = randomGreenSignalTimerRange[1]
    for i in range(noOfSignals):
        if isDynamicStep:
            greenTime = 0
        elif initialGreens is not None:
            greenTime = initialGreens[i]
        elif randomGreenSignalTimer:
            greenTime = random.randint(minTime, maxTime)
        else:
            greenTime = defaultGreen[i]
        signals.append(TrafficSignal(0, yellowSeconds, greenTime))
    if isDynamicStep:
        for i in range(noOfSignals):
            signals[i].red = 0 if i == currentGreen else 999
    else:
        recalculateSignalRedTimes()

def initialize():
    initializeSignals()

def printStatus():
    for i in range(0, 4):
        if(signals[i] != None):
            if(i==currentGreen):
                if(currentYellow==0):
                    print(" GREEN TS",i+1,"-> r:",signals[i].red," y:",signals[i].yellow," g:",signals[i].green)
                else:
                    print("YELLOW TS",i+1,"-> r:",signals[i].red," y:",signals[i].yellow," g:",signals[i].green)
            else:
                print("   RED TS",i+1,"-> r:",signals[i].red," y:",signals[i].yellow," g:",signals[i].green)
    print()

def getCurrentDirectionQueues():
    counts = {direction: 0 for direction in arrivalDirections}
    for vehicle in simulation:
        if isVehicleInQueue(vehicle):
            counts[vehicle.direction] += 1
    return counts

def getCurrentDirectionStats():
    queues = {direction: 0 for direction in arrivalDirections}
    waits = {direction: 0 for direction in arrivalDirections}
    for vehicle in simulation:
        if isVehicleInQueue(vehicle):
            queues[vehicle.direction] += 1
            if vehicle.waitingTimeSeconds > waits[vehicle.direction]:
                waits[vehicle.direction] = vehicle.waitingTimeSeconds
    return queues, waits

def advanceSignalCycle(signalController=None):
    global currentGreen, currentYellow, nextGreen
    isDynamicStep = bool(
        signalController is not None
        and getattr(signalController, "isDynamicStepController", False)
    )
    updateValues(isDynamicStep=isDynamicStep)

    if isDynamicStep:
        if currentYellow:
            signalController.onYellowSecond()
            if signals[currentGreen].yellow <= 0:
                currentYellow = 0
                signals[currentGreen].yellow = signalController.yellowSeconds
                signals[currentGreen].green = 0
                currentGreen = nextGreen
                nextGreen = (currentGreen + 1) % noOfSignals
                signalController.onPhaseChanged(currentGreen)
                for i in range(noOfSignals):
                    signals[i].red = 0 if i == currentGreen else 999
            return

        queueCounts, waitCounts = getCurrentDirectionStats()
        targetPhase = signalController.decideNextPhase(
            currentGreen,
            signals[currentGreen].green,
            queueCounts,
            waitCounts,
        )
        if targetPhase is not None:
            nextGreen = targetPhase
            currentYellow = 1
            signals[nextGreen].red = signals[currentGreen].yellow
            for lane in range(3):
                for vehicle in vehicles[directionNumbers[currentGreen]][lane]:
                    vehicle.stop = defaultStop[directionNumbers[currentGreen]]
        return

    if currentYellow:
        if signals[currentGreen].yellow <= 0:
            currentYellow = 0
            if signalController is not None:
                if nextGreen == 0:
                    updatedGreens = signalController.onCycleComplete(
                        getCurrentDirectionQueues()
                    )
                    for i in range(noOfSignals):
                        signals[i].green = updatedGreens[i]
                        signals[i].yellow = signalController.yellowSeconds
                else:
                    signals[currentGreen].green = signalController.currentGreens[currentGreen]
                    signals[currentGreen].yellow = signalController.yellowSeconds
            else:
                if randomGreenSignalTimer:
                    signals[currentGreen].green = random.randint(
                        randomGreenSignalTimerRange[0],
                        randomGreenSignalTimerRange[1],
                    )
                else:
                    signals[currentGreen].green = defaultGreen[currentGreen]
                signals[currentGreen].yellow = defaultYellow
            currentGreen = nextGreen
            nextGreen = (currentGreen + 1) % noOfSignals
            recalculateSignalRedTimes()
        return

    if signals[currentGreen].green <= 0:
        currentYellow = 1
        for lane in range(3):
            for vehicle in vehicles[directionNumbers[currentGreen]][lane]:
                vehicle.stop = defaultStop[directionNumbers[currentGreen]]

def updateValues(isDynamicStep=False):
    for i in range(0, noOfSignals):
        if(i==currentGreen):
            if(currentYellow==0):
                if isDynamicStep:
                    signals[i].green+=1
                else:
                    signals[i].green-=1
            else:
                signals[i].yellow-=1
        else:
            if isDynamicStep:
                if currentYellow == 1 and i == nextGreen:
                    signals[i].red-=1
                else:
                    signals[i].red = 999
            else:
                signals[i].red-=1

def spawnVehicle(direction, willTurn=None):
    vehicleTypeIndex = random.choice(allowedVehicleTypesList)
    laneNumber = random.randint(1, 2)
    if willTurn is None:
        willTurn = 1 if random.randint(0, 99) < 40 else 0
    directionNumber = next(
        index for index, name in directionNumbers.items() if name == direction
    )
    return Vehicle(
        laneNumber,
        vehicleTypes[vehicleTypeIndex],
        directionNumber,
        direction,
        willTurn,
    )

def spawnArrivals(arrivalRates):
    spawnedCount = 0
    arrivalsByLane = {
        direction: {1: 0, 2: 0} for direction in arrivalDirections
    }
    for direction in arrivalDirections:
        arrivals = poissonCount(arrivalRates[direction])
        for _ in range(arrivals):
            vehicle = spawnVehicle(direction)
            arrivalsByLane[direction][vehicle.lane] += 1
        spawnedCount += arrivals
    return spawnedCount, arrivalsByLane

def isVehicleInQueue(vehicle):
    return not vehicle.crossed and vehicle.isWaiting

def updateLiveStats(stats, spawnedCount, arrivalsByLane):
    stats["elapsed_seconds"] += 1
    stats["total_arrivals"] += spawnedCount
    queueCounts = {direction: 0 for direction in arrivalDirections}

    for vehicle in simulation:
        if vehicle.crossed:
            if not vehicle.waitingStatsRecorded:
                stats["completed_wait_seconds"] += vehicle.waitingTimeSeconds
                stats["completed_wait_count"] += 1
                stats["wait_by_direction"][vehicle.direction] += (
                    vehicle.waitingTimeSeconds
                )
                stats["wait_count_by_direction"][vehicle.direction] += 1
                vehicle.waitingStatsRecorded = True
        elif isVehicleInQueue(vehicle):
            vehicle.waitingTimeSeconds += 1
            queueCounts[vehicle.direction] += 1

    for direction in arrivalDirections:
        stats["queue_by_direction"][direction] += queueCounts[direction]

    queueCount = sum(queueCounts.values())
    stats["queue_total"] += queueCount
    stats["queue_samples"] += 1

def advanceSimulationTime(
    frameDelta, accumulator, arrivalRates, stats, signalController=None
):
    global timeElapsed
    accumulator += frameDelta * simulationSpeedMultiplier
    while accumulator >= 1:
        advanceSignalCycle(signalController)
        spawnedCount, arrivalsByLane = spawnArrivals(arrivalRates)
        if signalController is not None:
            arrivalsByDirection = {
                direction: sum(arrivalsByLane[direction].values())
                for direction in arrivalDirections
            }
            signalController.recordSecond(arrivalsByDirection)
        timeElapsed += 1
        updateLiveStats(stats, spawnedCount, arrivalsByLane)
        if timeElapsed % simulationSpeedMultiplier == 0:
            printStatus()
        accumulator -= 1
        if timeElapsed >= simulationTime:
            return accumulator, True
    return accumulator, False

def totalVehiclesPassed():
    return sum(vehicles[direction]["crossed"] for direction in arrivalDirections)

def getStatsMetrics(stats):
    elapsed = stats["elapsed_seconds"]
    passed = totalVehiclesPassed()
    avgArrivals = stats["total_arrivals"] / elapsed if elapsed else 0
    avgQueue = stats["queue_total"] / stats["queue_samples"] if stats["queue_samples"] else 0
    avgWait = (
        stats["completed_wait_seconds"] / stats["completed_wait_count"]
        if stats["completed_wait_count"]
        else 0
    )
    throughput = passed / elapsed if elapsed else 0
    return (
        ("Elapsed time", f"{elapsed} s"),
        ("Average arrivals", f"{avgArrivals:.2f} /s"),
        ("Average queue", f"{avgQueue:.2f} vehicles"),
        ("Average wait", f"{avgWait:.1f} s / vehicle"),
        ("Throughput", f"{throughput:.2f} /s"),
        ("Total vehicles passed", str(passed)),
    )

def showStats():
    totalVehicles = 0
    print('Direction-wise Vehicle Counts')
    for i in range(0,4):
        if(signals[i]!=None):
            print('Direction',i+1,':',vehicles[directionNumbers[i]]['crossed'])
            totalVehicles += vehicles[directionNumbers[i]]['crossed']
    print('Total vehicles passed:',totalVehicles)
    print('Total time:',timeElapsed)

def resetSimulationState():
    global vehicles, x, y, vehiclesTurned, vehiclesNotTurned
    global currentGreen, currentYellow, nextGreen, timeElapsed
    simulation.empty()
    signals.clear()
    vehicles = {
        direction: {0: [], 1: [], 2: [], "crossed": 0}
        for direction in arrivalDirections
    }
    x = {
        "right": [0, 0, 0],
        "down": [755, 727, 697],
        "left": [1400, 1400, 1400],
        "up": [602, 627, 657],
    }
    y = {
        "right": [348, 370, 398],
        "down": [0, 0, 0],
        "left": [498, 466, 436],
        "up": [800, 800, 800],
    }
    vehiclesTurned = {
        direction: {1: [], 2: []} for direction in arrivalDirections
    }
    vehiclesNotTurned = {
        direction: {1: [], 2: []} for direction in arrivalDirections
    }
    currentGreen = 0
    currentYellow = 0
    nextGreen = 1
    timeElapsed = 0

def runSimulation(
    scenarioName,
    runDurationSeconds,
    modelLabel="Fixed cycle",
    signalController=None,
):
    global allowedVehicleTypesList, currentGreen, currentYellow, nextGreen
    global timeElapsed, simulationSpeedMultiplier, simulationTime
    trafficScenario = loadTrafficScenarios()[scenarioName]
    arrivalRates = trafficScenario["arrivals_per_second"]
    resetSimulationState()
    allowedVehicleTypesList = []
    i = 0
    for vehicleType in allowedVehicleTypes:
        if(allowedVehicleTypes[vehicleType]):
            allowedVehicleTypesList.append(i)
        i += 1
    currentGreen = 0
    currentYellow = 0
    nextGreen = 1
    timeElapsed = 0
    simulationTime = runDurationSeconds
    simulationSpeedMultiplier = 1
    signals.clear()
    if signalController is not None:
        isDynamicStep = getattr(signalController, "isDynamicStepController", False)
        initialGreens = signalController.initialGreens()
        initializeSignals(
            initialGreens=initialGreens,
            yellowSeconds=signalController.yellowSeconds,
            isDynamicStep=isDynamicStep,
        )
    else:
        initializeSignals()

    # Colours 
    black = (0, 0, 0)
    white = (255, 255, 255)

    # Setting background image i.e. image of intersection
    background = pygame.image.load(str(assetsDirectory / "intersection.png"))

    displaySurface = pygame.display.get_surface()
    screen = pygame.Surface((1400, 800))
    pygame.display.set_caption(
        f"SIMULATION - {trafficScenario['label']} traffic ({modelLabel})"
    )
    showLiveStats = False
    statsButtonRect = pygame.Rect(0, 0, 190, 46)
    backButtonRect = pygame.Rect(24, 112, 110, 42)
    speedPanelRect = pygame.Rect(24, 24, 250, 76)
    speedTrackRect = speedSliderTrack(speedPanelRect)
    draggingSpeed = False
    liveStats = {
        "elapsed_seconds": 0,
        "total_arrivals": 0,
        "queue_total": 0,
        "queue_samples": 0,
        "lane_queues": {
            direction: {1: 0, 2: 0} for direction in arrivalDirections
        },
        "completed_wait_seconds": 0,
        "completed_wait_count": 0,
        "queue_by_direction": {direction: 0 for direction in arrivalDirections},
        "wait_by_direction": {direction: 0 for direction in arrivalDirections},
        "wait_count_by_direction": {direction: 0 for direction in arrivalDirections},
    }

    # Loading signal images and font
    redSignal = pygame.image.load(str(assetsDirectory / "signals" / "red.png"))
    yellowSignal = pygame.image.load(str(assetsDirectory / "signals" / "yellow.png"))
    greenSignal = pygame.image.load(str(assetsDirectory / "signals" / "green.png"))
    font = pygame.font.Font(None, 30)
    frameClock = pygame.time.Clock()
    simulationTimeAccumulator = 0.0

    while True:
        frameDelta = min(frameClock.tick(60) / 1000, 0.25)
        statsButtonRect.topleft = (
            max(20, displaySurface.get_width() - 220),
            24 if showLiveStats else 104,
        )
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return "launcher"
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if statsButtonRect.collidepoint(event.pos):
                    showLiveStats = not showLiveStats
                elif backButtonRect.collidepoint(event.pos):
                    return "launcher"
                elif speedPanelRect.collidepoint(event.pos):
                    draggingSpeed = True
                    simulationSpeedMultiplier = updateSpeedFromMouse(
                        event.pos[0],
                        speedTrackRect,
                    )
            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                draggingSpeed = False
            if event.type == pygame.MOUSEMOTION and draggingSpeed:
                simulationSpeedMultiplier = updateSpeedFromMouse(
                    event.pos[0],
                    speedTrackRect,
                )

        simulationTimeAccumulator, simulationEnded = advanceSimulationTime(
            frameDelta,
            simulationTimeAccumulator,
            arrivalRates,
            liveStats,
            signalController=signalController,
        )
        if simulationEnded:
            break

        screen.blit(background,(0,0))   # display background in simulation
        for i in range(0,noOfSignals):  # display signal and set timer according to current status: green, yello, or red
            if(i==currentGreen):
                if(currentYellow==1):
                    signals[i].signalText = signals[i].yellow
                    screen.blit(yellowSignal, signalCoods[i])
                else:
                    signals[i].signalText = signals[i].green
                    screen.blit(greenSignal, signalCoods[i])
            else:
                if(signals[i].red<=10):
                    signals[i].signalText = signals[i].red
                else:
                    signals[i].signalText = "---"
                screen.blit(redSignal, signalCoods[i])
        signalTexts = ["","","",""]

        # display signal timer
        for i in range(0,noOfSignals):  
            signalTexts[i] = font.render(str(signals[i].signalText), True, white, black)
            screen.blit(signalTexts[i],signalTimerCoods[i])

        # display vehicle count
        for i in range(0,noOfSignals):
            displayText = vehicles[directionNumbers[i]]['crossed']
            vehicleCountTexts[i] = font.render(str(displayText), True, black, white)
            screen.blit(vehicleCountTexts[i],vehicleCountCoods[i])

        # display time elapsed
        timeElapsedText = font.render(("Time Elapsed: "+str(timeElapsed)), True, black, white)
        screen.blit(timeElapsedText,timeElapsedCoods)

        # display the vehicles
        for vehicle in simulation:  
            screen.blit(vehicle.image, [vehicle.x, vehicle.y])
            vehicle.move()
        drawLiveStats(
            displaySurface,
            screen,
            trafficScenario["label"],
            showLiveStats,
            statsButtonRect,
            getStatsMetrics(liveStats),
            modelLabel=modelLabel,
        )
        drawSpeedControl(
            displaySurface,
            speedPanelRect,
            speedTrackRect,
            simulationSpeedMultiplier,
        )
        backHover = backButtonRect.collidepoint(pygame.mouse.get_pos())
        pygame.draw.rect(
            displaySurface,
            (46, 125, 240) if backHover else (20, 34, 57),
            backButtonRect,
            border_radius=10,
        )
        backFont = pygame.font.SysFont("segoeui", 15, bold=True)
        backLabel = backFont.render("Back", True, (255, 255, 255))
        displaySurface.blit(backLabel, backLabel.get_rect(center=backButtonRect.center))
        pygame.display.flip()

    finalMetrics = getStatsMetrics(liveStats)
    directionCounts = {
        direction: vehicles[direction]["crossed"] for direction in arrivalDirections
    }
    runNumber, pngPath, txtPath, csvPath = buildReportPaths(
        modelLabel,
        trafficScenario["label"],
        runDurationSeconds,
    )
    savedReportNote = (
        f"Saved report #{runNumber} to live_simulation_audit/{pngPath.name}"
    )

    pygame.display.set_caption("SIMULATION COMPLETE")
    actionRects = drawFinalStats(
        displaySurface,
        finalMetrics,
        trafficScenario["label"],
        runDurationSeconds,
        modelLabel=modelLabel,
        savedReportNote=savedReportNote,
    )
    pygame.display.flip()
    pygame.image.save(displaySurface, str(pngPath))
    saveLiveSimulationTextAndCsv(
        runNumber=runNumber,
        txtPath=txtPath,
        csvPath=csvPath,
        pngPath=pngPath,
        modelLabel=modelLabel,
        scenarioLabel=trafficScenario["label"],
        runDurationSeconds=runDurationSeconds,
        metrics=finalMetrics,
        liveStats=liveStats,
        directionCounts=directionCounts,
    )
    print(f"[Audit] Saved live simulation report #{runNumber} -> {pngPath} & {txtPath}")

    summaryClock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return "launcher"
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if actionRects[0].collidepoint(event.pos):
                    return "launcher"
                if actionRects[1].collidepoint(event.pos):
                    return "rerun"
                if actionRects[2].collidepoint(event.pos):
                    return "exit"
        actionRects = drawFinalStats(
            displaySurface,
            finalMetrics,
            trafficScenario["label"],
            runDurationSeconds,
            modelLabel=modelLabel,
            savedReportNote=savedReportNote,
        )
        pygame.display.flip()
        summaryClock.tick(60)