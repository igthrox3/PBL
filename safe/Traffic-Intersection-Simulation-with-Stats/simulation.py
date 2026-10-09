import random
import pygame
import sys
import json
import math
from functools import lru_cache
from pathlib import Path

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

pygame.init()
simulation = pygame.sprite.Group()
assetsDirectory = Path(__file__).resolve().parent / "images"
trafficScenariosPath = Path(__file__).resolve().parent / "json" / "traffic_scenarios.json"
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
        self.waitingTimeSeconds = 0
        self.waitingStatsRecorded = False
        self.willTurn = will_turn
        self.turned = 0
        self.rotateAngle = 0
        vehicles[direction][lane].append(self)
        self.index = len(vehicles[direction][lane]) - 1
        self.crossedIndex = 0
        path = assetsDirectory / direction / (vehicleClass + ".png")
        self.originalImage = pygame.image.load(str(path))
        self.image = pygame.image.load(str(path))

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
        global rotationAngle
        originalX, originalY = self.x, self.y
        originalRotationAngle = rotationAngle
        rotationAngle = BASE_ROTATION_ANGLE * simulationSpeedMultiplier
        try:
            self._moveAtNormalSpeed()
        finally:
            rotationAngle = originalRotationAngle

        self.x = originalX + (self.x - originalX) * simulationSpeedMultiplier
        self.y = originalY + (self.y - originalY) * simulationSpeedMultiplier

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

# Initialization of signals with default values
def initializeSignals():
    minTime = randomGreenSignalTimerRange[0]
    maxTime = randomGreenSignalTimerRange[1]
    if(randomGreenSignalTimer):
        ts1 = TrafficSignal(0, defaultYellow, random.randint(minTime,maxTime))
        signals.append(ts1)
        ts2 = TrafficSignal(ts1.red+ts1.yellow+ts1.green, defaultYellow, random.randint(minTime,maxTime))
        signals.append(ts2)
        ts3 = TrafficSignal(defaultRed, defaultYellow, random.randint(minTime,maxTime))
        signals.append(ts3)
        ts4 = TrafficSignal(defaultRed, defaultYellow, random.randint(minTime,maxTime))
        signals.append(ts4)
    else:
        ts1 = TrafficSignal(0, defaultYellow, defaultGreen[0])
        signals.append(ts1)
        ts2 = TrafficSignal(ts1.yellow+ts1.green, defaultYellow, defaultGreen[1])
        signals.append(ts2)
        ts3 = TrafficSignal(defaultRed, defaultYellow, defaultGreen[2])
        signals.append(ts3)
        ts4 = TrafficSignal(defaultRed, defaultYellow, defaultGreen[3])
        signals.append(ts4)

def initialize():
    initializeSignals()

# Print the signal timers on cmd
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

def advanceSignalCycle():
    global currentGreen, currentYellow, nextGreen
    updateValues()

    if currentYellow:
        if signals[currentGreen].yellow <= 0:
            currentYellow = 0
            if randomGreenSignalTimer:
                signals[currentGreen].green = random.randint(
                    randomGreenSignalTimerRange[0],
                    randomGreenSignalTimerRange[1],
                )
            else:
                signals[currentGreen].green = defaultGreen[currentGreen]
            signals[currentGreen].yellow = defaultYellow
            signals[currentGreen].red = defaultRed
            currentGreen = nextGreen
            nextGreen = (currentGreen + 1) % noOfSignals
            signals[nextGreen].red = (
                signals[currentGreen].yellow + signals[currentGreen].green
            )
        return

    if signals[currentGreen].green <= 0:
        currentYellow = 1
        for lane in range(3):
            for vehicle in vehicles[directionNumbers[currentGreen]][lane]:
                vehicle.stop = defaultStop[directionNumbers[currentGreen]]

# Update values of the signal timers after every second
def updateValues():
    for i in range(0, noOfSignals):
        if(i==currentGreen):
            if(currentYellow==0):
                signals[i].green-=1
            else:
                signals[i].yellow-=1
        else:
            signals[i].red-=1

# Generate one vehicle while preserving the existing lane, vehicle-type, and turn probabilities.
def spawnVehicle(direction):
    vehicleTypeIndex = random.choice(allowedVehicleTypesList)
    laneNumber = random.randint(1, 2)
    willTurn = 1 if random.randint(0, 99) < 40 else 0
    directionNumber = next(
        index for index, name in directionNumbers.items() if name == direction
    )
    Vehicle(
        laneNumber,
        vehicleTypes[vehicleTypeIndex],
        directionNumber,
        direction,
        willTurn,
    )

def spawnArrivals(arrivalRates):
    spawnedCount = 0
    for direction in arrivalDirections:
        arrivals = poissonCount(arrivalRates[direction])
        for _ in range(arrivals):
            spawnVehicle(direction)
        spawnedCount += arrivals
    return spawnedCount

def isVehicleInQueue(vehicle):
    if vehicle.crossed:
        return False

    imageRect = vehicle.image.get_rect()
    if vehicle.direction == "right":
        return vehicle.x + imageRect.width <= stopLines[vehicle.direction]
    elif vehicle.direction == "left":
        return vehicle.x >= stopLines[vehicle.direction]
    elif vehicle.direction == "down":
        return vehicle.y + imageRect.height <= stopLines[vehicle.direction]
    elif vehicle.direction == "up":
        return vehicle.y >= stopLines[vehicle.direction]
    return False

def updateLiveStats(stats, spawnedCount):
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
            stats["queue_by_direction"][vehicle.direction] += 1

    queueCount = sum(queueCounts.values())
    stats["queue_total"] += queueCount
    stats["queue_samples"] += 1

def advanceSimulationTime(frameDelta, accumulator, arrivalRates, stats):
    global timeElapsed
    accumulator += frameDelta * simulationSpeedMultiplier
    while accumulator >= 1:
        advanceSignalCycle()
        spawnedCount = spawnArrivals(arrivalRates)
        timeElapsed += 1
        updateLiveStats(stats, spawnedCount)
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

def drawLiveStats(displaySurface, sceneSurface, stats, scenarioLabel, showStats, toggleRect):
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
            renderUiText(f"{scenarioLabel} traffic  |  Fixed cycle", 14, mutedColor),
            (panelX + 22, 158),
        )

        metrics = getStatsMetrics(stats)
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

def drawFinalStats(displaySurface, stats, scenarioLabel, runDurationSeconds):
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
        f"{scenarioLabel} traffic  |  Fixed cycle  |  {runDurationSeconds} seconds",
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
    for index, (label, value) in enumerate(getStatsMetrics(stats)):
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

    instruction = renderUiText("Press Esc or close the window to exit.", 15, mutedColor)
    displaySurface.blit(
        instruction,
        instruction.get_rect(center=(screenWidth // 2, screenHeight - 44)),
    )

def speedSliderTrack(panelRect):
    return pygame.Rect(panelRect.x + 18, panelRect.y + 57, panelRect.width - 36, 6)

def updateSpeedFromMouse(mouseX, trackRect):
    global simulationSpeedMultiplier
    position = max(trackRect.left, min(mouseX, trackRect.right))
    fraction = (position - trackRect.left) / max(trackRect.width, 1)
    simulationSpeedMultiplier = round(1 + fraction * 29)

def drawSpeedControl(displaySurface, panelRect, trackRect):
    panel = pygame.Surface(panelRect.size, pygame.SRCALPHA)
    panel.fill((20, 34, 57, 225))
    displaySurface.blit(panel, panelRect.topleft)
    displaySurface.blit(
        renderUiText("SIMULATION SPEED", 12, (169, 186, 208), True),
        (panelRect.x + 16, panelRect.y + 9),
    )
    displaySurface.blit(
        renderUiText(f"{simulationSpeedMultiplier}x", 19, (250, 252, 255), True),
        (panelRect.right - 53, panelRect.y + 5),
    )

    pygame.draw.rect(displaySurface, (74, 91, 115), trackRect, border_radius=4)
    progress = (simulationSpeedMultiplier - 1) / 29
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

def showStats():
    totalVehicles = 0
    print('Direction-wise Vehicle Counts')
    for i in range(0,4):
        if(signals[i]!=None):
            print('Direction',i+1,':',vehicles[directionNumbers[i]]['crossed'])
            totalVehicles += vehicles[directionNumbers[i]]['crossed']
    print('Total vehicles passed:',totalVehicles)
    print('Total time:',timeElapsed)

def parseRunDuration(value):
    if not value or not value.isascii() or not value.isdigit():
        return None
    duration = int(value)
    return duration if duration > 0 else None

def runDurationSelection():
    displaySurface = pygame.display.get_surface()
    clock = pygame.time.Clock()
    durationText = ""
    errorMessage = ""
    backgroundColor = (246, 248, 252)
    ink = (26, 39, 61)
    muted = (112, 126, 148)
    accent = (39, 112, 228)
    card = (255, 255, 255)
    screenWidth, screenHeight = displaySurface.get_size()
    panelRect = pygame.Rect(0, 0, 600, 400)
    panelRect.center = (screenWidth // 2, screenHeight // 2)
    inputRect = pygame.Rect(panelRect.x + 72, panelRect.y + 156, 456, 62)
    startRect = pygame.Rect(panelRect.x + 155, panelRect.y + 268, 290, 56)

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
                if event.key == pygame.K_BACKSPACE:
                    durationText = durationText[:-1]
                    errorMessage = ""
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    duration = parseRunDuration(durationText)
                    if duration is not None:
                        return duration
                    errorMessage = "Enter a whole number of seconds greater than zero."
                elif event.unicode in "0123456789" and len(durationText) < 8:
                    durationText += event.unicode
                    errorMessage = ""
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if startRect.collidepoint(event.pos):
                    duration = parseRunDuration(durationText)
                    if duration is not None:
                        return duration
                    errorMessage = "Enter a whole number of seconds greater than zero."

        displaySurface.fill(backgroundColor)
        pygame.draw.rect(displaySurface, card, panelRect, border_radius=22)
        title = renderUiText("Set simulation duration", 30, ink, True)
        displaySurface.blit(title, title.get_rect(center=(panelRect.centerx, panelRect.y + 68)))
        subtitle = renderUiText(
            "How many simulated seconds should this run?",
            17,
            muted,
        )
        displaySurface.blit(subtitle, subtitle.get_rect(center=(panelRect.centerx, panelRect.y + 111)))
        pygame.draw.rect(displaySurface, (255, 255, 255), inputRect, border_radius=10)
        pygame.draw.rect(displaySurface, accent, inputRect, width=2, border_radius=10)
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
        pygame.display.flip()
        clock.tick(60)

def showModelNotReady(modelName, scenarioName, runDurationSeconds):
    displaySurface = pygame.display.get_surface()
    clock = pygame.time.Clock()
    backgroundColor = (13, 22, 38)
    panelColor = (20, 34, 57)
    mutedColor = (169, 186, 208)
    valueColor = (250, 252, 255)
    accentColor = (39, 112, 228)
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
        pygame.draw.rect(displaySurface, panelColor, panelRect, border_radius=22)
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
        pygame.display.flip()
        clock.tick(60)

def runLauncher():
    trafficScenarios = loadTrafficScenarios()
    displaySurface = pygame.display.set_mode(
        (1400, 800),
        pygame.FULLSCREEN | pygame.SCALED,
    )
    pygame.display.set_caption("Adaptive Traffic Management System")
    offsetX = (displaySurface.get_width() - 1100) // 2
    offsetY = (displaySurface.get_height() - 760) // 2
    screen = displaySurface.subsurface(
        pygame.Rect(offsetX, offsetY, 1100, 760)
    )
    clock = pygame.time.Clock()

    background = (246, 248, 252)
    ink = (26, 39, 61)
    muted = (112, 126, 148)
    accent = (39, 112, 228)
    accentHover = (29, 92, 199)
    card = (255, 255, 255)
    border = (226, 232, 241)
    softBlue = (239, 245, 255)
    options = ["C-Fixed Signal", "Deep Q-Learning", "Webster Model"]
    font = pygame.font.SysFont("segoeui", 17)
    smallFont = pygame.font.SysFont("segoeui", 14)
    titleFont = pygame.font.SysFont("segoeui", 35, bold=True)
    headingFont = pygame.font.SysFont("segoeui", 25, bold=True)
    statusFont = pygame.font.SysFont("segoeui", 10, bold=True)
    dropdownRect = pygame.Rect(530, 360, 490, 58)
    compareRect = pygame.Rect(530, 565, 490, 56)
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
                        scenarioSelectionOpen = True
                    elif not dropdownRect.collidepoint(eventPosition):
                        if compareRect.collidepoint(eventPosition):
                            noticeOpen = True
                elif dropdownRect.collidepoint(eventPosition):
                    dropdownOpen = True
                elif compareRect.collidepoint(eventPosition):
                    noticeOpen = True

        displaySurface.fill(background)
        screen.fill(background)

        # Dark branded panel and a simple illustrated intersection.
        pygame.draw.rect(screen, (20, 35, 61), (0, 0, 430, 760))
        pygame.draw.circle(screen, (31, 53, 86), (375, 95), 165)
        pygame.draw.circle(screen, (25, 45, 75), (65, 675), 190)
        pygame.draw.rect(screen, (31, 51, 80), (58, 50, 42, 42), border_radius=12)
        pygame.draw.rect(screen, (46, 125, 240), (69, 61, 20, 20), border_radius=6)
        pygame.draw.circle(screen, (255, 255, 255), (79, 71), 4)
        drawText("TRAFFIC LAB", smallFont, (213, 226, 246), (112, 63))
        drawText("Smarter signals,", titleFont, (255, 255, 255), (58, 145))
        drawText("smoother streets.", titleFont, (255, 255, 255), (58, 188))
        drawText("Explore strategies for managing", smallFont, (185, 199, 220), (60, 253))
        drawText("traffic at a busy intersection.", smallFont, (185, 199, 220), (60, 276))

        road = pygame.Rect(50, 390, 330, 170)
        pygame.draw.rect(screen, (60, 72, 89), road, border_radius=18)
        pygame.draw.rect(screen, (71, 84, 101), (172, 390, 86, 170))
        pygame.draw.rect(screen, (71, 84, 101), (50, 432, 330, 86))
        for y in (427, 523):
            pygame.draw.line(screen, (215, 221, 226), (66, y), (162, y), 3)
            pygame.draw.line(screen, (215, 221, 226), (269, y), (365, y), 3)
        for x in (166, 264):
            pygame.draw.line(screen, (215, 221, 226), (x, 400), (x, 426), 3)
            pygame.draw.line(screen, (215, 221, 226), (x, 524), (x, 550), 3)
        pygame.draw.line(screen, (242, 193, 78), (214, 397), (214, 424), 3)
        pygame.draw.line(screen, (242, 193, 78), (214, 526), (214, 553), 3)
        for x, y, color in ((127, 449, (69, 190, 139)), (297, 488, (238, 167, 73)), (227, 412, (80, 151, 242))):
            pygame.draw.rect(screen, color, (x, y, 34, 16), border_radius=5)

        signalPanel = pygame.Rect(75, 595, 78, 106)
        pygame.draw.rect(screen, (38, 56, 83), signalPanel, border_radius=14)
        for y, color in ((616, (239, 91, 94)), (647, (244, 190, 77)), (678, (70, 194, 137))):
            pygame.draw.circle(screen, color, (114, y), 8)
        drawText("Live intersection view", smallFont, (185, 199, 220), (174, 632))
        drawText("Choose a model to get started", smallFont, (185, 199, 220), (174, 656))

        drawText("MODEL SELECTION", statusFont, accent, (490, 79))
        drawText("Choose your strategy", titleFont, ink, (490, 105))
        drawText("Select a signal-control model for your simulation.", smallFont, muted, (492, 157))

        panelRect = pygame.Rect(480, 205, 560, 475)
        pygame.draw.rect(screen, (231, 236, 244), panelRect.move(0, 7), border_radius=20)
        pygame.draw.rect(screen, card, panelRect, border_radius=20)
        drawText("Select a model", headingFont, ink, (530, 244))
        drawText("Choose a traffic level after selecting a model.", smallFont, muted, (530, 280))

        availableRect = pygame.Rect(530, 315, 132, 25)
        pygame.draw.rect(screen, (230, 247, 239), availableRect, border_radius=12)
        pygame.draw.circle(screen, (39, 164, 111), (545, 327), 4)
        drawText("1 MODEL AVAILABLE", statusFont, (36, 130, 91), (555, 320))

        pygame.draw.rect(screen, (255, 255, 255), dropdownRect, border_radius=12)
        pygame.draw.rect(screen, accent if dropdownOpen else border, dropdownRect, width=2, border_radius=12)
        drawText(selectedModel or "Choose a model", font, ink, (552, 379))
        arrow = "^" if dropdownOpen else "v"
        drawText(arrow, headingFont, muted, (980, 376))

        if dropdownOpen:
            optionRect = pygame.Rect(dropdownRect.x, dropdownRect.bottom + 7, dropdownRect.width, 43)
            for index, option in enumerate(options):
                row = optionRect.move(0, index * 46)
                hovered = row.collidepoint(mousePosition)
                pygame.draw.rect(screen, softBlue if hovered else card, row, border_radius=9)
                pygame.draw.rect(screen, border, row, width=1, border_radius=8)
                drawText(option, smallFont, ink, (row.x + 18, row.y + 13))
                status = "READY" if index == 0 else "COMING SOON"
                statusColor = (24, 137, 93) if index == 0 else muted
                drawText(status, statusFont, statusColor, (row.right - 116, row.y + 15))

        compareColor = accentHover if compareRect.collidepoint(mousePosition) else accent
        pygame.draw.rect(screen, compareColor, compareRect, border_radius=12)
        drawText("Compare models", font, (255, 255, 255), compareRect.center, centered=True)
        drawText("Deep Q-Learning and Webster are coming soon.", smallFont, muted, (530, 640))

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
                    softBlue if hovered else (248, 250, 253),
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
            pygame.draw.rect(screen, (242, 245, 249), scenarioBackRect, border_radius=9)
            drawText("Back", smallFont, muted, scenarioBackRect.center, centered=True)

        pygame.display.flip()
        clock.tick(60)

def runSimulation(scenarioName, runDurationSeconds):
    global allowedVehicleTypesList, currentGreen, currentYellow, nextGreen
    global timeElapsed, simulationSpeedMultiplier, simulationTime
    trafficScenario = loadTrafficScenarios()[scenarioName]
    arrivalRates = trafficScenario["arrivals_per_second"]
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
    initializeSignals()

    # Colours 
    black = (0, 0, 0)
    white = (255, 255, 255)

    # Setting background image i.e. image of intersection
    background = pygame.image.load(str(assetsDirectory / "intersection.png"))

    displaySurface = pygame.display.get_surface()
    screen = pygame.Surface((1400, 800))
    pygame.display.set_caption(f"SIMULATION - {trafficScenario['label']} traffic")
    showLiveStats = False
    statsButtonRect = pygame.Rect(0, 0, 190, 46)
    speedPanelRect = pygame.Rect(24, 24, 250, 76)
    speedTrackRect = speedSliderTrack(speedPanelRect)
    draggingSpeed = False
    liveStats = {
        "elapsed_seconds": 0,
        "total_arrivals": 0,
        "queue_total": 0,
        "queue_samples": 0,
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
                showStats()
                pygame.quit()
                sys.exit()
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if statsButtonRect.collidepoint(event.pos):
                    showLiveStats = not showLiveStats
                elif speedPanelRect.collidepoint(event.pos):
                    draggingSpeed = True
                    updateSpeedFromMouse(event.pos[0], speedTrackRect)
            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                draggingSpeed = False
            if event.type == pygame.MOUSEMOTION and draggingSpeed:
                updateSpeedFromMouse(event.pos[0], speedTrackRect)

        simulationTimeAccumulator, simulationEnded = advanceSimulationTime(
            frameDelta,
            simulationTimeAccumulator,
            arrivalRates,
            liveStats,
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
            liveStats,
            trafficScenario["label"],
            showLiveStats,
            statsButtonRect,
        )
        drawSpeedControl(displaySurface, speedPanelRect, speedTrackRect)
        pygame.display.flip()

    pygame.display.set_caption("SIMULATION COMPLETE")
    summaryClock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                pygame.quit()
                sys.exit()
        drawFinalStats(
            displaySurface,
            liveStats,
            trafficScenario["label"],
            runDurationSeconds,
        )
        pygame.display.flip()
        summaryClock.tick(60)


if __name__ == "__main__":
    while True:
        selectedModel, selectedScenario = runLauncher()
        selectedDuration = runDurationSelection()
        if selectedModel == "C-Fixed Signal":
            runSimulation(selectedScenario, selectedDuration)
        else:
            showModelNotReady(
                selectedModel,
                selectedScenario,
                selectedDuration,
            )