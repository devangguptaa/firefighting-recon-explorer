#include <Bluepad32.h>

// ############################
// The following code/file has been adapted from

//  Name of the external resource: ricardoquesada/bluepad32

// Link to the external resource:  https://bluepad32.readthedocs.io/en/latest/plat_arduino/ 

// # The code has been adapted to use joystick input for teleoperation of 4WD chassis

// Motor pins
#define speedPinR 13
#define RightMotorDirPin1 14
#define RightMotorDirPin2 27
#define speedPinL 12
#define LeftMotorDirPin1 33
#define LeftMotorDirPin2 25

// #define MAX_MOTOR_SPEED 190   // 50% of 255
#define MAX_FORWARD_SPEED 127   // 50% of 255
#define MAX_TURN_SPEED 255      // 100% turning

ControllerPtr myControllers[BP32_MAX_GAMEPADS];

// Motor control

void stop_Stop() {
  digitalWrite(RightMotorDirPin1, LOW);
  digitalWrite(RightMotorDirPin2, LOW);
  digitalWrite(LeftMotorDirPin1, LOW);
  digitalWrite(LeftMotorDirPin2, LOW);
  analogWrite(speedPinL, 0);
  analogWrite(speedPinR, 0);
}

void setLeftMotor(int speed) {
  speed = constrain(speed, -255, 255);

  if (speed > 0) {
    digitalWrite(LeftMotorDirPin1, HIGH);
    digitalWrite(LeftMotorDirPin2, LOW);
    analogWrite(speedPinL, speed);
  } else if (speed < 0) {
    digitalWrite(LeftMotorDirPin1, LOW);
    digitalWrite(LeftMotorDirPin2, HIGH);
    analogWrite(speedPinL, -speed);
  } else {
    digitalWrite(LeftMotorDirPin1, LOW);
    digitalWrite(LeftMotorDirPin2, LOW);
    analogWrite(speedPinL, 0);
  }
}

void setRightMotor(int speed) {
  speed = constrain(speed, -255, 255);

  if (speed > 0) {
    digitalWrite(RightMotorDirPin1, HIGH);
    digitalWrite(RightMotorDirPin2, LOW);
    analogWrite(speedPinR, speed);
  } else if (speed < 0) {
    digitalWrite(RightMotorDirPin1, LOW);
    digitalWrite(RightMotorDirPin2, HIGH);
    analogWrite(speedPinR, -speed);
  } else {
    digitalWrite(RightMotorDirPin1, LOW);
    digitalWrite(RightMotorDirPin2, LOW);
    analogWrite(speedPinR, 0);
  }
}

void init_GPIO() {
  pinMode(RightMotorDirPin1, OUTPUT);
  pinMode(RightMotorDirPin2, OUTPUT);
  pinMode(speedPinR, OUTPUT);

  pinMode(LeftMotorDirPin1, OUTPUT);
  pinMode(LeftMotorDirPin2, OUTPUT);
  pinMode(speedPinL, OUTPUT);

  stop_Stop();
}

int applyDeadzone(int value, int deadzone) {
  if (abs(value) < deadzone) return 0;
  return value;
}


// Bluepad32 callbacks
void onConnectedController(ControllerPtr ctl) {
  bool foundEmptySlot = false;

  for (int i = 0; i < BP32_MAX_GAMEPADS; i++) {
    if (myControllers[i] == nullptr) {
      Serial.printf("Controller connected, slot=%d\n", i);
      myControllers[i] = ctl;
      foundEmptySlot = true;
      break;
    }
  }

  if (!foundEmptySlot) {
    Serial.println("No empty controller slot found");
  }
}

void onDisconnectedController(ControllerPtr ctl) {
  bool foundController = false;

  for (int i = 0; i < BP32_MAX_GAMEPADS; i++) {
    if (myControllers[i] == ctl) {
      Serial.printf("Controller disconnected, slot=%d\n", i);
      myControllers[i] = nullptr;
      foundController = true;
      break;
    }
  }

  stop_Stop();

  if (!foundController) {
    Serial.println("Disconnected controller not found in array");
  }
}


// Gamepad control logic
void processGamepad(ControllerPtr ctl) {
  // Left joystick
  int rawX = ctl->axisX();   // left/right
  int rawY = ctl->axisY();   // forward/backward

  // Forward on many controllers is negative Y, so invert it
  int steering = applyDeadzone(rawX, 40);
  int throttle = applyDeadzone(-rawY, 40);


  // Throttle is limited to 50%, steering can go up to 100%
  steering = map(steering, -512, 512, -MAX_TURN_SPEED, MAX_TURN_SPEED);
  throttle = map(throttle, -512, 512, -MAX_FORWARD_SPEED, MAX_FORWARD_SPEED);

  // Differential drive mix
  int leftSpeed  = throttle + steering;
  int rightSpeed = throttle - steering;

  // Motors themselves can still use full PWM range
  leftSpeed  = constrain(leftSpeed, -255, 255);
  rightSpeed = constrain(rightSpeed, -255, 255);

  // Safety button: A stops the car
  if (ctl->a()) {
    stop_Stop();
    return;
  }

  setLeftMotor(leftSpeed);
  setRightMotor(rightSpeed);

  Serial.printf("X=%d Y=%d throttle=%d steering=%d left=%d right=%d\n",
                rawX, rawY, throttle, steering, leftSpeed, rightSpeed);
}

void processControllers() {
  for (auto ctl : myControllers) {
    if (ctl && ctl->isConnected() && ctl->hasData()) {
      if (ctl->isGamepad()) {
        processGamepad(ctl);
      }
    }
  }
}


// Arduino setup 
void setup() {
  Serial.begin(115200);

  init_GPIO();

  Serial.printf("Firmware: %s\n", BP32.firmwareVersion());

  const uint8_t* addr = BP32.localBdAddress();
  Serial.printf("BD Addr: %02X:%02X:%02X:%02X:%02X:%02X\n",
                addr[0], addr[1], addr[2], addr[3], addr[4], addr[5]);

  BP32.setup(&onConnectedController, &onDisconnectedController);


  BP32.forgetBluetoothKeys();

  BP32.enableVirtualDevice(false);

  Serial.println("Ready. Pair your Bluetooth controller.");
}

void loop() {
  bool dataUpdated = BP32.update();

  if (dataUpdated) {
    processControllers();
  }

  // If no controller is connected, keep stopped
  bool anyConnected = false;
  for (auto ctl : myControllers) {
    if (ctl && ctl->isConnected()) {
      anyConnected = true;
      break;
    }
  }

  if (!anyConnected) {
    stop_Stop();
  }

  delay(10);
}