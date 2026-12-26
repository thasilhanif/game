# Virtual Steering Wheel

A computer-vision prototype that visualizes steering directions from two hand positions in a webcam feed.

## Features

- Hand landmark tracking with MediaPipe.
- Computes the relative angle between hands.
- Displays left, right, or straight on the webcam preview.

## Getting started

Use Python, a webcam, and a desktop environment with GUI support. From the repository directory:

```bash
python -m pip install opencv-python numpy "mediapipe==0.10.21"
python "car.py"
```

## Usage

Hold both hands in view and tilt them like a virtual steering wheel. Press q to exit. The program displays steering direction only; it does not control a game.

## Project status

Learning prototype. Requires a working webcam and a MediaPipe version that includes the legacy Hands API. Real-time tracking has not been tested here.
