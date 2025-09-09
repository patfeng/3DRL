# Dual Gyroscope Vertical Rod Balance - Reinforcement Learning

A reinforcement learning project that trains an AI agent to balance a vertical rod using two perpendicular gyroscopes in a MuJoCo physics simulation.

## Demo

![Dual Gyroscope Balance Demo](demo.gif)

*Replace `demo.gif` with your actual GIF file showing the trained agent balancing the rod*

## Overview

This project simulates a vertical rod mounted on a gimbal system with two perpendicular gyroscopes. The RL agent learns to control the gyroscope torques to keep the rod upright, mimicking the physics of gyroscopic stabilization systems used in spacecraft and marine vessels.

## Features

- **Physics Simulation**: Realistic MuJoCo simulation of gyroscopic dynamics
- **Reinforcement Learning**: PPO (Proximal Policy Optimization) agent training
- **Visualization**: Real-time 3D rendering of the balancing system
- **Analysis Tools**: Physics analysis and strategy comparison
- **Parallel Training**: Multi-environment training for faster convergence

## Requirements

- Python 3.8+
- MuJoCo 3.0+
- stable-baselines3
- gymnasium
- numpy
- matplotlib

## Installation

1. **Install MuJoCo** (follow [official installation guide](https://mujoco.readthedocs.io/en/latest/programming.html#getting-started))

2. **Install Python dependencies**:
```bash
pip install stable-baselines3[extra] gymnasium mujoco matplotlib numpy
```

3. **Ensure you have the MuJoCo XML file** (`dual_gyro.xml`) in your project directory

## Usage

### Quick Start

Run the main training script:
```bash
python train.py
```

Choose from the menu:
1. **Train new agent** - Train a fresh RL agent from scratch
2. **Test existing agent** - Test a previously trained model
3. **Analyze physics** - Compare different control strategies
4. **All of the above** - Complete pipeline

### Individual Components

**Train an agent:**
```bash
python -c "from train import train_gyroscope_agent; train_gyroscope_agent()"
```

**Test the environment:**
```bash
python gyro_env.py
```

**Load and test a trained model:**
```bash
python -c "from train import test_trained_agent; test_trained_agent('dual_gyroscope_agent')"
```

## File Structure

- `gyro_env.py` - Custom Gymnasium environment for the dual gyroscope system
- `train.py` - Training script with PPO agent, evaluation, and analysis tools
- `dual_gyro.xml` - MuJoCo XML model definition (not included - create your own)
- `logs/` - Training logs and best model checkpoints
- `tensorboard_logs/` - TensorBoard training metrics

## Environment Details

### Observation Space (8 dimensions)
- Gyroscope 1: angle, angular velocity
- Gyroscope 2: angle, angular velocity  
- Rod: tilt_x, tilt_y, angular_velocity_x, angular_velocity_y

### Action Space (2 dimensions)
- Continuous torque control for both gyroscopes (-1 to +1, scaled to ±10 N⋅m)

### Reward Function
- **Primary**: Exponential reward for staying upright (e^(-10×tilt))
- **Bonus**: Gyroscope momentum (spinning gyros provide stability)
- **Penalties**: Angular velocity (discourage oscillation), control effort

## Training Parameters

- **Algorithm**: PPO (Proximal Policy Optimization)
- **Learning Rate**: 3×10⁻⁴
- **Training Steps**: 500,000
- **Parallel Environments**: 4
- **Episode Length**: 1,000 steps
- **Success Threshold**: Reward > 0.95

## Results

The trained agent learns to:
- **Maintain balance** with minimal rod tilt (<5°)
- **Use gyroscopic precession** effectively for stabilization
- **Recover** from initial disturbances
- **Minimize control effort** while maintaining stability

## Creating the Demo GIF

To capture a GIF of your trained agent:

1. **Train your model** first using the training script
2. **Run the test function** with rendering enabled
3. **Screen record** the MuJoCo visualization window
4. **Convert to GIF** using tools like FFmpeg:
   ```bash
   ffmpeg -i screen_recording.mov -vf "fps=10,scale=480:-1" demo.gif
   ```
5. **Replace the placeholder** in this README

## Physics Background

This simulation demonstrates:
- **Gyroscopic Effects**: How spinning masses create stabilizing torques
- **Precession**: The 90° phase shift in gyroscopic response
- **Angular Momentum Conservation**: The physics principle underlying gyroscopic stability
- **Control Theory**: PID-like control strategies vs. learned policies

## Contributing

Feel free to experiment with:
- Different reward functions
- Alternative RL algorithms (SAC, TD3, A2C)
- Modified physics parameters
- Additional sensors or actuators

## License

MIT License - Feel free to use and modify for educational and research purposes. 