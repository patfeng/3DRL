import gymnasium as gym
import numpy as np
import mujoco
import mujoco.viewer
from gymnasium import spaces
import os

class DualGyroscopeEnv(gym.Env):
    """
    Environment for training RL agent to balance a vertical rod using two perpendicular gyroscopes.
    
    Observation space: [gyro1_angle, gyro1_velocity, gyro2_angle, gyro2_velocity, 
                       rod_tilt_x, rod_tilt_y, rod_angular_vel_x, rod_angular_vel_y]
    Action space: [gyro1_torque, gyro2_torque] (continuous)
    
    Goal: Keep the vertical rod upright by controlling gyroscope spins
    """
    
    def __init__(self, xml_path="dual_gyro.xml", render_mode=None):
        super().__init__()
        
        # Load MuJoCo model
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"MuJoCo XML file not found: {xml_path}")
        
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        
        # Define action and observation spaces
        # Actions: torques for both gyroscopes
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        
        # Observations: gyro states + rod tilt
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32
        )
        
        # Rendering
        self.render_mode = render_mode
        self.viewer = None
        
        # Simulation parameters
        self.dt = self.model.opt.timestep
        self.max_episode_steps = 1000
        self.current_step = 0
        
        # Control parameters
        self.max_torque = 10.0
        
        # Get joint and sensor IDs
        self.gyro1_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'gyro1_joint')
        self.gyro2_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'gyro2_joint')
        
        # Get rod tilt joint IDs for direct tilt measurement
        self.rod_tilt_x_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'rod_tilt_x')
        self.rod_tilt_y_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'rod_tilt_y')
        
        # Get body IDs for calculating rod orientation
        self.rod_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'rod')
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Reset simulation
        mujoco.mj_resetData(self.model, self.data)
        
        # Add small random perturbations to make training more robust
        if self.np_random is not None:
            # Small random initial gyro angles
            self.data.qpos[self.gyro1_joint_id] = self.np_random.uniform(-0.1, 0.1)
            self.data.qpos[self.gyro2_joint_id] = self.np_random.uniform(-0.1, 0.1)
            
            # Small random initial velocities
            self.data.qvel[self.gyro1_joint_id] = self.np_random.uniform(-0.5, 0.5)
            self.data.qvel[self.gyro2_joint_id] = self.np_random.uniform(-0.5, 0.5)
            
            # Small random initial rod tilts (up to 1 degrees)
            self.data.qpos[self.rod_tilt_x_id] = self.np_random.uniform(-0.02, 0.02)  # ±1 degrees
            self.data.qpos[self.rod_tilt_y_id] = self.np_random.uniform(-0.02, 0.02)  # ±1 degrees
        
        # Forward simulation to get consistent state
        mujoco.mj_forward(self.model, self.data)
        
        self.current_step = 0
        
        observation = self._get_observation()
        info = {}
        
        return observation, info
    
    def step(self, action):
        # Clip and scale actions
        action = np.clip(action, -1.0, 1.0)
        
        # Apply torques to gyroscopes
        self.data.ctrl[0] = action[0] * self.max_torque  # gyro1
        self.data.ctrl[1] = action[1] * self.max_torque  # gyro2
        
        # Step simulation
        mujoco.mj_step(self.model, self.data)
        
        # Get observation
        observation = self._get_observation()
        
        # Calculate reward
        reward = self._calculate_reward(action)
        
        # Check if episode is done
        terminated = self._is_terminated()
        truncated = self.current_step >= self.max_episode_steps
        
        self.current_step += 1
        
        info = {
            'rod_tilt': np.linalg.norm(observation[4:6]),
            'gyro_speeds': np.abs(observation[1::2])
        }
        
        return observation, reward, terminated, truncated, info
    
    def _get_observation(self):
        """Get current state observation"""
        # Gyroscope states
        gyro1_angle = self.data.qpos[self.gyro1_joint_id]
        gyro1_velocity = self.data.qvel[self.gyro1_joint_id]
        gyro2_angle = self.data.qpos[self.gyro2_joint_id]
        gyro2_velocity = self.data.qvel[self.gyro2_joint_id]
        
        # Rod tilt angles (direct measurement from tilt joints)
        rod_tilt_x = self.data.qpos[self.rod_tilt_x_id]  # Tilt around X-axis
        rod_tilt_y = self.data.qpos[self.rod_tilt_y_id]  # Tilt around Y-axis
        
        # Rod angular velocities (tilt rates)
        rod_angular_vel_x = self.data.qvel[self.rod_tilt_x_id]
        rod_angular_vel_y = self.data.qvel[self.rod_tilt_y_id]
        
        observation = np.array([
            gyro1_angle, gyro1_velocity,
            gyro2_angle, gyro2_velocity,
            rod_tilt_x, rod_tilt_y,
            rod_angular_vel_x, rod_angular_vel_y
        ], dtype=np.float32)
        
        return observation
    
    def _calculate_reward(self, action):
        """Calculate reward based on rod balance and gyroscope efficiency"""
        obs = self._get_observation()
        
        # Primary reward: keep rod upright (minimize tilt)
        rod_tilt_x, rod_tilt_y = obs[4], obs[5]
        tilt_magnitude = np.sqrt(rod_tilt_x**2 + rod_tilt_y**2)
        
        # Reward for staying upright (exponential bonus for small tilts)
        balance_reward = np.exp(-10 * tilt_magnitude)
        
        # Penalty for angular velocity (want stable, not oscillating)
        angular_vel_penalty = 0.01 * (obs[6]**2 + obs[7]**2)
        
        # Small penalty for using too much control effort
        control_penalty = 0.001 * np.sum(action**2)
        
        # Bonus for gyroscope momentum (spinning gyros provide stability)
        gyro_momentum_bonus = 0.01 * (np.abs(obs[1]) + np.abs(obs[3]))
        
        total_reward = (balance_reward + 
                       gyro_momentum_bonus - 
                       angular_vel_penalty - 
                       control_penalty)
        
        return total_reward
    
    def _is_terminated(self):
        """Check if episode should end due to failure"""
        obs = self._get_observation()
        
        # End if rod tilts too much (fell over)
        max_tilt = np.pi / 3  # 60 degrees
        tilt_magnitude = np.sqrt(obs[4]**2 + obs[5]**2)
        
        if tilt_magnitude > max_tilt:
            return True
        
        return False
    
    def render(self):
        if self.render_mode == "human":
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.sync()
    
    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

# Example usage and training setup
if __name__ == "__main__":
    # Create environment
    env = DualGyroscopeEnv(render_mode="human")
    
    # Test random actions
    obs, info = env.reset()
    print(f"Initial observation shape: {obs.shape}")
    print(f"Initial observation: {obs}")
    
    for i in range(1000):
        # Random action
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        env.render()
        
        if terminated or truncated:
            print(f"Episode ended at step {i}")
            print(f"Final tilt: {info['rod_tilt']:.3f} radians")
            obs, info = env.reset()
        
        if i % 100 == 0:
            print(f"Step {i}: Reward = {reward:.3f}, Tilt = {info['rod_tilt']:.3f}")
    
    env.close()