from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.monitor import Monitor
import matplotlib.pyplot as plt
import numpy as np
import time

# Import the environment (assuming the previous code is saved as gyroscope_env.py)
from gyro_env import DualGyroscopeEnv

def train_gyroscope_agent():
    """Train an RL agent to balance using dual gyroscopes"""
    
    # Create training environment
    print("Creating training environment...")
    env = make_vec_env(lambda: DualGyroscopeEnv(), n_envs=4)  # Parallel training
    
    # Create evaluation environment
    eval_env = Monitor(DualGyroscopeEnv())
    
    # Set up callbacks
    stop_callback = StopTrainingOnRewardThreshold(reward_threshold=0.95, verbose=1)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./logs/",
        log_path="./logs/",
        eval_freq=10000,
        deterministic=True,
        render=False,
        callback_on_new_best=stop_callback
    )
    
    # Create PPO agent
    print("Creating PPO agent...")
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        tensorboard_log="./tensorboard_logs/"
    )
    
    # Train the agent
    print("Starting training...")
    model.learn(
        total_timesteps=500000,
        callback=eval_callback,
        progress_bar=True
    )
    
    # Save the final model
    model.save("dual_gyroscope_agent")
    print("Training completed! Model saved as 'dual_gyroscope_agent'")
    
    return model

def test_trained_agent(model_path="dual_gyroscope_agent"):
    """Test the trained agent with visualization"""
    
    # Load the trained model
    model = PPO.load(model_path)
    
    # Create test environment with rendering
    env = DualGyroscopeEnv(render_mode="human")
    
    print("Testing trained agent...")
    print("Watch the gyroscopes learn to balance the vertical rod!")
    
    # Test for multiple episodes
    for episode in range(5):
        obs, info = env.reset()
        episode_reward = 0
        step_count = 0
        
        print(f"\nEpisode {episode + 1}")
        
        while True:
            # Get action from trained agent
            action, _states = model.predict(obs, deterministic=True)
            
            # Take step
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            time.sleep(0.005)
            step_count += 1
            
            # Render
            env.render()
            
            # Print progress
            if step_count % 100 == 0:
                print(f"  Step {step_count}: Reward = {reward:.3f}, Tilt = {info['rod_tilt']:.3f}")
            
            if terminated or truncated:
                print(f"  Episode ended after {step_count} steps")
                print(f"  Total reward: {episode_reward:.2f}")
                print(f"  Final tilt: {info['rod_tilt']:.3f} radians")
                break
    
    env.close()

def analyze_gyroscope_physics():
    """Analyze the physics of the gyroscope system"""
    
    print("Analyzing gyroscope physics...")
    
    # Create environment for analysis
    env = DualGyroscopeEnv()
    
    # Test different control strategies
    strategies = {
        "No Control": lambda obs: [0.0, 0.0],
        "Random": lambda obs: env.action_space.sample(),
        "Proportional": lambda obs: [-5 * obs[4], -5 * obs[5]],  # Proportional to tilt
        "Gyro Counter": lambda obs: [obs[5], -obs[4]]  # Counter-rotate based on tilt
    }
    
    results = {}
    
    for strategy_name, strategy_func in strategies.items():
        print(f"\nTesting strategy: {strategy_name}")
        
        obs, info = env.reset()
        rewards = []
        tilts = []
        
        for step in range(500):
            action = strategy_func(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            
            rewards.append(reward)
            tilts.append(info['rod_tilt'])
            
            if terminated or truncated:
                break
        
        results[strategy_name] = {
            'avg_reward': np.mean(rewards),
            'avg_tilt': np.mean(tilts),
            'stability': np.std(tilts),
            'survived_steps': len(rewards)
        }
        
        print(f"  Average reward: {results[strategy_name]['avg_reward']:.3f}")
        print(f"  Average tilt: {results[strategy_name]['avg_tilt']:.3f}")
        print(f"  Tilt stability: {results[strategy_name]['stability']:.3f}")
        print(f"  Survived steps: {results[strategy_name]['survived_steps']}")
    
    # Plot results
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    strategies_list = list(results.keys())
    avg_rewards = [results[s]['avg_reward'] for s in strategies_list]
    plt.bar(strategies_list, avg_rewards)
    plt.title('Average Reward by Strategy')
    plt.ylabel('Reward')
    plt.xticks(rotation=45)
    
    plt.subplot(2, 2, 2)
    avg_tilts = [results[s]['avg_tilt'] for s in strategies_list]
    plt.bar(strategies_list, avg_tilts)
    plt.title('Average Tilt by Strategy')
    plt.ylabel('Tilt (radians)')
    plt.xticks(rotation=45)
    
    plt.subplot(2, 2, 3)
    stabilities = [results[s]['stability'] for s in strategies_list]
    plt.bar(strategies_list, stabilities)
    plt.title('Tilt Stability by Strategy')
    plt.ylabel('Tilt Standard Deviation')
    plt.xticks(rotation=45)
    
    plt.subplot(2, 2, 4)
    survived = [results[s]['survived_steps'] for s in strategies_list]
    plt.bar(strategies_list, survived)
    plt.title('Survival Time by Strategy')
    plt.ylabel('Steps Survived')
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.show()
    
    env.close()

if __name__ == "__main__":
    import os
    
    # Create directories
    os.makedirs("./logs", exist_ok=True)
    os.makedirs("./tensorboard_logs", exist_ok=True)
    
    print("Dual Gyroscope Vertical Rod Balance Training")
    print("=" * 50)
    
    choice = input("Choose option:\n1. Train new agent\n2. Test existing agent\n3. Analyze physics\n4. All of the above\nChoice (1-4): ")
    
    if choice == "1" or choice == "4":
        model = train_gyroscope_agent()
    
    if choice == "2" or choice == "4":
        test_trained_agent()
    
    if choice == "3" or choice == "4":
        analyze_gyroscope_physics()
    
    print("\nDone!")