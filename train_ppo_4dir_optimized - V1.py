import numpy as np
import gymnasium as gym
from gymnasium import spaces
import random
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from tqdm import tqdm
import os
import time
import pandas as pd

# --- PART 1: MAZE GENERATOR ---
class MazeGenerator:
    def __init__(self, size=20, seed_type="PRNG"):
        self.size = size
        self.seed_type = seed_type

    def generate(self, seed=None):
        maze = np.ones((self.size, self.size), dtype=int)
        if seed is not None:
            random.seed(seed)
        elif self.seed_type == "PRNG":
            random.seed(None) 
        
        def carve(x, y):
            maze[y, x] = 0
            # GENERATION: STRICT 4 DIRECTIONS (Manhattan Geometry)
            directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
            random.shuffle(directions)
            for dx, dy in directions:
                nx, ny = x + dx*2, y + dy*2
                if 0 <= nx < self.size and 0 <= ny < self.size and maze[ny, nx] == 1:
                    maze[y + dy, x + dx] = 0
                    carve(nx, ny)

        carve(1, 1)
        maze[1, 1] = 0
        maze[self.size-2, self.size-2] = 0
        return maze

# --- PART 2: HYBRID ENVIRONMENT ---
class LidarMazeEnv(gym.Env):
    maze_counter = 0  # Class variable to track total mazes
    
    def __init__(self, size=20, seed_type="PRNG", max_steps=500, seed_csv_path=None):
        super(LidarMazeEnv, self).__init__()
        self.size = size
        self.generator = MazeGenerator(size, seed_type)
        self.maze = None
        self.agent_pos = None
        self.target_pos = None
        self.max_steps = max_steps
        self.current_step = 0
        self.current_dist = 0
        self.visited_cells = set()  # Track explored cells for bonus
        self.current_maze_seed = None  # Track current maze seed
        
        # Load seeds from CSV if provided
        self.seeds = []
        self.seed_index = 0
        if seed_csv_path and os.path.exists(seed_csv_path):
            df = pd.read_csv(seed_csv_path)
            self.seeds = df['number'].tolist()
            print(f"Loaded {len(self.seeds)} seeds from {seed_csv_path}")
        else:
            print("No CSV provided or file not found - using random seeds") 
        
        # --- ACTION SPACE: STRICT 4 DIRECTIONS (Thesis Compliance) ---
        # 0=Up, 1=Right, 2=Down, 3=Left
        self.action_space = spaces.Discrete(4)
        
        # --- OBS SPACE: HIGH DEF 8-RAY LIDAR (Better Intelligence) ---
        # 8 Lidar rays + 2 Target Vector = 10 Inputs
        self.observation_space = spaces.Box(low=-1, high=1, shape=(10,), dtype=np.float32)

    def _get_manhattan_distance(self, y, x):
        """Fast Manhattan distance - no pathfinding needed"""
        return abs(self.target_pos[0] - y) + abs(self.target_pos[1] - x)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Get seed from CSV if available, otherwise generate random
        if self.seeds:
            self.current_maze_seed = self.seeds[self.seed_index % len(self.seeds)]
            self.seed_index += 1
        else:
            self.current_maze_seed = random.randint(0, 2**31 - 1)
        
        self.maze = self.generator.generate(seed=self.current_maze_seed)
        self.agent_pos = [1, 1]
        self.target_pos = [self.size-2, self.size-2]
        self.current_step = 0
        self.visited_cells = set()  # Reset visited cells for new maze
        self.visited_cells.add((1, 1))  # Mark starting position as visited
        self.current_dist = self._get_manhattan_distance(self.agent_pos[0], self.agent_pos[1])
        LidarMazeEnv.maze_counter += 1
        return self._get_obs(), {}

    def _get_lidar(self):
        # --- VISION: 8 DIRECTIONS (Allows seeing corners) ---
        directions = [
            (-1, 0), (-1, 1), (0, 1), (1, 1), 
            (1, 0), (1, -1), (0, -1), (-1, -1)
        ]
        readings = []
        for dy, dx in directions:
            dist = 0
            cy, cx = self.agent_pos[0], self.agent_pos[1]
            while True:
                cx += dx
                cy += dy
                if not (0 <= cx < self.size and 0 <= cy < self.size) or self.maze[cy, cx] == 1:
                    break
                dist += 1
            readings.append(dist / self.size)
        return readings

    def _get_obs(self):
        lidar = self._get_lidar()
        target_vec = [
            np.clip((self.target_pos[0] - self.agent_pos[0]) / self.size, -1, 1),
            np.clip((self.target_pos[1] - self.agent_pos[1]) / self.size, -1, 1)
        ]
        return np.array(lidar + target_vec, dtype=np.float32)

    def step(self, action):
        self.current_step += 1
        # --- MOVEMENT: STRICT 4 DIRECTIONS ---
        moves = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
        dy, dx = moves[action]
        
        old_dist = self.current_dist
        new_y = self.agent_pos[0] + dy
        new_x = self.agent_pos[1] + dx
        
        reward = -0.01  # Reduced step penalty

        if not (0 <= new_x < self.size and 0 <= new_y < self.size) or self.maze[new_y, new_x] == 1:
            reward = -0.5  # Reduced wall penalty
            terminated = False
        else:
            self.agent_pos = [new_y, new_x]
            new_dist = self._get_manhattan_distance(new_y, new_x)
            self.current_dist = new_dist
            
            # Exploration bonus for visiting new cells
            cell = (new_y, new_x)
            if cell not in self.visited_cells:
                self.visited_cells.add(cell)
                reward += 0.5  # Bonus for exploring new territory
            
            # Manhattan Distance Reward (faster than BFS)
            progress = old_dist - new_dist
            reward += progress * 3.0  # Stronger progress reward
            progress = old_dist - new_dist
            reward += progress * 3.0  # Stronger progress reward
            
            if self.agent_pos == self.target_pos:
                reward += 100 
                terminated = True
            else:
                terminated = False

        if self.current_step >= self.max_steps:
            truncated = True
            if not terminated: 
                reward += -5  # Reduced timeout penalty
        else:
            truncated = False
        
        return self._get_obs(), reward, terminated, truncated, {}

# --- PROGRESS BAR ---
class ProgressBarCallback(BaseCallback):
    def __init__(self, total_timesteps):
        super().__init__()
        self.pbar = None
        self.total_timesteps = total_timesteps
        self.episode_count = 0  # Track mazes
        self.success_count = 0  # Track successful completions
        self.failure_count = 0  # Track timeouts/failures
        
    def _on_training_start(self):
        self.pbar = tqdm(total=self.total_timesteps, desc="Training Progress")
        
    def _on_step(self):
        # Count completed episodes (mazes)
        if self.locals.get('dones') is not None:
            dones = self.locals['dones']
            infos = self.locals.get('infos', [])
            
            for i, done in enumerate(dones):
                if done:
                    self.episode_count += 1
                    # Check if success (from episode info)
                    if i < len(infos) and 'episode' in infos[i]:
                        episode_reward = infos[i]['episode']['r']
                        if episode_reward > 50:  # Success has +100 reward
                            self.success_count += 1
                        else:
                            self.failure_count += 1
            
        if self.pbar:
            self.pbar.update(self.num_timesteps - self.pbar.n)
            remaining = self.total_timesteps - self.num_timesteps
            self.pbar.set_postfix({
                "Steps Left": f"{remaining:,}",
                "Mazes": self.episode_count,
                "Success": self.success_count,
                "Fails": self.failure_count
            })
        return True
        
    def _on_training_end(self):
        if self.pbar: self.pbar.close()

# --- MAIN ---
if __name__ == "__main__":
    # ===== CONFIGURATION: SWAP CSV HERE =====
    SEED_CSV_PATH = "concatenated_qrng.csv"  # Change to "concatenated_qrng.csv" to switch to QRNG
    
    # CHECK GPU
    if torch.cuda.is_available():
        print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
        device_target = "cuda"
    else:
        print("⚠️ GPU NOT DETECTED")
        device_target = "cpu"
    
    # MAXIMIZE HARDWARE
    NUM_PARALLEL_ENVS = 12 
    TOTAL_TIMESTEPS = 10_000_000  # More training for better generalization
    MODEL_NAME = "PPO_20x20_Manhattan (V1) QRNG"

    print(f"--- Starting Hybrid PPO Training ---")
    print(f"Vision: 8 Rays (High Def)")
    print(f"Movement: 4 Directions (Valid)")
    print(f"Cores: {NUM_PARALLEL_ENVS} | GPU: {device_target}")
    print(f"Seed Source: {SEED_CSV_PATH}")

    def make_env():
        return Monitor(LidarMazeEnv(size=20, seed_type="PRNG", max_steps=500, seed_csv_path=SEED_CSV_PATH))
    
    env = SubprocVecEnv([make_env for _ in range(NUM_PARALLEL_ENVS)])
    env = VecFrameStack(env, n_stack=4)
    
    model = PPO("MlpPolicy", env, verbose=0, device=device_target,
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=512, 
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
                policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])))
    
    start_time = time.time()
    progress_callback = ProgressBarCallback(TOTAL_TIMESTEPS)
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=progress_callback)
    duration = time.time() - start_time
    
    model.save(MODEL_NAME)
    print(f"\n✅ Training Complete in {duration/60:.2f} minutes.")
    print(f"📊 Total Mazes Encountered: {progress_callback.episode_count}")
    print(f"🏆 Successes: {progress_callback.success_count} | ❌ Failures: {progress_callback.failure_count}")
    success_rate = (progress_callback.success_count / progress_callback.episode_count * 100) if progress_callback.episode_count > 0 else 0
    print(f"📈 Success Rate: {success_rate:.1f}%")
    print(f"📈 Average Steps per Maze: {TOTAL_TIMESTEPS / progress_callback.episode_count:.1f}")

    # EVALUATION
    print("\n--- RUNNING EVALUATION ---")
    eval_env = DummyVecEnv([lambda: Monitor(LidarMazeEnv(size=20, seed_type="PRNG", max_steps=500, seed_csv_path=SEED_CSV_PATH))])
    eval_env = VecFrameStack(eval_env, n_stack=4)
    mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=200, deterministic=True)  # More episodes for consistency check
    
    print(f"Final Score: {mean_reward:.2f} (+/- {std_reward:.2f})")
    
    # Calculate consistency metrics
    if std_reward < 30 and mean_reward > 70:
        print("🏆 EXCELLENT: High score with low variance - proper generalization achieved!")
    elif mean_reward > 50:
        print("✅ GOOD: Decent performance but high variance - partial generalization")
    else:
        print("❌ POOR: Low score - needs more training or hyperparameter tuning")