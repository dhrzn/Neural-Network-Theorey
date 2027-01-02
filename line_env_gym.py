# line_env.py in gymnasium 

import gymnasium as gym
import random
import numpy as np


class LineEnv(gym.Env):
  def __init__(self):
    super().__init__()
    self.x = 0
    self.t = 0
    self.steps = 0


# ----------------------- observation ----------------------------------------
    #defining what the agents can observe [in this case it will observe where its located currently and where is the target]
    self.observation_space = gym.spaces.Box(
        low= -np.inf, #defining minimum possible position
        high= np.inf, #defining maximum possible position
        shape=(2,), #each observation contains two values arranged in 1D array (our situation is 1D)
        dtype=np.float32
    )


# --------------------- action -----------------------------------------------
    #defining action boundaries
    self.action_space = gym.spaces.Box(
    low=-1.0, #minimum push
    high=1.0, #max push
    shape=(1,),
    dtype=np.float32
)
   

#----------------------- reset ---------------------------------------------
  def reset(self, seed=None, options=None):
    super().reset(seed=seed)

    if seed is not None:
      self.action_space.seed(seed)

    random_x = self.np_random.uniform(-10,10) #this is what the random point agent starts with
    random_t = self.np_random.uniform(-10,10) #this is the target goal
    self.x = random_x
    self.t = random_t
    self.steps = 0 #reset the step counter for new episode
    observation = np.array([self.x, self.t], dtype=np.float32)
    info = {}
    return observation, info

# ---------------------- step ---------------------------------------------
  def step(self, action):
    movement = float(action[0])
    self.x = self.x + movement

    error = self.x - self.t
    reward_points = -abs(error)

    self.steps += 1
    terminated = abs(error) < 0.1
    truncated = self.steps >= 100

    observation = np.array([self.x, self.t], dtype=np.float32)
    info = {}
    return observation, reward_points, terminated, truncated, info
    

# ------------------ loop ---------------------------------------------
if __name__ == "__main__":
    env = LineEnv() #env builds the "LineEnv" class blue print with its own self.x and own things. basically all of the functions now live under env

    obs, info = env.reset(seed=43)
    for i in range(100):
      action = env.action_space.sample() #choses a random allowed action
      obs, reward, terminated, truncated, info = env.step(action)

      print(obs, reward, terminated, truncated, env.steps)
      if terminated or truncated:
        break

        
#note to self:
# __init__ defines the environment and the tules [tells the agent what it sees and which actions it can take]
#then reset starts a round by chosing random statring position (x) and target position (t) and gives the agent its first obsevration then takes a step after
 
