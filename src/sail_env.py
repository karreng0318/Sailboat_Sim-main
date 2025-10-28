import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math
import matplotlib as plt


class SailboatEnv(gym.Env):

    def __init__(self):
        super().__init__()
        
        # Define observation space (e.g., vehicle's position and speed)
        self.observation_space = spaces.Box(
            low=np.array([-2*math.pi/3, -np.inf], dtype=np.float32),
            high=np.array([2*math.pi/3, np.inf], dtype=np.float32),
            shape=(2,),
            dtype=np.float32
        )
        self.Data_eta1 = np.array([])
        self.Data_nu1 = np.array([])
        self.Data_Vw1 = np.array([])
        self.Data_eta2 = np.array([])
        self.Data_nu2 = np.array([])
        self.Data_Vw2 = np.array([])
        self.Data_eta3 = np.array([])
        self.Data_nu3 = np.array([])
        self.Data_Course_d = np.array([])
        self.Data_Course_d_dot = np.array([])
        self.Data_Course_d_ddot = np.array([])


        
        # Define action space (e.g., discrete actions for movement)
        self.action_space = spaces.Box( low=np.array([0.25]), high=np.array([8]),shape=(1,), dtype=np.float32   )
    def _get_info(self):
        # Return any additional info you want to log, or just an empty dict
        return {}
    def _get_obs(self):
        # Concatenate all observation values into a single array
        return np.array([self.S.eta[2], self.S.nu[2]], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
         # Reset vehicle to initial state
        observation = self._get_obs()

        return observation

    def step(self, action):
        # Map action to vehicle movement
        
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self.S.set_wave_properties(0.1,.01,100)


        # Example of logging data (if needed)
        self.Data_T = np.append(getattr(self, 'Data_T', np.array([])), self.S.t)
        self.Data_eta1 = np.append(self.Data_eta1, self.S.eta[0])
        self.Data_nu1 = np.append(self.Data_nu1, self.S.nu[0])
        self.Data_Vw1 = np.append(self.Data_Vw1, self.S.Vw[0]) # Assuming Vw_sys is already a list/array or compatible
        self.Data_eta2 = np.append(self.Data_eta2, self.S.eta[1])
        self.Data_nu2 = np.append(self.Data_nu2, self.S.nu[1])
        self.Data_Vw2 = np.append(self.Data_Vw2, self.S.Vw[1])
        self.Data_eta3 = np.append(self.Data_eta3, self.S.eta[2])
        self.Data_nu3 = np.append(self.Data_nu3, self.S.nu[2])
        # If eta[3] and nu[3] exist, you can log them; otherwise, comment out
        # self.Data_eta4 = np.append(self.Data_eta4, self.S.eta[3])
        # self.Data_nu4 = np.append(self.Data_nu4, self.S.nu[3])
        self.Data_Course_d = np.append(self.Data_Course_d, self.S.course_d)
        self.Data_Course_d_dot = np.append(self.Data_Course_d_dot, self.S.course_d_dot)
        self.Data_Course_d_ddot = np.append(self.Data_Course_d_ddot, self.S.course_d_ddot)

        self.S.Path_Generator()
        self.S.Controller()
        self.S.System() # Updates Vw_sys, eta_sys, nu_sys, nu_dot_sys etc.
       # print(f"Vw_sys: {S1.Vw}")

        self.S.t += self.S.Ts
        observation = self._get_obs()

        reward = (self.S.roll_e)
        
            
        terminated = False # Example: set to True if a terminal condition is met
        truncated = False # Example: set to True if episode truncated (e.g., time limit)
        info = self._get_info()
        terminated = (self.S.t >= 100) or (np.abs(self.S.eta[2]) > 2.2)
        terminated = (self.S.t >= 100) 
        truncated = self.S.finished or self.S.eta[2] > math.pi
        truncated = self.S.finished
        return observation, reward, terminated, truncated, info

    def render(self):
        # Implement rendering logic if render_mode is "human" or "rgb_array"
        # For "human", you might print the vehicle's position
        
        if self.render_mode == "human":
            print(f"Sailboat at: ({self.S.eta[2]}, {self.S.nu[2]})")
        # For "rgb_array", return an array representing the visual state
        pass

    def close(self):
        # Clean up resources if necessary
        pass