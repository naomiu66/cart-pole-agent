import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import numpy as np
import torch
import torch.nn as nn
import os

base_dir = os.getcwd()
model_path = f"{base_dir}/RL/models/model1.pth"
video_path = f"{base_dir}/RL/videos/"

class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 5),
            nn.ReLU(),
            nn.Linear(5, 1)
        )
    def forward(self, state):
        return self.net(state)
    
model = PolicyNetwork()
model.load_state_dict(torch.load(model_path))
model.eval()
    
def choose_action(model, obs):
    with torch.no_grad():
        state = torch.as_tensor(obs, dtype=torch.float32)
        logit = model(state)

        prob = torch.sigmoid(logit)
        action = (prob > 0.5).long()

    return int(action.item())

env = gym.make("CartPole-v1", render_mode="rgb_array")
env = RecordVideo(
    env,
    video_folder=video_path,
    episode_trigger=lambda episode_id: True
)
obs, info = env.reset()
done = False

while not done:
    action = choose_action(model, obs)
    
    obs, reward, terminated, truncated, info = env.step(action)
    
    done = terminated or truncated
    
env.close()