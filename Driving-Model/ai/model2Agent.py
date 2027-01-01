import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ai.model2 import MyNetwork


class MyAgent:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.network = MyNetwork().to(self.device)

        self.target_network = MyNetwork().to(self.device)

        self.target_network.load_state_dict(
            self.network.state_dict()
        )

        self.target_network.eval()

        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=0.001
        )

        self.loss_function = nn.SmoothL1Loss()

        self.memory = deque(maxlen=50000)

        self.batch_size = 64

        self.gamma = 0.99

        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995

        self.training_steps = 0

        self.target_update_frequency = 500

    # REWARD SYSTEM

    def calculate_reward(
        self,
        car,
        crashed=False,
        passed_checkpoint=False,
        overtook=False,
        finished_lap=False,
        lap_time=None,
        off_track=False,
        wrong_way=False,
        car_collision=False,
    ):

        if crashed:
            return -200.0

        # Small per-step time pressure so the car pushes for faster laps
        reward = -0.05

        # Forward velocity incentive aligned with track direction
        max_speed = max(getattr(car, "max_speed", 1.0), 1e-6)
        forward_speed = getattr(car, "forward_velocity", getattr(car, "velocity", 0.0))
        speed_ratio = max(0.0, forward_speed / max_speed)
        reward += 0.1 * speed_ratio

        if passed_checkpoint:
            reward += 50.0

        if overtook:
            reward += 20.0

        if finished_lap:
            lap_bonus = 1000.0
            if lap_time is not None and lap_time > 0:
                lap_bonus += 500.0 / lap_time
            reward += lap_bonus

        if off_track:
            reward -= 1.0

        if wrong_way:
            reward -= 5.0

        if car_collision:
            reward -= 10.0

        return reward

    # ACTION SELECTION

    def select_action(self, state):

        if random.random() < self.epsilon:

            return random.randrange(5)

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        self.network.eval()

        with torch.no_grad():

            q_values = self.network(state_tensor)

        self.network.train()

        return q_values.argmax().item()

    # MEMORY

    def remember(self, state, action, reward, next_state, done):

        self.memory.append(
            (state, action, reward, next_state, done)
        )

    # LEARNING

    def learn(self):

        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(
            self.memory,
            self.batch_size
        )

        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(
            np.array(states),
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.tensor(
            actions,
            dtype=torch.long,
            device=self.device
        ).unsqueeze(1)

        rewards = torch.tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        )

        next_states = torch.tensor(
            np.array(next_states),
            dtype=torch.float32,
            device=self.device
        )

        dones = torch.tensor(
            dones,
            dtype=torch.float32,
            device=self.device
        )

        self.network.train()

        current_q = self.network(states).gather(
            1, actions
        ).squeeze(1)

        with torch.no_grad():

            next_q = self.target_network(
                next_states
            ).max(dim=1)[0]

            target_q = (
                rewards + self.gamma * next_q * (1.0 - dones)
            )

        loss = self.loss_function(current_q, target_q)

        self.optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.network.parameters(),
            10
        )

        self.optimizer.step()

        self.training_steps += 1

        if self.training_steps % self.target_update_frequency == 0:

            self.target_network.load_state_dict(
                self.network.state_dict()
            )

    # EPSILON

    def decay_epsilon(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    # SAVE

    def save(self, path):

        torch.save({

            "network": self.network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "training_steps": self.training_steps

        }, path)

    # LOAD

    def load(self, path):

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=True
        )

        self.network.load_state_dict(checkpoint["network"])

        self.target_network.load_state_dict(
            checkpoint["target_network"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        self.epsilon = checkpoint["epsilon"]

        self.training_steps = checkpoint["training_steps"]