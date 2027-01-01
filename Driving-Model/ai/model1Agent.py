import random
from collections import deque

import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

from ai.model1 import MyNetwork


class MyAgent:

    def __init__(self):

        # DEVICE

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # NETWORKS

        self.network = MyNetwork().to(self.device)

        self.target_network = MyNetwork().to(self.device)

        self.target_network.load_state_dict(
            self.network.state_dict()
        )

        self.target_network.eval()

        # OPTIMISER

        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=0.0003
        )

        self.loss_function = nn.SmoothL1Loss()

        # MEMORY

        self.memory = deque(maxlen=50000)

        self.batch_size = 64

        # DQN SETTINGS

        self.gamma = 0.99

        self.epsilon = 1.0

        self.epsilon_min = 0.05

        self.epsilon_decay = 0.995

        self.training_steps = 0

        self.target_update_frequency = 500

    # ==========================================
    # REWARD SYSTEM
    # ==========================================

    def calculate_reward(
        self,
        car,
        crashed,
        progress_delta=0,
        checkpoint_passed=False,
        finished=False,
        race_position=None,
        off_track=False,
        backwards=False,
        stationary=False
    ):

        # CRASH

        if crashed:
            return -10.0

        reward = 0.0

        # TRACK PROGRESS

        reward += progress_delta * 10.0

        # CHECKPOINTS

        if checkpoint_passed:
            reward += 5.0

        # SPEED

        speed_ratio = car.velocity / car.max_speed

        reward += 0.02 * max(0, speed_ratio)

        # OFF TRACK

        if off_track:
            reward -= 0.5

        # BACKWARDS

        if backwards:
            reward -= 0.1

        # STATIONARY

        if stationary:
            reward -= 0.05

        # FINISH

        if finished:
            reward += 100.0

        # RACE POSITION

        if race_position is not None:

            position_rewards = {
                1: 150.0,
                2: 100.0,
                3: 50.0,
                4: 20.0
            }

            reward += position_rewards.get(
                race_position, 0.0
            )

        return reward

    # ==========================================
    # ACTION SELECTION
    # ==========================================

    def select_action(self, state):

        if random.random() < self.epsilon:

            return random.randrange(5)

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        with torch.no_grad():

            q_values = self.network(state_tensor)

        return q_values.argmax().item()

    # ==========================================
    # MEMORY
    # ==========================================

    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        self.memory.append(
            (
                state,
                action,
                reward,
                next_state,
                done
            )
        )

    # ==========================================
    # LEARNING
    # ==========================================

    def learn(self):

        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(
            self.memory,
            self.batch_size
        )

        states, actions, rewards, next_states, dones = zip(
            *batch
        )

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

        # CURRENT Q VALUES

        current_q = self.network(states).gather(
            1,
            actions
        ).squeeze(1)

        # TARGET Q VALUES

        with torch.no_grad():

            next_q = self.target_network(
                next_states
            ).max(dim=1)[0]

            target_q = (
                rewards
                + self.gamma * next_q * (1 - dones)
            )

        # LOSS

        loss = self.loss_function(
            current_q,
            target_q
        )

        # OPTIMISATION

        self.optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.network.parameters(),
            10
        )

        self.optimizer.step()

        # UPDATE COUNTER

        self.training_steps += 1

        # TARGET NETWORK UPDATE

        if self.training_steps % self.target_update_frequency == 0:

            self.target_network.load_state_dict(
                self.network.state_dict()
            )

    # ==========================================
    # EPSILON DECAY
    # ==========================================

    def decay_epsilon(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    # ==========================================
    # SAVE
    # ==========================================

    def save(self, path):

        torch.save({

            "network": self.network.state_dict(),

            "target_network": self.target_network.state_dict(),

            "optimizer": self.optimizer.state_dict(),

            "epsilon": self.epsilon,

            "training_steps": self.training_steps

        }, path)

    # ==========================================
    # LOAD
    # ==========================================

    def load(self, path):

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=True
        )

        self.network.load_state_dict(
            checkpoint["network"]
        )

        self.target_network.load_state_dict(
            checkpoint["target_network"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        self.epsilon = checkpoint["epsilon"]

        self.training_steps = checkpoint["training_steps"]