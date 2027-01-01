import os
import importlib
import numpy as np
import pygame

from car import Car
from track import Track
from raycasting import get_sensor_data, draw_rays


class Trainer:

    def __init__(
        self,
        model_names,
        render=False,
        track_file=None,
        evaluation=False,
        resume=False,
        model_colours=None
    ):

        if evaluation and resume:
            raise ValueError("Evaluation and resume training are mutually exclusive.")

        if not evaluation and not model_names:
            raise ValueError(
                "Training requires at least one selected model."
            )

        self.render = render
        self.evaluation = evaluation
        self.resume = resume
        self.model_colours = model_colours or {}

        if self.render:

            pygame.init()

            self.screen = pygame.display.set_mode(
                (1200, 800)
            )

            pygame.display.set_caption(
                "AI Racing - Multiple Models"
            )

            self.clock = pygame.time.Clock()

            self.status_font = pygame.font.Font(None, 24)

        self.track = Track(track_file=track_file)

        self.models = {}

        self.reward_history = {}

        self.episodes = 500

        self.max_steps = 3000

        self.dt = 1 / 60

        os.makedirs("models", exist_ok=True)

        # Load selected models

        for filename in model_names:

            model_name = os.path.splitext(filename)[0]

            agent_filename = (
                "myAgent" if model_name == "myNetwork"
                else model_name + "Agent"
            )

            agent_module = importlib.import_module(
                f"ai.{agent_filename}"
            )

            agent_class = next(
                cls for cls in vars(agent_module).values()
                if isinstance(cls, type)
                and cls.__module__ == agent_module.__name__
                and cls.__name__.endswith("Agent")
            )

            agent = agent_class()

            if self.evaluation or self.resume:
                checkpoint_path = os.path.join(
                    "models",
                    f"{model_name}.pth"
                )
                if not os.path.isfile(checkpoint_path):
                    raise FileNotFoundError(
                        f"No saved checkpoint found for {model_name}: "
                        f"{checkpoint_path}"
                    )

                agent.load(checkpoint_path)
                if self.evaluation:
                    agent.epsilon = 0.0

            colour = self.model_colours.get(
                model_name,
                (255, 255, 255)
            )

            car = Car(
                *self.track.spawn_position,
                angle=self.track.spawn_angle,
                colour=colour
            )

            self.models[model_name] = {

                "agent": agent,

                "car": car,

                "reward": 0,

                "crashed": False,

                "laps": 0,

                "previous_position": self.track.spawn_position,

                "colour": colour

            }

            self.reward_history[model_name] = []

            print(f"Loaded {model_name} and {agent_filename}")

    # STATE

    def get_state(self, car):

        sensors = get_sensor_data(
            car,
            self.track
        )

        velocity = car.velocity / car.max_speed

        return np.array(
            sensors + [velocity],
            dtype=np.float32
        )

    # ACTIONS

    def decode_action(self, action):

        actions = {

            0: (1, 0),

            1: (1, -1),

            2: (1, 1),

            3: (0, 0),

            4: (0, 0)

        }

        return actions[action]

    # RESET

    def reset_models(self):

        for model in self.models.values():

            model["car"].reset(
                *self.track.spawn_position,
                self.track.spawn_angle
            )

            model["reward"] = 0

            model["crashed"] = False

            model["laps"] = 0

            model["previous_position"] = self.track.spawn_position

    # RENDER

    def render_frame(self, states, episode, step):

        for event in pygame.event.get():

            if event.type == pygame.QUIT:

                return False

        self.screen.fill((30, 30, 30))

        self.track.draw(self.screen)

        for name, model in self.models.items():

            car = model["car"]

            if not model["crashed"]:

                draw_rays(
                    self.screen,
                    car,
                    self.track,
                    sensor_data=states[name][:7]
                )

            car.draw(self.screen)

        active_cars = sum(
            not model["crashed"]
            for model in self.models.values()
        )
        status = self.status_font.render(
            f"Episode {episode}/{self.episodes}  "
            f"Step {step}/{self.max_steps}  "
            f"Active cars: {active_cars}",
            True,
            (255, 255, 255)
        )
        background = pygame.Surface(status.get_size(), pygame.SRCALPHA)
        background.fill((0, 0, 0, 170))
        self.screen.blit(background, (8, 8))
        self.screen.blit(status, (12, 9))

        pygame.display.flip()

        self.clock.tick(60)

        return True

    # SAVE

    def save_models(self):

        for name, model in self.models.items():

            path = f"models/{name}.pth"

            model["agent"].save(path)

    def save_reward_plot(self):

        if not any(self.reward_history.values()):
            return

        if not pygame.font.get_init():
            pygame.font.init()

        width = 1200
        height = 720
        left = 90
        top = 70
        plot_width = 820
        plot_height = 540
        right = left + plot_width
        bottom = top + plot_height

        surface = pygame.Surface((width, height))
        surface.fill((255, 255, 255))

        title_font = pygame.font.SysFont("Arial", 28)
        label_font = pygame.font.SysFont("Arial", 18)
        tick_font = pygame.font.SysFont("Arial", 15)

        title = title_font.render("Reward per Episode", True, (25, 25, 25))
        surface.blit(title, (left, 20))

        all_rewards = [
            reward
            for rewards in self.reward_history.values()
            for reward in rewards
        ]
        min_reward = min(all_rewards)
        max_reward = max(all_rewards)
        padding = max((max_reward - min_reward) * 0.05, 1.0)
        min_reward -= padding
        max_reward += padding

        for tick in range(6):
            fraction = tick / 5
            y = top + round(plot_height * fraction)
            reward = max_reward - (max_reward - min_reward) * fraction
            surface.blit(
                tick_font.render(f"{reward:.1f}", True, (70, 70, 70)),
                (left - 65, y - 9)
            )
            pygame.draw.line(
                surface,
                (225, 225, 225),
                (left, y),
                (right, y),
                1
            )

        episode_count = max(
            len(rewards) for rewards in self.reward_history.values()
        )

        for tick in range(5):
            episode = 1 + round((episode_count - 1) * tick / 4)
            x = left + round(plot_width * tick / 4)
            surface.blit(
                tick_font.render(str(episode), True, (70, 70, 70)),
                (x - 10, bottom + 12)
            )

        pygame.draw.rect(
            surface,
            (60, 60, 60),
            (left, top, plot_width, plot_height),
            1
        )

        surface.blit(
            label_font.render("Episodes", True, (35, 35, 35)),
            (left + plot_width // 2 - 40, bottom + 42)
        )

        reward_label = label_font.render("Reward", True, (35, 35, 35))
        surface.blit(
            pygame.transform.rotate(reward_label, 90),
            (18, top + plot_height // 2 - 35)
        )

        for name, rewards in self.reward_history.items():
            if not rewards:
                continue

            points = []
            for index, reward in enumerate(rewards):
                x_fraction = (
                    index / (episode_count - 1)
                    if episode_count > 1
                    else 0
                )
                y_fraction = (
                    (max_reward - reward) / (max_reward - min_reward)
                )
                points.append((
                    left + round(plot_width * x_fraction),
                    top + round(plot_height * y_fraction)
                ))

            colour = self.models[name]["colour"]
            if len(points) == 1:
                pygame.draw.circle(surface, colour, points[0], 4)
            else:
                pygame.draw.lines(surface, colour, False, points, 3)

        legend_x = right + 35
        legend_y = top + 8
        for name, model in self.models.items():
            if not self.reward_history[name]:
                continue

            pygame.draw.line(
                surface,
                model["colour"],
                (legend_x, legend_y + 9),
                (legend_x + 28, legend_y + 9),
                4
            )
            surface.blit(
                label_font.render(name, True, (35, 35, 35)),
                (legend_x + 38, legend_y)
            )
            legend_y += 32

        pygame.image.save(surface, "models/reward_history.png")

    # TRAIN

    def train(self):

        for episode in range(1, self.episodes + 1):

            self.track.load_random_track()

            self.reset_models()

            states = {

                name: self.get_state(model["car"])

                for name, model in self.models.items()

            }

            for step in range(self.max_steps):

                for name, model in self.models.items():

                    if model["crashed"]:
                        continue

                    agent = model["agent"]

                    car = model["car"]

                    state = states[name]

                    # Select action

                    action = agent.select_action(state)

                    throttle, steering = self.decode_action(
                        action
                    )

                    # Update car

                    car.update(
                        self.dt,
                        controls=(throttle, steering)
                    )

                    current_position = (car.x, car.y)
                    lap_completed = self.track.crossed_start_finish(
                        model["previous_position"],
                        current_position
                    )
                    model["previous_position"] = current_position

                    # Collision detection

                    crashed = not self.track.is_car_on_road(car)

                    # Calculate individual reward

                    reward = agent.calculate_reward(
                        car,
                        crashed
                    )

                    if lap_completed and not crashed:
                        model["laps"] += 1
                        reward += 25.0

                    next_state = self.get_state(car)

                    # Store experience

                    if not self.evaluation:
                        agent.remember(
                            state,
                            action,
                            reward,
                            next_state,
                            crashed
                        )

                        # Train individual network

                        agent.learn()

                    model["reward"] += reward

                    states[name] = next_state

                    if crashed:

                        model["crashed"] = True

                # Render all cars

                if self.render:

                    if not self.render_frame(states, episode, step + 1):

                        if not self.evaluation:
                            self.save_models()
                            self.save_reward_plot()

                        pygame.quit()

                        return

                if (
                    self.evaluation
                    and not self.render
                    and (step + 1) % 300 == 0
                ):
                    active_cars = sum(
                        not model["crashed"]
                        for model in self.models.values()
                    )
                    print(
                        f"Evaluation progress: {step + 1}/{self.max_steps} "
                        f"steps; {active_cars} active cars.",
                        flush=True
                    )

                # Stop when everyone has crashed

                if all(
                    model["crashed"]
                    for model in self.models.values()
                ):

                    break

            # Episode finished

            print(f"\nEpisode {episode}/{self.episodes}")

            for name, model in self.models.items():

                agent = model["agent"]

                if not self.evaluation:
                    agent.decay_epsilon()

                self.reward_history[name].append(model["reward"])

                print(

                    f"{name}: "

                    f"Reward = {model['reward']:.2f} | "

                    f"Laps = {model['laps']} | "

                    f"Crashed = {model['crashed']} | "

                    f"Epsilon = {agent.epsilon:.3f}"

                )

            if not self.evaluation and episode % 25 == 0:

                self.save_models()

                self.save_reward_plot()

                print("Models and reward graph saved.")

        if not self.evaluation:
            self.save_models()
            self.save_reward_plot()

        if self.evaluation:
            print("\nEvaluation completed.")
        else:
            print("\nTraining completed.")

        if self.render:

            pygame.quit()