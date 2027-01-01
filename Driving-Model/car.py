import pygame
import math


class Car:

    def __init__(self, x, y, angle=0, colour=(30, 100, 255)):

        # Position
        self.x = float(x)
        self.y = float(y)

        # Direction
        self.angle = angle

        # Physics
        self.velocity = 0

        self.acceleration = 180
        self.max_speed = 420

        self.reverse_speed = 180

        self.friction = 0.985
        self.deceleration = 250

        self.steering_speed = 180

        # Appearance
        self.width = 40
        self.height = 22

        self.colour = colour

        self.original_image = pygame.Surface(
            (self.width, self.height),
            pygame.SRCALPHA
        )

        pygame.draw.polygon(
            self.original_image,
            self.colour,
            [
                (2, 2),
                (29, 2),
                (39, 11),
                (29, 20),
                (2, 20)
            ]
        )

        pygame.draw.polygon(
            self.original_image,
            (180, 220, 255),
            [
                (25, 5),
                (32, 11),
                (25, 17)
            ]
        )

        self.image = self.original_image

        self.rect = self.image.get_rect(
            center=(self.x, self.y)
        )


    def handle_input(self, dt):

        keys = pygame.key.get_pressed()

        throttle = 0
        steering = 0

        if keys[pygame.K_UP] or keys[pygame.K_w]:
            throttle = 1

        elif keys[pygame.K_DOWN] or keys[pygame.K_s]:
            throttle = -1

        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            steering = -1

        elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            steering = 1

        self.apply_controls(throttle, steering, dt)


    def apply_controls(self, throttle, steering, dt):

        if throttle > 0:

            self.velocity += self.acceleration * throttle * dt

        elif throttle < 0:

            self.velocity += self.acceleration * throttle * dt

        else:

            if self.velocity > 0:

                self.velocity = max(
                    0,
                    self.velocity - self.deceleration * dt
                )

            elif self.velocity < 0:

                self.velocity = min(
                    0,
                    self.velocity + self.deceleration * dt
                )


        self.velocity = max(
            -self.reverse_speed,
            min(self.velocity, self.max_speed)
        )


        if abs(self.velocity) > 1:

            direction = 1 if self.velocity > 0 else -1

            self.angle -= (
                steering *
                self.steering_speed *
                direction *
                dt
            )


        self.angle %= 360


    def update(self, dt, controls=None):

        if controls is None:

            self.handle_input(dt)

        else:

            throttle, steering = controls

            self.apply_controls(
                throttle,
                steering,
                dt
            )


        self.velocity *= self.friction ** (dt * 60)

        radians = math.radians(self.angle)

        self.x += math.cos(radians) * self.velocity * dt

        self.y -= math.sin(radians) * self.velocity * dt


        self.image = pygame.transform.rotate(
            self.original_image,
            self.angle
        )

        self.rect = self.image.get_rect(
            center=(self.x, self.y)
        )


    def get_collision_points(self):

        half_width = self.width / 2
        half_height = self.height / 2

        local_points = [

            (0, 0),

            (-half_width, -half_height),
            (half_width, -half_height),

            (-half_width, half_height),
            (half_width, half_height),

            (0, -half_height),
            (0, half_height),

            (-half_width, 0),
            (half_width, 0)

        ]

        radians = math.radians(self.angle)

        cos_a = math.cos(radians)
        sin_a = math.sin(radians)

        points = []

        for px, py in local_points:

            rotated_x = px * cos_a + py * sin_a
            rotated_y = -px * sin_a + py * cos_a

            points.append((
                self.x + rotated_x,
                self.y + rotated_y
            ))

        return points


    def draw(self, screen):

        screen.blit(self.image, self.rect)


    def reset(self, x, y, angle=0):

        self.x = float(x)
        self.y = float(y)

        self.angle = angle

        self.velocity = 0

        self.image = pygame.transform.rotate(
            self.original_image,
            self.angle
        )

        self.rect = self.image.get_rect(
            center=(self.x, self.y)
        )