"""Early version 4: a steerable car with friction, on a black background.

Controls:
    W / Up arrow      accelerate
    S / Down arrow    brake / reverse
    A / Left arrow    steer left
    D / Right arrow   steer right
    R                 reset the car
    Esc               quit

Friction is added to the steering model: when the throttle is released the
car gradually coasts to a stop instead of rolling forever.
"""

import math

import pygame

WIDTH, HEIGHT = 800, 600
FPS = 60

BLACK = (0, 0, 0)
MUTED_TEXT = (135, 145, 165)
CAR_COLOUR = (40, 110, 255)
WINDOW_COLOUR = (175, 220, 255)
REAR_WINDOW_COLOUR = (90, 155, 235)
WHEEL_COLOUR = (55, 60, 72)

ACCELERATION = 260.0  # pixels per second squared
MAX_SPEED = 360.0  # pixels per second
REVERSE_SPEED = 160.0  # pixels per second
TURN_SPEED = 170.0  # degrees per second at full speed
MIN_STEER_SPEED = 10.0  # the car must be moving to steer
FRICTION = 0.985  # speed multiplier per 60 Hz frame while coasting
STOP_SPEED = 1.0  # speeds below this are treated as a full stop


class Car:
    def __init__(self, x, y):
        self.start_position = pygame.Vector2(x, y)
        self.position = self.start_position.copy()
        self.angle = 0.0  # degrees; 0 points up, increasing turns clockwise
        self.speed = 0.0  # pixels per second; negative means reversing
        self.friction_enabled = True

    def reset(self):
        self.position.update(self.start_position)
        self.angle = 0.0
        self.speed = 0.0

    def heading(self):
        radians = math.radians(self.angle)
        return pygame.Vector2(math.sin(radians), -math.cos(radians))

    def update(self, throttle, steering, dt):
        # Throttle: +1 accelerates, -1 brakes/reverses, 0 coasts.
        self.speed += throttle * ACCELERATION * dt
        self.speed = max(-REVERSE_SPEED, min(self.speed, MAX_SPEED))

        # Friction: with no throttle the car loses speed over time and
        # eventually comes to rest.
        if throttle == 0:
            self.speed *= FRICTION ** (dt * FPS)
            if abs(self.speed) < STOP_SPEED:
                self.speed = 0.0

        # Steering only works while the car is moving. Turning is faster at
        # higher speed, and reverses direction when the car is in reverse.
        if abs(self.speed) > MIN_STEER_SPEED:
            turn_rate = TURN_SPEED * (self.speed / MAX_SPEED)
            self.angle = (self.angle + steering * turn_rate * dt) % 360

        self.position += self.heading() * self.speed * dt

        # Wrap around the window edges so the car never leaves the screen.
        self.position.x %= WIDTH
        self.position.y %= HEIGHT

    def _to_world(self, x, y, offset_x, offset_y):
        """Convert car-local (side, forward) coordinates to screen points."""
        radians = math.radians(self.angle)
        right = pygame.Vector2(math.cos(radians), math.sin(radians))
        forward = pygame.Vector2(math.sin(radians), -math.cos(radians))
        return self.position + (offset_x, offset_y) + right * x + forward * y

    def _polygon(self, points, offset_x, offset_y):
        return [self._to_world(x, y, offset_x, offset_y) for x, y in points]

    def _draw_at(self, surface, offset_x, offset_y):
        # Wheels first so the body sits on top of them.
        wheel_boxes = [
            (-20, 9, -14, 22),  # front left
            (14, 9, 20, 22),  # front right
            (-20, -22, -14, -9),  # rear left
            (14, -22, 20, -9),  # rear right
        ]
        for left, bottom, right, top in wheel_boxes:
            corners = [(left, bottom), (right, bottom), (right, top), (left, top)]
            pygame.draw.polygon(
                surface,
                WHEEL_COLOUR,
                self._polygon(corners, offset_x, offset_y),
            )

        body = [
            (-15, -27),
            (15, -27),
            (15, 17),
            (10, 28),
            (-10, 28),
            (-15, 17),
        ]
        pygame.draw.polygon(
            surface, CAR_COLOUR, self._polygon(body, offset_x, offset_y)
        )

        rear_window = [(-10, -19), (10, -19), (12, -11), (-12, -11)]
        pygame.draw.polygon(
            surface,
            REAR_WINDOW_COLOUR,
            self._polygon(rear_window, offset_x, offset_y),
        )

        windshield = [(-11, 5), (11, 5), (9, 15), (-9, 15)]
        pygame.draw.polygon(
            surface, WINDOW_COLOUR, self._polygon(windshield, offset_x, offset_y)
        )

    def draw(self, surface):
        # Draw wrapped copies so crossing a window edge looks seamless.
        for offset_x in (-WIDTH, 0, WIDTH):
            for offset_y in (-HEIGHT, 0, HEIGHT):
                self._draw_at(surface, offset_x, offset_y)


def read_controls():
    keys = pygame.key.get_pressed()

    throttle = 0
    if keys[pygame.K_w] or keys[pygame.K_UP]:
        throttle += 1
    if keys[pygame.K_s] or keys[pygame.K_DOWN]:
        throttle -= 1

    steering = 0
    if keys[pygame.K_a] or keys[pygame.K_LEFT]:
        steering -= 1
    if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
        steering += 1

    return throttle, steering


def draw_hud(surface, font, car):
    friction_state = "ON (the car coasts to a stop)" if car.friction_enabled else "OFF"
    lines = [
        "W/Up accelerate | S/Down brake/reverse | A/D or Arrows steer | R reset | Esc quit",
        f"Speed: {abs(car.speed):5.1f} px/s    Friction: {friction_state}",
    ]

    for index, text in enumerate(lines):
        rendered = font.render(text, True, MUTED_TEXT)
        surface.blit(rendered, (16, 12 + index * 24))


def main():
    pygame.init()

    try:
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Early Version 4 - Steering With Friction")
        clock = pygame.time.Clock()
        font = pygame.font.Font(None, 21)

        car = Car(WIDTH // 2, HEIGHT // 2)

        running = True
        while running:
            dt = min(clock.tick(FPS) / 1000.0, 0.05)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        car.reset()

            if not running:
                break

            throttle, steering = read_controls()
            car.update(throttle, steering, dt)

            screen.fill(BLACK)
            car.draw(screen)
            draw_hud(screen, font, car)
            pygame.display.flip()
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
