"""Early version 2: a rectangle that moves left and right on a black background.

Controls:
    A / Left arrow   move left
    D / Right arrow  move right
    Esc              quit
"""

import pygame

WIDTH, HEIGHT = 800, 600
FPS = 60

BLACK = (0, 0, 0)
RECT_COLOUR = (40, 110, 255)

RECT_WIDTH, RECT_HEIGHT = 90, 60
MOVE_SPEED = 360.0  # pixels per second


def read_movement():
    keys = pygame.key.get_pressed()

    direction = 0
    if keys[pygame.K_LEFT] or keys[pygame.K_a]:
        direction -= 1
    if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
        direction += 1

    return direction


def main():
    pygame.init()

    try:
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Early Version 2 - Lateral Movement (A/D or Arrows)")
        clock = pygame.time.Clock()

        rectangle = pygame.Rect(0, 0, RECT_WIDTH, RECT_HEIGHT)
        rectangle.center = (WIDTH // 2, HEIGHT // 2)
        screen_rect = screen.get_rect()

        running = True
        while running:
            # Cap dt so a slow frame cannot make the rectangle jump too far.
            dt = min(clock.tick(FPS) / 1000.0, 0.05)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False

            direction = read_movement()
            rectangle.x += round(direction * MOVE_SPEED * dt)
            rectangle.clamp_ip(screen_rect)

            screen.fill(BLACK)
            pygame.draw.rect(screen, RECT_COLOUR, rectangle)
            pygame.display.flip()
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
