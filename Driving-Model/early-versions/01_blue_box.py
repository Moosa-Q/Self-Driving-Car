"""Early version 1: a blue box on a black background."""

import pygame

WIDTH, HEIGHT = 800, 600
FPS = 60

BLACK = (0, 0, 0)
BLUE = (40, 110, 255)

BOX_SIZE = 80


def main():
    pygame.init()

    try:
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Early Version 1 - Blue Box")
        clock = pygame.time.Clock()

        box = pygame.Rect(0, 0, BOX_SIZE, BOX_SIZE)
        box.center = (WIDTH // 2, HEIGHT // 2)

        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False

            screen.fill(BLACK)
            pygame.draw.rect(screen, BLUE, box)
            pygame.display.flip()

            clock.tick(FPS)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
