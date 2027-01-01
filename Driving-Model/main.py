import pygame

from car import Car
from track import Track
from raycasting import draw_rays, get_sensor_data


pygame.init()

WIDTH = 1200
HEIGHT = 800

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("AI Racing Simulator")

clock = pygame.time.Clock()


# Load track
track = Track()

# Create car at spawn position and orientation
car = Car(
    *track.spawn_position,
    angle=track.spawn_angle
)


running = True

show_rays = True

while running:

    dt = clock.tick(60) / 1000

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:

            # Reset car
            if event.key == pygame.K_r:
                car.reset(
                    *track.spawn_position,
                    angle=track.spawn_angle
                )

            # Toggle raycasting display
            if event.key == pygame.K_TAB:
                show_rays = not show_rays


    # Update car
    car.update(dt)


    # Check collisions
    if not track.is_car_on_road(car):

        car.reset(
            *track.spawn_position,
            angle=track.spawn_angle
        )


    # Get AI sensor inputs
    sensors = get_sensor_data(car, track)


    # Draw everything
    screen.fill((30, 30, 30))

    track.draw(screen)

    if show_rays:
        draw_rays(screen, car, track)

    car.draw(screen)

    pygame.display.flip()


pygame.quit()