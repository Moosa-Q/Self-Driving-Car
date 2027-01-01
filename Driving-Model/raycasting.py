import pygame
import math


# Sensor angles relative to the car
RAY_ANGLES = [

    -90,
    -60,
    -30,
    0,
    30,
    60,
    90

]


MAX_DISTANCE = 200

RAY_STEP = 2


def cast_ray(car, track, angle):

    radians = math.radians(
        car.angle + angle
    )

    direction_x = math.cos(radians)

    direction_y = -math.sin(radians)


    distance = 0

    while distance < MAX_DISTANCE:

        distance += RAY_STEP

        x = car.x + direction_x * distance

        y = car.y + direction_y * distance

        if not track.is_road((x, y)):

            return distance, (x, y)


    # No boundary detected
    endpoint = (
        car.x + direction_x * MAX_DISTANCE,
        car.y + direction_y * MAX_DISTANCE
    )

    return MAX_DISTANCE, endpoint


def cast_rays(car, track):

    distances = []

    for angle in RAY_ANGLES:

        distance, endpoint = cast_ray(
            car,
            track,
            angle
        )

        distances.append(distance)

    return distances


def get_sensor_data(car, track):

    distances = cast_rays(car, track)

    # Normalise distances between 0 and 1
    normalised = [

        distance / MAX_DISTANCE

        for distance in distances

    ]

    return normalised


def draw_rays(screen, car, track, sensor_data=None):

    for index, angle in enumerate(RAY_ANGLES):

        if sensor_data is None:
            distance, endpoint = cast_ray(
                car,
                track,
                angle
            )
        else:
            distance = sensor_data[index] * MAX_DISTANCE
            radians = math.radians(car.angle + angle)
            endpoint = (
                car.x + math.cos(radians) * distance,
                car.y - math.sin(radians) * distance
            )

        start = (
            int(car.x),
            int(car.y)
        )

        end = (
            int(endpoint[0]),
            int(endpoint[1])
        )

        # Red = close to boundary
        # Green = further from boundary
        if distance < 50:

            colour = (255, 50, 50)

        else:

            colour = (50, 255, 100)


        pygame.draw.line(
            screen,
            colour,
            start,
            end,
            2
        )

        pygame.draw.circle(
            screen,
            colour,
            end,
            3
        )