import pygame
import os
import random
import math


class Track:

    def __init__(self, folder="tracks", track_file=None):

        self.folder = folder
        self.track_file = (
            os.path.basename(track_file)
            if track_file is not None
            else None
        )

        self.width = 1200
        self.height = 800

        self.track_files = [
            file for file in os.listdir(folder)
            if file.lower().endswith(
                (".png", ".jpg", ".jpeg")
            )
        ]

        if not self.track_files:
            raise ValueError("No tracks found!")

        if self.track_file is not None and self.track_file not in self.track_files:
            raise ValueError(
                f"Track {self.track_file!r} not found in {self.folder!r}."
            )

        self.load_random_track()


    def load_random_track(self):

        filename = (
            self.track_file
            if self.track_file is not None
            else random.choice(self.track_files)
        )

        self.load_track(filename)


    def load_track(self, filename):

        path = os.path.join(
            self.folder,
            filename
        )

        original_image = pygame.image.load(path)

        if pygame.display.get_surface() is not None:
            original_image = original_image.convert()

        # Find spawn marker before resizing
        spawn_points = []

        marker_colour = (30, 100, 255)

        green_colour = (0, 255, 0)

        for y in range(original_image.get_height()):

            for x in range(original_image.get_width()):

                colour = original_image.get_at((x, y))

                rgb = (colour.r, colour.g, colour.b)

                if rgb == marker_colour:

                    spawn_points.append((x, y))


        # Support the original green marker too
        if not spawn_points:

            for y in range(original_image.get_height()):

                for x in range(original_image.get_width()):

                    colour = original_image.get_at((x, y))

                    rgb = (colour.r, colour.g, colour.b)

                    if rgb == green_colour:

                        spawn_points.append((x, y))


        if not spawn_points:

            raise ValueError(
                f"No spawn marker found in {filename}. "
                "Expected blue (30, 100, 255) "
                "or green (0, 255, 0)."
            )


        # Calculate original spawn position
        average_x = sum(p[0] for p in spawn_points) / len(spawn_points)

        average_y = sum(p[1] for p in spawn_points) / len(spawn_points)


        # Scale spawn position
        scale_x = self.width / original_image.get_width()

        scale_y = self.height / original_image.get_height()

        self.spawn_position = (
            average_x * scale_x,
            average_y * scale_y
        )


        # Spawn orientation
        # 0 degrees = facing right
        self.spawn_angle = 90


        # Resize track
        self.image = pygame.transform.smoothscale(
            original_image,
            (self.width, self.height)
        )


        # Generate road collision mask
        self.road_mask = pygame.mask.from_threshold(
            self.image,
            (255, 255, 255),
            (35, 35, 35, 255)
        )


        # Include spawn marker in road mask
        # so the car doesn't immediately collide
        # with the marker itself.

        marker_radius = 18

        sx = int(self.spawn_position[0])
        sy = int(self.spawn_position[1])

        for y in range(
            max(0, sy - marker_radius),
            min(self.height, sy + marker_radius + 1)
        ):

            for x in range(
                max(0, sx - marker_radius),
                min(self.width, sx + marker_radius + 1)
            ):

                if (x - sx) ** 2 + (y - sy) ** 2 <= marker_radius ** 2:

                    self.road_mask.set_at((x, y), 1)


        print(f"Loaded track: {filename}")

        print(f"Spawn position: {self.spawn_position}")

        print(f"Spawn orientation: {self.spawn_angle}")


    def is_road(self, position):

        x = int(position[0])
        y = int(position[1])

        if not (
            0 <= x < self.width and
            0 <= y < self.height
        ):

            return False

        return bool(
            self.road_mask.get_at((x, y))
        )


    def is_car_on_road(self, car):

        points = car.get_collision_points()

        for point in points:

            if not self.is_road(point):

                return False

        return True

    def crossed_start_finish(self, previous_position, current_position):

        radians = math.radians(self.spawn_angle)
        forward_x = math.cos(radians)
        forward_y = -math.sin(radians)

        previous_x = previous_position[0] - self.spawn_position[0]
        previous_y = previous_position[1] - self.spawn_position[1]
        current_x = current_position[0] - self.spawn_position[0]
        current_y = current_position[1] - self.spawn_position[1]

        previous_distance = (
            previous_x * forward_x + previous_y * forward_y
        )
        current_distance = (
            current_x * forward_x + current_y * forward_y
        )

        if previous_distance >= 0 or current_distance < 0:
            return False

        fraction = previous_distance / (
            previous_distance - current_distance
        )
        crossing_x = (
            previous_position[0]
            + fraction * (current_position[0] - previous_position[0])
        )
        crossing_y = (
            previous_position[1]
            + fraction * (current_position[1] - previous_position[1])
        )

        lateral_x = crossing_x - self.spawn_position[0]
        lateral_y = crossing_y - self.spawn_position[1]
        lateral_distance = (
            lateral_x * math.sin(radians)
            + lateral_y * math.cos(radians)
        )

        return (
            abs(lateral_distance) <= 100
            and self.is_road((crossing_x, crossing_y))
        )

    def draw(self, screen):

        screen.blit(self.image, (0, 0))