
import pygame
import math
import sys

pygame.init()

# =====================================================
# CONFIGURATION
# =====================================================

WIDTH = 1600
HEIGHT = 950

FPS = 60

BACKGROUND = (65, 73, 201)
WHITE = (255, 255, 255)
GREEN = (40, 240, 100)
RED = (255, 55, 55)

TRACK_WIDTH = 150

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("AI Racing Simulation")

clock = pygame.time.Clock()

font = pygame.font.SysFont("Arial", 30, bold=True)


# =====================================================
# MODEL COLOURS
# =====================================================

MODEL_COLOURS = {

    "myNetwork": (30, 100, 255),

    "model1": (255, 50, 50),

    "model2": (50, 220, 80),

    "model3": (219, 108, 70),

    "model4": (180, 80, 255)

}


# =====================================================
# TRACK CONTROL POINTS
# =====================================================

CONTROL_POINTS = [

    (80, 650),
    (80, 470),
    (220, 330),
    (380, 290),
    (550, 350),
    (700, 470),
    (850, 450),
    (920, 300),
    (1080, 260),
    (1250, 330),
    (1400, 350),
    (1510, 260),
    (1510, 100)

]


# =====================================================
# GENERATE SMOOTH TRACK
# =====================================================

def catmull_rom(points, samples=30):

    result = []

    for i in range(len(points) - 1):

        p0 = points[max(i - 1, 0)]
        p1 = points[i]
        p2 = points[i + 1]
        p3 = points[min(i + 2, len(points) - 1)]

        for j in range(samples):

            t = j / samples

            t2 = t * t
            t3 = t * t * t

            x = 0.5 * (
                2 * p1[0]
                + (-p0[0] + p2[0]) * t
                + (2*p0[0] - 5*p1[0] + 4*p2[0] - p3[0]) * t2
                + (-p0[0] + 3*p1[0] - 3*p2[0] + p3[0]) * t3
            )

            y = 0.5 * (
                2 * p1[1]
                + (-p0[1] + p2[1]) * t
                + (2*p0[1] - 5*p1[1] + 4*p2[1] - p3[1]) * t2
                + (-p0[1] + 3*p1[1] - 3*p2[1] + p3[1]) * t3
            )

            result.append((x, y))

    result.append(points[-1])

    return result


TRACK_POINTS = catmull_rom(CONTROL_POINTS)


# =====================================================
# CALCULATE TRACK LENGTH
# =====================================================

SEGMENT_LENGTHS = []

TOTAL_LENGTH = 0

for i in range(len(TRACK_POINTS) - 1):

    p1 = TRACK_POINTS[i]
    p2 = TRACK_POINTS[i + 1]

    length = math.dist(p1, p2)

    SEGMENT_LENGTHS.append(length)

    TOTAL_LENGTH += length


# =====================================================
# GET POSITION ON TRACK
# =====================================================

def get_track_position(progress):

    distance = progress * TOTAL_LENGTH

    for i, length in enumerate(SEGMENT_LENGTHS):

        if distance <= length:

            p1 = TRACK_POINTS[i]
            p2 = TRACK_POINTS[i + 1]

            t = distance / length

            x = p1[0] + (p2[0] - p1[0]) * t
            y = p1[1] + (p2[1] - p1[1]) * t

            angle = math.atan2(
                p2[1] - p1[1],
                p2[0] - p1[0]
            )

            return x, y, angle

        distance -= length

    x, y = TRACK_POINTS[-1]

    return x, y, 0


# =====================================================
# DRAW TRACK
# =====================================================

def draw_track():

    pygame.draw.lines(
        screen,
        WHITE,
        False,
        TRACK_POINTS,
        TRACK_WIDTH
    )

    # Rounded corners

    for point in TRACK_POINTS:

        pygame.draw.circle(
            screen,
            WHITE,
            (int(point[0]), int(point[1])),
            TRACK_WIDTH // 2
        )


# =====================================================
# CAR CLASS
# =====================================================

class Car:

    def __init__(
        self,
        name,
        colour,
        speed,
        lane_offset=0,
        crash_at=None
    ):

        self.name = name

        self.colour = colour

        self.speed = speed

        self.lane_offset = lane_offset

        self.crash_at = crash_at

        self.progress = 0

        self.x = 0
        self.y = 0

        self.angle = 0

        self.crashed = False

        self.finished = False

        self.ray_count = 13

        self.ray_length = 115

        self.crash_angle = 0

        self.update_position()


    # -------------------------------------------------
    # UPDATE POSITION
    # -------------------------------------------------

    def update_position(self):

        x, y, angle = get_track_position(self.progress)

        # Move sideways to create separate racing lanes

        perpendicular = angle + math.pi / 2

        self.x = (
            x + math.cos(perpendicular) * self.lane_offset
        )

        self.y = (
            y + math.sin(perpendicular) * self.lane_offset
        )

        self.angle = angle


    # -------------------------------------------------
    # UPDATE CAR
    # -------------------------------------------------

    def update(self, dt):

        if self.crashed or self.finished:

            return

        self.progress += self.speed * dt

        # Check crash

        if self.crash_at is not None:

            if self.progress >= self.crash_at:

                self.progress = self.crash_at

                self.update_position()

                self.crashed = True

                self.crash_angle = self.angle + math.radians(65)

                return

        # Check finish

        if self.progress >= 1:

            self.progress = 1

            self.update_position()

            self.finished = True

            return

        self.update_position()


    # -------------------------------------------------
    # DRAW SENSOR RAYS
    # -------------------------------------------------

    def draw_rays(self):

        for i in range(self.ray_count):

            relative_angle = math.radians(
                -145 + i * (290 / (self.ray_count - 1))
            )

            ray_angle = self.angle + relative_angle

            end_x = (
                self.x
                + math.cos(ray_angle) * self.ray_length
            )

            end_y = (
                self.y
                + math.sin(ray_angle) * self.ray_length
            )

            pygame.draw.line(
                screen,
                GREEN,
                (int(self.x), int(self.y)),
                (int(end_x), int(end_y)),
                2
            )

            pygame.draw.circle(
                screen,
                GREEN,
                (int(end_x), int(end_y)),
                4
            )


    # -------------------------------------------------
    # DRAW CAR
    # -------------------------------------------------

    def draw(self):

        self.draw_rays()

        length = 48
        width = 29

        corners = [

            (-length / 2, -width / 2),
            (length / 2, -width / 2),
            (length / 2 + 8, 0),
            (length / 2, width / 2),
            (-length / 2, width / 2)

        ]

        current_angle = (
            self.crash_angle
            if self.crashed
            else self.angle
        )

        rotated = []

        for px, py in corners:

            rx = (
                px * math.cos(current_angle)
                - py * math.sin(current_angle)
            )

            ry = (
                px * math.sin(current_angle)
                + py * math.cos(current_angle)
            )

            rotated.append((

                int(self.x + rx),
                int(self.y + ry)

            ))

        pygame.draw.polygon(
            screen,
            self.colour,
            rotated
        )

        # Windscreen

        wx = self.x + math.cos(current_angle) * 10

        wy = self.y + math.sin(current_angle) * 10

        pygame.draw.circle(
            screen,
            (190, 220, 255),
            (int(wx), int(wy)),
            7
        )

        # Crash indicator

        if self.crashed:

            pygame.draw.circle(
                screen,
                RED,
                (int(self.x), int(self.y)),
                32,
                3
            )


# =====================================================
# CREATE FIVE MODELS
# =====================================================

def create_cars():

    return [

        # Blue: narrowly loses

        Car(
            "myNetwork",
            MODEL_COLOURS["myNetwork"],
            speed=0.105,
            lane_offset=-36
        ),

        # Red: crashes

        Car(
            "model1",
            MODEL_COLOURS["model1"],
            speed=0.102,
            lane_offset=-18,
            crash_at=0.55
        ),

        # Green: crashes

        Car(
            "model2",
            MODEL_COLOURS["model2"],
            speed=0.100,
            lane_offset=0,
            crash_at=0.73
        ),

        # Orange: wins

        Car(
            "model3",
            MODEL_COLOURS["model3"],
            speed=0.106,
            lane_offset=18
        ),

        # Purple: crashes

        Car(
            "model4",
            MODEL_COLOURS["model4"],
            speed=0.105,
            lane_offset=36,
            crash_at=0.36
        )

    ]


cars = create_cars()


# =====================================================
# FINISH LINE
# =====================================================

def draw_finish_line():

    x, y, angle = get_track_position(1)

    perpendicular = angle + math.pi / 2

    dx = math.cos(perpendicular) * 75
    dy = math.sin(perpendicular) * 75

    start = (int(x - dx), int(y - dy))
    end = (int(x + dx), int(y + dy))

    pygame.draw.line(
        screen,
        (20, 20, 20),
        start,
        end,
        8
    )

    pygame.draw.line(
        screen,
        WHITE,
        start,
        end,
        4
    )


# =====================================================
# RACE LOOP
# =====================================================

running = True

race_finished = False

winner = None

while running:

    dt = clock.tick(FPS) / 1000

    # ---------------------------------------------
    # EVENTS
    # ---------------------------------------------

    for event in pygame.event.get():

        if event.type == pygame.QUIT:

            running = False

        if event.type == pygame.KEYDOWN:

            if event.key == pygame.K_ESCAPE:

                running = False

            if event.key == pygame.K_r:

                cars = create_cars()

                race_finished = False

                winner = None


    # ---------------------------------------------
    # UPDATE
    # ---------------------------------------------

    for car in cars:

        car.update(dt)


    # ---------------------------------------------
    # DETECT WINNER
    # ---------------------------------------------

    if not race_finished:

        for car in cars:

            if car.finished:

                winner = car

                race_finished = True

                break


    # ---------------------------------------------
    # DRAW BACKGROUND
    # ---------------------------------------------

    screen.fill(BACKGROUND)


    # ---------------------------------------------
    # DRAW TRACK
    # ---------------------------------------------

    draw_track()

    draw_finish_line()


    # ---------------------------------------------
    # DRAW CARS
    # ---------------------------------------------

    for car in cars:

        car.draw()


    # ---------------------------------------------
    # WINNER ANNOUNCEMENT
    # ---------------------------------------------

    if race_finished:

        winner_text = font.render(
            f"{winner.name} WINS!",
            True,
            winner.colour
        )

        screen.blit(
            winner_text,
            (WIDTH - 300, 30)
        )


    # ---------------------------------------------
    # DISPLAY
    # ---------------------------------------------

    pygame.display.flip()


# =====================================================
# EXIT
# =====================================================

pygame.quit()

sys.exit()
