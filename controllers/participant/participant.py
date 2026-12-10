"""Pehlivan: NAO controller for the Humanoid Robot Wrestling Competition.

- Finds the opponent by its color (blue or red) in the top camera image.
- Walks towards it with the inverse-kinematics gait of the utils (like the Fatima demo) to push it out of
  the ring or knock it down.
- Backs off when the bottom camera sees the wooden floor outside the ring right in front of its feet.
- Gets up after a fall (utils.FallDetection, like the David demo).
"""

import sys
import cv2
import numpy as np
from controller import Robot
sys.path.append('..')
from utils.fall_detection import FallDetection
from utils.gait_manager import GaitManager


class Pehlivan(Robot):
    VISION_PERIOD = 0.04  # s between two image analyses (cameras are enabled with the same period)
    SMALLEST_TURNING_RADIUS = 0.1  # m, turning radius used when the opponent is at the border of the image
    SEARCH_RADIUS = 0.05  # m, smaller than 0.1 m: the gait turns in place
    RETREAT_DURATION = 1.5  # s of walking backwards after seeing the edge of the ring

    def __init__(self):
        Robot.__init__(self)
        self.time_step = int(self.getBasicTimeStep())
        self.top_camera = self.getDevice('CameraTop')
        self.bottom_camera = self.getDevice('CameraBottom')
        for camera in [self.top_camera, self.bottom_camera]:
            camera.enable(int(self.VISION_PERIOD * 1000))
        self.fall_detector = FallDetection(self.time_step, self)
        self.gait_manager = GaitManager(self, self.time_step)
        # in the competition world, the red robot is named "participant" and the blue one "opponent"
        self.opponent_is_blue = self.getName() == 'participant'
        self.opponent_x = None  # horizontal position of the opponent in the image, in [-1, 1]
        self.last_seen_side = 1  # sign of opponent_x when the opponent was last seen
        self.edge_ahead = False
        self.last_vision_time = -1
        self.retreat_end_time = 0

    def run(self):
        while self.step(self.time_step) != -1:
            self.gait_manager.update_theta()
            self.fall_detector.check()  # blocks until the robot is back on its feet
            t = self.getTime()
            if t - self.last_vision_time >= self.VISION_PERIOD:
                self.last_vision_time = t
                self.opponent_x = self.locate_opponent()
                self.edge_ahead = self.detect_edge()
            if self.edge_ahead:
                self.retreat_end_time = t + self.RETREAT_DURATION
            if t < self.retreat_end_time:
                self.gait_manager.command_to_motors(heading_angle=np.pi)  # walk backwards
            elif self.opponent_x is None:  # turn in place towards the side where the opponent was last seen
                self.gait_manager.command_to_motors(desired_radius=self.last_seen_side * self.SEARCH_RADIUS)
            else:  # walk towards the opponent, the more it is on the side, the sharper the turn (R > 0: right)
                self.last_seen_side = 1 if self.opponent_x >= 0 else -1
                radius = self.SMALLEST_TURNING_RADIUS / self.opponent_x if abs(self.opponent_x) > 1e-3 else None
                self.gait_manager.command_to_motors(desired_radius=radius)

    @staticmethod
    def hsv_image(camera):
        bgra = np.frombuffer(camera.getImage(), np.uint8).reshape((camera.getHeight(), camera.getWidth(), 4))
        return cv2.cvtColor(cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR), cv2.COLOR_BGR2HSV)

    def locate_opponent(self):
        """Returns the horizontal position of the opponent in the top camera image in [-1, 1], None if not seen."""
        hsv = self.hsv_image(self.top_camera)
        if self.opponent_is_blue:
            mask = cv2.inRange(hsv, (100, 150, 60), (125, 255, 255))
        else:  # the red of the robot (hue ~175) is distinct from the orange-red of the ring border (hue ~5)
            mask = cv2.inRange(hsv, (165, 150, 80), (180, 255, 255)) | cv2.inRange(hsv, (0, 150, 80), (2, 255, 255))
        columns = np.nonzero(mask)[1]
        if len(columns) < 15:
            return None
        return float(np.median(columns)) * 2 / mask.shape[1] - 1

    def detect_edge(self):
        """Returns True if the wooden floor around the ring fills the bottom of the bottom camera image."""
        hsv = self.hsv_image(self.bottom_camera)[70:]  # the lowest rows show the ground just in front of the feet
        wood = cv2.inRange(hsv, (3, 90, 40), (16, 255, 190))
        return np.count_nonzero(wood) > 0.3 * wood.size


# create the Robot instance and run main loop
wrestler = Pehlivan()
wrestler.run()
