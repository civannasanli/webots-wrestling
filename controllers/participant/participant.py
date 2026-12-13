"""Pehlivan: NAO wrestler whose moves are chosen by a language model (LLM).

Several times per second, the controller describes what the robot sees in words (where the opponent is in the
camera image, how close it looks, whether the ring edge is ahead, how much time is left) and asks a local LLM,
served by Ollama, which move to make. The move is executed with the inverse-kinematics gait of the utils until the
LLM answers again. The LLM runs in a background thread, so the robot keeps walking while it thinks.

Two reflexes stay in code because they must be immediate: getting up after a fall and stepping back when the ring
edge is right in front of the feet.

Requirements: Ollama running on this computer with the model pulled (ollama pull qwen2.5:3b).
"""

import json
import os
import sys
import threading
import time
import urllib.request
import cv2
import numpy as np
from controller import Robot
sys.path.append('..')
from utils.fall_detection import FallDetection
from utils.gait_manager import GaitManager

OLLAMA_URL = os.environ.get('OLLAMA_URL', 'http://127.0.0.1:11434/api/chat')
LLM_MODEL = os.environ.get('LLM_MODEL', 'qwen2.5:3b')
# move -> arguments of GaitManager.command_to_motors (a radius > 0 turns right, a heading of pi walks backwards)
MOVES = {
    'forward': {},
    'forward_left': {'desired_radius': -0.3},
    'forward_right': {'desired_radius': 0.3},
    'turn_left': {'desired_radius': -0.05},
    'turn_right': {'desired_radius': 0.05},
    'backward': {'heading_angle': np.pi},
}
SYSTEM_PROMPT = """You are the brain of a NAO humanoid robot in a wrestling match against another NAO on a 2 m x 2 m ring.
Goal: push the opponent down or out of the ring without leaving the ring yourself, and keep moving.
Several times per second you receive what the robot sees and you choose its next move among: \
forward, forward_left, forward_right, turn_left, turn_right, backward.
Use the first of these rules that applies:
1. Ring edge right in front of your feet: backward.
2. Opponent not visible: turn_left if it was last seen on the left or never seen, \
turn_right if it was last seen on the right.
3. Opponent far to the left: turn_left. Opponent far to the right: turn_right.
4. Opponent slightly to the left: forward_left. Opponent slightly to the right: forward_right.
5. Opponent straight ahead: forward.
Answer in JSON with a short reason (at most 8 words) and the move."""


def situation_text(time_left, edge, opponent, move):
    """The situation as the LLM reads it, in the order of the rules (also used to write the examples)."""
    return f'Time left: {time_left:.0f} s.\nRing edge: {edge}\nOpponent: {opponent}\nCurrent move: {move}.'


# solved examples, one per rule and side, help a small model to apply the rules
EXAMPLES = [
    (situation_text(170, 'not ahead.', 'visible far to the right, at medium distance (position +0.70).', 'forward'),
     {'reason': 'rule 3: opponent far to the right', 'move': 'turn_right'}),
    (situation_text(165, 'not ahead.', 'visible far to the left, very close (position -0.80).', 'forward_left'),
     {'reason': 'rule 3: opponent far to the left', 'move': 'turn_left'}),
    (situation_text(160, 'not ahead.', 'visible slightly to the left, at medium distance (position -0.30).',
                    'turn_left'),
     {'reason': 'rule 4: opponent slightly to the left', 'move': 'forward_left'}),
    (situation_text(150, 'close ahead.', 'visible slightly to the right, very close (position +0.25).', 'forward'),
     {'reason': 'rule 4: opponent slightly to the right', 'move': 'forward_right'}),
    (situation_text(120, 'not ahead.', 'not visible, last seen 3 s ago on the left.', 'forward'),
     {'reason': 'rule 2: last seen on the left', 'move': 'turn_left'}),
    (situation_text(90, 'right in front of your feet!', 'visible straight ahead, far away (position +0.05).',
                    'forward'),
     {'reason': 'rule 1: ring edge in front of my feet', 'move': 'backward'}),
    (situation_text(60, 'close ahead.', 'visible straight ahead, very close (position -0.08).', 'forward_left'),
     {'reason': 'rule 5: opponent straight ahead', 'move': 'forward'}),
]
ANSWER_SCHEMA = {
    'type': 'object',
    'properties': {'reason': {'type': 'string', 'maxLength': 60}, 'move': {'type': 'string', 'enum': list(MOVES)}},
    'required': ['reason', 'move'],
}


def ask_llm(situation):
    """Asks the LLM for the next move. Returns (move, reason, seconds), raises OSError or ValueError on failure."""
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]
    for example, answer in EXAMPLES:
        messages += [{'role': 'user', 'content': example}, {'role': 'assistant', 'content': json.dumps(answer)}]
    messages.append({'role': 'user', 'content': situation})
    body = {
        'model': LLM_MODEL,
        'messages': messages,
        'format': ANSWER_SCHEMA,
        'stream': False,
        'keep_alive': '1h',
        'options': {'temperature': 0, 'num_predict': 60},
    }
    request = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
    start = time.time()
    # long timeout: the first request loads the model, which can take more than a minute
    with urllib.request.urlopen(request, timeout=120) as response:
        answer = json.loads(json.loads(response.read())['message']['content'])
    if answer.get('move') not in MOVES:
        raise ValueError(f'invalid answer: {answer}')
    return answer['move'], answer.get('reason', ''), time.time() - start


class Pehlivan(Robot):
    VISION_PERIOD = 0.04  # s between two image analyses (cameras are enabled with the same period)
    RETREAT_DURATION = 1.5  # s of walking backwards after seeing the ring edge right in front of the feet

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
        self.opponent = None  # (horizontal position in the image in [-1, 1], apparent height in [0, 1]) if visible
        self.last_seen_time = None
        self.last_seen_x = 0
        self.wood = 0  # fraction of the bottom of the bottom camera image showing the floor outside the ring
        self.last_vision_time = -1
        self.retreat_end_time = 0
        self.move = None  # current move chosen by the LLM, None until its first answer: the robot stands still
        self.thinking = None  # thread waiting for the LLM
        self.answer = None  # (question, (move, reason, seconds)) or (question, error) written by the thread
        self.last_error = None

    def run(self):
        print(f'Pehlivan: moves chosen by {LLM_MODEL} ({OLLAMA_URL})', flush=True)
        while self.step(self.time_step) != -1:
            self.gait_manager.update_theta()
            self.fall_detector.check()  # reflex: blocks until the robot is back on its feet
            t = self.getTime()
            if t - self.last_vision_time >= self.VISION_PERIOD:
                self.last_vision_time = t
                self.see(t)
            self.think(t)
            if self.wood > 0.3:  # reflex: the ring edge is right in front of the feet
                self.retreat_end_time = t + self.RETREAT_DURATION
            if t < self.retreat_end_time:
                self.gait_manager.command_to_motors(heading_angle=np.pi)
            elif self.move is not None:
                self.gait_manager.command_to_motors(**MOVES[self.move])

    def see(self, t):
        self.opponent = self.locate_opponent()
        if self.opponent is not None:
            self.last_seen_time = t
            self.last_seen_x = self.opponent[0]
        self.wood = self.measure_wood()

    def think(self, t):
        """Applies the last answer of the LLM and asks it again about the current situation."""
        if self.thinking is not None and self.thinking.is_alive():
            return
        if self.answer is not None:
            question, result = self.answer
            if isinstance(result, Exception):
                if str(result) != self.last_error:
                    self.last_error = str(result)
                    print(f'[{t:6.2f} s] LLM error: {result}', flush=True)
            else:
                self.move, reason, seconds = result
                situation = question.replace('\n', ' | ')
                print(f'[{t:6.2f} s] {situation} -> {self.move} ({reason}) [{seconds * 1000:.0f} ms]', flush=True)
        question = self.describe(t)
        self.thinking = threading.Thread(target=self.ask, args=(question,), daemon=True)
        self.thinking.start()

    def ask(self, question):
        try:
            self.answer = (question, ask_llm(question))
        except (OSError, ValueError, KeyError) as error:
            self.answer = (question, error)

    def describe(self, t):
        """Describes the situation of the robot in words for the LLM."""
        if self.opponent is not None:
            x, height = self.opponent
            if abs(x) < 0.15:
                side = 'straight ahead'
            else:
                side = ('slightly' if abs(x) < 0.5 else 'far') + (' to the right' if x > 0 else ' to the left')
            distance = 'far away' if height < 0.35 else 'very close' if height > 0.6 else 'at medium distance'
            opponent = f'visible {side}, {distance} (position {x:+.2f}).'
        elif self.last_seen_time is None:
            opponent = 'not seen yet.'
        else:
            side = 'right' if self.last_seen_x > 0 else 'left'
            opponent = f'not visible, last seen {t - self.last_seen_time:.0f} s ago on the {side}.'
        edge = 'right in front of your feet!' if self.wood > 0.3 else 'close ahead.' if self.wood > 0.1 else 'not ahead.'
        return situation_text(max(0, 180 - t), edge, opponent, self.move or 'standing still')

    @staticmethod
    def hsv_image(camera):
        bgra = np.frombuffer(camera.getImage(), np.uint8).reshape((camera.getHeight(), camera.getWidth(), 4))
        return cv2.cvtColor(cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR), cv2.COLOR_BGR2HSV)

    def locate_opponent(self):
        """Finds the opponent by its color in the top camera image."""
        hsv = self.hsv_image(self.top_camera)
        if self.opponent_is_blue:
            mask = cv2.inRange(hsv, (100, 150, 60), (125, 255, 255))
        else:  # the red of the robot (hue ~175) is distinct from the orange-red of the ring border (hue ~5)
            mask = cv2.inRange(hsv, (165, 150, 80), (180, 255, 255)) | cv2.inRange(hsv, (0, 150, 80), (2, 255, 255))
        rows, columns = np.nonzero(mask)
        if len(columns) < 15:
            return None
        x = float(np.median(columns)) * 2 / mask.shape[1] - 1
        height = float(np.percentile(rows, 98) - np.percentile(rows, 2)) / mask.shape[0]
        return x, height

    def measure_wood(self):
        """Returns the fraction of the bottom of the bottom camera image showing the wooden floor outside the ring."""
        hsv = self.hsv_image(self.bottom_camera)[70:]  # the lowest rows show the ground just in front of the feet
        wood = cv2.inRange(hsv, (3, 90, 40), (16, 255, 190))
        return np.count_nonzero(wood) / wood.size


# create the Robot instance and run main loop
wrestler = Pehlivan()
wrestler.run()
