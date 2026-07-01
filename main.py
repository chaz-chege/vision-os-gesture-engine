"""
VISION OS V7 - Hand Gesture OS Control
---------------------------------------
Changelog from V6:
  - FIX: Hand left/right role assignment now uses MediaPipe's own handedness
    classifier instead of sorting by x-position. Position-sort swapped roles
    whenever your hands crossed paths; the classifier doesn't.
  - FIX: "Noisy" one-shot gestures (Escape, Start Menu, Volume, Brightness,
    Media) no longer compete with everyday hand poses. They only evaluate at
    all inside a "Command Session" that you enter deliberately by holding an
    open palm. This kills the "too many confusing gestures" collision problem
    without making every gesture take 2 seconds to fire.
  - NEW: GestureArmer - generic hold-to-confirm gate, reused everywhere a
    gesture needs to prove it's not just a hand passing through a pose on its
    way to somewhere else.
  - NEW: On-screen legend (always visible, compact) + full help overlay
    (toggle with 'h').
  - NEW: try/finally guarantees mouseUp() fires on crash/Ctrl+C - no more
    stuck "held down" left click if the script dies mid-drag.
  - NEW: Optional global panic hotkey (Ctrl+Alt+Q) via the `keyboard` package,
    so you can kill the app even if it just stole your window focus with
    win+d. Falls back to 'q' in the camera window if `keyboard` isn't
    installed.
  - PERF: Explicit lower capture resolution + CAP_DSHOW backend (Windows) to
    cut per-frame MediaPipe cost, which was almost certainly your real lag
    source, not gesture logic. FPS counter added so you can verify.

Requires: opencv-python, mediapipe, pyautogui, numpy
Optional: screen_brightness_control (brightness gestures)
Optional: keyboard (global panic hotkey; run as admin on Windows for it to
          hook reliably)
"""

import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import math
from collections import deque

# --- OPTIONAL: BRIGHTNESS CONTROL ---
try:
    import screen_brightness_control as sbc
    HAS_SBC = True
except ImportError:
    HAS_SBC = False
    print("WARNING: 'screen_brightness_control' not found. Brightness gestures disabled.")

# --- OPTIONAL: GLOBAL PANIC HOTKEY ---
try:
    import keyboard
    HAS_KEYBOARD = True
except ImportError:
    HAS_KEYBOARD = False
    print("WARNING: 'keyboard' not found. Panic hotkey disabled - only 'q' "
          "in the camera window will exit, and it needs window focus.")

# --- SYSTEM CONFIGURATION ---
pyautogui.FAILSAFE = False  # Handled safely by numpy bounds clamping
pyautogui.PAUSE = 0         # Zero forced delay between pyautogui calls


class Config:
    """Categorized settings. Tune here, not in the logic."""

    class Camera:
        WIDTH = 960          # Lower = faster MediaPipe inference. 960x540 is
        HEIGHT = 540          # a good speed/accuracy tradeoff on mid CPUs.
        TARGET_FPS = 30
        USE_DSHOW = True      # Windows only. Faster open, lower latency than MSMF.

    class Tracking:
        FRAME_MARGIN_X = 120
        FRAME_MARGIN_Y = 100
        STATE_BUFFER_SIZE = 5      # Frames required to confirm a finger state
        MODEL_COMPLEXITY = 1       # 0 = fastest/least accurate, 1 = balanced

        # Which MediaPipe handedness label is your "control" hand (cursor,
        # scroll, command gestures). The other label is the "click" hand
        # (pinch to left/right click) when both hands are visible.
        # Because we flip the camera for a mirror view, MediaPipe's label
        # may not match your anatomical hand - if roles feel backwards when
        # you test it, just flip this constant.
        PRIMARY_HAND_LABEL = "Right"

    class Cursor:
        PINCH_RATIO = 0.30
        CLICK_FREEZE_TIME = 0.2
        DEADZONE = 1.5

    class Gestures:
        # --- Arming delays: how long a pose must be held before it fires.
        # Kept short for things you do constantly, longer only where it
        # actually buys you collision-safety. This is the fix for "too
        # sensitive" - it is NOT a flat 1-2s tax on every gesture, because
        # that would make the app painful to use. See CommandSession below
        # for the actual structural fix.
        SCROLL_ARM = 0.20          # brief hold before auto-scroll engages
        SLEEP_ARM = 0.35           # thumbs-down hold before toggling sleep
        SESSION_ENTRY_HOLD = 0.40  # open-palm hold to enter Command Session
        SESSION_ACTION_ARM = 0.30  # hold time for a sub-gesture once inside

        # --- Command Session: the structural fix. Escape / Start / Volume /
        # Brightness / Media are ONLY checked while a session is active, and
        # a session only opens after a deliberate open-palm hold. Outside a
        # session those poses do nothing, so your hand transitioning through
        # them during normal use can't trigger anything.
        SESSION_TIMEOUT = 3.0          # session auto-closes after this long
        SESSION_ACTION_COOLDOWN = 0.4  # min gap between two discrete actions

        SWIPE_VELOCITY_THRESH = 90
        SCROLL_MAX_SPEED = 150
        COOLDOWN_DEFAULT = 1.0
        COOLDOWN_VOL = 0.12
        COOLDOWN_BRIGHT = 0.35   # brightness hits the OS driver - slower than a keypress


class MathUtils:
    @staticmethod
    def get_dist(p1, p2, w=1, h=1):
        return math.hypot((p1.x - p2.x) * w, (p1.y - p2.y) * h)


class Smoother1D:
    def __init__(self, alpha=0.2):
        self.value = 0.0
        self.alpha = alpha

    def update(self, target):
        self.value = self.value + self.alpha * (target - self.value)
        return self.value


class DynamicSmoother:
    """Dynamic EMA for 2D cursor movement, with a deadzone to kill micro-jitter."""

    def __init__(self, min_alpha=0.03, max_alpha=0.8, speed_scale=80.0):
        self.prev_x = None
        self.prev_y = None
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self.speed_scale = speed_scale

    def update(self, curr_x, curr_y):
        if self.prev_x is None or self.prev_y is None:
            self.prev_x, self.prev_y = curr_x, curr_y
            return curr_x, curr_y

        dist = math.hypot(curr_x - self.prev_x, curr_y - self.prev_y)
        if dist < Config.Cursor.DEADZONE:
            return self.prev_x, self.prev_y

        alpha = self.min_alpha + (self.max_alpha - self.min_alpha) * min(1.0, dist / self.speed_scale)
        smoothed_x = self.prev_x + alpha * (curr_x - self.prev_x)
        smoothed_y = self.prev_y + alpha * (curr_y - self.prev_y)
        self.prev_x, self.prev_y = smoothed_x, smoothed_y
        return smoothed_x, smoothed_y


class GestureArmer:
    """
    Generic hold-to-confirm gate. A gesture must be reported as the SAME
    name on consecutive calls for `delay` seconds before check() returns
    True. This is what stops a hand mid-transition between two real
    gestures from firing something neither one of you intended.
    """

    def __init__(self):
        self._current = {}   # key -> gesture name currently being held
        self._start = {}     # key -> time that hold started

    def check(self, key, gesture_name, delay):
        now = time.time()
        if gesture_name is None:
            self._current.pop(key, None)
            return False
        if self._current.get(key) != gesture_name:
            self._current[key] = gesture_name
            self._start[key] = now
            return False
        return (now - self._start.get(key, now)) >= delay

    def reset(self, key):
        self._current.pop(key, None)
        self._start.pop(key, None)


class HandAnalyzer:
    """Converts raw landmarks into stable, debounced finger states (hysteresis-filtered)."""

    def __init__(self):
        self.finger_history = [deque(maxlen=Config.Tracking.STATE_BUFFER_SIZE) for _ in range(4)]
        self.thumb_history = deque(maxlen=Config.Tracking.STATE_BUFFER_SIZE)
        self.current_fingers = [0, 0, 0, 0]
        self.current_thumb = 0

    def analyze(self, hand, w, h):
        lm = hand.landmark
        palm_h = MathUtils.get_dist(lm[0], lm[9], w, h)
        palm_w = MathUtils.get_dist(lm[5], lm[17], w, h)

        raw_fingers = [
            1 if MathUtils.get_dist(lm[0], lm[8], w, h) > palm_h * 1.3 else 0,
            1 if MathUtils.get_dist(lm[0], lm[12], w, h) > palm_h * 1.3 else 0,
            1 if MathUtils.get_dist(lm[0], lm[16], w, h) > palm_h * 1.25 else 0,
            1 if MathUtils.get_dist(lm[0], lm[20], w, h) > palm_h * 1.15 else 0,
        ]

        thumb_pinky_dist = MathUtils.get_dist(lm[4], lm[17], w, h)
        raw_thumb = 1 if thumb_pinky_dist > (palm_w * 1.5) else 0

        for i in range(4):
            self.finger_history[i].append(raw_fingers[i])
            if sum(self.finger_history[i]) == Config.Tracking.STATE_BUFFER_SIZE:
                self.current_fingers[i] = 1
            elif sum(self.finger_history[i]) == 0:
                self.current_fingers[i] = 0

        self.thumb_history.append(raw_thumb)
        if sum(self.thumb_history) == Config.Tracking.STATE_BUFFER_SIZE:
            self.current_thumb = 1
        elif sum(self.thumb_history) == 0:
            self.current_thumb = 0

        return self.current_fingers, self.current_thumb, lm


def assign_hands(results, w):
    """
    Return (control_hand, click_hand) landmark objects using MediaPipe's own
    handedness classification instead of raw x-position, so roles don't
    swap when your hands cross in frame. Falls back to x-sort in the rare
    case both hands get the same label.
    """
    landmarks_list = results.multi_hand_landmarks
    handedness_list = results.multi_handedness

    if len(landmarks_list) < 2:
        return None, None

    primary = Config.Tracking.PRIMARY_HAND_LABEL
    control_hand = click_hand = None

    for lm_hand, handedness in zip(landmarks_list, handedness_list):
        label = handedness.classification[0].label
        if label == primary and control_hand is None:
            control_hand = lm_hand
        else:
            click_hand = lm_hand

    if control_hand is None or click_hand is None:
        # Fallback: both hands got the same label (rare misclassification).
        hands_sorted = sorted(landmarks_list, key=lambda h: h.landmark[0].x)
        click_hand, control_hand = hands_sorted[0], hands_sorted[1]

    return control_hand, click_hand


class HUDManager:
    """All drawing/visual feedback, including the instruction legend."""

    LEGEND_ALWAYS = [
        "POINT index = move cursor      PINCH thumb+index = click/drag",
        "PINCH thumb+middle = right-click      FIST = freeze (clutch)",
        "INDEX+MIDDLE (thumb in) = scroll      OPEN PALM (hold) = Command Mode",
        "THUMBS DOWN (hold) = sleep toggle      [H] full gesture list  [Q] quit",
    ]

    LEGEND_SESSION = [
        "COMMAND MODE ACTIVE - swipe wrist to snap windows, or hold a shape:",
        "  Drop index only [_,1,1,1]      = Start Menu",
        "  Drop pinky only [1,1,1,_]      = Brightness (tip up/down)",
        "  Pinky only + thumb out         = Volume (tip up/down)",
        "  Index+pinky ('rock on')        = Media (swipe = skip, still = play/pause)",
        "  Index+middle + thumb out       = Escape",
    ]

    @staticmethod
    def draw_tracking_box(img, w, h):
        cv2.rectangle(img, (Config.Tracking.FRAME_MARGIN_X, Config.Tracking.FRAME_MARGIN_Y),
                      (w - Config.Tracking.FRAME_MARGIN_X, h - Config.Tracking.FRAME_MARGIN_Y),
                      (255, 0, 255), 2)

    @staticmethod
    def draw_status(img, text, color=(255, 255, 255), pos=(20, 70), scale=0.8):
        cv2.putText(img, text, (pos[0] + 2, pos[1] + 2), cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), 2)
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_DUPLEX, scale, color, 2)

    @staticmethod
    def draw_cursor(img, x, y, color=(255, 255, 0), radius=10):
        cv2.circle(img, (x, y), radius, color, cv2.FILLED)
        cv2.circle(img, (x, y), radius + 3, (0, 0, 0), 2)

    @staticmethod
    def _panel(img, lines, top, line_h=22, scale=0.5):
        h, w = img.shape[:2]
        pad = 10
        panel_h = line_h * len(lines) + pad * 2
        overlay = img.copy()
        cv2.rectangle(overlay, (0, top), (w, top + panel_h), (0, 0, 0), cv2.FILLED)
        cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
        for i, line in enumerate(lines):
            y = top + pad + (i + 1) * line_h - 6
            cv2.putText(img, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)

    @classmethod
    def draw_legend(cls, img, session_active, show_full_help):
        h, w = img.shape[:2]
        if show_full_help:
            lines = cls.LEGEND_ALWAYS + [""] + cls.LEGEND_SESSION
            cls._panel(img, lines, top=h - (len(lines) * 22 + 20))
        else:
            cls._panel(img, [cls.LEGEND_ALWAYS[0]], top=h - 42, scale=0.5)
        if session_active:
            cls._panel(img, cls.LEGEND_SESSION[:1], top=0, line_h=26, scale=0.6)

    @staticmethod
    def draw_fps(img, fps):
        cv2.putText(img, f"{fps:.0f} FPS", (img.shape[1] - 110, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


class GestureController:
    """Core state machine: stabilized finger states -> OS commands."""

    def __init__(self):
        self.cooldowns = {
            'play': 0, 'window_swipe': 0, 'vol': 0, 'bright': 0,
            'sys_keys': 0, 'right_click': 0, 'sleep': 0, 'media_swipe': 0,
            'discrete_action': 0,
        }
        self.wrist_history_x = deque(maxlen=10)
        self.wrist_history_y = deque(maxlen=10)

        self.is_sleeping = False
        self.armer = GestureArmer()

        self.session_active = False
        self.session_start = 0

        self.scroll_smoother = Smoother1D(alpha=0.15)

    # ---- helpers -----------------------------------------------------

    def _fire_discrete(self, now):
        """Call after any one-shot session action fires. Enforces a shared
        cooldown so one accidental extra frame can't double-fire, and closes
        the session so you must deliberately re-open your palm for the next
        action (prevents chained misfires during the hand's return to rest)."""
        self.cooldowns['discrete_action'] = now
        self.session_active = False
        self.armer.reset('session_sub')

    def _discrete_ready(self, now):
        return now - self.cooldowns['discrete_action'] > Config.Gestures.SESSION_ACTION_COOLDOWN

    # ---- session sub-gestures (only checked while session_active) ----

    def _handle_session_gestures(self, img, fingers, thumb_out, lm, now):
        name = None
        if fingers == [1, 1, 0, 0] and thumb_out:
            name = "escape"
        elif fingers == [0, 1, 1, 1]:
            name = "start"
        elif fingers == [1, 1, 1, 0]:
            name = "brightness"
        elif fingers == [0, 0, 0, 1] and thumb_out:
            name = "volume"
        elif fingers == [1, 0, 0, 1] and thumb_out:
            name = "media"

        if name is None:
            self.armer.reset('session_sub')
            return False

        armed = self.armer.check('session_sub', name, Config.Gestures.SESSION_ACTION_ARM)

        if name == "escape":
            HUDManager.draw_status(img, "ESCAPE (hold...)" if not armed else "ESCAPE", (255, 255, 255))
            if armed and self._discrete_ready(now):
                pyautogui.press('esc')
                self._fire_discrete(now)
            return True

        if name == "start":
            HUDManager.draw_status(img, "START MENU (hold...)" if not armed else "START MENU", (255, 255, 255))
            if armed and self._discrete_ready(now):
                pyautogui.press('win')
                self._fire_discrete(now)
            return True

        if name == "volume":
            HUDManager.draw_status(img, "VOLUME", (0, 255, 255))
            if armed and now - self.cooldowns['vol'] > Config.Gestures.COOLDOWN_VOL:
                if lm[4].y < lm[20].y:
                    pyautogui.press('volumeup')
                else:
                    pyautogui.press('volumedown')
                self.cooldowns['vol'] = now
                self.session_start = now  # keep session open while actively adjusting
            return True

        if name == "brightness" and HAS_SBC:
            HUDManager.draw_status(img, "BRIGHTNESS", (255, 255, 255))
            if armed and now - self.cooldowns['bright'] > Config.Gestures.COOLDOWN_BRIGHT:
                current = sbc.get_brightness(display=0)[0]
                if lm[8].y < lm[0].y - 0.2:
                    sbc.set_brightness(min(100, current + 5))
                elif lm[8].y > lm[0].y - 0.1:
                    sbc.set_brightness(max(0, current - 5))
                self.cooldowns['bright'] = now
                self.session_start = now
            return True

        if name == "media":
            HUDManager.draw_status(img, "MEDIA CONTROL", (255, 0, 255))
            if len(self.wrist_history_x) == self.wrist_history_x.maxlen and armed:
                dx = self.wrist_history_x[-1] - self.wrist_history_x[0]
                if dx > Config.Gestures.SWIPE_VELOCITY_THRESH and now - self.cooldowns['media_swipe'] > 1.0:
                    pyautogui.press('nexttrack')
                    self.cooldowns['media_swipe'] = now
                    self._fire_discrete(now)
                elif dx < -Config.Gestures.SWIPE_VELOCITY_THRESH and now - self.cooldowns['media_swipe'] > 1.0:
                    pyautogui.press('prevtrack')
                    self.cooldowns['media_swipe'] = now
                    self._fire_discrete(now)
                elif abs(dx) < 30 and self._discrete_ready(now):
                    pyautogui.press('playpause')
                    self._fire_discrete(now)
            return True

        return False

    # ---- main entry point ---------------------------------------------

    def process_system_gestures(self, img, fingers, thumb_out, lm, w, h, is_dragging):
        now = time.time()
        wx, wy = int(lm[0].x * w), int(lm[0].y * h)
        self.wrist_history_x.append(wx)
        self.wrist_history_y.append(wy)

        # --- SLEEP TOGGLE (thumbs down, held) ---
        sleep_pose = "sleep" if (sum(fingers) == 0 and lm[4].y > lm[0].y + 0.1) else None
        sleep_armed = self.armer.check('sleep', sleep_pose, Config.Gestures.SLEEP_ARM)
        if sleep_pose:
            if sleep_armed and now - self.cooldowns['sleep'] > Config.Gestures.COOLDOWN_DEFAULT:
                self.is_sleeping = not self.is_sleeping
                self.cooldowns['sleep'] = now
                if is_dragging:
                    pyautogui.mouseUp()
            HUDManager.draw_status(img, "TOGGLING SLEEP..." if not sleep_armed else "SLEEP TOGGLED", (0, 165, 255))
            return True, is_dragging

        if self.is_sleeping:
            HUDManager.draw_status(img, "SYSTEM ASLEEP : THUMBS DOWN TO WAKE", (0, 0, 255), scale=0.7)
            return True, is_dragging

        # --- COMMAND SESSION already open: sub-gestures + swipes ---
        if self.session_active:
            if now - self.session_start > Config.Gestures.SESSION_TIMEOUT:
                self.session_active = False
            else:
                if self._handle_session_gestures(img, fingers, thumb_out, lm, now):
                    return True, is_dragging

                if sum(fingers) == 4 and thumb_out:
                    HUDManager.draw_status(img, "COMMAND MODE (swipe to snap)", (255, 100, 100))
                    if len(self.wrist_history_x) == self.wrist_history_x.maxlen:
                        dx = self.wrist_history_x[-1] - self.wrist_history_x[0]
                        dy = self.wrist_history_y[-1] - self.wrist_history_y[0]
                        if now - self.cooldowns['window_swipe'] > Config.Gestures.COOLDOWN_DEFAULT:
                            if abs(dx) > abs(dy):
                                if dx > Config.Gestures.SWIPE_VELOCITY_THRESH:
                                    pyautogui.hotkey('win', 'right')
                                    self.cooldowns['window_swipe'] = now
                                elif dx < -Config.Gestures.SWIPE_VELOCITY_THRESH:
                                    pyautogui.hotkey('win', 'left')
                                    self.cooldowns['window_swipe'] = now
                            else:
                                if dy > Config.Gestures.SWIPE_VELOCITY_THRESH:
                                    pyautogui.hotkey('win', 'd')
                                    self.cooldowns['window_swipe'] = now
                                elif dy < -Config.Gestures.SWIPE_VELOCITY_THRESH:
                                    pyautogui.hotkey('win', 'up')
                                    self.cooldowns['window_swipe'] = now
                    return True, is_dragging

                if sum(fingers) == 0 and not thumb_out:
                    self.session_active = False  # fist closes the session early

        # --- CLUTCH (fist) ---
        if sum(fingers) == 0 and not thumb_out:
            HUDManager.draw_status(img, "CLUTCH (FROZEN)", (0, 0, 255))
            if is_dragging:
                pyautogui.mouseUp()
                is_dragging = False
            self.scroll_smoother.update(0)
            self.armer.reset('palm_session')
            return True, is_dragging

        # --- OPEN PALM: arm & enter Command Session ---
        if sum(fingers) == 4 and thumb_out:
            armed = self.armer.check('palm_session', "palm", Config.Gestures.SESSION_ENTRY_HOLD)
            if armed:
                self.session_active = True
                self.session_start = now
                HUDManager.draw_status(img, "COMMAND MODE ACTIVE", (255, 100, 100))
            else:
                HUDManager.draw_status(img, "HOLD TO ENGAGE...", (200, 200, 200))
            return True, is_dragging
        else:
            self.armer.reset('palm_session')

        # --- AUTO SCROLL (index+middle, thumb tucked) ---
        scroll_pose = "scroll" if (fingers == [1, 1, 0, 0] and not thumb_out) else None
        scroll_armed = self.armer.check('scroll', scroll_pose, Config.Gestures.SCROLL_ARM)
        if scroll_pose:
            if not scroll_armed:
                HUDManager.draw_status(img, "SCROLL (hold...)", (150, 150, 0))
                self.scroll_smoother.update(0)
                return True, is_dragging

            HUDManager.draw_status(img, "AUTO SCROLL", (255, 255, 0))
            hand_y = lm[9].y
            deadzone_top, deadzone_bottom = 0.40, 0.60
            target_speed = 0
            if hand_y < deadzone_top:
                intensity = (deadzone_top - hand_y) / deadzone_top
                target_speed = int(intensity * Config.Gestures.SCROLL_MAX_SPEED)
            elif hand_y > deadzone_bottom:
                intensity = (hand_y - deadzone_bottom) / (1.0 - deadzone_bottom)
                target_speed = -int(intensity * Config.Gestures.SCROLL_MAX_SPEED)

            actual_speed = int(self.scroll_smoother.update(target_speed))
            if abs(actual_speed) > 0:
                pyautogui.scroll(actual_speed)

            center_h = int(h / 2)
            scroll_offset = int((actual_speed / Config.Gestures.SCROLL_MAX_SPEED) * 100)
            cv2.line(img, (50, center_h), (50, center_h - scroll_offset), (255, 255, 0), 10)

            if is_dragging:
                pyautogui.mouseUp()
                is_dragging = False
            return True, is_dragging

        self.scroll_smoother.update(0)
        return False, is_dragging


class VisionOS:
    def __init__(self):
        backend = cv2.CAP_DSHOW if Config.Camera.USE_DSHOW else 0
        self.cap = cv2.VideoCapture(0, backend)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.Camera.WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.Camera.HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, Config.Camera.TARGET_FPS)

        if not self.cap.isOpened():
            raise RuntimeError(
                "Could not open webcam (index 0). Check that it's not in use "
                "by another app, and that your camera privacy settings allow it."
            )

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.8,
            min_tracking_confidence=0.8,
            model_complexity=Config.Tracking.MODEL_COMPLEXITY,
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.screen_w, self.screen_h = pyautogui.size()

        self.smoother = DynamicSmoother()
        self.analyzer = HandAnalyzer()
        self.gestures = GestureController()

        self.dragging = False
        self.frozen_x, self.frozen_y = self.screen_w / 2, self.screen_h / 2
        self.is_frozen = False
        self.pinch_start_time = 0

        self.show_help = False
        self.panic = False
        if HAS_KEYBOARD:
            keyboard.add_hotkey('ctrl+alt+q', self._trigger_panic)

    def _trigger_panic(self):
        self.panic = True

    def run(self):
        kill_switch_msg = "Ctrl+Alt+Q (works globally)" if HAS_KEYBOARD else "'q' in camera window ONLY"
        print("VISION OS V7 online.")
        print(f"-> Kill switch: {kill_switch_msg}")
        print("-> Press 'h' in the camera window for the full gesture list.")
        print("-> THUMBS DOWN (hold) to pause the system.")

        prev_t = time.time()
        fps = 0.0

        try:
            while self.cap.isOpened():
                if self.panic:
                    break

                success, img = self.cap.read()
                if not success:
                    break

                img = cv2.flip(img, 1)
                h, w, _ = img.shape

                now_t = time.time()
                dt = now_t - prev_t
                prev_t = now_t
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt)

                HUDManager.draw_tracking_box(img, w, h)

                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_rgb.flags.writeable = False
                results = self.hands.process(img_rgb)
                img_rgb.flags.writeable = True

                if not results.multi_hand_landmarks and self.dragging:
                    pyautogui.mouseUp()
                    self.dragging = False

                mode = 0
                control_hand = click_hand = None
                left_click_held = right_click_triggered = False

                if results.multi_hand_landmarks:
                    if len(results.multi_hand_landmarks) == 2:
                        control_hand, click_hand = assign_hands(results, w)
                        mode = 2
                        HUDManager.draw_status(img, "MODE: 2-HAND (PRO)", (0, 255, 0), (20, 30), 0.6)
                    else:
                        control_hand = results.multi_hand_landmarks[0]
                        mode = 1
                        HUDManager.draw_status(img, "MODE: 1-HAND", (255, 255, 0), (20, 30), 0.6)

                    # ---- click hand (2-hand mode) ----
                    if mode == 2 and click_hand is not None and not self.gestures.is_sleeping:
                        self.mp_draw.draw_landmarks(img, click_hand, self.mp_hands.HAND_CONNECTIONS)
                        lm = click_hand.landmark
                        palm_w = MathUtils.get_dist(lm[5], lm[17], w, h)
                        idx_pinch = (MathUtils.get_dist(lm[4], lm[8], w, h) / palm_w) < Config.Cursor.PINCH_RATIO
                        mid_pinch = (MathUtils.get_dist(lm[4], lm[12], w, h) / palm_w) < Config.Cursor.PINCH_RATIO
                        if idx_pinch:
                            left_click_held = True
                        if mid_pinch and not idx_pinch:
                            right_click_triggered = True

                    # ---- control hand ----
                    if control_hand is not None:
                        self.mp_draw.draw_landmarks(img, control_hand, self.mp_hands.HAND_CONNECTIONS)
                        fingers, thumb_out, lm = self.analyzer.analyze(control_hand, w, h)

                        gesture_handled, self.dragging = self.gestures.process_system_gestures(
                            img, fingers, thumb_out, lm, w, h, self.dragging
                        )

                        if not gesture_handled and not self.gestures.is_sleeping:
                            ix, iy = int(lm[8].x * w), int(lm[8].y * h)
                            mapped_x = np.interp(ix, [Config.Tracking.FRAME_MARGIN_X, w - Config.Tracking.FRAME_MARGIN_X], [0, self.screen_w])
                            mapped_y = np.interp(iy, [Config.Tracking.FRAME_MARGIN_Y, h - Config.Tracking.FRAME_MARGIN_Y], [0, self.screen_h])

                            if mode == 2:
                                if left_click_held or right_click_triggered:
                                    if not self.is_frozen:
                                        self.frozen_x, self.frozen_y = self.smoother.prev_x, self.smoother.prev_y
                                        self.is_frozen = True
                                    cursor_x, cursor_y = self.frozen_x, self.frozen_y
                                    HUDManager.draw_cursor(img, ix, iy, color=(0, 0, 255), radius=15)
                                else:
                                    self.is_frozen = False
                                    cursor_x, cursor_y = self.smoother.update(mapped_x, mapped_y)
                                    HUDManager.draw_cursor(img, ix, iy, color=(255, 255, 0), radius=10)

                            else:  # mode == 1
                                palm_w = MathUtils.get_dist(lm[5], lm[17], w, h)
                                idx_pinch = (MathUtils.get_dist(lm[4], lm[8], w, h) / palm_w) < Config.Cursor.PINCH_RATIO
                                mid_pinch = (MathUtils.get_dist(lm[4], lm[12], w, h) / palm_w) < Config.Cursor.PINCH_RATIO

                                if idx_pinch:
                                    left_click_held = True
                                    if not self.dragging:
                                        self.pinch_start_time = time.time()
                                    if (time.time() - self.pinch_start_time < Config.Cursor.CLICK_FREEZE_TIME
                                            and self.smoother.prev_x is not None):
                                        mapped_x, mapped_y = self.smoother.prev_x, self.smoother.prev_y
                                    HUDManager.draw_cursor(img, ix, iy, color=(0, 255, 0), radius=15)
                                else:
                                    HUDManager.draw_cursor(img, ix, iy, color=(255, 255, 0), radius=10)

                                if mid_pinch and not idx_pinch:
                                    right_click_triggered = True

                                cursor_x, cursor_y = self.smoother.update(mapped_x, mapped_y)

                            try:
                                pyautogui.moveTo(cursor_x, cursor_y, _pause=False)
                            except pyautogui.FailSafeException:
                                pass

                        HUDManager.draw_legend(img, self.gestures.session_active, self.show_help)

                if not self.gestures.is_sleeping:
                    if left_click_held:
                        HUDManager.draw_status(img, f"LEFT CLICK ({'LEFT HAND' if mode == 2 else '1-HAND'})",
                                                (0, 255, 0), (20, 110), 0.7)
                        if not self.dragging:
                            pyautogui.mouseDown()
                            self.dragging = True
                    else:
                        if self.dragging:
                            pyautogui.mouseUp()
                            self.dragging = False

                    if right_click_triggered and (time.time() - self.gestures.cooldowns['right_click'] > 0.5):
                        HUDManager.draw_status(img, "RIGHT CLICK", (0, 0, 255), (20, 150), 0.7)
                        pyautogui.rightClick()
                        self.gestures.cooldowns['right_click'] = time.time()

                if not results.multi_hand_landmarks:
                    HUDManager.draw_legend(img, self.gestures.session_active, self.show_help)

                HUDManager.draw_fps(img, fps)

                cv2.imshow("VISION OS V7", img)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                if key == ord('h'):
                    self.show_help = not self.show_help

        finally:
            # Guarantees the mouse button isn't left "stuck down" system-wide
            # no matter how this loop exits - crash, panic hotkey, or 'q'.
            if self.dragging:
                pyautogui.mouseUp()
            if HAS_KEYBOARD:
                keyboard.unhook_all_hotkeys()
            self.cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    app = VisionOS()
    app.run()