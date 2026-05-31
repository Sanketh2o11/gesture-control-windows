"""
Hand gesture control for Spotify + Windows.

Architecture
------------
[ML-POWERED]   MediaPipe HandLandmarker detects 21 landmarks per hand each frame.
[RULE-BASED]   Pure geometric checks on those landmarks classify the gesture,
               a hold-frame counter filters out transient shapes, and a
               cooldown rate-limits the resulting Spotify / hotkey actions.
"""

import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import pyautogui
import spotipy
from dotenv import load_dotenv
from spotipy.oauth2 import SpotifyOAuth

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
COOLDOWN_SECONDS       = 1.5    # min seconds between actions
HOLD_FRAMES            = 10     # frames a gesture must be stable before firing
HISTORY_LENGTH         = 10     # position-history buffer size
SPREAD_THRESHOLD_RATIO = 0.18   # 18% of frame width for two-hand spread
VOLUME_STEP            = 10     # % volume change per gesture
THUMB_Y_THRESHOLD      = 0.10   # thumb tip distance from wrist (normalised)

MODEL_PATH = Path("hand_landmarker.task")
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

# MediaPipe landmark indices (0=wrist, 4=thumb tip, 8=index tip, …)
TIP_IDS = [4, 8, 12, 16, 20]
PIP_IDS = [3, 6, 10, 14, 18]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (0, 9), (9, 10), (10, 11), (11, 12),       # middle
    (0, 13), (13, 14), (14, 15), (15, 16),     # ring
    (0, 17), (17, 18), (18, 19), (19, 20),     # pinky
    (5, 9), (9, 13), (13, 17),                 # palm
]


# ---------------------------------------------------------------------------
# One-time model download (~8 MB)
# ---------------------------------------------------------------------------
def ensure_model():
    if not MODEL_PATH.exists():
        print("Downloading hand_landmarker.task model (~8 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded.")


# ---------------------------------------------------------------------------
# Spotify client (OAuth credentials loaded from .env)
# ---------------------------------------------------------------------------
load_dotenv()
sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
    scope="user-modify-playback-state user-read-playback-state",
))


# ---------------------------------------------------------------------------
# [ML-POWERED] Create a HandLandmarker in VIDEO mode
# ---------------------------------------------------------------------------
def create_landmarker():
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.75,
        min_hand_presence_confidence=0.70,
        min_tracking_confidence=0.65,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


# ---------------------------------------------------------------------------
# Draw 21 landmarks + skeletal connections
# ---------------------------------------------------------------------------
def draw_hand_landmarks(frame, landmarks, h, w):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 200, 0), 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, (255, 0, 0), -1)


# ---------------------------------------------------------------------------
# [RULE-BASED] Classify a single hand's pose from its landmarks
# ---------------------------------------------------------------------------
def classify_gesture(landmarks):
    # Four non-thumb fingers are extended when tip.y < pip.y (y grows downward)
    index  = landmarks[TIP_IDS[1]].y < landmarks[PIP_IDS[1]].y
    middle = landmarks[TIP_IDS[2]].y < landmarks[PIP_IDS[2]].y
    ring   = landmarks[TIP_IDS[3]].y < landmarks[PIP_IDS[3]].y
    pinky  = landmarks[TIP_IDS[4]].y < landmarks[PIP_IDS[4]].y

    # Thumb direction: tip vs wrist on the y-axis
    thumb_tip_y = landmarks[4].y
    wrist_y     = landmarks[0].y
    thumb_up    = thumb_tip_y < wrist_y - THUMB_Y_THRESHOLD
    thumb_down  = thumb_tip_y > wrist_y + THUMB_Y_THRESHOLD

    no_fingers = not (index or middle or ring or pinky)

    if index and middle and ring and pinky:             return "open_palm"
    if no_fingers and thumb_up:                          return "thumbs_up"
    if no_fingers and thumb_down:                        return "thumbs_down"
    if index and middle and not ring and not pinky:      return "peace"
    if index and middle and ring and not pinky:          return "three_fingers"
    if index and not middle and not ring and not pinky:  return "point"
    return "unknown"


# ---------------------------------------------------------------------------
# [RULE-BASED] Two-hand spread — index tips moving apart horizontally
# ---------------------------------------------------------------------------
def detect_spread(spread_history, frame_w):
    if len(spread_history) < 2:
        return False
    return (spread_history[-1] - spread_history[0]) > SPREAD_THRESHOLD_RATIO * frame_w


# ---------------------------------------------------------------------------
# Gesture → action mapping
# ---------------------------------------------------------------------------
GESTURE_ACTION = {
    "open_palm":      "play",       # 1 open palm  → play
    "two_open_palms": "pause",      # 2 open palms → pause
    "thumbs_up":      "volume_up",
    "thumbs_down":    "volume_down",
    "peace":          "next",
    "three_fingers":  "previous",
}


# ---------------------------------------------------------------------------
# Action execution. Errors are swallowed so the app never crashes mid-demo.
# ---------------------------------------------------------------------------
def execute_action(action, overlay):
    try:
        if action == "play":
            sp.start_playback()
            overlay["message"] = "▶  Playing"
        elif action == "pause":
            sp.pause_playback()
            overlay["message"] = "⏸  Paused"
        elif action == "next":
            sp.next_track()
            overlay["message"] = "⏭  Next Track"
        elif action == "previous":
            sp.previous_track()
            overlay["message"] = "⏮  Previous Track"
        elif action in ("volume_up", "volume_down"):
            playback = sp.current_playback()
            if playback and playback.get("device"):
                current = playback["device"]["volume_percent"]
                vol = (min(100, current + VOLUME_STEP) if action == "volume_up"
                       else max(0, current - VOLUME_STEP))
                sp.volume(vol)
                overlay["message"] = f"{'🔊' if action == 'volume_up' else '🔉'}  Volume {vol}%"
        elif action == "minimize":
            pyautogui.hotkey("win", "d")
            overlay["message"] = "Minimize All"
    except Exception:
        pass  # silent during presentation


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    ensure_model()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: cannot open webcam")
        return

    spread_history: deque = deque(maxlen=HISTORY_LENGTH)
    overlay          = {"message": ""}
    last_action_time = 0.0
    start_time       = time.time()

    # Hold-frame state — gesture must be stable HOLD_FRAMES before firing
    hold_gesture = "none"
    hold_count   = 0

    with create_landmarker() as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # mirror feed for natural interaction
            h, w, _ = frame.shape

            # [ML-POWERED] Run hand landmark detection on this frame
            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms    = int((time.time() - start_time) * 1000)
            result   = landmarker.detect_for_video(mp_image, ts_ms)

            num_hands       = len(result.hand_landmarks)
            current_gesture = "none"
            action          = None

            # --- Two-hand gestures ------------------------------------------
            if num_hands == 2:
                lm0, lm1 = result.hand_landmarks[0], result.hand_landmarks[1]
                draw_hand_landmarks(frame, lm0, h, w)
                draw_hand_landmarks(frame, lm1, h, w)

                g0 = classify_gesture(lm0)
                g1 = classify_gesture(lm1)

                if g0 == "open_palm" and g1 == "open_palm":
                    current_gesture = "two_open_palms"
                elif g0 == "point" and g1 == "point":
                    dist = abs(lm0[8].x - lm1[8].x) * w
                    spread_history.append(dist)
                    current_gesture = "spread_pending"
                    if detect_spread(spread_history, w):
                        action = "minimize"
                        spread_history.clear()
                else:
                    spread_history.clear()
                    current_gesture = "unknown"

            # --- Single-hand gestures ---------------------------------------
            elif num_hands == 1:
                spread_history.clear()
                lm = result.hand_landmarks[0]
                draw_hand_landmarks(frame, lm, h, w)
                current_gesture = classify_gesture(lm)

            # --- No hands ---------------------------------------------------
            else:
                spread_history.clear()
                hold_gesture, hold_count = "none", 0

            # --- Hold-frame stability gate (actionable gestures only) -------
            if current_gesture in GESTURE_ACTION:
                if current_gesture == hold_gesture:
                    hold_count += 1
                else:
                    hold_gesture, hold_count = current_gesture, 1
                if hold_count >= HOLD_FRAMES and action is None:
                    action = GESTURE_ACTION[hold_gesture]
            elif current_gesture != "spread_pending":
                hold_gesture, hold_count = "none", 0

            # --- Fire action (rate-limited by cooldown) ---------------------
            now = time.time()
            if action and (now - last_action_time) >= COOLDOWN_SECONDS:
                execute_action(action, overlay)
                last_action_time = now
                hold_count = 0   # release & re-hold required to fire again

            # --- Overlays ---------------------------------------------------
            label = hold_gesture if hold_gesture != "none" else current_gesture
            cv2.putText(frame, f"Gesture: {label}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # Hold progress bar (only while arming an actionable gesture)
            if 0 < hold_count < HOLD_FRAMES:
                bar_full = int(w * 0.3)
                bar_now  = int(bar_full * hold_count / HOLD_FRAMES)
                cv2.rectangle(frame, (10, 55), (10 + bar_full, 70), (60, 60, 60), -1)
                cv2.rectangle(frame, (10, 55), (10 + bar_now,  70), (0, 220, 255), -1)

            # Last action message (visible for 2 s after firing)
            if overlay["message"] and (now - last_action_time) < 2.0:
                cv2.putText(frame, overlay["message"], (10, 95),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 0), 2)

            # Cheat sheet (bottom-right)
            guide = [
                "1 palm  = Play       2 palms = Pause",
                "Thumb up / down = Volume +/-",
                "Peace = Next        3 fingers = Previous",
                "2x point spread = Minimize",
            ]
            for i, line in enumerate(guide):
                cv2.putText(frame, line, (w - 380, h - 20 - (len(guide)-1-i)*22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow("Gesture Control", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
