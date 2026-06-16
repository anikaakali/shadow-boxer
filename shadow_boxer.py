"""
Shadow Boxer — MediaPipe Tasks API (mediapipe >= 0.10)
------------------------------------------------------
Setup:
  pip install opencv-python mediapipe

Download the hand landmarker model (run once):
  curl -O https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

Then run:
  python shadow_boxer.py
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import random
import math
import os

from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

# ── Model path ───────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "hand_landmarker.task not found.\n"
        "Download it with:\n"
        "  curl -O https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )

# ── Build landmarker (VIDEO mode — we supply timestamps ourselves) ────────────
options = HandLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.5,
)
landmarker = HandLandmarker.create_from_options(options)

# ── Constants ────────────────────────────────────────────────────────────────
W, H = 1280, 720
GAME_DURATION = 45          # seconds

# Colors (BGR)
BG_COLOR   = (10,  10,  10)
RED        = (0,   40,  220)
ORANGE     = (0,   140, 255)
CYAN       = (200, 230, 0)
WHITE      = (255, 255, 255)
YELLOW     = (0,   220, 255)
PURPLE     = (200, 80,  180)
DARK_RED   = (0,   20,  120)

# ── Helpers ──────────────────────────────────────────────────────────────────
def draw_glow_circle(frame, cx, cy, radius, color, thickness=2, layers=4):
    cx, cy = int(cx), int(cy)
    for i in range(layers, 0, -1):
        overlay = frame.copy()
        cv2.circle(overlay, (cx, cy), int(radius + i * 5), color,
                   max(1, thickness + i * 2))
        cv2.addWeighted(overlay, 0.07 * i, frame, 1 - 0.07 * i, 0, frame)
    cv2.circle(frame, (cx, cy), radius, color, thickness)
    inner_color = tuple(min(255, c + 80) for c in color)
    cv2.circle(frame, (cx, cy), max(1, radius - 4), inner_color, 1)


def draw_shockwave(frame, cx, cy, progress, color=ORANGE):
    cx, cy = int(cx), int(cy)
    r = int(120 * progress)
    alpha = max(0.0, 1.0 - progress) * 0.75
    overlay = frame.copy()
    cv2.circle(overlay, (cx, cy), r, ORANGE, 3)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    for i in range(8):
        a = (2 * math.pi / 8) * i
        x1 = int(cx + r * 0.4 * math.cos(a))
        y1 = int(cy + r * 0.4 * math.sin(a))
        x2 = int(cx + r * math.cos(a))
        y2 = int(cy + r * math.sin(a))
        ov2 = frame.copy()
        cv2.line(ov2, (x1, y1), (x2, y2), YELLOW, 2)
        cv2.addWeighted(ov2, alpha * 0.8, frame, 1 - alpha * 0.8, 0, frame)


def draw_text(frame, text, pos, scale=1.0, color=WHITE, thickness=2, shadow=True):
    x, y = int(pos[0]), int(pos[1])
    font = cv2.FONT_HERSHEY_DUPLEX
    if shadow:
        cv2.putText(frame, text, (x + 2, y + 2), font, scale, (0, 0, 0), thickness + 1)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness)


def draw_combo_pop(frame, combo, flash_alpha):
    if combo < 2 or flash_alpha <= 0:
        return
    labels = {2: "DOUBLE!", 3: "TRIPLE!", 4: "QUAD!", 5: "RAMPAGE!"}
    colors = {2: CYAN, 3: YELLOW, 4: ORANGE, 5: RED}
    label = labels.get(min(combo, 5), "MONSTER!")
    color = colors.get(min(combo, 5), RED)
    scale = 1.2 + combo * 0.12
    size  = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, scale, 3)[0]
    x = W // 2 - size[0] // 2
    y = int(H * 0.38 - flash_alpha * 30)
    overlay = frame.copy()
    draw_text(overlay, label, (x, y), scale, color, 3)
    cv2.addWeighted(overlay, flash_alpha, frame, 1 - flash_alpha, 0, frame)


def draw_scanlines(frame, spacing=4, alpha=0.06):
    overlay = frame.copy()
    for y in range(0, H, spacing):
        cv2.line(overlay, (0, y), (W, y), (0, 0, 0), 1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


_vignette = None
def get_vignette():
    global _vignette
    if _vignette is None:
        mask = np.zeros((H, W), dtype=np.float32)
        cx, cy = W // 2, H // 2
        for yy in range(H):
            for xx in range(W):
                d = math.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
                mask[yy, xx] = max(0.0, 1.0 - d * 0.7)
        _vignette = np.stack([mask] * 3, axis=-1)
    return _vignette


def fist_center(hand_landmarks):
    """Average of wrist + 4 knuckle bases — stable fist proxy."""
    ids = [0, 5, 9, 13, 17]
    xs = [hand_landmarks[i].x * W for i in ids]
    ys = [hand_landmarks[i].y * H for i in ids]
    return np.array([np.mean(xs), np.mean(ys)])


def draw_hud(frame, score, combo, time_left, hp, level):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (W, 68), (5, 5, 5), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.line(frame, (0, 68), (W, 68), DARK_RED, 1)

    draw_text(frame, f"SCORE  {score:06d}", (28, 48), 1.1, CYAN, 2)

    tc = RED if time_left < 10 else (YELLOW if time_left < 20 else WHITE)
    draw_text(frame, f"{int(time_left):02d}s", (W // 2 - 32, 50), 1.4, tc, 2)

    if combo >= 2:
        bar_w = min(combo * 28, 190)
        cv2.rectangle(frame, (W // 2 - 95, 22), (W // 2 - 95 + bar_w, 50), ORANGE, -1)
        draw_text(frame, f"x{combo}", (W // 2 + 105, 46), 1.0, ORANGE, 2)

    draw_text(frame, "HP ", (W - 230, 48), 0.9, WHITE, 2)
    for i in range(5):
        c = RED if i < hp else (30, 30, 30)
        cv2.rectangle(frame, (W - 185 + i * 34, 18), (W - 165 + i * 34, 56), c, -1)
        cv2.rectangle(frame, (W - 185 + i * 34, 18), (W - 165 + i * 34, 56), WHITE, 1)

    draw_text(frame, f"LV{level}", (W - 55, 48), 0.8, YELLOW, 2)


# ── Target ────────────────────────────────────────────────────────────────────
class Target:
    COLORS = {"normal": RED, "fast": ORANGE, "big": PURPLE, "combo": CYAN}
    POINTS = {"normal": 10,  "fast": 20,     "big": 5,      "combo": 30}

    def __init__(self, level=1):
        margin = 100
        self.x = random.randint(margin, W - margin)
        self.y = random.randint(margin + 80, H - margin)
        self.kind = random.choices(
            ["normal", "fast", "big", "combo"], weights=[50, 25, 15, 10]
        )[0]
        self.radius = {"normal": 45, "fast": 32, "big": 65, "combo": 40}[self.kind]
        self.color  = self.COLORS[self.kind]
        self.points = self.POINTS[self.kind]
        self.born   = time.time()
        speed = {"normal": 0, "fast": 3 + level * 0.5, "big": 0, "combo": 1.5}[self.kind]
        angle = random.uniform(0, 2 * math.pi)
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed
        self.lifetime = max(1.5, {"normal": 3.0, "fast": 2.0, "big": 4.0, "combo": 2.5}[self.kind] - level * 0.1)
        self.alive    = True
        self.hit      = False
        self.hit_time = None
        self.phase    = random.uniform(0, 2 * math.pi)

    def update(self):
        if self.hit:
            return
        self.x += self.vx
        self.y += self.vy
        if self.x < 60 or self.x > W - 60:  self.vx *= -1
        if self.y < 80 or self.y > H - 60:  self.vy *= -1
        if time.time() - self.born > self.lifetime:
            self.alive = False

    def draw(self, frame):
        if not self.alive:
            return
        if self.hit:
            dt = time.time() - self.hit_time
            draw_shockwave(frame, self.x, self.y, min(1.0, dt * 3))
            return

        age   = time.time() - self.born
        frac  = age / self.lifetime
        pulse = 0.5 + 0.5 * math.sin(time.time() * 6 + self.phase)
        warn  = frac > 0.7
        alpha = (0.5 + 0.5 * pulse) if warn else 1.0

        # glow + ring
        draw_glow_circle(frame, self.x, self.y, self.radius, self.color, 2, 3)

        # inner fill
        ov = frame.copy()
        cv2.circle(ov, (int(self.x), int(self.y)), self.radius - 4, self.color, -1)
        cv2.addWeighted(ov, 0.22 * alpha, frame, 1 - 0.22 * alpha, 0, frame)

        # crosshair
        cx, cy = int(self.x), int(self.y)
        arm = self.radius - 12
        cv2.line(frame, (cx - arm, cy), (cx + arm, cy), WHITE, 1)
        cv2.line(frame, (cx, cy - arm), (cx, cy + arm), WHITE, 1)

        # type label
        label = {"fast": "FAST", "big": "TANK", "combo": "COMBO"}.get(self.kind, "")
        if label:
            draw_text(frame, label, (cx - 22, cy + 5), 0.4, WHITE, 1, shadow=False)

        # lifetime arc (dot ring)
        bar_frac = 1.0 - frac
        for i in range(30):
            if i / 30 > bar_frac:
                break
            a = (2 * math.pi / 30) * i - math.pi / 2
            px = int(cx + (self.radius + 10) * math.cos(a))
            py = int(cy + (self.radius + 10) * math.sin(a))
            cv2.circle(frame, (px, py), 2, self.color, -1)


# ── Main ─────────────────────────────────────────────────────────────────────
def run():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, 60)

    score = 0; hp = 5; combo = 0; combo_timer = 0.0
    COMBO_WINDOW = 0.8
    combo_flash  = 0.0
    impact_flash = 0.0

    prev_pos   = {}   # hand_index -> np.array
    last_punch = {}   # hand_index -> float (timestamp)
    PUNCH_THRESH = 1800   # pixels/sec
    PUNCH_COOL   = 0.15   # sec

    targets = []; popups = []
    state = "intro"; start_time = None
    level = 1; hits_total = 0

    frame_ts_ms = 0   # monotonic ms counter for VIDEO mode

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        now = time.time()

        # ── MediaPipe Tasks: detect hands ────────────────────────────────────
        # VIDEO mode requires a strictly-increasing timestamp in milliseconds
        frame_ts_ms += 33   # ~30 fps safe increment; real dt would also work
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        detection = landmarker.detect_for_video(mp_image, frame_ts_ms)

        punch_events = []

        for idx, hand_lms in enumerate(detection.hand_landmarks):
            pos = fist_center(hand_lms)

            if idx in prev_pos:
                dt_frame = 1.0 / 30.0      # approx; good enough for velocity
                vel = np.linalg.norm(pos - prev_pos[idx]) / dt_frame
                cool = now - last_punch.get(idx, 0)
                if vel > PUNCH_THRESH and cool > PUNCH_COOL:
                    punch_events.append(pos.copy())
                    last_punch[idx] = now

            prev_pos[idx] = pos.copy()

            # draw hand overlay
            cx, cy = int(pos[0]), int(pos[1])
            cv2.circle(frame, (cx, cy), 18, ORANGE, 2)
            cv2.circle(frame, (cx, cy), 5,  ORANGE, -1)
            for kid in [5, 9, 13, 17]:
                kx = int(hand_lms[kid].x * W)
                ky = int(hand_lms[kid].y * H)
                cv2.circle(frame, (kx, ky), 5, WHITE, -1)

        # ── State machine ────────────────────────────────────────────────────
        if state == "intro":
            ov = frame.copy()
            cv2.rectangle(ov, (W//2-360, H//2-160), (W//2+360, H//2+160), (5,5,5), -1)
            cv2.addWeighted(ov, 0.85, frame, 0.15, 0, frame)
            cv2.rectangle(frame, (W//2-360, H//2-160), (W//2+360, H//2+160), DARK_RED, 2)
            draw_text(frame, "SHADOW BOXER",        (W//2-270, H//2-80), 2.2, RED,    3)
            draw_text(frame, "Punch the targets!",  (W//2-200, H//2),    0.9, WHITE,  2)
            draw_text(frame, "Chain hits to COMBO", (W//2-210, H//2+45), 0.85, CYAN,  2)
            draw_text(frame, "Throw a punch to start", (W//2-240, H//2+100), 0.85, YELLOW, 2)
            if punch_events:
                state = "playing"
                start_time = time.time()
                targets = [Target(level) for _ in range(4)]

        elif state == "playing":
            time_left = GAME_DURATION - (now - start_time)
            if time_left <= 0 or hp <= 0:
                state = "gameover"
                continue

            level = 1 + hits_total // 10

            # spawn
            active = sum(1 for t in targets if t.alive and not t.hit)
            while active < min(3 + level, 7):
                targets.append(Target(level)); active += 1

            # update & expire
            for t in targets:
                was_alive = t.alive
                t.update()
                if was_alive and not t.alive and not t.hit:
                    hp = max(0, hp - 1)
                    impact_flash = 0.35

            targets = [t for t in targets if t.alive or (t.hit and now - t.hit_time < 0.5)]

            # punch → hit detection
            for ppos in punch_events:
                px, py = int(ppos[0]), int(ppos[1])
                for t in targets:
                    if t.hit or not t.alive:
                        continue
                    dist = math.hypot(px - t.x, py - t.y)
                    if dist < t.radius + 15:
                        t.hit = True; t.hit_time = now
                        combo = (combo + 1) if (now - combo_timer < COMBO_WINDOW) else 1
                        combo_timer = now; combo_flash = 1.0
                        pts = t.points * combo
                        score += pts; hits_total += 1; impact_flash = 0.5
                        popups.append([t.x, t.y - 20, f"+{pts}",
                                       YELLOW if combo == 1 else ORANGE, now])
                        break

            # decay
            if combo and now - combo_timer > COMBO_WINDOW * 2:
                combo = 0
            combo_flash  = max(0.0, combo_flash  - 1.0 / 20)
            impact_flash = max(0.0, impact_flash - 1.0 / 15)

            # flash tint
            if impact_flash > 0:
                ov = frame.copy()
                ov[:] = (0, 60, 180)
                cv2.addWeighted(ov, impact_flash * 0.12, frame, 1 - impact_flash * 0.12, 0, frame)

            for t in targets:
                t.draw(frame)

            # score popups
            for p in popups:
                age_p = now - p[4]
                if age_p >= 0.8: continue
                a = 1.0 - age_p / 0.8
                ov = frame.copy()
                draw_text(ov, p[2], (int(p[0]), int(p[1] - age_p * 60)), 1.0, p[3], 2)
                cv2.addWeighted(ov, a, frame, 1 - a, 0, frame)
            popups = [p for p in popups if now - p[4] < 0.8]

            draw_combo_pop(frame, combo, combo_flash)
            draw_scanlines(frame)
            draw_hud(frame, score, combo, time_left, hp, level)

        elif state == "gameover":
            ov = frame.copy()
            cv2.rectangle(ov, (0, 0), (W, H), (0, 0, 0), -1)
            cv2.addWeighted(ov, 0.70, frame, 0.30, 0, frame)
            draw_text(frame, "GAME OVER",              (W//2-220, H//2-80), 2.5, RED,   4)
            draw_text(frame, f"SCORE  {score:06d}",    (W//2-230, H//2),    1.3, CYAN,  2)
            draw_text(frame, f"Hits: {hits_total}  LV{level}", (W//2-150, H//2+60), 0.9, WHITE, 2)
            draw_text(frame, "Q = quit    P = play again", (W//2-240, H//2+115), 0.85, YELLOW, 2)

        # vignette
        frame = (frame.astype(np.float32) * get_vignette()).clip(0, 255).astype(np.uint8)
        cv2.imshow("SHADOW BOXER", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p") and state == "gameover":
            score=0; hp=5; combo=0; targets=[]; popups=[]; hits_total=0; level=1
            start_time = time.time(); state = "playing"

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()