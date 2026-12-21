"""
GameLearnerAI - lightweight screen-based learning prototype.
Windows 10+, Python 3.10+. No CUDA / ML frameworks.
Controls only the selected game window through keyboard input.
Use only with offline single-player games.
"""
import os
import sys
import json
import time
import random
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path

import numpy as np
import cv2
import mss
import pydirectinput

APP_DIR = Path(os.getenv("LOCALAPPDATA", str(Path.home()))) / "GameLearnerAI"
PROFILE_DIR = APP_DIR / "profiles"
PROFILE_DIR.mkdir(parents=True, exist_ok=True)

GAMES = ["Geometry Dash", "Minecraft", "ADOFAI", "FNAF PS", "UCN"]
ACTIONS = {
    "Geometry Dash": ["wait", "tap", "hold"],
    "Minecraft": ["wait", "forward", "jump_forward", "look_left", "look_right", "mine"],
    "ADOFAI": ["wait", "tap"],
    "FNAF PS": ["wait", "fan_off", "flash_left", "flash_right", "task"],
    "UCN": ["wait", "door_left", "door_right", "flash", "heater", "music_box"],
}
KEYS = {
    "wait": None, "tap": "space", "hold": "space",
    "forward": "w", "jump_forward": "space", "look_left": "left",
    "look_right": "right", "mine": None,
    "fan_off": "space", "flash_left": "a", "flash_right": "d",
    "task": "space", "door_left": "a", "door_right": "d",
    "flash": "ctrl", "heater": "1", "music_box": "m",
}
pydirectinput.PAUSE = 0.01
pydirectinput.FAILSAFE = False

class Learner:
    """Tiny tabular Q learner over coarse image features; persisted per game."""
    def __init__(self, game):
        self.game = game
        self.actions = ACTIONS[game]
        self.path = PROFILE_DIR / (self.safe_name(game) + ".json")
        self.q = {}
        self.epsilon = 0.72
        self.alpha = 0.16
        self.gamma = 0.82
        self.attempts = 0
        self.best_score = 0.0
        self.load()

    @staticmethod
    def safe_name(name):
        return name.lower().replace(" ", "_")

    def load(self):
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            if d.get("game") == self.game:
                self.q = d.get("q", {})
                self.epsilon = float(d.get("epsilon", 0.72))
                self.attempts = int(d.get("attempts", 0))
                self.best_score = float(d.get("best_score", 0))
        except (OSError, ValueError, TypeError):
            pass

    def save(self):
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({
                "game": self.game, "q": self.q, "epsilon": self.epsilon,
                "attempts": self.attempts, "best_score": self.best_score
            }), encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            pass

    def choose(self, state, rules):
        values = self.q.setdefault(state, [random.uniform(-0.15, 0.15) for _ in self.actions])
        scores = list(values)
        # Plain-English rules map to small, immediate policy nudges.
        rule = rules.lower()
        for i, action in enumerate(self.actions):
            if "dont spam" in rule or "don't spam" in rule or "stop spamming" in rule:
                if action in ("tap", "hold", "jump_forward", "flash", "flash_left", "flash_right"):
                    scores[i] -= 0.22
            if "jump earlier" in rule and action in ("tap", "jump_forward"):
                scores[i] += 0.55
            if "tap on beat" in rule and action == "tap":
                scores[i] += 0.5
            if "check left vent more" in rule and action in ("flash_left", "door_left"):
                scores[i] += 0.55
            if "check right vent more" in rule and action in ("flash_right", "door_right"):
                scores[i] += 0.55
            if "be cautious" in rule and action == "wait":
                scores[i] += 0.25
            if "move more" in rule and action in ("forward", "jump_forward"):
                scores[i] += 0.25
        if random.random() < self.epsilon:
            return random.randrange(len(self.actions))
        return int(np.argmax(scores))

    def learn(self, state, action_index, reward, next_state):
        old = self.q.setdefault(state, [0.0] * len(self.actions))[action_index]
        future = max(self.q.setdefault(next_state, [0.0] * len(self.actions)))
        self.q[state][action_index] = old + self.alpha * (reward + self.gamma * future - old)
        self.epsilon = max(0.12, self.epsilon * 0.9995)

def image_features(frame, previous):
    """Small, inexpensive features; no object-recognition model is used."""
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 70, 150)
    h, w = gray.shape
    # Split the view into a few broad zones. Quantization keeps the Q table small.
    brightness = float(gray.mean()) / 255.0
    edge_density = float(np.count_nonzero(edges)) / edges.size
    red = float(np.mean((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 168)))
    saturation = float(hsv[:, :, 1].mean()) / 255.0
    left_edges = float(np.count_nonzero(edges[:, :w//3])) / (h * (w//3))
    center_edges = float(np.count_nonzero(edges[:, w//3:2*w//3])) / (h * (w//3))
    right_edges = float(np.count_nonzero(edges[:, 2*w//3:])) / (h * (w//3))
    motion = 0.0
    if previous is not None and previous.shape == small.shape:
        motion = float(cv2.absdiff(gray, previous).mean()) / 255.0
    vals = [brightness, edge_density, red, saturation, left_edges, center_edges, right_edges, motion]
    # Quantize into 4 bins each; 8 features produce a compact string state.
    return tuple(min(3, int(max(0, x) * 4)) for x in vals), gray

class RegionOverlay(tk.Toplevel):
    def __init__(self, parent, callback):
        super().__init__(parent)
        self.callback = callback
        self.attributes("-fullscreen", True)
        self.attributes("-alpha", 0.28)
        self.attributes("-topmost", True)
        self.configure(bg="black")
        self.canvas = tk.Canvas(self, bg="black", cursor="cross", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(30, 30, anchor="nw", fill="white",
            font=("Segoe UI", 16, "bold"),
            text="Drag a rectangle around the game view. Press Esc to cancel.")
        self.start = None
        self.rect = None
        self.canvas.bind("<ButtonPress-1>", self.begin)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.finish)
        self.bind("<Escape>", lambda e: self.destroy())
        self.focus_force()

    def begin(self, e):
        self.start = (e.x_root, e.y_root)
        if self.rect:
            self.canvas.delete(self.rect)
        self.rect = self.canvas.create_rectangle(e.x, e.y, e.x, e.y,
                                                  outline="#00ff88", width=3)

    def drag(self, e):
        if self.start and self.rect:
            x0 = self.start[0] - self.winfo_rootx()
            y0 = self.start[1] - self.winfo_rooty()
            self.canvas.coords(self.rect, x0, y0, e.x, e.y)

    def finish(self, e):
        if not self.start:
            return
        x1, y1 = self.start
        x2, y2 = e.x_root, e.y_root
        left, top = min(x1, x2), min(y1, y2)
        width, height = abs(x2-x1), abs(y2-y1)
        if width >= 80 and height >= 60:
            self.callback({"left": left, "top": top, "width": width, "height": height})
        else:
            messagebox.showwarning("Region too small", "Select an area at least 80 × 60 pixels.")
        self.destroy()

class GameLearnerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("GameLearnerAI")
        self.root.geometry("720x600")
        self.root.minsize(650, 540)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.game = tk.StringVar(value=GAMES[0])
        self.status = tk.StringVar(value="Ready. Select a game and screen region.")
        self.attempt_text = tk.StringVar(value="0")
        self.time_text = tk.StringVar(value="0.0s")
        self.best_text = tk.StringVar(value="0.0s")
        self.skill_text = tk.StringVar(value="Clueless Beginner")
        self.region = None
        self.running = False
        self.paused = False
        self.learner = Learner(self.game.get())
        self.started_at = 0
        self.last_action_at = 0
        self.last_action = None
        self.last_state = None
        self.previous_gray = None
        self.attempt_start = 0
        self.last_frame = None
        self.last_motion = 0.0
        self._build()
        self.root.after(200, self.tick)

    def _build(self):
        pad = {"padx": 12, "pady": 6}
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)
        ttk.Label(main, text="GameLearnerAI", font=("Segoe UI", 20, "bold")).pack(anchor="w")
        ttk.Label(main, text="Lightweight offline game-learning prototype • CPU only",
                  foreground="#555").pack(anchor="w", pady=(0, 12))

        row = ttk.Frame(main)
        row.pack(fill="x", **pad)
        ttk.Label(row, text="Game:").pack(side="left")
        self.combo = ttk.Combobox(row, textvariable=self.game, values=GAMES,
                                  state="readonly", width=28)
        self.combo.pack(side="left", padx=8)
        self.combo.bind("<<ComboboxSelected>>", self.change_game)
        ttk.Button(row, text="Select Screen Region", command=self.select_region).pack(side="left", padx=8)

        controls = ttk.Frame(main)
        controls.pack(fill="x", **pad)
        self.start_btn = ttk.Button(controls, text="Start", command=self.start)
        self.start_btn.pack(side="left", padx=(0, 8))
        self.pause_btn = ttk.Button(controls, text="Pause", command=self.pause, state="disabled")
        self.pause_btn.pack(side="left", padx=8)
        self.stop_btn = ttk.Button(controls, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=8)

        stats = ttk.LabelFrame(main, text="Live Stats", padding=10)
        stats.pack(fill="x", **pad)
        for label, var in [("Current Attempt", self.attempt_text),
                           ("Survival Time", self.time_text),
                           ("Best Score", self.best_text),
                           ("Current Skill Level", self.skill_text)]:
            line = ttk.Frame(stats)
            line.pack(fill="x", pady=2)
            ttk.Label(line, text=label, width=22).pack(side="left")
            ttk.Label(line, textvariable=var, font=("Segoe UI", 10, "bold")).pack(side="left")

        coach = ttk.LabelFrame(main, text="Coach Rules (applied immediately)", padding=10)
        coach.pack(fill="both", expand=True, **pad)
        self.coach = tk.Text(coach, height=5, wrap="word", font=("Consolas", 10))
        self.coach.pack(fill="both", expand=True)
        self.coach.insert("1.0", "dont spam")
        ttk.Label(coach, text='Examples: "dont spam", "jump earlier", "check left vent more", "tap on beat", "be cautious"',
                  foreground="#555", wraplength=640).pack(anchor="w", pady=(5, 0))

        ttk.Label(main, textvariable=self.status, relief="sunken", anchor="w").pack(fill="x", pady=(10, 0))
        ttk.Label(main, text="Safety: use only in offline single-player. The agent sends keyboard inputs to the active game.",
                  foreground="#8a4b00", wraplength=660).pack(anchor="w", pady=(8, 0))

    def change_game(self, _=None):
        if self.running:
            self.stop()
        self.learner.save()
        self.learner = Learner(self.game.get())
        self.best_text.set(f"{self.learner.best_score:.1f}s")
        self.attempt_text.set(str(self.learner.attempts))
        self.skill_text.set(self.skill_name())
        self.status.set(f"Loaded {self.game.get()} profile.")

    def select_region(self):
        if self.running:
            messagebox.showinfo("Pause first", "Stop the agent before selecting a region.")
            return
        self.root.withdraw()
        def done(region):
            self.region = region
            self.root.deiconify()
            self.status.set(f"Screen region set: {region['width']} × {region['height']}.")
        def cancelled():
            self.root.deiconify()
        overlay = RegionOverlay(self.root, done)
        overlay.bind("<Destroy>", lambda e: self.root.after(100, lambda: self.root.deiconify()))
        self.status.set("Select the game area on screen.")

    def start(self):
        if not self.region:
            messagebox.showwarning("Screen region required", "Click Select Screen Region and drag around the game.")
            return
        if self.running:
            return
        self.running, self.paused = True, False
        self.attempt_start = time.time()
        self.started_at = self.attempt_start
        self.last_action_at = 0
        self.last_action = None
        self.last_state = None
        self.previous_gray = None
        self.learner.attempts += 1
        self.attempt_text.set(str(self.learner.attempts))
        self.pause_btn.configure(state="normal", text="Pause")
        self.stop_btn.configure(state="normal")
        self.status.set("Running. Keep the game window visible and focused.")
        self.tick()

    def pause(self):
        if not self.running:
            return
        self.paused = not self.paused
        self.pause_btn.configure(text="Resume" if self.paused else "Pause")
        if self.paused:
            self.release_keys()
            self.status.set("Paused.")
        else:
            self.status.set("Resumed.")

    def stop(self):
        if self.running:
            elapsed = max(0, time.time() - self.attempt_start)
            self.learner.best_score = max(self.learner.best_score, elapsed)
            self.learner.save()
        self.running, self.paused = False, False
        self.release_keys()
        self.pause_btn.configure(state="disabled", text="Pause")
        self.stop_btn.configure(state="disabled")
        self.best_text.set(f"{self.learner.best_score:.1f}s")
        self.status.set("Stopped. Learning profile saved.")

    def release_keys(self):
        for key in set(k for k in KEYS.values() if k):
            try:
                pydirectinput.keyUp(key)
            except Exception:
                pass

    def skill_name(self):
        eps = self.learner.epsilon
        if eps > 0.55: return "Clueless Beginner"
        if eps > 0.28: return "Novice"
        return "Getting Better"

    def coach_rules(self):
        return self.coach.get("1.0", "end-1c")

    def perform(self, action):
        self.release_keys()
        if action == "mine":
            try:
                pydirectinput.click(button="left")
            except Exception as exc:
                self.status.set(f"Input error: {exc}")
            return
        key = KEYS.get(action)
        if key is None:
            return
        try:
            if action == "hold":
                pydirectinput.keyDown(key)
            else:
                pydirectinput.keyDown(key)
                # Short, game-friendly pulses. Minecraft movement gets a longer step.
                duration = 0.16 if action in ("forward", "jump_forward") else 0.07
                self.root.after(int(duration * 1000), lambda k=key: self.safe_keyup(k))
        except Exception as exc:
            self.status.set(f"Input error: {exc}")

    def safe_keyup(self, key):
        try: pydirectinput.keyUp(key)
        except Exception: pass

    def tick(self):
        if not self.running:
            return
        if not self.paused:
            elapsed = time.time() - self.attempt_start
            self.time_text.set(f"{elapsed:.1f}s")
            try:
                with mss.mss() as sct:
                    shot = np.array(sct.grab(self.region))
                frame = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
                state_tuple, gray = image_features(frame, self.previous_gray)
                state = ",".join(map(str, state_tuple))
                # Basic survival proxy: major visual changes and damage-like red flashes
                red_flash = state_tuple[2] >= 2
                motion = state_tuple[7]
                reward = 0.04 + min(0.12, motion * 0.3)
                if red_flash:
                    reward -= 0.20
                if self.last_state is not None and self.last_action is not None:
                    # Small positive time reward; visual red flash is a penalty.
                    self.learner.learn(self.last_state, self.last_action, reward, state)
                # Do not issue inputs faster than about 3.3 actions/second.
                if time.time() - self.last_action_at >= 0.30:
                    idx = self.learner.choose(state, self.coach_rules())
                    action = self.learner.actions[idx]
                    self.perform(action)
                    self.last_action, self.last_state = idx, state
                    self.last_action_at = time.time()
                    self.status.set(f"Running • last action: {action} • exploration: {self.learner.epsilon:.2f}")
                self.previous_gray = gray
                self.skill_text.set(self.skill_name())
                self.best_text.set(f"{max(self.learner.best_score, elapsed):.1f}s")
                if self.learner.attempts % 3 == 0:
                    self.learner.save()
            except Exception as exc:
                self.status.set(f"Capture error: {exc}")
        self.root.after(180, self.tick)

    def close(self):
        self.stop()
        self.learner.save()
        self.root.destroy()

def main():
    if sys.platform != "win32":
        print("GameLearnerAI is intended for Windows.")
    root = tk.Tk()
    try:
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
    except Exception:
        pass
    GameLearnerApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
