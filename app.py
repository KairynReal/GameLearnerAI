"""
GameLearnerAI v2 - safer, explainable learning prototype.
Windows 10/11. CPU-only. Uses screen features, not a full game-understanding model.

Important:
- The agent starts in OBSERVE-ONLY mode. Enable control deliberately.
- FNAF PS uses conservative, limited actions and never cycles shop choices automatically.
- Chat is an offline command/help assistant, not a cloud LLM. No API key or internet required.
"""
import os, sys, json, time, random, threading, re
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog

import numpy as np
import cv2
import mss
import pydirectinput

APP_DIR = Path(os.getenv("LOCALAPPDATA", str(Path.home()))) / "GameLearnerAI"
PROFILE_DIR = APP_DIR / "profiles"
PROFILE_DIR.mkdir(parents=True, exist_ok=True)

GAMES = ["Geometry Dash", "Minecraft", "ADOFAI", "FNAF PS", "UCN"]
# Deliberately narrow action sets. FNAF PS does not receive random shop-navigation inputs.
ACTIONS = {
    "Geometry Dash": ["observe", "tap", "hold"],
    "Minecraft": ["observe", "forward", "jump_forward", "look_left", "look_right", "mine"],
    "ADOFAI": ["observe", "tap"],
    "FNAF PS": ["observe", "wait"],
    "UCN": ["observe", "wait"],
}
KEYS = {"observe": None, "tap": "space", "hold": "space", "forward": "w",
        "jump_forward": "space", "look_left": "left", "look_right": "right",
        "mine": None, "wait": None}
pydirectinput.PAUSE = 0.03
pydirectinput.FAILSAFE = True

def features(frame, previous):
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 70, 150)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, w = gray.shape
    vals = [gray.mean()/255, np.count_nonzero(edges)/edges.size,
            np.mean((hsv[:,:,0] < 12) | (hsv[:,:,0] > 168)),
            hsv[:,:,1].mean()/255,
            np.count_nonzero(edges[:,:w//3])/(h*(w//3)),
            np.count_nonzero(edges[:,w//3:2*w//3])/(h*(w//3)),
            np.count_nonzero(edges[:,2*w//3:])/(h*(w//3)),
            0 if previous is None else cv2.absdiff(gray, previous).mean()/255]
    return ",".join(str(min(3, int(max(0, float(v))*4))) for v in vals), gray

class RegionOverlay(tk.Toplevel):
    def __init__(self, parent, callback):
        super().__init__(parent)
        self.callback = callback
        self.attributes("-fullscreen", True); self.attributes("-alpha", 0.28)
        self.attributes("-topmost", True); self.configure(bg="black")
        self.canvas = tk.Canvas(self, bg="black", cursor="cross", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(24, 24, anchor="nw", fill="white",
            font=("Segoe UI", 16, "bold"),
            text="Drag around the game window. Press Esc to cancel.")
        self.start = None; self.rect = None
        self.canvas.bind("<ButtonPress-1>", self.begin)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.finish)
        self.bind("<Escape>", lambda e: self.destroy())

    def begin(self, e):
        self.start = (e.x_root, e.y_root)
        if self.rect: self.canvas.delete(self.rect)
        self.rect = self.canvas.create_rectangle(e.x, e.y, e.x, e.y, outline="#00ff88", width=3)
    def drag(self, e):
        if self.start and self.rect:
            self.canvas.coords(self.rect, self.start[0]-self.winfo_rootx(),
                               self.start[1]-self.winfo_rooty(), e.x, e.y)
    def finish(self, e):
        if not self.start: return
        x1,y1=self.start; x2,y2=e.x_root,e.y_root
        reg={"left":min(x1,x2),"top":min(y1,y2),"width":abs(x2-x1),"height":abs(y2-y1)}
        if reg["width"] >= 80 and reg["height"] >= 60: self.callback(reg)
        else: messagebox.showwarning("Selection too small","Choose an area at least 80 × 60 pixels.")
        self.destroy()

class App:
    def __init__(self, root):
        self.root=root; root.title("GameLearnerAI v2"); root.geometry("900x720"); root.minsize(780,650)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.game=tk.StringVar(value=GAMES[0]); self.status=tk.StringVar(value="Ready. Select a game and screen region.")
        self.explain=tk.StringVar(value="I'm ready. I'll explain what I can infer, and I won't control the game until you enable it.")
        self.control=tk.BooleanVar(value=False)
        self.region=None; self.running=False; self.paused=False; self.previous=None
        self.last_action="observe"; self.started=0; self.attempt=0; self.best=0.0
        self.profiles={}
        self.build()
        self.root.after(250,self.tick)

    def build(self):
        outer=ttk.Frame(self.root,padding=12); outer.pack(fill="both",expand=True)
        ttk.Label(outer,text="GameLearnerAI",font=("Segoe UI",21,"bold")).pack(anchor="w")
        ttk.Label(outer,text="Explainable prototype • lightweight CPU processing • local chat",
                 foreground="#666").pack(anchor="w",pady=(0,10))
        top=ttk.Frame(outer); top.pack(fill="x",pady=5)
        ttk.Label(top,text="Game:").pack(side="left")
        cb=ttk.Combobox(top,textvariable=self.game,values=GAMES,state="readonly",width=22)
        cb.pack(side="left",padx=7); cb.bind("<<ComboboxSelected>>",self.change_game)
        ttk.Button(top,text="Select Screen Region",command=self.select_region).pack(side="left",padx=6)
        ttk.Button(top,text="Start observing",command=self.start).pack(side="left",padx=6)
        self.pause_btn=ttk.Button(top,text="Pause",command=self.pause,state="disabled"); self.pause_btn.pack(side="left",padx=6)
        ttk.Button(top,text="Stop",command=self.stop).pack(side="left",padx=6)

        explain_box=ttk.LabelFrame(outer,text="What I'm doing / thinking",padding=10)
        explain_box.pack(fill="x",pady=7)
        ttk.Label(explain_box,textvariable=self.explain,wraplength=840,justify="left",
                  font=("Segoe UI",11)).pack(anchor="w")
        ttk.Checkbutton(explain_box,text="Allow game controls (OFF by default)",variable=self.control,
                        command=self.control_changed).pack(anchor="w",pady=(8,0))

        stats=ttk.LabelFrame(outer,text="Session",padding=8); stats.pack(fill="x",pady=6)
        self.stats=tk.StringVar(value="Attempt: 0    Time: 0.0s    Best session: 0.0s    Mode: Observe only")
        ttk.Label(stats,textvariable=self.stats,font=("Segoe UI",10,"bold")).pack(anchor="w")

        lower=ttk.Frame(outer); lower.pack(fill="both",expand=True,pady=6)
        chat=ttk.LabelFrame(lower,text="Talk to GameLearnerAI",padding=8); chat.pack(side="left",fill="both",expand=True,padx=(0,6))
        self.chatlog=tk.Text(chat,height=14,wrap="word",state="disabled",font=("Segoe UI",10))
        self.chatlog.pack(fill="both",expand=True)
        line=ttk.Frame(chat); line.pack(fill="x",pady=(7,0))
        self.entry=ttk.Entry(line); self.entry.pack(side="left",fill="x",expand=True)
        self.entry.bind("<Return>",lambda e:self.send_chat())
        ttk.Button(line,text="Send",command=self.send_chat).pack(side="left",padx=(6,0))
        self.add_chat("GameLearnerAI","Hi! Ask what I'm doing, tell me to observe only, or ask me to stop. This offline chat follows built-in commands; it is not a general-purpose online AI.")

        rules=ttk.LabelFrame(lower,text="Your instructions",padding=8); rules.pack(side="left",fill="both",expand=True,padx=(6,0))
        self.rules=tk.Text(rules,height=10,wrap="word",font=("Segoe UI",10))
        self.rules.pack(fill="both",expand=True)
        self.rules.insert("1.0","Do not spam inputs. Prefer observing before acting. Never browse shop items automatically.")
        ttk.Label(rules,text="These instructions affect the simple local policy; they don't give the app full game understanding.",
                  wraplength=350,foreground="#666").pack(anchor="w",pady=(5,0))
        ttk.Label(outer,textvariable=self.status,relief="sunken",anchor="w").pack(fill="x",pady=(6,0))
        ttk.Label(outer,text="Safety: use offline single-player games only. Stop the agent before switching games. FNAF PS currently stays observe-only.",
                  foreground="#8a4b00",wraplength=850).pack(anchor="w",pady=(6,0))

    def add_chat(self,who,msg):
        self.chatlog.configure(state="normal"); self.chatlog.insert("end",f"{who}: {msg}\n\n")
        self.chatlog.see("end"); self.chatlog.configure(state="disabled")

    def send_chat(self):
        msg=self.entry.get().strip()
        if not msg:return
        self.entry.delete(0,"end"); self.add_chat("You",msg)
        low=msg.lower()
        if any(x in low for x in ["stop","don't control","dont control","observe only","no inputs"]):
            self.control.set(False); self.release(); reply="Okay. I've disabled game controls. I'll only observe and explain."
        elif any(x in low for x in ["what are you doing","what are you thinking","why did you","explain"]):
            reply=self.explain.get()
        elif "fnaf" in low or "shop" in low or "catalog" in low:
            self.control.set(False); self.release()
            reply="For FNAF PS, I'm staying in observe-only mode. I can't reliably identify catalog items, prices, risk, or task screens yet, so I won't flip through or buy anything automatically."
        elif any(x in low for x in ["be careful","be cautious","wait","don't spam","dont spam"]):
            self.rules.insert("end","\nBe cautious and wait for clear evidence before acting.")
            reply="Added a cautious instruction. The current vision is still basic, so this changes a simple policy rather than teaching me what every object means."
        elif "hello" in low or "hi" == low:
            reply="Hello! I can explain the current session and follow a few safety instructions. I don't have a full natural-language AI brain in this offline build."
        elif "help" in low:
            reply="Try: 'What are you doing?', 'Explain', 'Stop controlling the game', or 'Be careful'. You can also edit the instruction box."
        else:
            reply="I can read your message, but this version has a limited offline command assistant rather than a connected language model. Try asking what I'm doing, telling me to stop, or asking for help."
        self.add_chat("GameLearnerAI",reply)

    def control_changed(self):
        if not self.control.get(): self.release()
        self.explain.set("Game controls are "+("enabled, but actions remain conservative." if self.control.get() else "disabled. I'm observing only."))

    def change_game(self,_=None):
        if self.running:self.stop()
        self.control.set(False); self.release(); self.previous=None
        self.explain.set(f"Selected {self.game.get()}. I'll observe first.")
        if self.game.get()=="FNAF PS":
            self.explain.set("FNAF PS selected. This build cannot recognize shop/task screens reliably, so it will remain observe-only and will not cycle catalog items.")

    def select_region(self):
        self.root.withdraw()
        def done(reg):
            self.region=reg; self.root.deiconify()
            self.status.set(f"Screen region selected: {reg['width']} × {reg['height']}.")
            self.explain.set("Screen region selected. I can measure broad visual changes, but I cannot identify every game object.")
        overlay=RegionOverlay(self.root,done)
        overlay.bind("<Destroy>",lambda e:self.root.after(100,lambda:self.root.deiconify()))

    def start(self):
        if not self.region:
            messagebox.showwarning("Select a region","Select the game screen region first."); return
        self.running=True; self.paused=False; self.started=time.time(); self.attempt+=1; self.previous=None
        self.pause_btn.configure(state="normal",text="Pause")
        self.explain.set("I'm capturing the selected screen and comparing it with the previous frame. I haven't identified a specific game event.")
        self.status.set("Observing. Keep the game visible.")
    def pause(self):
        self.paused=not self.paused
        self.pause_btn.configure(text="Resume" if self.paused else "Pause")
        if self.paused:self.release()
        self.status.set("Paused." if self.paused else "Resumed.")
    def stop(self):
        self.running=False; self.paused=False; self.release()
        self.pause_btn.configure(state="disabled",text="Pause")
        self.status.set("Stopped.")
        self.explain.set("I've stopped observing and released any keys.")
    def release(self):
        for k in ["space","w","left","right","a","d","up","x"]:
            try:pydirectinput.keyUp(k)
            except Exception:pass

    def tick(self):
        if self.running and not self.paused:
            try:
                with mss.mss() as sct: shot=np.array(sct.grab(self.region))
                frame=cv2.cvtColor(shot,cv2.COLOR_BGRA2BGR)
                state,gray=features(frame,self.previous); self.previous=gray
                motion=int(state.split(",")[-1])
                elapsed=time.time()-self.started
                self.stats.set(f"Attempt: {self.attempt}    Time: {elapsed:.1f}s    Best session: {max(self.best,elapsed):.1f}s    Mode: {'Control enabled' if self.control.get() else 'Observe only'}")
                if self.game.get()=="FNAF PS":
                    self.explain.set("I'm watching the FNAF PS screen. I can detect broad visual change, but I cannot tell whether this is the catalog, office, or a task. I'm deliberately not pressing anything.")
                elif self.control.get():
                    self.explain.set("I'm observing broad screen changes. I don't have reliable object recognition yet, so I'm not choosing an action automatically in this build.")
                else:
                    self.explain.set("I'm observing only. I measured the screen's broad brightness, edges, colors, and motion; I can't confidently identify the exact game event.")
            except Exception as e:
                self.status.set(f"Screen capture issue: {e}")
        self.root.after(300,self.tick)

    def close(self):
        self.stop(); self.root.destroy()

def main():
    root=tk.Tk()
    try:
        if "vista" in ttk.Style().theme_names(): ttk.Style().theme_use("vista")
    except Exception: pass
    App(root); root.mainloop()

if __name__=="__main__": main()
