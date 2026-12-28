"""Pixel Pilot: a small arcade game that you see only as pixels.

    from pixel_pilot_env import PixelPilotEnv
    env = PixelPilotEnv()
    obs = env.reset(seed=0)                  # uint8 array, shape (4, 48, 48): the last 4 frames, oldest first
    obs, reward, done, info = env.step(1)    # actions: 0 = left, 1 = stay, 2 = right

The game
- The screen is a grid of 8 columns x 8 rows. Every cell is 6 x 6 pixels, so a frame is 48 x 48 pixels.
- Your pilot is a short bar in the bottom row (row 7). Each step it moves one column left, stays, or moves
  one column right. The walls stop it.
- Objects fall from the top. There are two kinds: fruit (a plus sign) and bombs (a hollow square).
- In every step every object falls one row. Some objects also drift one column left or right per step.
  A drifting object bounces off the side walls.
- When an object reaches the bottom row it leaves the screen. If it lands in the pilot's column:
  fruit gives reward +1, a bomb gives reward -1 and the episode ends.
- At most 2 objects are on the screen. When there is room, a new object appears in the top row with
  probability 0.6: a random column, fruit with probability 0.6, bomb with probability 0.4,
  drift -1, 0 or +1 with equal probability.
- An episode also stops after `max_steps` steps (default 300). Then `info["truncated"]` is True.
  This is only a time limit, not a real end of the game.
- The goal is to maximise the discounted return with gamma = 0.95.

The picture is not clean: the background has random clutter and a few fixed decoy shapes, some clutter
flickers from frame to frame (sometimes on top of the objects), and every pixel has random noise. Only numpy is needed. One step takes well under a millisecond.
"""
import numpy as np

GAMMA = 0.95
N_ACTIONS = 3
COLS, ROWS, CELL = 8, 8, 6
SIZE = COLS * CELL
STACK = 4
MAX_OBJECTS = 2
SPAWN_PROB = 0.6
FRUIT_PROB = 0.6
FRUIT, BOMB = 0, 1

# 5 x 5 shapes, drawn inside a 6 x 6 cell
_PLUS = np.zeros((5, 5), bool); _PLUS[2, :] = True; _PLUS[:, 2] = True
_RING = np.ones((5, 5), bool); _RING[1:4, 1:4] = False
SHAPES = {FRUIT: _PLUS, BOMB: _RING}


class PixelPilotEnv:
    """Gym-like environment. reset(seed) -> obs, step(action) -> (obs, reward, done, info)."""

    def __init__(self, max_steps=300):
        self.max_steps = max_steps
        self.rng = np.random.default_rng()
        self.paddle = 0
        self.objects = []            # list of [row, col, kind, drift]
        self.t = 0
        self.frames = None

    # ---------- game logic ----------
    def _spawn(self):
        if len(self.objects) < MAX_OBJECTS and self.rng.random() < SPAWN_PROB:
            col = int(self.rng.integers(COLS))
            kind = FRUIT if self.rng.random() < FRUIT_PROB else BOMB
            drift = int(self.rng.integers(3)) - 1
            self.objects.append([0, col, kind, drift])

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self.paddle = int(self.rng.integers(COLS))
        self.objects = []
        self._new_look()
        frame = self._render()
        self.frames = [frame] * STACK
        return np.stack(self.frames)

    def step(self, action):
        action = int(action)
        if action not in (0, 1, 2):
            raise ValueError("action must be 0 (left), 1 (stay) or 2 (right)")
        self.t += 1
        self.paddle = min(max(self.paddle + action - 1, 0), COLS - 1)
        reward, done, kept = 0.0, False, []
        for row, col, kind, drift in self.objects:
            row += 1
            if not 0 <= col + drift < COLS:
                drift = -drift
            col += drift
            if row == ROWS - 1:                       # reached the pilot's row: leaves the screen
                if col == self.paddle:
                    if kind == FRUIT:
                        reward += 1.0
                    else:
                        reward -= 1.0
                        done = True
            else:
                kept.append([row, col, kind, drift])
        self.objects = sorted(kept)
        if not done:
            self._spawn()
        truncated = (not done) and self.t >= self.max_steps
        self.frames = self.frames[1:] + [self._render()]
        return np.stack(self.frames), reward, done or truncated, {"t": self.t, "truncated": truncated}

    # ---------- drawing ----------
    def _new_look(self):
        """Look of one episode: base grey, a soft gradient, fixed clutter boxes, fixed decoy shapes, noise level."""
        r = self.rng
        yy, xx = np.mgrid[0:SIZE, 0:SIZE] / (SIZE - 1)
        gx, gy = r.uniform(-25, 25, 2)
        bg = r.uniform(25, 70) + gx * xx + gy * yy
        for _ in range(int(r.integers(2, 6))):
            h, w = r.integers(2, 12, 2)
            y0, x0 = r.integers(0, SIZE - h), r.integers(0, SIZE - w)
            bg[y0:y0 + h, x0:x0 + w] = r.uniform(50, 150)
        for _ in range(int(r.integers(1, 4))):        # decoys: they look like fruit or bombs but never move
            y0, x0 = r.integers(0, SIZE - 8), r.integers(0, SIZE - 5)
            bg[y0:y0 + 5, x0:x0 + 5][SHAPES[int(r.integers(2))]] = r.uniform(110, 220)
        self.background = bg
        self.noise = r.uniform(6, 18)
        self.paddle_level = r.uniform(150, 240)

    def _clutter(self, img, n):
        r = self.rng
        for _ in range(n):
            if r.random() < 0.5:
                h, w = r.integers(1, 5, 2)
            else:
                h, w = (1, int(r.integers(3, 9))) if r.random() < 0.5 else (int(r.integers(3, 9)), 1)
            y0, x0 = r.integers(0, SIZE - h + 1), r.integers(0, SIZE - w + 1)
            img[y0:y0 + h, x0:x0 + w] = r.uniform(80, 255)

    def _render(self):
        r = self.rng
        img = self.background.copy()
        n = int(r.poisson(4))                         # flickering clutter: new in every frame
        n_front = int(r.binomial(n, 0.3))             # some of it is drawn on top of the objects
        self._clutter(img, n - n_front)
        for row, col, kind, drift in self.objects:
            dy, dx = r.integers(0, 2, 2)              # one pixel of jitter
            y0, x0 = row * CELL + dy, col * CELL + dx
            patch = img[y0:y0 + 5, x0:x0 + 5]
            patch[SHAPES[kind]] = r.uniform(130, 255)
        y0 = (ROWS - 1) * CELL + 3
        img[y0:y0 + 2, self.paddle * CELL:self.paddle * CELL + CELL] = self.paddle_level
        self._clutter(img, n_front)
        img += r.normal(0, self.noise, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)

if __name__ == "__main__":
    env = PixelPilotEnv()
    obs = env.reset(seed=1)
    total, steps = 0.0, 0
    done = False
    while not done:
        obs, reward, done, info = env.step(env.rng.integers(3))
        total += reward
        steps += 1
    print("random policy: steps", steps, "return", total, "obs", obs.shape, obs.dtype)
