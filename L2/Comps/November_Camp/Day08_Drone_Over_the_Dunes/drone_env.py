"""Drone Over the Dunes: the simulator.

    from drone_env import DroneEnv
    env = DroneEnv()
    obs = env.reset(seed=1)               # obs has shape (2, 56, 56, 3), uint8: the older frame first
    obs, reward, done = env.step(2)       # 0 up, 1 right, 2 down, 3 left, 4 hover

THE RULES OF THE WORLD (the same text is in README.md)

The map is 7 x 7 cells, seen from above. Row 0 is the top, column 0 is the left side.
Every cell is drawn as 8 x 8 pixels, so a frame is 56 x 56 pixels, RGB.
Every cell is one of: sand, sandstorm, landing pad, rock, palm tree. A map has 1 landing pad,
3 to 5 rocks, 2 to 4 palm trees and 4 to 8 sandstorm cells (in one or two patches; when two patches
overlap there can be fewer). Every sand or sandstorm cell can reach the pad (moving up, down, left and
right without touching a rock or a palm).

The drone and the falcon are always over a cell. One step of the game:
1. The drone moves one cell: 0 up, 1 right, 2 down, 3 left, 4 hover (stay). A move into the border
   keeps the drone where it is.
2. Sandstorm: if the drone STARTED the step on a sandstorm cell (whatever the action, also hover),
   then with probability 1/2 the wind pushes it one more cell, in one of the four directions
   (up, right, down, left, each with probability 1/8). A push into the border does nothing.
   Only the cell where the drone ends counts. Flying INTO a sandstorm cell is safe; leaving it,
   or staying in it, is risky.
3. The falcon flies one cell along its velocity (vr, vc), where vr and vc are -1, 0 or +1 and not both 0
   (so 8 directions: straight or diagonal). Before it moves, every part of the velocity that would take
   it off the map changes sign: it bounces off the border. Its velocity never changes otherwise.
   The falcon flies over everything (rocks, palms, the pad).
4. Result of the step, checked in this order:
   - the drone ends on a rock or a palm tree: crash, reward -1, the episode ends;
   - the drone ends on the falcon's new cell, or the drone and the falcon swapped cells: crash,
     reward -1, the episode ends;
   - the drone ends on the landing pad: landed, reward +1, the episode ends;
   - otherwise reward 0 and the game goes on.
There is no step cost. Future rewards are discounted with gamma = 0.95, so landing sooner is better.
The best action is the one with the highest expected discounted return (Q*). The simulator has no
time limit.

The observation is the last two frames, the older one first. The falcon's direction cannot be seen
in one frame: the falcon sprite looks the same whatever its direction.
Drawing noise: every object has a slightly different colour, the pad, rocks and palm trees sit at a
small random offset inside their cell (fixed for a map), the drone and the falcon at a small random
offset in every frame, and every frame has a few random sand speckles.

After reset(), the frame before the start shows the drone in the same cell and the falcon one cell
back along its velocity. A new map: the drone starts at least 3 moves (by distance, not counting
obstacles) from the pad, the falcon starts at least 3 cells away from the drone (in both directions
at once counted as one, like a king in chess).

The hidden state is in the attributes: env.kinds (7 x 7 array of SAND, STORM, PAD, ROCK, PALM),
env.drone (row, col), env.falcon (row, col), env.vel (vr, vc). The test set does not give it to you.
"""
import numpy as np

GRID = 7                      # the map is 7 x 7 cells
CELL = 8                      # every cell is 8 x 8 pixels
SIZE = GRID * CELL            # a frame is 56 x 56 pixels
GAMMA = 0.95                  # discount of future rewards
P_PUSH = 0.5                  # chance that a sandstorm pushes the drone
ACTIONS = ["up", "right", "down", "left", "hover"]
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1), (0, 0)]                 # (row change, column change) of each action
FALCON_DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
SAND, STORM, PAD, ROCK, PALM = 0, 1, 2, 3, 4                      # the kinds of cell

# Sprites: 6 x 6 pictures. '.' is transparent, every letter is one colour of the object.
SPRITES = {
    "pad":    ["aaaaaa", "abaaba", "abbbba", "abaaba", "abaaba", "aaaaaa"],     # a dark square with an H
    "rock":   [".aaa..", "aaaaa.", "aabaaa", "abbaaa", ".aaaa.", "..aa.."],     # a grey stone
    "palm":   ["a..a..", ".aaa.a", "aaaaa.", ".abaa.", "..b...", "..b..."],     # green leaves, brown trunk
    "drone":  ["aa..aa", "aa..aa", "..bb..", "..bb..", "aa..aa", "aa..aa"],     # four rotors and a body
    "falcon": ["a....a", "aa..aa", "aaaaaa", ".abba.", "..aa..", "......"],     # two wings and a head
}
COLOURS = {   # base colour of every letter, before the random change of each object
    "pad": {"a": (70, 70, 80), "b": (245, 245, 245)},
    "rock": {"a": (135, 130, 125), "b": (85, 80, 75)},
    "palm": {"a": (30, 150, 50), "b": (120, 70, 30)},
    "drone": {"a": (40, 80, 220), "b": (220, 40, 40)},
    "falcon": {"a": (75, 45, 25), "b": (240, 200, 40)},
}
SAND_COLOUR, SPECK_COLOUR = (225, 195, 140), (185, 155, 105)
STORM_COLOURS = ((195, 145, 85), (240, 222, 185))      # the two colours of the diagonal stripes of a sandstorm
N_SPECKS = 10                                           # random sand speckles per frame


def move(cell, delta):
    """The cell one step from `cell`. A move into the border keeps the cell."""
    r, c = cell[0] + delta[0], cell[1] + delta[1]
    return (r, c) if 0 <= r < GRID and 0 <= c < GRID else tuple(cell)


def falcon_step(pos, vel):
    """One flight step of the falcon: bounce off the border first, then move one cell."""
    (r, c), (vr, vc) = pos, vel
    if not 0 <= r + vr < GRID:
        vr = -vr
    if not 0 <= c + vc < GRID:
        vc = -vc
    return (r + vr, c + vc), (vr, vc)


def connected(free):
    """True if all True cells of the 7 x 7 array `free` are connected (up, down, left, right)."""
    cells = list(zip(*np.nonzero(free)))
    seen, todo = {cells[0]}, [cells[0]]
    while todo:
        cell = todo.pop()
        for d in MOVES[:4]:
            nxt = move(cell, d)
            if free[nxt] and nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    return len(seen) == len(cells)


def make_map(rng):
    """A random map: a 7 x 7 array of cell kinds."""
    while True:
        kinds = np.full((GRID, GRID), SAND, np.int8)
        n_storm = rng.integers(4, 9)
        patches = 1 if n_storm < 6 or rng.random() < 0.5 else 2
        for p in range(patches):                       # grow each sandstorm patch from a random cell
            size = n_storm // patches + (p < n_storm % patches)
            patch = [tuple(rng.integers(0, GRID, 2))]
            while len(patch) < size:
                nxt = move(patch[rng.integers(len(patch))], MOVES[rng.integers(4)])
                if nxt not in patch:
                    patch.append(nxt)
            for cell in patch:
                kinds[cell] = STORM
        sand = list(zip(*np.nonzero(kinds == SAND)))
        order = rng.permutation(len(sand))
        n_rock, n_palm = rng.integers(3, 6), rng.integers(2, 5)
        kinds[sand[order[0]]] = PAD
        for i in order[1:1 + n_rock]:
            kinds[sand[i]] = ROCK
        for i in order[1 + n_rock:1 + n_rock + n_palm]:
            kinds[sand[i]] = PALM
        if connected((kinds != ROCK) & (kinds != PALM)):
            return kinds


def make_look(rng):
    """How a map is drawn: a colour change for every cell (for the object in it), one for the drone and the
    falcon, and the offset of the pad, the rocks and the palm trees inside their cells (0, 1 or 2 pixels)."""
    return {"cell_shift": rng.integers(-12, 13, (GRID, GRID, 3)),
            "drone_shift": rng.integers(-12, 13, 3), "falcon_shift": rng.integers(-12, 13, 3),
            "sand_shift": rng.integers(-8, 9, 3),
            "offset": rng.integers(0, 3, (GRID, GRID, 2))}


def paste(img, name, cell, offset, shift):
    """Draw sprite `name` in `cell`, `offset` pixels from the top-left corner of the cell."""
    y0, x0 = cell[0] * CELL + offset[0], cell[1] * CELL + offset[1]
    for i, row in enumerate(SPRITES[name]):
        for j, ch in enumerate(row):
            if ch != ".":
                img[y0 + i, x0 + j] = np.clip(np.array(COLOURS[name][ch]) + shift, 0, 255)


def draw(kinds, look, drone, falcon, rng):
    """One frame (56, 56, 3) uint8 of the map with the drone and the falcon."""
    img = np.empty((SIZE, SIZE, 3), np.uint8)
    img[:] = np.clip(np.array(SAND_COLOUR) + look["sand_shift"], 0, 255)
    yy, xx = np.mgrid[0:CELL, 0:CELL]
    stripes = (yy + xx) % 4 < 2                                       # diagonal stripes
    for r in range(GRID):
        for c in range(GRID):
            k, shift = kinds[r, c], look["cell_shift"][r, c]
            if k == STORM:
                a, b = (np.clip(np.array(col) + shift, 0, 255) for col in STORM_COLOURS)
                img[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = np.where(stripes[:, :, None], a, b)
            elif k != SAND:
                paste(img, {PAD: "pad", ROCK: "rock", PALM: "palm"}[k], (r, c), look["offset"][r, c], shift)
    ys, xs = rng.integers(0, SIZE, N_SPECKS), rng.integers(0, SIZE, N_SPECKS)
    img[ys, xs] = SPECK_COLOUR                                         # sand speckles
    paste(img, "drone", drone, rng.integers(0, 3, 2), look["drone_shift"])
    paste(img, "falcon", falcon, rng.integers(0, 3, 2), look["falcon_shift"])
    return img


class DroneEnv:
    """The game. reset(seed) starts a new random map, step(action) plays one step."""

    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.kinds = make_map(self.rng)
        self.look = make_look(self.rng)
        pad = tuple(np.argwhere(self.kinds == PAD)[0])
        starts = [tuple(x) for x in np.argwhere((self.kinds == SAND) | (self.kinds == STORM))
                  if abs(x[0] - pad[0]) + abs(x[1] - pad[1]) >= 3]
        self.drone = starts[self.rng.integers(len(starts))]
        while True:
            falcon = tuple(self.rng.integers(0, GRID, 2))
            vel = FALCON_DIRECTIONS[self.rng.integers(8)]
            before = (falcon[0] - vel[0], falcon[1] - vel[1])            # where the falcon was one step ago
            far = max(abs(falcon[0] - self.drone[0]), abs(falcon[1] - self.drone[1])) >= 3
            if far and 0 <= before[0] < GRID and 0 <= before[1] < GRID:
                break
        self.falcon, self.vel = falcon, vel
        self.frames = [draw(self.kinds, self.look, self.drone, before, self.rng), self.frame()]
        return np.stack(self.frames)

    def frame(self):
        """A new drawing of the current state."""
        return draw(self.kinds, self.look, self.drone, self.falcon, self.rng)

    def step(self, action):
        """Play one step. Returns (observation, reward, done)."""
        start = self.drone
        cell = move(start, MOVES[action])
        if self.kinds[start] == STORM and self.rng.random() < P_PUSH:          # the wind pushes the drone
            cell = move(cell, MOVES[self.rng.integers(4)])
        old_falcon = self.falcon
        self.falcon, self.vel = falcon_step(self.falcon, self.vel)
        self.drone = cell
        if self.kinds[cell] in (ROCK, PALM):
            reward, done = -1.0, True
        elif cell == self.falcon or (cell == old_falcon and start == self.falcon):
            reward, done = -1.0, True
        elif self.kinds[cell] == PAD:
            reward, done = 1.0, True
        else:
            reward, done = 0.0, False
        self.frames = [self.frames[1], self.frame()]
        return np.stack(self.frames), reward, done
