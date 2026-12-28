"""Lost in the Fog: the simulator. numpy only.

A corridor is a row of cells 0, 1, ..., n_cells - 1. The goal is the last cell.
The walker is in thick fog: it never sees where it is. Every cell looks the same (observation 0).
Actions: 0 = left, 1 = right.
  - In a mirror cell the two actions are switched.
  - With probability `slip` the move is reversed (after the mirror rule).
  - Moving left in cell 0 leaves the walker in cell 0 (a wall).
Every step gives reward -1. The episode ends at the goal, or after `step_limit` steps.

    from fog import FogWorld
    world = FogWorld(n_cells=4, start=0, mirrors=[1], slip=0.0, step_limit=60, seed=0)
    obs = world.reset()
    obs, reward, terminated, truncated = world.step(1)      # one step to the right
    returns, n_right, n_left = world.run_episodes(p_right=0.6, n_episodes=1000)
"""
import numpy as np


def parse_mirrors(text):
    """ "1;3" -> [1, 3].   "2" or 2 -> [2].   "" or NaN -> []."""
    if text is None or text != text or str(text) == "":       # text != text is true only for NaN
        return []
    return [int(float(x)) for x in str(text).split(";")]


class FogWorld:
    def __init__(self, n_cells, start, mirrors, slip, step_limit, seed=0):
        self.n_cells = int(n_cells)
        self.start = int(start)
        self.goal = self.n_cells - 1
        self.slip = float(slip)
        self.step_limit = int(step_limit)
        self.is_mirror = np.zeros(self.n_cells, dtype=bool)
        self.is_mirror[list(mirrors)] = True
        self.rng = np.random.default_rng(seed)
        self.reset()

    @classmethod
    def from_row(cls, row, seed=0):
        """Build a world from one row of worlds.csv."""
        return cls(row["n_cells"], row["start"], parse_mirrors(row["mirrors"]), row["slip"], row["step_limit"], seed)

    # ---- one walker, one step at a time (like Gymnasium) ----
    def reset(self):
        self.cell = self.start        # hidden from the walker
        self.t = 0
        return 0                      # the observation: fog. It is always 0.

    def step(self, action):
        go_right = (action == 1)
        if self.is_mirror[self.cell]:
            go_right = not go_right               # mirror cell: the actions are switched
        if self.rng.random() < self.slip:
            go_right = not go_right               # slip: the move is reversed
        if go_right:
            self.cell = self.cell + 1
        else:
            self.cell = max(self.cell - 1, 0)     # the wall on the left
        self.t += 1
        terminated = (self.cell == self.goal)
        truncated = (not terminated) and (self.t >= self.step_limit)
        return 0, -1.0, terminated, truncated

    # ---- many walkers at once, all with the same policy ----
    def run_episodes(self, p_right, n_episodes):
        """Play n_episodes full episodes. In every step each walker chooses right with probability p_right.

        Returns three arrays of length n_episodes:
          returns  the return of each episode (minus the number of steps)
          n_right  how many times the walker chose action 1
          n_left   how many times the walker chose action 0
        """
        cell = np.full(n_episodes, self.start)
        steps = np.zeros(n_episodes, dtype=np.int64)
        n_right = np.zeros(n_episodes, dtype=np.int64)
        walking = cell != self.goal
        for t in range(self.step_limit):
            if not walking.any():
                break
            action = self.rng.random(n_episodes) < p_right
            go_right = action ^ self.is_mirror[cell]                    # mirror: switched
            go_right = go_right ^ (self.rng.random(n_episodes) < self.slip)   # slip: reversed
            new_cell = np.maximum(cell + np.where(go_right, 1, -1), 0)
            cell = np.where(walking, new_cell, cell)
            steps += walking
            n_right += action & walking
            walking = walking & (cell != self.goal)
        return -steps.astype(float), n_right, steps - n_right
