"""Procedural lawn maps.

Two independent difficulty knobs:

* ``obstacle_density`` - fraction of all cells turned into scattered single-cell obstacles.
* ``n_walls`` - dividing walls, each with a single one-cell door (narrow passages).

Every generated map has one 4-connected region of grass, so full coverage is always possible.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class LawnMap:
    obstacles: np.ndarray  # bool (size, size); True = obstacle
    start: tuple[int, int]  # (row, col) of the mower's first cell

    @property
    def n_grass(self) -> int:
        return int((~self.obstacles).sum())


@lru_cache(maxsize=None)
def _neighbors(size: int) -> tuple[tuple[int, ...], ...]:
    """4-neighbours of every cell, as flat indices."""
    out = []
    for r in range(size):
        for c in range(size):
            nb = []
            if r > 0:
                nb.append((r - 1) * size + c)
            if r < size - 1:
                nb.append((r + 1) * size + c)
            if c > 0:
                nb.append(r * size + c - 1)
            if c < size - 1:
                nb.append(r * size + c + 1)
            out.append(tuple(nb))
    return tuple(out)


def _connected(blocked: list[bool], size: int) -> bool:
    n_free = len(blocked) - sum(blocked)
    if n_free == 0:
        return False
    nbrs = _neighbors(size)
    first = blocked.index(False)
    seen = [False] * len(blocked)
    seen[first] = True
    stack = [first]
    reached = 1
    while stack:
        for j in nbrs[stack.pop()]:
            if not blocked[j] and not seen[j]:
                seen[j] = True
                reached += 1
                stack.append(j)
    return reached == n_free


def is_connected(obstacles: np.ndarray) -> bool:
    """True if all non-obstacle cells form a single 4-connected region."""
    grid = np.asarray(obstacles, dtype=bool)
    return _connected(grid.ravel().tolist(), grid.shape[0])


def _wall_lines(lo: int, hi: int) -> range:
    """Indices where a wall may cut [lo, hi); keeps rooms 2 cells thick when there is space."""
    margin = 2 if hi - lo >= 5 else 1
    return range(lo + margin, hi - margin)


def _add_walls(blocked: list[bool], size: int, n_walls: int, rng: np.random.Generator) -> int:
    """Recursive division: split the largest room with a wall that has a one-cell door.

    A wall is never placed where one of its ends would sit in front of an existing door,
    so every door stays passable and the lawn stays connected by construction.
    """
    regions = [(0, size, 0, size)]  # half-open (r0, r1, c0, c1)
    doors: set[tuple[int, int]] = set()
    placed = 0
    while placed < n_walls and regions:
        areas = [(r1 - r0) * (c1 - c0) for r0, r1, c0, c1 in regions]
        best = [i for i, a in enumerate(areas) if a == max(areas)]
        r0, r1, c0, c1 = regions.pop(int(rng.choice(best)))
        h, w = r1 - r0, c1 - c0
        if h == w:
            orientations = ["h", "v"] if rng.random() < 0.5 else ["v", "h"]
        else:
            orientations = ["h", "v"] if h > w else ["v", "h"]
        for orient in orientations:
            if orient == "h":  # horizontal wall across the room at row `line`
                lines = [r for r in _wall_lines(r0, r1) if (r, c0 - 1) not in doors and (r, c1) not in doors]
            else:
                lines = [c for c in _wall_lines(c0, c1) if (r0 - 1, c) not in doors and (r1, c) not in doors]
            if not lines:
                continue
            line = int(rng.choice(lines))
            if orient == "h":
                door = (line, int(rng.integers(c0, c1)))
                for c in range(c0, c1):
                    blocked[line * size + c] = (line, c) != door
                regions += [(r0, line, c0, c1), (line + 1, r1, c0, c1)]
            else:
                door = (int(rng.integers(r0, r1)), line)
                for r in range(r0, r1):
                    blocked[r * size + line] = (r, line) != door
                regions += [(r0, r1, c0, line), (r0, r1, line + 1, c1)]
            doors.add(door)
            placed += 1
            break
        # A room that cannot be split in either direction is simply dropped from the list.
    return placed


def _scatter(blocked: list[bool], size: int, n_obstacles: int, rng: np.random.Generator) -> int:
    """Block random free cells one at a time, skipping any that would disconnect the lawn."""
    free_cells = [i for i, b in enumerate(blocked) if not b]
    placed = 0
    for i in rng.permutation(free_cells).tolist():
        if placed >= n_obstacles or len(free_cells) - placed <= 2:
            break
        blocked[i] = True
        if _connected(blocked, size):
            placed += 1
        else:
            blocked[i] = False
    return placed


def generate_map(
    size: int = 10,
    obstacle_density: float = 0.15,
    n_walls: int = 0,
    random_start: bool = True,
    rng: np.random.Generator | int | None = None,
) -> LawnMap:
    """Generate a connected lawn. The same arguments and seed always give the same map."""
    if size < 3:
        raise ValueError("size must be at least 3")
    if not 0.0 <= obstacle_density <= 0.6:
        raise ValueError("obstacle_density must be in [0, 0.6]")
    if n_walls < 0:
        raise ValueError("n_walls must be >= 0")
    rng = np.random.default_rng(rng)

    blocked = [False] * (size * size)
    _add_walls(blocked, size, n_walls, rng)
    _scatter(blocked, size, round(obstacle_density * size * size), rng)

    free_cells = [i for i, b in enumerate(blocked) if not b]
    start = int(rng.choice(free_cells)) if random_start else free_cells[0]
    obstacles = np.array(blocked, dtype=bool).reshape(size, size)
    return LawnMap(obstacles=obstacles, start=(start // size, start % size))
