"""Solver-independent description of the collapse problem: written by fem_setup, read by the
collapse (forward) and fit steps.

Reference configuration = inflated lung; optional target = the collapsed lung's surface, matched
by closest point. Plain numpy arrays, LPS, mm, so that any FEM core can read them.
"""

from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np


@dataclass
class CollapseProblem:
    nodes: np.ndarray          # (n, 3) volume mesh nodes, reference (inflated) configuration
    tets: np.ndarray           # (m, 4) linear tetrahedra, positive volume
    surface_nodes: np.ndarray  # (N,) volume node of each surface point
    tris: np.ndarray           # (T, 3) surface triangles (surface point indices), outward
    clamped_tri: np.ndarray    # (T,) bool, hilum triangles with u = 0 (Dirichlet)
    target: np.ndarray         # (N, 3) closest point of each surface point on the collapsed lung
    levels: np.ndarray         # (L,) number of pressure regions per level, coarse -> fine
    regions: np.ndarray        # (L, T) region of each triangle per level, -1 on clamped triangles
    clean_field: np.ndarray    # (N, 3) displacement the regions were clustered on
    # optional rigid cavity wall (empty arrays = no wall): surface point i must stay where the
    # signed distance to the wall (> 0 outside) is <= wall_allow[i]
    wall_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    wall_tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int64))
    wall_allow: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # the same wall as a smooth field (solver option wall_update "potential"; empty = not built):
    # smoothed signed distance on a regular grid (wall_field.py), and the margin of each surface
    # point measured with this field
    wall_grid: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), dtype=np.float32))
    wall_origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    wall_spacing: np.ndarray = field(default_factory=lambda: np.zeros(()))        # mm
    wall_smoothing_mm: np.ndarray = field(default_factory=lambda: np.zeros(()))   # Gaussian sigma
    wall_field_allow: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # the collapsed lung's surface (its own nodes, no correspondence with the reference); `target`
    # is then the closest point of each reference point on it. Empty = no collapsed lung
    target_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    target_tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int64))
    # model accurate: the structure of each tetrahedron (0 = parenchyma, k = config.STRUCTURES[k-1]); empty = all parenchyma
    tet_label: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8))

    @property
    def has_wall(self):
        return len(self.wall_tris) > 0

    @property
    def has_wall_field(self):
        return self.wall_grid.size > 0

    def wall_field(self):
        """The smooth wall field (wall_field.WallField)."""
        from .wall_field import WallField
        return WallField(self.wall_grid, self.wall_origin, float(self.wall_spacing))

    @property
    def has_target(self):
        """True when the problem has a collapsed lung to compare with."""
        return len(self.target_tris) > 0

    @property
    def closest_point(self):
        """True when the target is a surface matched by closest point (unregistered reference)."""
        return len(self.target_tris) > 0

    @property
    def target_surface(self):
        """(points, triangles) of the collapsed surface."""
        return (self.target_points, self.target_tris) if self.closest_point else (self.target, self.tris)

    @property
    def reference(self):
        """(N, 3) surface points in the reference configuration."""
        return self.nodes[self.surface_nodes]

    @property
    def has_structures(self):
        """True when some tetrahedra belong to a structure with a material of its own (model accurate)."""
        return len(self.tet_label) == len(self.tets) and bool(np.any(self.tet_label > 0))

    @property
    def faces(self):
        """(T, 3) surface triangles as volume node indices."""
        return self.surface_nodes[self.tris]

    @property
    def clamped_points(self):
        """Surface point indices with u = 0."""
        return np.unique(self.tris[self.clamped_tri])

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f.name: getattr(self, f.name) for f in fields(self)})
        return path

    @classmethod
    def load(cls, path):
        with np.load(path) as d:
            return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})
