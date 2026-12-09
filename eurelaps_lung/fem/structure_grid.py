"""The structures with a material of their own (model "accurate"; fem/structures.py): where the mesh is
refined and which tetrahedra take their materials.

The structures are closed surfaces exported from their segments (inputs.<structure>: the tumour, airways,
arteries, veins), in the inflated lung, LPS. Only the part inside the lung counts. Everything is done on
one voxel grid over the lung (fem_setup.structures.voxel_mm):

  1. each structure and the lung are rasterised (vtkPolyDataToImageStencil: no itk, Slicer has VTK)
  2. local radius of a structure = its distance transform; the medial voxels (local maxima of it) give
     points with a radius, where the element size is limited to clip(size_factor x radius, min_mm,
     max_mm) (Netgen CalcLocalH + RestrictLocalH, volume_mesh.tet_mesh(local_h=...)). That is for the
     trees (tubes); a compact structure (config.COMPACT: the tumour, a ball) gets in all its voxels
     clip(R / compact_elements, min_mm, max_mm), R the radius of the ball of its volume
  3. after meshing, a tetrahedron belongs to a structure when its centroid lies in the structure's voxels;
     its label is the structure's index in config.STRUCTURES + 1 (0 = parenchyma); where structures
     overlap, the order of STRUCTURES decides (the tumour, then airways, arteries, veins)

numpy + scipy + VTK only.
"""

import logging
import time

import numpy as np

from ..config import COMPACT, STRUCTURES      # label k = STRUCTURES[k - 1] in problem.npz tet_label

log = logging.getLogger(__name__)


def _polydata(P, tris):
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    pd = vtkPolyData()
    pts = vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(P, dtype=float), deep=True))
    pd.SetPoints(pts)
    tris = np.asarray(tris, np.int64)
    cells = vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(tris) + 1, 3, dtype=np.int64), deep=True),
                  numpy_to_vtkIdTypeArray(np.ascontiguousarray(tris.ravel()), deep=True))
    pd.SetPolys(cells)
    return pd


def rasterize(P, tris, origin, spacing, shape):
    """Bool mask (z, y, x) of the closed surface on the grid: voxel centres origin + index * spacing."""
    from vtkmodules.vtkImagingStencil import vtkImageStencilToImage, vtkPolyDataToImageStencil
    from vtkmodules.util.numpy_support import vtk_to_numpy
    st = vtkPolyDataToImageStencil()
    st.SetInputData(_polydata(P, tris))
    st.SetOutputOrigin(*map(float, origin))
    st.SetOutputSpacing(spacing, spacing, spacing)
    st.SetOutputWholeExtent(0, shape[2] - 1, 0, shape[1] - 1, 0, shape[0] - 1)
    conv = vtkImageStencilToImage()
    conv.SetInputConnection(st.GetOutputPort())
    conv.SetInsideValue(1)
    conv.SetOutsideValue(0)
    conv.SetOutputScalarTypeToUnsignedChar()
    conv.Update()
    return vtk_to_numpy(conv.GetOutput().GetPointData().GetScalars()).reshape(shape).astype(bool)


def label_of(name):
    """The tetrahedron label of a structure (problem.npz tet_label)."""
    return STRUCTURES.index(name) + 1


class StructureGrid:
    """The structures on a voxel grid over the lung: label per voxel (0 = parenchyma or outside,
    label_of(structure)), and the medial points with their radius."""

    def __init__(self, lung, structures, voxel_mm=0.75, min_radius_mm=0.75):
        """lung: (points, outward triangles) of the inflated lung; structures: {name: (points, triangles)}."""
        from scipy import ndimage
        t0 = time.time()
        X, _ = lung
        self.spacing = float(voxel_mm)
        lo, hi = X.min(0) - 2 * voxel_mm, X.max(0) + 2 * voxel_mm
        self.origin = lo
        n = np.ceil((hi - lo) / voxel_mm).astype(int) + 1
        self.shape = (int(n[2]), int(n[1]), int(n[0]))                    # (z, y, x)
        inside = rasterize(*lung, self.origin, self.spacing, self.shape)
        self.label = np.zeros(self.shape, np.int8)
        self.medial = {}                                                   # name -> (points (M, 3), radius (M,))
        self.voxels = {}                                                   # compact name -> its voxel centres
        self.volume_mL = {}
        for k, name in enumerate(STRUCTURES, start=1):
            if name not in structures:
                continue
            m = rasterize(*structures[name], self.origin, self.spacing, self.shape) & inside
            self.label[m & (self.label == 0)] = k
            self.volume_mL[name] = float(m.sum()) * voxel_mm ** 3 / 1000.0
            if not m.any():
                log.warning("%s: no voxel inside the lung", name)
                self.medial[name] = (np.zeros((0, 3)), np.zeros(0))
                continue
            if name in COMPACT:
                iz, iy, ix = np.nonzero(m)
                self.voxels[name] = self.origin + np.c_[ix, iy, iz] * voxel_mm
            sl = ndimage.find_objects(m.astype(np.int8))[0]
            sl = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in sl)
            sub = m[sl]
            d = ndimage.distance_transform_edt(sub, sampling=voxel_mm)
            ridge = sub & (d >= ndimage.maximum_filter(d, size=3)) & (d >= min_radius_mm)
            iz, iy, ix = np.nonzero(ridge)
            off = np.array([s.start for s in sl])
            idx = np.c_[ix + off[2], iy + off[1], iz + off[0]]
            self.medial[name] = (self.origin + idx * voxel_mm, d[ridge])
        log.info("structures on a %s grid of %.2f mm: %s inside the lung; %.1f s", "x".join(map(str, self.shape[::-1])),
                 voxel_mm, ", ".join("%s %.1f mL (%d medial points, radius median %.1f, max %.1f mm)"
                                     % (n, self.volume_mL[n], len(self.medial[n][1]),
                                        np.median(self.medial[n][1]) if len(self.medial[n][1]) else 0,
                                        self.medial[n][1].max() if len(self.medial[n][1]) else 0)
                                     for n in self.medial), time.time() - t0)

    def local_h(self, size_factor=1.5, min_mm=2.0, max_mm=8.0, compact_elements=3.0):
        """(M, 4) [x, y, z, h]: element size limits along the structures, thinned to one point per cell of
        min_mm (the smallest size of each cell kept)."""
        rows = []
        for name, (P, r) in self.medial.items():
            if name in self.voxels:                                        # a ball: ~compact_elements per radius
                R = (3.0 * self.volume_mL[name] * 1000.0 / (4.0 * np.pi)) ** (1.0 / 3.0)
                h = float(np.clip(R / compact_elements, min_mm, max_mm))
                V = self.voxels[name]
                rows.append(np.c_[V, np.full(len(V), h)])
                log.info("%s: ball of radius %.1f mm, element size %.1f mm in it", name, R, h)
            elif len(P):
                rows.append(np.c_[P, np.clip(size_factor * r, min_mm, max_mm)])
        if not rows:
            return np.zeros((0, 4))
        a = np.concatenate(rows)
        cell = np.floor((a[:, :3] - self.origin) / min_mm).astype(np.int64)
        key = np.ravel_multi_index(cell.T, cell.max(0) + 1)
        order = np.lexsort((a[:, 3], key))                  # per cell, the smallest h first
        first = np.r_[True, key[order][1:] != key[order][:-1]]
        return a[order[first]]

    def labels_at(self, points):
        """Label (0 or label_of(structure)) of the voxel of each point (0 outside the grid)."""
        idx = np.rint((np.asarray(points, float) - self.origin) / self.spacing).astype(np.int64)
        ok = np.all((idx >= 0) & (idx < np.array(self.shape[::-1])), axis=1)
        out = np.zeros(len(idx), np.int8)
        out[ok] = self.label[idx[ok, 2], idx[ok, 1], idx[ok, 0]]
        return out

    def tet_labels(self, nodes, tets):
        """Structure label of each tetrahedron: the label at its centroid."""
        return self.labels_at(np.asarray(nodes)[np.asarray(tets)].mean(axis=1))
