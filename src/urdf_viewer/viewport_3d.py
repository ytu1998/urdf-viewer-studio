from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtGui import QVector3D
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from .scene_builder import MeshInstance


@dataclass
class ViewportStatus:
    available: bool
    message: str


class MeshViewport(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._available = False
        self._message = "3D backend is unavailable."
        self._mesh_items: list[object] = []
        self._camera_initialized = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        try:
            import pyqtgraph as pg
            import pyqtgraph.opengl as gl

            self._pg = pg
            self._gl = gl
        except Exception as exc:
            self._pg = None
            self._gl = None
            self._message = f"3D backend import failed: {exc}"
            fallback = QLabel(self._message)
            fallback.setWordWrap(True)
            fallback.setStyleSheet("border: 1px solid #a7a7a7; border-radius: 8px; padding: 12px;")
            layout.addWidget(fallback, 1)
            return

        self._available = True
        self._message = "3D backend ready."
        self._pg.setConfigOptions(antialias=True)

        self._view = self._gl.GLViewWidget()
        self._view.opts["distance"] = 2.0
        self._view.opts["elevation"] = 18
        self._view.opts["azimuth"] = 34
        layout.addWidget(self._view, 1)

        grid = self._gl.GLGridItem()
        grid.setSize(2, 2)
        grid.setSpacing(0.1, 0.1)
        self._view.addItem(grid)

        axis = self._gl.GLAxisItem()
        axis.setSize(0.25, 0.25, 0.25)
        self._view.addItem(axis)

    @property
    def status(self) -> ViewportStatus:
        return ViewportStatus(available=self._available, message=self._message)

    def clear_scene(self) -> None:
        if not self._available:
            return
        for item in self._mesh_items:
            self._view.removeItem(item)
        self._mesh_items.clear()

    def _add_mesh_item(self, mesh: MeshInstance) -> None:
        mesh_data = self._gl.MeshData(vertexes=mesh.vertices, faces=mesh.faces)
        item = self._gl.GLMeshItem(
            meshdata=mesh_data,
            smooth=False,
            drawEdges=mesh.draw_edges,
            drawFaces=mesh.draw_faces,
            shader="shaded",
            color=mesh.color,
        )
        item.setGLOptions("translucent" if mesh.color[3] < 1.0 else "opaque")
        self._view.addItem(item)
        self._mesh_items.append(item)

    def set_scene(
        self,
        visual_meshes: list[MeshInstance],
        collision_meshes: list[MeshInstance] | None = None,
        refit_camera: bool = False,
    ) -> None:
        if not self._available:
            return

        self.clear_scene()
        all_meshes = list(visual_meshes)
        if collision_meshes:
            all_meshes.extend(collision_meshes)
        if not all_meshes:
            return

        cloud: list[np.ndarray] = []
        for mesh in all_meshes:
            self._add_mesh_item(mesh)
            cloud.append(mesh.vertices)

        points = np.concatenate(cloud, axis=0)
        bbox_min = points.min(axis=0)
        bbox_max = points.max(axis=0)
        center = (bbox_min + bbox_max) * 0.5
        span = np.maximum(bbox_max - bbox_min, 1e-3)
        distance = float(max(span) * 2.4 + 0.4)

        if refit_camera or not self._camera_initialized:
            self._view.opts["center"] = QVector3D(float(center[0]), float(center[1]), float(center[2]))
            self._view.setCameraPosition(distance=distance, elevation=16, azimuth=32)
            self._camera_initialized = True
