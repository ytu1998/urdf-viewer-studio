from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .model_parser import ParsedModel, parse_model
from .scene_builder import JointControl, SceneBuildResult, SceneModel, load_scene_model, render_scene
from .viewport_3d import MeshViewport


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("URDF Viewer")
        self.resize(1540, 900)

        self._current_model: ParsedModel | None = None
        self._scene_model: SceneModel | None = None

        self._joint_values: dict[str, float] = {}
        self._joint_by_name: dict[str, JointControl] = {}
        self._joint_sliders: dict[str, QSlider] = {}
        self._joint_inputs: dict[str, QLineEdit] = {}

        self._robot_offset: dict[str, float] = {"x": 0.0, "y": 0.0, "z": 0.0}
        self._robot_xyz_sliders: dict[str, QSlider] = {}
        self._robot_xyz_inputs: dict[str, QLineEdit] = {}
        self._xyz_limit: float = 1.0

        self._last_collision_pairs: set[tuple[str, str]] = set()

        self._build_ui()
        self._build_menu()
        self._apply_styles()
        self.statusBar().showMessage("Ready")

    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)

        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(10)

        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)
        title = QLabel("URDF Viewer Studio")
        title.setObjectName("TitleLabel")
        subtitle = QLabel("URDF · XACRO · XML(MJCF) Visual Inspector")
        subtitle.setObjectName("SubtitleLabel")
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        header_layout.addLayout(title_col)

        header_layout.addStretch(1)

        self.open_button = QPushButton("Open Model")
        self.open_button.clicked.connect(self.open_model_dialog)
        header_layout.addWidget(self.open_button)

        self.show_collision_checkbox = QCheckBox("Show Collision")
        self.show_collision_checkbox.stateChanged.connect(self._on_view_option_changed)
        header_layout.addWidget(self.show_collision_checkbox)

        self.reset_pose_button = QPushButton("Reset Pose")
        self.reset_pose_button.setEnabled(False)
        self.reset_pose_button.clicked.connect(self._reset_pose)
        header_layout.addWidget(self.reset_pose_button)

        self.reset_xyz_button = QPushButton("Reset XYZ")
        self.reset_xyz_button.clicked.connect(self._reset_robot_xyz)
        header_layout.addWidget(self.reset_xyz_button)

        root_layout.addWidget(header)

        content = QHBoxLayout()
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(10)
        root_layout.addLayout(content, 1)

        left_col = self._build_left_column()
        center_col = self._build_center_column()
        right_col = self._build_right_column()

        left_col.setMinimumWidth(330)
        left_col.setMaximumWidth(410)
        right_col.setMinimumWidth(380)
        right_col.setMaximumWidth(470)

        content.addWidget(left_col, 2)
        content.addWidget(center_col, 5)
        content.addWidget(right_col, 3)

        self._reset_tree()
        self._reset_joint_controls()
        self._sync_xyz_widgets()
        if not self.viewport.status.available:
            self._append_log(f"[ERROR] {self.viewport.status.message}")

    def _build_left_column(self) -> QWidget:
        col = QWidget()
        layout = QVBoxLayout(col)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        info_card = self._make_card()
        info_layout = QVBoxLayout(info_card)
        info_layout.setContentsMargins(12, 12, 12, 12)
        info_layout.setSpacing(8)
        info_layout.addWidget(self._section_label("Model Structure"))

        self.structure_tree = QTreeWidget()
        self.structure_tree.setHeaderLabels(["Links / Joints"])
        info_layout.addWidget(self.structure_tree, 1)
        layout.addWidget(info_card, 3)

        log_card = self._make_card()
        log_layout = QVBoxLayout(log_card)
        log_layout.setContentsMargins(12, 12, 12, 12)
        log_layout.setSpacing(8)
        log_layout.addWidget(self._section_label("Event Log"))

        self.log_panel = QTextEdit()
        self.log_panel.setReadOnly(True)
        self.log_panel.setMinimumHeight(160)
        self.log_panel.setMaximumHeight(220)
        self.log_panel.setObjectName("LogPanel")
        log_layout.addWidget(self.log_panel)
        layout.addWidget(log_card, 1)

        return col

    def _build_center_column(self) -> QWidget:
        card = self._make_card()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.model_path_label = QLabel("No model loaded")
        self.model_path_label.setObjectName("ModelPath")
        layout.addWidget(self.model_path_label)

        self.viewport = MeshViewport()
        layout.addWidget(self.viewport, 1)
        return card

    def _build_right_column(self) -> QWidget:
        card = self._make_card()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        layout.addWidget(self._section_label("World Transform"))

        for axis in ("x", "y", "z"):
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(6)

            axis_label = QLabel(axis.upper())
            axis_label.setFixedWidth(16)
            row_layout.addWidget(axis_label)

            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 1000)
            slider.setValue(500)
            slider.valueChanged.connect(lambda raw, key=axis: self._on_xyz_slider_changed(key, raw))
            row_layout.addWidget(slider, 1)

            value_input = QLineEdit("0.000")
            value_input.setFixedWidth(82)
            value_input.setAlignment(Qt.AlignmentFlag.AlignRight)
            value_input.editingFinished.connect(lambda key=axis: self._on_robot_xyz_committed(key))
            row_layout.addWidget(value_input)

            row_layout.addWidget(QLabel("m"))
            layout.addWidget(row)

            self._robot_xyz_sliders[axis] = slider
            self._robot_xyz_inputs[axis] = value_input

        xyz_hint = QLabel("Tip: type values directly or drag slider")
        xyz_hint.setObjectName("HintLabel")
        layout.addWidget(xyz_hint)

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setObjectName("Divider")
        layout.addWidget(divider)

        layout.addWidget(self._section_label("Joint Control"))

        self.joint_scroll = QScrollArea()
        self.joint_scroll.setWidgetResizable(True)
        self.joint_container = QWidget()
        self.joint_layout = QVBoxLayout(self.joint_container)
        self.joint_layout.setContentsMargins(4, 4, 4, 4)
        self.joint_layout.setSpacing(8)
        self.joint_layout.addStretch(1)
        self.joint_scroll.setWidget(self.joint_container)
        layout.addWidget(self.joint_scroll, 1)

        return card

    def _make_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        return card

    def _section_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("SectionTitle")
        return label

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #0d1117;
                color: #e6edf3;
                font-family: "Segoe UI";
                font-size: 12px;
            }
            QFrame#Card {
                background: #151b24;
                border: 1px solid #273447;
                border-radius: 12px;
            }
            QLabel#TitleLabel {
                font-size: 18px;
                font-weight: 700;
                color: #f0f6fc;
            }
            QLabel#SubtitleLabel {
                font-size: 11px;
                color: #8ea6c0;
            }
            QLabel#SectionTitle {
                font-size: 12px;
                font-weight: 600;
                color: #9fb3c8;
                letter-spacing: 0.2px;
            }
            QLabel#ModelPath {
                color: #7d94ad;
            }
            QLabel#HintLabel {
                color: #7d94ad;
                font-size: 11px;
            }
            QFrame#Divider {
                border: none;
                border-top: 1px solid #2a3647;
            }
            QPushButton {
                background: #1f6feb;
                color: #ffffff;
                border: 1px solid #347dff;
                border-radius: 8px;
                padding: 7px 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background: #2b7dff;
            }
            QPushButton:disabled {
                background: #273447;
                border-color: #2c3b50;
                color: #90a2b8;
            }
            QCheckBox {
                spacing: 6px;
                color: #d2ddea;
            }
            QCheckBox::indicator {
                width: 14px;
                height: 14px;
                border-radius: 3px;
                border: 1px solid #3a4a60;
                background: #0d1117;
            }
            QCheckBox::indicator:checked {
                background: #1f6feb;
                border-color: #347dff;
            }
            QLineEdit {
                background: #0f1620;
                border: 1px solid #31445b;
                border-radius: 6px;
                padding: 4px 6px;
                color: #f0f6fc;
                selection-background-color: #347dff;
            }
            QLineEdit:focus {
                border: 1px solid #5ea1ff;
            }
            QTreeWidget, QTextEdit {
                background: #0f1620;
                border: 1px solid #2b3a4d;
                border-radius: 8px;
                padding: 4px;
            }
            QTreeWidget::item {
                padding: 3px;
            }
            QTreeWidget::item:selected {
                background: #21466f;
            }
            QTextEdit#LogPanel {
                font-family: "Consolas";
                font-size: 11px;
                color: #c9d7e6;
            }
            QSlider::groove:horizontal {
                background: #2b3a4d;
                height: 6px;
                border-radius: 3px;
            }
            QSlider::sub-page:horizontal {
                background: #2f81f7;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #d0e3ff;
                border: 1px solid #7aa2d9;
                width: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }
            QScrollArea {
                border: none;
                background: transparent;
            }
            QMenuBar {
                background: #0d1117;
                color: #dbe6f3;
            }
            QMenuBar::item:selected {
                background: #1c2634;
            }
            QStatusBar {
                background: #111722;
                color: #8ea6c0;
                border-top: 1px solid #243246;
            }
            """
        )

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        open_action = file_menu.addAction("Open...")
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_model_dialog)
        file_menu.addSeparator()
        file_menu.addAction("Exit").triggered.connect(self.close)

    def _reset_tree(self) -> None:
        self.structure_tree.clear()
        root = QTreeWidgetItem(["No model loaded"])
        self.structure_tree.addTopLevelItem(root)
        root.setExpanded(True)

    def _clear_joint_layout(self) -> None:
        while self.joint_layout.count():
            item = self.joint_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _reset_joint_controls(self) -> None:
        self._clear_joint_layout()
        self.joint_layout.addWidget(QLabel("No controllable joints"))
        self.joint_layout.addStretch(1)
        self._joint_sliders.clear()
        self._joint_inputs.clear()
        self._joint_by_name.clear()
        self._joint_values.clear()
        self.reset_pose_button.setEnabled(False)

    def open_model_dialog(self) -> None:
        selected_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open URDF/XACRO/XML",
            str(Path.cwd()),
            "Robot Model (*.urdf *.xacro *.xml);;All Files (*)",
        )
        if not selected_path:
            return
        self.load_model(selected_path)

    def load_model(self, file_path: str) -> None:
        try:
            model = parse_model(file_path)
            scene_model = load_scene_model(file_path)
        except Exception as exc:  # pragma: no cover
            QMessageBox.critical(self, "Load Failed", str(exc))
            self._append_log(f"[ERROR] {exc}")
            return

        self._current_model = model
        self._scene_model = scene_model
        self._model_loaded_reset()
        self._populate_tree(model)
        self._build_joint_controls(scene_model)
        scene = self._render_current_scene(log_collision_changes=False, refit_camera=True)
        if scene is not None:
            self._append_model_log(model, scene)
        self.model_path_label.setText(str(model.path))
        self.statusBar().showMessage(f"Loaded: {model.path.name}")

    def _model_loaded_reset(self) -> None:
        self._robot_offset = {"x": 0.0, "y": 0.0, "z": 0.0}
        self._xyz_limit = 1.0
        self._sync_xyz_widgets()

    def _populate_tree(self, model: ParsedModel) -> None:
        self.structure_tree.clear()
        root_title = model.robot_name or model.path.stem
        root = QTreeWidgetItem([f"Robot: {root_title}"])
        self.structure_tree.addTopLevelItem(root)

        meta = QTreeWidgetItem([f"Format: {model.path.suffix.lower()}"])
        root.addChild(meta)
        meta.addChild(QTreeWidgetItem([f"Root tag: {model.root_tag}"]))
        meta.addChild(QTreeWidgetItem([f"XACRO detected: {model.is_xacro}"]))

        links = QTreeWidgetItem([f"Links ({len(model.link_names)})"])
        for name in model.link_names:
            links.addChild(QTreeWidgetItem([name]))
        root.addChild(links)

        joints = QTreeWidgetItem([f"Joints ({len(model.joint_names)})"])
        for name in model.joint_names:
            joints.addChild(QTreeWidgetItem([name]))
        root.addChild(joints)

        root.setExpanded(True)
        links.setExpanded(True)
        joints.setExpanded(True)

    def _joint_to_slider(self, joint: JointControl, value: float) -> int:
        if joint.upper <= joint.lower:
            return 500
        ratio = (value - joint.lower) / (joint.upper - joint.lower)
        ratio = max(0.0, min(1.0, ratio))
        return int(round(ratio * 1000))

    def _slider_to_joint(self, joint: JointControl, slider_value: int) -> float:
        if joint.upper <= joint.lower:
            return joint.default
        ratio = slider_value / 1000.0
        return joint.lower + ratio * (joint.upper - joint.lower)

    def _joint_unit(self, joint: JointControl) -> str:
        if joint.joint_type in {"revolute", "continuous"}:
            return "rad"
        if joint.joint_type == "prismatic":
            return "m"
        return ""

    def _format_joint_numeric(self, value: float) -> str:
        return f"{value:.4f}"

    def _parse_joint_input(self, raw_text: str) -> float:
        text = raw_text.strip().lower()
        if not text:
            raise ValueError("empty")
        if text.endswith("deg"):
            return math.radians(float(text[:-3].strip()))
        if text.endswith("rad"):
            return float(text[:-3].strip())
        if text.endswith("m"):
            return float(text[:-1].strip())
        return float(text)

    def _build_joint_controls(self, scene_model: SceneModel) -> None:
        self._clear_joint_layout()
        self._joint_sliders.clear()
        self._joint_inputs.clear()
        self._joint_by_name.clear()
        self._joint_values.clear()

        controllable = [joint for joint in scene_model.joints if joint.controllable]
        if not controllable:
            self.joint_layout.addWidget(QLabel("No controllable joints"))
            self.joint_layout.addStretch(1)
            self.reset_pose_button.setEnabled(False)
            return

        for joint in controllable:
            self._joint_by_name[joint.name] = joint
            self._joint_values[joint.name] = joint.default

            row = QFrame()
            row.setObjectName("Card")
            row_layout = QVBoxLayout(row)
            row_layout.setContentsMargins(8, 8, 8, 8)
            row_layout.setSpacing(4)

            title = QLabel(joint.name)
            title.setObjectName("SectionTitle")
            row_layout.addWidget(title)

            range_label = QLabel(f"{joint.lower:.3f} ~ {joint.upper:.3f} {self._joint_unit(joint)}")
            range_label.setObjectName("HintLabel")
            row_layout.addWidget(range_label)

            slider_row = QHBoxLayout()
            slider_row.setContentsMargins(0, 0, 0, 0)
            slider_row.setSpacing(6)

            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 1000)
            slider.setValue(self._joint_to_slider(joint, joint.default))
            slider.valueChanged.connect(lambda raw, name=joint.name: self._on_joint_slider_changed(name, raw))
            slider_row.addWidget(slider, 1)

            value_input = QLineEdit(self._format_joint_numeric(joint.default))
            value_input.setFixedWidth(86)
            value_input.setAlignment(Qt.AlignmentFlag.AlignRight)
            value_input.editingFinished.connect(lambda name=joint.name: self._on_joint_input_committed(name))
            slider_row.addWidget(value_input)

            slider_row.addWidget(QLabel(self._joint_unit(joint)))
            row_layout.addLayout(slider_row)
            self.joint_layout.addWidget(row)

            self._joint_sliders[joint.name] = slider
            self._joint_inputs[joint.name] = value_input

        self.joint_layout.addStretch(1)
        self.reset_pose_button.setEnabled(True)

    def _on_joint_slider_changed(self, joint_name: str, slider_value: int) -> None:
        joint = self._joint_by_name.get(joint_name)
        if joint is None:
            return
        value = self._slider_to_joint(joint, slider_value)
        self._set_joint_value(joint_name, value, source="slider")
        self._render_current_scene(log_collision_changes=True)

    def _on_joint_input_committed(self, joint_name: str) -> None:
        joint = self._joint_by_name.get(joint_name)
        input_box = self._joint_inputs.get(joint_name)
        if joint is None or input_box is None:
            return
        try:
            value = self._parse_joint_input(input_box.text())
        except Exception:
            current = self._joint_values.get(joint_name, joint.default)
            with QSignalBlocker(input_box):
                input_box.setText(self._format_joint_numeric(current))
            self.statusBar().showMessage(f"Invalid value for {joint_name}. Example: 0.2 or 30deg")
            return

        self._set_joint_value(joint_name, value, source="input")
        self._render_current_scene(log_collision_changes=True)

    def _set_joint_value(self, joint_name: str, value: float, source: str | None = None) -> None:
        joint = self._joint_by_name.get(joint_name)
        if joint is None:
            return
        if joint.joint_type != "continuous":
            value = max(joint.lower, min(joint.upper, value))
        self._joint_values[joint_name] = value

        slider = self._joint_sliders.get(joint_name)
        if slider is not None and source != "slider":
            with QSignalBlocker(slider):
                slider.setValue(self._joint_to_slider(joint, value))

        input_box = self._joint_inputs.get(joint_name)
        if input_box is not None and source != "input":
            with QSignalBlocker(input_box):
                input_box.setText(self._format_joint_numeric(value))

    def _reset_pose(self) -> None:
        for name, joint in self._joint_by_name.items():
            self._set_joint_value(name, joint.default)
        self._render_current_scene(log_collision_changes=True)

    def _format_xyz_numeric(self, value: float) -> str:
        return f"{value:.3f}"

    def _xyz_to_slider(self, value: float) -> int:
        if self._xyz_limit <= 0.0:
            return 500
        ratio = (value + self._xyz_limit) / (2.0 * self._xyz_limit)
        ratio = max(0.0, min(1.0, ratio))
        return int(round(ratio * 1000))

    def _slider_to_xyz(self, slider_value: int) -> float:
        if self._xyz_limit <= 0.0:
            return 0.0
        ratio = slider_value / 1000.0
        return -self._xyz_limit + ratio * (2.0 * self._xyz_limit)

    def _sync_xyz_widgets(self, source_axis: str | None = None, source: str | None = None) -> None:
        for axis in ("x", "y", "z"):
            value = self._robot_offset[axis]
            slider = self._robot_xyz_sliders.get(axis)
            input_box = self._robot_xyz_inputs.get(axis)
            if slider is not None and not (source == "slider" and axis == source_axis):
                with QSignalBlocker(slider):
                    slider.setValue(self._xyz_to_slider(value))
            if input_box is not None and not (source == "input" and axis == source_axis):
                with QSignalBlocker(input_box):
                    input_box.setText(self._format_xyz_numeric(value))

    def _on_xyz_slider_changed(self, axis: str, slider_value: int) -> None:
        self._robot_offset[axis] = self._slider_to_xyz(slider_value)
        self._sync_xyz_widgets(source_axis=axis, source="slider")
        self._render_current_scene(log_collision_changes=False)

    def _on_robot_xyz_committed(self, axis: str) -> None:
        input_box = self._robot_xyz_inputs.get(axis)
        if input_box is None:
            return
        raw = input_box.text().strip().lower()
        if raw.endswith("m"):
            raw = raw[:-1].strip()
        try:
            value = float(raw)
        except Exception:
            self._sync_xyz_widgets()
            self.statusBar().showMessage(f"Invalid {axis.upper()} value. Example: 0.15")
            return

        if abs(value) > self._xyz_limit:
            self._xyz_limit = min(max(abs(value) * 1.15, self._xyz_limit), 10.0)
        self._robot_offset[axis] = value
        self._sync_xyz_widgets(source_axis=axis, source="input")
        self._render_current_scene(log_collision_changes=False)

    def _reset_robot_xyz(self) -> None:
        self._robot_offset = {"x": 0.0, "y": 0.0, "z": 0.0}
        self._xyz_limit = 1.0
        self._sync_xyz_widgets()
        self._render_current_scene(log_collision_changes=False)

    def _on_view_option_changed(self, *_args) -> None:
        self._render_current_scene(log_collision_changes=False)

    def _render_current_scene(self, log_collision_changes: bool, refit_camera: bool = False) -> SceneBuildResult | None:
        if self._scene_model is None:
            return None

        scene = render_scene(
            self._scene_model,
            joint_positions=self._joint_values,
            robot_offset=(self._robot_offset["x"], self._robot_offset["y"], self._robot_offset["z"]),
            show_collision=self.show_collision_checkbox.isChecked(),
            detect_collision=True,
        )

        visible_collision = scene.collision_meshes if self.show_collision_checkbox.isChecked() else []
        self.viewport.set_scene(scene.visual_meshes, visible_collision, refit_camera=refit_camera)

        self.statusBar().showMessage(
            f"visual={scene.rendered_meshes}  collision={scene.rendered_collision_meshes}  "
            f"pairs={len(scene.collision_pairs)}  xyz=({self._robot_offset['x']:.3f}, "
            f"{self._robot_offset['y']:.3f}, {self._robot_offset['z']:.3f})"
        )

        if log_collision_changes:
            pairs = {tuple(sorted(pair)) for pair in scene.collision_pairs}
            if pairs != self._last_collision_pairs:
                self._last_collision_pairs = pairs
                if pairs:
                    self._append_log(f"[COLLISION] {len(pairs)} pair(s) detected")
                    for left, right in sorted(pairs)[:6]:
                        self._append_log(f"[COLLISION] {left} <-> {right}")
                else:
                    self._append_log("[COLLISION] clear")
        else:
            self._last_collision_pairs = {tuple(sorted(pair)) for pair in scene.collision_pairs}

        return scene

    def _append_model_log(self, model: ParsedModel, scene: SceneBuildResult) -> None:
        self._append_log("=" * 56)
        self._append_log(f"[LOAD] {model.path}")
        self._append_log(f"[INFO] root_tag={model.root_tag}, robot={model.robot_name or '(none)'}")
        self._append_log(f"[INFO] links={len(model.link_names)}, joints={len(model.joint_names)}")
        self._append_log(
            f"[INFO] rendered_visual={scene.rendered_meshes}, rendered_collision={scene.rendered_collision_meshes}"
        )
        if scene.collision_pairs:
            self._append_log(f"[INFO] collision_pairs={len(scene.collision_pairs)}")
        for warning in scene.warnings:
            self._append_log(f"[WARN] {warning}")

    def _append_log(self, text: str) -> None:
        self.log_panel.append(text)
