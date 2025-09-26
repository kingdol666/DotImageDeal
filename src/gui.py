import sys
import os
from PyQt6.QtWidgets import (QApplication, QMainWindow, QLabel, QPushButton,
                             QVBoxLayout, QWidget, QFileDialog, QHBoxLayout,
                             QSlider, QDoubleSpinBox, QFrame, QRubberBand,
                             QProgressDialog, QLineEdit, QGroupBox, QGridLayout, QSizePolicy, QMessageBox, QDialog, QScrollArea, QStyle, QSplitter, QComboBox)
from PyQt6.QtGui import QPixmap, QIcon, QFont, QFont
from PyQt6.QtCore import Qt, QRect, QPoint, QSize, pyqtSignal
from PIL import Image, ImageDraw
from PIL.ImageQt import ImageQt
from main import (mark_dark_particles_adaptive, mark_dark_particles_gradient, 
                    mark_particles_with_clustering, analyze_and_highlight_particles, 
                    save_particle_data_to_csv)

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")

    return os.path.join(base_path, relative_path)

class ScaledPixmapLabel(QLabel):
    """
    一个自定义的QLabel，可以自动缩放其显示的QPixmap以适应窗口大小，同时保持原始的宽高比。
    """
    def __init__(self, *args, **kwargs):
        """
        构造函数。初始化QLabel并设置最小尺寸。
        """
        super().__init__(*args, **kwargs)
        self.setMinimumSize(1, 1)
        self._unscaled_pixmap = QPixmap()

    def setPixmap(self, pixmap):
        """
        设置要显示的原始QPixmap。

        Args:
            pixmap (QPixmap): 未经缩放的原始图像。
        """
        self._unscaled_pixmap = pixmap
        self._update_scaled_pixmap()

    def pixmap(self):
        """
        重写父类方法，返回当前正在显示的、已经过缩放的QPixmap。

        Returns:
            QPixmap: 已缩放的图像。
        """
        return super().pixmap()

    def unscaled_pixmap(self):
        """
        返回未经缩放的原始QPixmap。

        Returns:
            QPixmap: 原始图像。
        """
        return self._unscaled_pixmap

    def resizeEvent(self, event):
        """
        当窗口大小改变时触发的事件，调用更新缩放图像的方法。

        Args:
            event (QResizeEvent): 尺寸改变事件。
        """
        self._update_scaled_pixmap()
        super().resizeEvent(event)

    def _update_scaled_pixmap(self):
        """
        根据当前窗口的大小，重新计算并设置缩放后的QPixmap。
        """
        if self._unscaled_pixmap.isNull():
            super().setPixmap(QPixmap())
            return
        
        scaled = self._unscaled_pixmap.scaled(self.size(),
                                             Qt.AspectRatioMode.KeepAspectRatio,
                                             Qt.TransformationMode.SmoothTransformation)
        super().setPixmap(scaled)

class ImageSelectionLabel(ScaledPixmapLabel):
    """
    继承自ScaledPixmapLabel，增加了使用鼠标进行矩形区域选择（橡皮筋）的功能。
    """
    selection_changed = pyqtSignal() # 当选区发生变化时发射的信号

    def __init__(self, *args, **kwargs):
        """
        构造函数。初始化父类和橡皮筋选择工具。
        """
        super().__init__(*args, **kwargs)
        self.rubber_band = QRubberBand(QRubberBand.Shape.Rectangle, self)
        self.selection_origin = QPoint()
        self.is_moving_selection = False
        self.move_offset = QPoint()
        self.setMouseTracking(True) # 允许在没有按下鼠标按钮的情况下跟踪鼠标移动

    def mousePressEvent(self, event):
        """
        当鼠标左键按下时，开始橡皮筋选择。

        Args:
            event (QMouseEvent): 鼠标事件。
        """
        if event.button() == Qt.MouseButton.LeftButton and not self.unscaled_pixmap().isNull():
            if self.rubber_band.isVisible() and self.rubber_band.geometry().contains(event.pos()):
                self.is_moving_selection = True
                self.move_offset = event.pos() - self.rubber_band.pos()
            else:
                self.is_moving_selection = False
                self.selection_origin = event.pos()
                self.rubber_band.setGeometry(QRect(self.selection_origin, QSize()))
                self.rubber_band.show()

    def mouseMoveEvent(self, event):
        """
        当鼠标拖动时，更新橡皮筋选区的大小。

        Args:
            event (QMouseEvent): 鼠标事件。
        """
        # 仅在按下左键时移动或调整大小
        if event.buttons() == Qt.MouseButton.LeftButton:
            if self.is_moving_selection:
                new_pos = event.pos() - self.move_offset
                self.rubber_band.move(new_pos)
            elif not self.selection_origin.isNull() and not self.unscaled_pixmap().isNull():
                self.rubber_band.setGeometry(QRect(self.selection_origin, event.pos()).normalized())

        # 无论是否按下按钮，都根据悬停位置更新光标形状
        if self.rubber_band.isVisible() and self.rubber_band.geometry().contains(event.pos()):
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)

    def mouseReleaseEvent(self, event):
        """
        当鼠标左键释放时，结束选择并隐藏橡皮筋，同时发射selection_changed信号。

        Args:
            event (QMouseEvent): 鼠标事件。
        """
        if event.button() == Qt.MouseButton.LeftButton and not self.unscaled_pixmap().isNull():
            if self.is_moving_selection:
                self.is_moving_selection = False
            else:
                self.rubber_band.hide() # 仅在创建新选区时隐藏
            
            if self.rubber_band.width() < 5 or self.rubber_band.height() < 5:
                self.rubber_band.hide()
            else:
                self.rubber_band.show()

            self.selection_changed.emit()

    def get_selection(self):
        """
        获取当前橡皮筋选区的几何信息。

        Returns:
            QRect: 选区的矩形。
        """
        return self.rubber_band.geometry()

class MainWindow(QMainWindow):
    """
    程序的主窗口类，负责UI的初始化、布局和所有用户交互逻辑。
    """
    def __init__(self):
        """
        构造函数。初始化整个用户界面。
        """
        super().__init__()
        self.setWindowTitle("Dark Particle Analyzer - 深色粒子分析器")
        self.setGeometry(100, 100, 1600, 700)
        self.setWindowIcon(QIcon(resource_path("public/images/icon.svg")))

        # 初始化图像显示区域
        self.original_image_label = ImageSelectionLabel()
        
        self.original_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.original_image_label.setFrameShape(QFrame.Shape.StyledPanel)
        self.original_image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.original_image_label.selection_changed.connect(self.process_image)

        self.processed_image_label = ScaledPixmapLabel("点击Load Image按钮选择一张需要处理的模板图像.")
        self.processed_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.processed_image_label.setFrameShape(QFrame.Shape.StyledPanel)
        self.processed_image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        # 初始化功能按钮
        self.load_button = QPushButton("Load Image")
        self.load_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton))
        self.load_button.clicked.connect(self.load_image)

        self.save_button = QPushButton("Save Result")
        self.save_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
        self.save_button.clicked.connect(self.save_image)
        self.save_button.setEnabled(False)

        self.export_csv_button = QPushButton("Export CSV")
        self.export_csv_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogDetailedView))
        self.export_csv_button.clicked.connect(self.export_csv)
        self.export_csv_button.setEnabled(False)
        self.clear_button = QPushButton("Clear Selection")
        self.clear_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TrashIcon))
        self.clear_button.clicked.connect(self.clear_selection)
        self.clear_button.setEnabled(False)

        self.batch_button = QPushButton("Batch Process")
        self.batch_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogListView))
        self.batch_button.clicked.connect(self.batch_process_images)

        self.theme_button = QPushButton("Toggle Theme")
        self.theme_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload))
        self.theme_button.clicked.connect(self.toggle_theme)

        self.help_button = QPushButton("Help")
        self.help_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxQuestion))
        self.help_button.clicked.connect(self.show_help)

        # --- 模式选择下拉菜单 ---
        self.mode_label = QLabel("Processing Mode:")
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Standard", "Gradient", "Clustering", "Outline"])
        self.mode_combo.setToolTip("Select the particle marking mode.")
        self.mode_combo.currentTextChanged.connect(self.on_mode_changed)

        # 为按钮设置对象名以便在QSS中应用特定样式
        self.load_button.setObjectName("iconButton")
        self.save_button.setObjectName("iconButton")
        self.export_csv_button.setObjectName("iconButton")
        self.clear_button.setObjectName("iconButton")
        self.batch_button.setObjectName("iconButton")
        self.theme_button.setObjectName("iconButton")
        self.help_button.setObjectName("iconButton")
        
        # --- 参数设置区域 ---
        params_group = QGroupBox("Processing Parameters")
        params_layout = QGridLayout(params_group)

        # 灵敏度下限
        self.sensitivity_min_label = QLabel("Sensitivity Min:")
        self.sensitivity_min_label.setToolTip("识别灵敏度下限 (0.0 ~ 1.0)。")
        self.sensitivity_min_slider = QSlider(Qt.Orientation.Horizontal)
        self.sensitivity_min_slider.setRange(0, 100)
        self.sensitivity_min_slider.setValue(20)
        self.sensitivity_min_spinbox = QDoubleSpinBox()
        self.sensitivity_min_spinbox.setRange(0.0, 1.0)
        self.sensitivity_min_spinbox.setSingleStep(0.01)
        self.sensitivity_min_spinbox.setValue(0.2)
        self.sensitivity_min_slider.valueChanged.connect(lambda val: self.sensitivity_min_spinbox.setValue(val / 100.0))
        self.sensitivity_min_spinbox.valueChanged.connect(lambda val: self.sensitivity_min_slider.setValue(int(val * 100)))
        self.sensitivity_min_spinbox.valueChanged.connect(self.process_image)

        # 灵敏度上限
        self.sensitivity_max_label = QLabel("Sensitivity Max:")
        self.sensitivity_max_label.setToolTip("识别灵敏度上限 (0.0 ~ 1.0)。")
        self.sensitivity_max_slider = QSlider(Qt.Orientation.Horizontal)
        self.sensitivity_max_slider.setRange(0, 100)
        self.sensitivity_max_slider.setValue(90)
        self.sensitivity_max_spinbox = QDoubleSpinBox()
        self.sensitivity_max_spinbox.setRange(0.0, 1.0)
        self.sensitivity_max_spinbox.setSingleStep(0.01)
        self.sensitivity_max_spinbox.setValue(0.9)
        self.sensitivity_max_slider.valueChanged.connect(lambda val: self.sensitivity_max_spinbox.setValue(val / 100.0))
        self.sensitivity_max_spinbox.valueChanged.connect(lambda val: self.sensitivity_max_slider.setValue(int(val * 100)))
        self.sensitivity_max_spinbox.valueChanged.connect(self.process_image)

        # 模糊半径
        self.blur_label = QLabel("Blur Radius:")
        self.blur_label.setToolTip("用于计算局部背景亮度的模糊半径。\n该值应大于要识别的最大粒子的半径。")
        self.blur_slider = QSlider(Qt.Orientation.Horizontal)
        self.blur_slider.setRange(1, 100)
        self.blur_slider.setValue(8)
        self.blur_spinbox = QDoubleSpinBox()
        self.blur_spinbox.setRange(1, 100)
        self.blur_spinbox.setSingleStep(1)
        self.blur_spinbox.setValue(8)
        self.blur_slider.valueChanged.connect(self.blur_spinbox.setValue)
        self.blur_spinbox.valueChanged.connect(lambda val: self.blur_slider.setValue(int(val)))
        self.blur_spinbox.valueChanged.connect(self.process_image)

        # 边框宽度
        self.border_label = QLabel("Border Width:")
        self.border_label.setToolTip("要忽略的图像边框宽度（像素）。\n此区域内的任何内容都不会被标记。")
        self.border_slider = QSlider(Qt.Orientation.Horizontal)
        self.border_slider.setRange(0, 100)
        self.border_slider.setValue(2)
        self.border_spinbox = QDoubleSpinBox()
        self.border_spinbox.setRange(0, 100)
        self.border_spinbox.setSingleStep(1)
        self.border_spinbox.setValue(2)
        self.border_slider.valueChanged.connect(self.border_spinbox.setValue)
        self.border_spinbox.valueChanged.connect(lambda val: self.border_slider.setValue(int(val)))
        self.border_spinbox.valueChanged.connect(self.process_image)

        params_layout.addWidget(self.sensitivity_min_label, 0, 0)
        params_layout.addWidget(self.sensitivity_min_slider, 0, 1)
        params_layout.addWidget(self.sensitivity_min_spinbox, 0, 2)
        params_layout.addWidget(self.sensitivity_max_label, 1, 0)
        params_layout.addWidget(self.sensitivity_max_slider, 1, 1)
        params_layout.addWidget(self.sensitivity_max_spinbox, 1, 2)
        params_layout.addWidget(self.blur_label, 2, 0)
        params_layout.addWidget(self.blur_slider, 2, 1)
        params_layout.addWidget(self.blur_spinbox, 2, 2)
        params_layout.addWidget(self.border_label, 3, 0)
        params_layout.addWidget(self.border_slider, 3, 1)
        params_layout.addWidget(self.border_spinbox, 3, 2)

        # --- 粒子大小筛选区域 ---
        size_params_group = QGroupBox("Particle Size Filter")
        size_params_layout = QGridLayout(size_params_group)
        self.min_size_label = QLabel("Min Particle Size:")
        self.min_size_label.setToolTip("标记的最小粒子面积（像素数）。\n设置为0则不限制。")
        self.min_size_slider = QSlider(Qt.Orientation.Horizontal)
        self.min_size_slider.setRange(0, 1000)
        self.min_size_slider.setValue(0)
        self.min_size_spinbox = QDoubleSpinBox()
        self.min_size_spinbox.setRange(0, 10000)
        self.min_size_spinbox.setSingleStep(10)
        self.min_size_spinbox.setValue(0)
        self.min_size_slider.valueChanged.connect(self.min_size_spinbox.setValue)
        self.min_size_spinbox.valueChanged.connect(lambda val: self.min_size_slider.setValue(int(val)))
        self.min_size_spinbox.valueChanged.connect(self.process_image)

        self.max_size_label = QLabel("Max Particle Size:")
        self.max_size_label.setToolTip("标记的最大粒子面积（像素数）。\n设置为0则不限制。")
        self.max_size_slider = QSlider(Qt.Orientation.Horizontal)
        self.max_size_slider.setRange(0, 10000)
        self.max_size_slider.setValue(0)
        self.max_size_spinbox = QDoubleSpinBox()
        self.max_size_spinbox.setRange(0, 100000)
        self.max_size_spinbox.setSingleStep(100)
        self.max_size_spinbox.setValue(0)
        self.max_size_slider.valueChanged.connect(self.max_size_spinbox.setValue)
        self.max_size_spinbox.valueChanged.connect(lambda val: self.max_size_slider.setValue(int(val)))
        self.max_size_spinbox.valueChanged.connect(self.process_image)

        size_params_layout.addWidget(self.min_size_label, 0, 0)
        size_params_layout.addWidget(self.min_size_slider, 0, 1)
        size_params_layout.addWidget(self.min_size_spinbox, 0, 2)
        size_params_layout.addWidget(self.max_size_label, 1, 0)
        size_params_layout.addWidget(self.max_size_slider, 1, 1)
        size_params_layout.addWidget(self.max_size_spinbox, 1, 2)

        # --- 聚类参数区域 ---
        self.cluster_params_group = QGroupBox("Clustering Parameters")
        cluster_params_layout = QGridLayout(self.cluster_params_group)
        self.cluster_eps_label = QLabel("Cluster EPS:")
        self.cluster_eps_label.setToolTip("DBSCAN聚类中两个样本被视为邻居的最大距离。")
        self.cluster_eps_slider = QSlider(Qt.Orientation.Horizontal)
        self.cluster_eps_slider.setRange(1, 200)
        self.cluster_eps_slider.setValue(50)
        self.cluster_eps_spinbox = QDoubleSpinBox()
        self.cluster_eps_spinbox.setRange(1, 500)
        self.cluster_eps_spinbox.setSingleStep(1)
        self.cluster_eps_spinbox.setValue(50)
        self.cluster_eps_slider.valueChanged.connect(self.cluster_eps_spinbox.setValue)
        self.cluster_eps_spinbox.valueChanged.connect(lambda val: self.cluster_eps_slider.setValue(int(val)))
        self.cluster_eps_spinbox.valueChanged.connect(self.process_image)

        self.cluster_min_samples_label = QLabel("Min Samples:")
        self.cluster_min_samples_label.setToolTip("DBSCAN聚类中一个点被视为核心点的邻域中的样本数。")
        self.cluster_min_samples_slider = QSlider(Qt.Orientation.Horizontal)
        self.cluster_min_samples_slider.setRange(1, 20)
        self.cluster_min_samples_slider.setValue(5)
        self.cluster_min_samples_spinbox = QDoubleSpinBox()
        self.cluster_min_samples_spinbox.setRange(1, 50)
        self.cluster_min_samples_spinbox.setSingleStep(1)
        self.cluster_min_samples_spinbox.setValue(5)
        self.cluster_min_samples_slider.valueChanged.connect(self.cluster_min_samples_spinbox.setValue)
        self.cluster_min_samples_spinbox.valueChanged.connect(lambda val: self.cluster_min_samples_slider.setValue(int(val)))
        self.cluster_min_samples_spinbox.valueChanged.connect(self.process_image)

        cluster_params_layout.addWidget(self.cluster_eps_label, 0, 0)
        cluster_params_layout.addWidget(self.cluster_eps_slider, 0, 1)
        cluster_params_layout.addWidget(self.cluster_eps_spinbox, 0, 2)
        cluster_params_layout.addWidget(self.cluster_min_samples_label, 1, 0)
        cluster_params_layout.addWidget(self.cluster_min_samples_slider, 1, 1)
        cluster_params_layout.addWidget(self.cluster_min_samples_spinbox, 1, 2)
        self.cluster_params_group.setVisible(False) # 默认隐藏

        # --- 批量处理区域 ---
        batch_group = QGroupBox("Batch Processing")
        batch_main_layout = QVBoxLayout(batch_group)

        # 文件夹选择行
        dir_layout = QHBoxLayout()
        self.output_dir_label = QLabel("Output Directory:")
        self.output_dir_line_edit = QLineEdit(os.path.abspath("output"))
        self.output_dir_line_edit.setReadOnly(True)
        self.output_dir_button = QPushButton("Browse...")
        self.output_dir_button.clicked.connect(self.select_output_directory)
        dir_layout.addWidget(self.output_dir_label)
        dir_layout.addWidget(self.output_dir_line_edit, 1)
        dir_layout.addWidget(self.output_dir_button)

        # 动作按钮行
        action_layout = QHBoxLayout()
        action_layout.addStretch() # 将按钮推到右侧
        action_layout.addWidget(self.batch_button)

        batch_main_layout.addLayout(dir_layout)
        batch_main_layout.addLayout(action_layout)

        # --- 主布局 ---
        central_widget = QWidget()
        central_widget.setObjectName("centralWidget")
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0,0,0,0) # 占满整个窗口

        # 左侧：图像显示区
        image_container = QWidget()
        image_layout = QVBoxLayout(image_container)
        
        self.workspace_title_label = QLabel("Work Space")
        self.workspace_title_label.setObjectName("workspaceTitle")
        self.workspace_title_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        
        image_panels_layout = QHBoxLayout()
        image_panels_layout.addWidget(self.original_image_label, 1)
        image_panels_layout.addWidget(self.processed_image_label, 1)

        self.result_label = QLabel("Load an image and select a region to begin.")
        self.result_label.setObjectName("resultLabel")
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # --- Footer ---
        footer_layout = QHBoxLayout()
        footer_layout.setContentsMargins(10, 0, 10, 5)
        
        logo_label = QLabel()
        logo_label.setPixmap(QPixmap(resource_path("public/images/logo.svg")).scaled(96, 48, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

        logo_label.setObjectName("footerLogo")

        email_label = QLabel("作者邮箱: zhanghaozheng@mail.ustc.edu.cn")
        email_label.setObjectName("footerLabel")
        email_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # 设置字体为楷体并加粗
        font = QFont("楷体", 10, QFont.Weight.Bold)
        email_label.setFont(font)
        
        footer_layout.addWidget(logo_label)
        footer_layout.addStretch(1)
        footer_layout.addWidget(email_label)
        footer_layout.addStretch(1)

        image_layout.addWidget(self.workspace_title_label)
        image_layout.addLayout(image_panels_layout)
        image_layout.addWidget(self.result_label)
        image_layout.addLayout(footer_layout)

        # 右侧：控制面板
        control_panel = QWidget()
        control_panel.setObjectName("controlPanel")
        control_panel_layout = QVBoxLayout(control_panel)

        top_buttons_layout = QGridLayout()
        top_buttons_layout.addWidget(self.load_button, 0, 0)
        top_buttons_layout.addWidget(self.save_button, 0, 1)
        top_buttons_layout.addWidget(self.export_csv_button, 0, 2)
        top_buttons_layout.addWidget(self.clear_button, 1, 0)
        top_buttons_layout.addWidget(self.help_button, 1, 1)
        
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(self.mode_label)
        mode_layout.addWidget(self.mode_combo)
        top_buttons_layout.addLayout(mode_layout, 1, 2)
        
        control_panel_layout.addLayout(top_buttons_layout)
        control_panel_layout.addWidget(params_group)
        control_panel_layout.addWidget(size_params_group)
        control_panel_layout.addWidget(self.cluster_params_group)
        control_panel_layout.addWidget(batch_group)
        control_panel_layout.addStretch() # 将所有控件推到顶部

        # --- 分隔器，用于调整左右区域大小 ---
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(image_container)
        splitter.addWidget(control_panel)
        splitter.setSizes([800, 400]) # 设置初始尺寸比例
        splitter.setHandleWidth(10)
        splitter.setObjectName("mainSplitter")

        main_layout.addWidget(splitter)
        self.setCentralWidget(central_widget)

        # 初始化状态变量
        self.pil_image = None
        self.last_selection_box = None
        self.last_result_image = None
        self.last_particle_data = None
        self.last_image_dimensions = None

        # 初始化主题属性
        self.is_dark_theme = True
        self.dark_style = ""
        self.light_style = ""
        self.load_themes()
        self.toggle_theme() # 应用初始主题

    def load_themes(self):
        """
        从 .qss 文件中加载深色和浅色两种主题的样式表。
        """
        try:
            bg_path = resource_path('public/images/background.png').replace('\\', '/')
            with open(resource_path('src/style/style.qss'), 'r') as f:
                self.dark_style = f.read().replace('BG_IMG_PATH', bg_path)
            with open(resource_path('src/style/style_light.qss'), 'r') as f:
                self.light_style = f.read().replace('BG_IMG_PATH', bg_path)
        except FileNotFoundError as e:
            print(f"加载样式表失败: {e}。请确保 style.qss 和 style_light.qss 文件位于 src/style 目录下。")

    def toggle_theme(self):
        """
        切换应用程序的深色和浅色主题。
        """
        if self.is_dark_theme:
            QApplication.instance().setStyleSheet(self.light_style)
        else:
            QApplication.instance().setStyleSheet(self.dark_style)
        self.is_dark_theme = not self.is_dark_theme

    def on_mode_changed(self, mode):
        """
        当处理模式改变时调用。
        """
        is_clustering = (mode == "Clustering")
        self.cluster_params_group.setVisible(is_clustering)
        self.process_image()

    def select_output_directory(self):
        """
        打开一个对话框，让用户选择批量处理结果的输出目录。
        """
        output_dir = QFileDialog.getExistingDirectory(self, "选择输出目录", self.output_dir_line_edit.text())
        if output_dir:
            self.output_dir_line_edit.setText(output_dir)

    def batch_process_images(self):
        """
        执行批量处理操作。
        """
        file_paths, _ = QFileDialog.getOpenFileNames(self, "选择要批量处理的图片", "", "Image Files (*.png *.jpg *.bmp)")
        if not file_paths:
            return

        output_dir = self.output_dir_line_edit.text()
        if not output_dir or not os.path.isdir(output_dir):
            self.result_label.setText("错误：无效或未选择输出目录。")
            return

        # 获取当前设置的参数
        sensitivity_min = self.sensitivity_min_spinbox.value()
        sensitivity_max = self.sensitivity_max_spinbox.value()
        blur_radius = int(self.blur_spinbox.value())
        border_width = int(self.border_spinbox.value())
        min_size = int(self.min_size_spinbox.value())
        max_size = int(self.max_size_spinbox.value()) if self.max_size_spinbox.value() > 0 else None
        
        # 获取聚类参数
        cluster_eps = int(self.cluster_eps_spinbox.value())
        cluster_min_samples = int(self.cluster_min_samples_spinbox.value())
        
        current_mode = self.mode_combo.currentText()

        # 创建并显示进度条
        progress = QProgressDialog("正在处理图片...", "取消", 0, len(file_paths), self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setAutoClose(True)
        progress.setMinimumDuration(0)

        for i, file_path in enumerate(file_paths):
            progress.setValue(i)
            if progress.wasCanceled():
                break

            base_name = os.path.basename(file_path)
            name, ext = os.path.splitext(base_name)
            output_path = os.path.join(output_dir, f"{name}_marked{ext}")
            
            try:
                params = {
                    "image_input": file_path,
                    "sensitivity_min": sensitivity_min,
                    "sensitivity_max": sensitivity_max,
                    "output_path": output_path,
                    "blur_radius": blur_radius,
                    "border_width": border_width,
                    "selection_box": self.last_selection_box,
                    "min_particle_size": min_size,
                    "max_particle_size": max_size,
                }
                if current_mode == "Standard":
                    mark_dark_particles_adaptive(**params)
                elif current_mode == "Gradient":
                    mark_dark_particles_gradient(**params)
                elif current_mode == "Clustering":
                    params["cluster_eps"] = int(self.cluster_eps_spinbox.value())
                    params["cluster_min_samples"] = int(self.cluster_min_samples_spinbox.value())
                    try:
                        result_img, percentage, num_particles, cluster_count = mark_particles_with_clustering(**params)
                    except Exception as e:
                        QMessageBox.warning(self, "聚类失败", "检测到的粒子少于2个，无法进行聚类，请调整参数或选择更大的区域。")
                        self.result_label.setText("Particle Percentage: N/A  |  Particle Count: < 2  |  Cluster Count: N/A")
                        return
                elif current_mode == "Outline":
                    result_img, percentage, num_particles, self.last_particle_data = analyze_and_highlight_particles(**params)
                    cluster_count = None
                    self.export_csv_button.setEnabled(True) # 修正: 无论是否找到粒子都启用
                else:
                    return # Should not happen
            
            except Exception as e:
                print(f"处理 {file_path} 时出错: {e}")
        
        progress.setValue(len(file_paths))

    def pil_to_pixmap(self, pil_img):
        """
        将Pillow Image对象转换为QPixmap对象。

        Args:
            pil_img (PIL.Image.Image): Pillow图像对象。

        Returns:
            QPixmap: PyQt图像对象。
        """
        if pil_img is None:
            return QPixmap()
        qt_img = ImageQt(pil_img.convert("RGBA"))
        return QPixmap.fromImage(qt_img)

    def load_image(self):
        """
        打开文件对话框以加载新图像。
        """
        file_path, _ = QFileDialog.getOpenFileName(self, "打开图片", "", "Image Files (*.png *.jpg *.bmp)")
        if file_path:
            self.pil_image = Image.open(file_path)
            self.clear_selection(clear_image=False) # 重置状态但保留新图像
            self.original_image_label.setPixmap(self.pil_to_pixmap(self.pil_image))
            self.processed_image_label.setText("请选择一个区域进行处理。")
            self.result_label.setText("请选择一个区域开始分析。")

    def clear_selection(self, clear_image=True):
        """
        清除当前的选择和处理结果。

        Args:
            clear_image (bool): 是否同时清除已加载的图像。
        """
        self.last_selection_box = None
        self.last_result_image = None
        self.last_particle_data = None
        self.save_button.setEnabled(False)
        self.export_csv_button.setEnabled(False)
        self.clear_button.setEnabled(False)
        
        if clear_image and self.pil_image:
            self.original_image_label.setPixmap(self.pil_to_pixmap(self.pil_image))
        
        self.processed_image_label.setPixmap(QPixmap())
        self.processed_image_label.setText("请选择一个区域进行处理。")
        self.result_label.setText("粒子百分比: N/A | 粒子数量: N/A")

    def export_csv(self):
        """
        将分析出的粒子数据导出为CSV文件。
        """
        if self.last_particle_data is None:
            QMessageBox.warning(self, "无数据", "没有可供导出的粒子数据。请先在'Outline'模式下处理一张图片。")
            return

        file_path, _ = QFileDialog.getSaveFileName(self, "导出数据为CSV", "particle_data.csv", "CSV Files (*.csv)")
        
        if file_path:
            width, height = (None, None)
            if self.last_selection_box:
                left, top, right, bottom = self.last_selection_box
                width = right - left
                height = bottom - top
            
            save_particle_data_to_csv(self.last_particle_data, file_path, image_width=width, image_height=height)
            QMessageBox.information(self, "成功", f"数据已成功导出至:\n{file_path}")

    def save_image(self):
        """
        保存处理后的图像到文件。
        """
        if not self.last_result_image:
            return
        
        file_path, _ = QFileDialog.getSaveFileName(self, "保存图片", "marked_result.png", "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg)")
        if file_path:
            try:
                self.last_result_image.save(file_path)
                print(f"结果已保存至 {file_path}")
            except Exception as e:
                print(f"保存文件时出错: {e}")

    def process_image(self):
        """
        核心图像处理函数。根据当前参数处理选定区域或整个图像。
        """
        if not self.pil_image:
            return
        
        self.last_image_dimensions = self.pil_image.size

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            selection_qrect = self.original_image_label.get_selection()
            
            if not selection_qrect.isNull() and selection_qrect.width() > 1 and selection_qrect.height() > 1:
                scaled_pixmap = self.original_image_label.pixmap()
                if scaled_pixmap.isNull():
                    return

                label_size = self.original_image_label.size()
                pixmap_size = scaled_pixmap.size()
                offset_x = (label_size.width() - pixmap_size.width()) / 2
                offset_y = (label_size.height() - pixmap_size.height()) / 2
                adj_rect = selection_qrect.translated(-int(offset_x), -int(offset_y))

                img_width, img_height = self.pil_image.size
                if pixmap_size.width() == 0 or pixmap_size.height() == 0:
                    return

                x_scale = img_width / pixmap_size.width()
                y_scale = img_height / pixmap_size.height()

                left = int(adj_rect.left() * x_scale)
                top = int(adj_rect.top() * y_scale)
                right = int(adj_rect.right() * x_scale)
                bottom = int(adj_rect.bottom() * y_scale)
                
                left, right = sorted((max(0, left), min(img_width, right)))
                top, bottom = sorted((max(0, top), min(img_height, bottom)))
                self.last_selection_box = (left, top, right, bottom)
            
            if not self.last_selection_box:
                return

            sensitivity_min = self.sensitivity_min_spinbox.value()
            sensitivity_max = self.sensitivity_max_spinbox.value()
            blur_radius = int(self.blur_spinbox.value())
            border_width = int(self.border_spinbox.value())
            min_size = int(self.min_size_spinbox.value())
            max_size = int(self.max_size_spinbox.value()) if self.max_size_spinbox.value() > 0 else None
            
            current_mode = self.mode_combo.currentText()

            # 重置粒子数据和导出按钮状态
            self.last_particle_data = None
            self.export_csv_button.setEnabled(False)

            # Ensure the output directory exists before processing
            os.makedirs("output", exist_ok=True)
            
            params = {
                "image_input": self.pil_image.copy(),
                "sensitivity_min": sensitivity_min,
                "sensitivity_max": sensitivity_max,
                "output_path": 'output/gui_marked_result.png',
                "blur_radius": blur_radius,
                "border_width": border_width,
                "selection_box": self.last_selection_box,
                "min_particle_size": min_size,
                "max_particle_size": max_size,
            }

            if current_mode == "Standard":
                result_img, percentage, num_particles = mark_dark_particles_adaptive(**params)
                cluster_count = None
            elif current_mode == "Gradient":
                result_img, percentage, num_particles = mark_dark_particles_gradient(**params)
                cluster_count = None
            elif current_mode == "Clustering":
                params["cluster_eps"] = int(self.cluster_eps_spinbox.value())
                params["cluster_min_samples"] = int(self.cluster_min_samples_spinbox.value())
                try:
                    result_img, percentage, num_particles, cluster_count = mark_particles_with_clustering(**params)
                except Exception as e:
                    QMessageBox.warning(self, "聚类失败", "检测到的粒子少于2个，无法进行聚类，请调整参数或选择更大的区域。")
                    self.result_label.setText("Particle Percentage: N/A  |  Particle Count: < 2  |  Cluster Count: N/A")
                    return
            elif current_mode == "Outline":
                result_img, percentage, num_particles, self.last_particle_data = analyze_and_highlight_particles(**params)
                cluster_count = None
                self.export_csv_button.setEnabled(True) # 修正: 无论是否找到粒子都启用
            else:
                return # Should not happen
            
            original_with_box = self.pil_image.copy()
            draw = ImageDraw.Draw(original_with_box)
            draw.rectangle(self.last_selection_box, outline="blue", width=3)

            self.last_result_image = result_img
            self.save_button.setEnabled(True)
            self.clear_button.setEnabled(True)
            
            self.original_image_label.setPixmap(self.pil_to_pixmap(original_with_box))
            self.processed_image_label.setPixmap(self.pil_to_pixmap(result_img))
            
            result_text = f"Particle Percentage: {percentage:.2f}%  |  Particle Count: {num_particles}"
            if cluster_count is not None:
                result_text += f"  |  Cluster Count: {cluster_count}"
            self.result_label.setText(result_text)

        finally:
            QApplication.restoreOverrideCursor()

    def show_help(self):
        """
        显示一个包含程序使用说明的帮助对话框。
        """
        try:
            with open(resource_path('README.md'), 'r', encoding='utf-8') as f:
                help_text = f.read()

            dialog = QDialog(self)
            dialog.setWindowTitle("Help - 使用说明")
            dialog.setMinimumSize(800, 600)

            scroll_area = QScrollArea(dialog)
            scroll_area.setWidgetResizable(True)

            help_label = QLabel(help_text, dialog)
            help_label.setTextFormat(Qt.TextFormat.MarkdownText)
            help_label.setWordWrap(True)
            help_label.setOpenExternalLinks(True)
            help_label.setContentsMargins(10, 10, 10, 10)

            scroll_area.setWidget(help_label)

            layout = QVBoxLayout(dialog)
            layout.addWidget(scroll_area)
            dialog.setLayout(layout)

            dialog.setStyleSheet("""
                QDialog {
                    background-color: #f0f0f0;
                }
                QLabel {
                    color: #333;
                    background-color: #ffffff;
                }
                QScrollArea {
                    border: none;
                }
                QScrollBar:vertical {
                    border: 1px solid #cccccc;
                    background: #f0f0f0;
                    width: 15px;
                    margin: 0px 0px 0px 0px;
                }
                QScrollBar::handle:vertical {
                    background: #cccccc;
                    min-height: 20px;
                    border-radius: 7px;
                }
                QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                    height: 0px;
                }
            """)
            
            dialog.exec()

        except FileNotFoundError:
            QMessageBox.warning(self, "Error", "找不到帮助文件 (README.md)。")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
