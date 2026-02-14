import sys
import cv2
from PyQt5.QtWidgets import (QApplication, QMainWindow, QPushButton, QVBoxLayout,
                             QHBoxLayout, QWidget, QLabel, QFileDialog)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from ultralytics import YOLO

from screen_detect import ScreenDetector, ScreenRegionSelector
# --- 导入我们写好的三个模块 ---
from main.camera_detect import CameraDetector
from screen_detect import ScreenDetector
from main.file_detect import FileDetector

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        print("正在预加载模型，请稍候...")
        self.shared_model = YOLO('../trainpy/safehat_project/v2_train/weights/best.pt')
        print("模型加载完成！")
        self.setWindowTitle("YOLOv8 模块化检测系统")
        self.setGeometry(100, 100, 1000, 700)

        # 1. 界面布局
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout()
        self.central_widget.setLayout(self.layout)

        # 视频显示区
        self.image_label = QLabel("欢迎使用！请选择下方的检测功能")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background-color: #222; color: #FFF; font-size: 20px;")
        self.image_label.setMinimumSize(800, 500)
        self.layout.addWidget(self.image_label)

        # 按钮区
        self.btn_layout = QHBoxLayout()
        self.btn_cam = QPushButton("🎥 开启摄像头")
        self.btn_scr = QPushButton("🖥️ 开启屏幕检测")
        self.btn_file = QPushButton("📂 上传文件")
        self.btn_stop = QPushButton("🛑 停止")

        # 美化按钮
        for btn in [self.btn_cam, self.btn_scr, self.btn_file, self.btn_stop]:
            btn.setMinimumHeight(50)
            btn.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.btn_stop.setStyleSheet("background-color: #ff5555; color: white; font-size: 16px;")

        self.btn_layout.addWidget(self.btn_cam)
        self.btn_layout.addWidget(self.btn_scr)
        self.btn_layout.addWidget(self.btn_file)
        self.btn_layout.addWidget(self.btn_stop)
        self.layout.addLayout(self.btn_layout)

        # 2. 信号与槽连接
        self.btn_cam.clicked.connect(self.start_camera)
        self.btn_scr.clicked.connect(self.start_screen)
        self.btn_file.clicked.connect(self.start_file)
        self.btn_stop.clicked.connect(self.stop_all)

        # 3. 实例化功能模块
        self.camera_thread = CameraDetector(self.shared_model)
        self.screen_thread = ScreenDetector(self.shared_model)
        self.file_thread = FileDetector(self.shared_model)

        # 新增：实例化一个选择器工具
        self.selector_tool = ScreenRegionSelector()
        # 连接选择器的信号 -> 这里的 start_screen_thread 函数
        self.selector_tool.selection_finished.connect(self.start_screen_thread)

        # 连接模块的信号到界面的更新函数
        self.camera_thread.change_pixmap_signal.connect(self.update_image)
        self.screen_thread.change_pixmap_signal.connect(self.update_image)
        self.file_thread.change_pixmap_signal.connect(self.update_image)
        self.camera_thread.alarm_status_signal.connect(self.handle_alarm_ui)

    def stop_all(self):
        """停止所有正在运行的线程"""
        if self.camera_thread.isRunning(): self.camera_thread.stop()
        if self.screen_thread.isRunning(): self.screen_thread.stop()
        if self.file_thread.isRunning(): self.file_thread.stop()
        self.image_label.setText("检测已停止")
        self.image_label.clear() # 清除画面

    def start_camera(self):
        self.stop_all() # 先停止其他的
        self.image_label.setText("正在启动摄像头...")
        self.camera_thread.start()

    def start_screen(self):
        self.stop_all()
        self.image_label.setText("请在屏幕上拖拽鼠标选择检测区域...")
        # 显示全屏选择器
        self.selector_tool.show()

    def start_screen_thread(self, monitor_coords):
        """
        步骤 2: 用户选完后，选择器会自动调用这个函数，传入坐标
        """
        self.image_label.setText(f"正在检测区域: {monitor_coords}")

        # 将坐标传给检测线程
        self.screen_thread.set_region(monitor_coords)

        # 启动线程
        self.screen_thread.start()

    def start_file(self):
        self.stop_all()
        file_path, _ = QFileDialog.getOpenFileName(self, "选择文件", "", "Videos/Images (*.mp4 *.avi *.jpg *.png)")
        if file_path:
            self.image_label.setText("正在加载文件...")
            self.file_thread.set_source(file_path)
            self.file_thread.start()

    def update_image(self, cv_img):
        """将OpenCV图像转换为Qt图像并显示"""
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        # 缩放图片适应窗口
        pixmap = QPixmap.fromImage(qt_img).scaled(
            self.image_label.width(),
            self.image_label.height(),
            Qt.KeepAspectRatio
        )
        self.image_label.setPixmap(pixmap)

    def closeEvent(self, event):
        self.stop_all()
        event.accept()

    def handle_alarm_ui(self, is_alarm):
        def handle_alarm_ui(self, is_alarm):
            # 使用 try-except 保护，防止主线程崩溃
            try:
                if is_alarm:
                    self.statusBar().showMessage("警告：未戴安全帽！")
                    # 暂时注释掉复杂的 setStyleSheet，只改文字测试稳定性
                    # self.statusBar().setStyleSheet("color: red;")
                else:
                    self.statusBar().showMessage("状态正常")
            except Exception as e:
                print(f"GUI Error: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())