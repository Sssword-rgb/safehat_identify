import cv2
import numpy as np
from mss import mss
from ultralytics import YOLO
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QRect
from PyQt5.QtWidgets import QWidget, QApplication
from PyQt5.QtGui import QPainter, QPen, QBrush, QColor


# --- 1. 新增：屏幕区域选择器 (类似截图工具) ---
class ScreenRegionSelector(QWidget):
    # 定义一个信号，当选择完成时，把坐标(left, top, width, height)发出去
    selection_finished = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        # 设置窗口全屏、无边框、顶层显示
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setStyleSheet("background-color: black;")
        self.setWindowOpacity(0.3)  # 设置透明度，让用户能看到屏幕背后
        self.setGeometry(QApplication.desktop().screenGeometry())
        self.setCursor(Qt.CrossCursor)  # 鼠标变成十字架

        self.start_point = None
        self.end_point = None
        self.is_selecting = False

    def mousePressEvent(self, event):
        self.start_point = event.pos()
        self.end_point = event.pos()
        self.is_selecting = True
        self.update()

    def mouseMoveEvent(self, event):
        if self.is_selecting:
            self.end_point = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        self.is_selecting = False
        self.close()  # 释放鼠标后关闭窗口

        # 计算最终的选区
        rect = QRect(self.start_point, self.end_point).normalized()

        # 转换为 mss 需要的格式 (top, left, width, height)
        # 注意：需要防止宽度或高度为0
        if rect.width() > 10 and rect.height() > 10:
            monitor = {
                "top": rect.y(),
                "left": rect.x(),
                "width": rect.width(),
                "height": rect.height()
            }
            self.selection_finished.emit(monitor)

    def paintEvent(self, event):
        if self.start_point and self.end_point:
            painter = QPainter(self)
            painter.setPen(QPen(QColor(255, 0, 0), 2, Qt.SolidLine))  # 红色边框
            painter.setBrush(QBrush(QColor(255, 255, 255, 50)))  # 内部填充淡白色

            rect = QRect(self.start_point, self.end_point).normalized()
            painter.drawRect(rect)


# --- 2. 修改：屏幕检测线程 ---
class ScreenDetector(QThread):
    change_pixmap_signal = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.running = True
        self.model = YOLO('../models/yolov8m.pt')
        self.sct = mss()
        # 默认值，会被 set_region 覆盖
        self.monitor = {"top": 100, "left": 100, "width": 800, "height": 600}

    def set_region(self, monitor_dict):
        """设置检测区域"""
        self.monitor = monitor_dict

    def run(self):
        self.running = True
        while self.running:
            try:
                # 截屏
                img = np.array(self.sct.grab(self.monitor))
                # 转换颜色 BGRA -> BGR
                frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

                # YOLO 推理
                results = self.model(frame, stream=True, verbose=False)
                for r in results:
                    frame = r.plot()

                self.change_pixmap_signal.emit(frame)
            except Exception as e:
                print(f"Screen capture error: {e}")
                # 防止坐标越界导致崩溃
                self.running = False
                break

    def stop(self):
        self.running = False
        self.wait()


# 独立测试代码
if __name__ == "__main__":
    import sys

    app = QApplication(sys.argv)

    # 测试选择器
    selector = ScreenRegionSelector()


    def on_selected(monitor):
        print(f"Selected Region: {monitor}")
        # 这里可以启动检测线程...


    selector.selection_finished.connect(on_selected)
    selector.show()
    sys.exit(app.exec_())