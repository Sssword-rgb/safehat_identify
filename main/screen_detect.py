import cv2
import numpy as np
from mss import mss
from ultralytics import YOLO
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QRect
from PyQt5.QtWidgets import QWidget, QApplication
from PyQt5.QtGui import QPainter, QPen, QBrush, QColor


# --- 1. 屏幕区域选择器 (保持不变) ---
class ScreenRegionSelector(QWidget):
    selection_finished = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setStyleSheet("background-color: black;")
        self.setWindowOpacity(0.3)
        self.setGeometry(QApplication.desktop().screenGeometry())
        self.setCursor(Qt.CrossCursor)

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
        self.close()
        rect = QRect(self.start_point, self.end_point).normalized()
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
            painter.setPen(QPen(QColor(255, 0, 0), 2, Qt.SolidLine))
            painter.setBrush(QBrush(QColor(255, 255, 255, 50)))
            rect = QRect(self.start_point, self.end_point).normalized()
            painter.drawRect(rect)


# --- 2. 屏幕检测线程 (修复关键部分) ---
class ScreenDetector(QThread):
    change_pixmap_signal = pyqtSignal(object)

    def __init__(self, model):
        super().__init__()
        self.running = True
        self.model = model
        # 初始默认区域
        self.monitor = {"top": 100, "left": 100, "width": 800, "height": 600}

    def set_region(self, monitor_dict):
        """设置检测区域"""
        self.monitor = monitor_dict

    def run(self):
        self.running = True
        # 【修改点 1】使用 with 语句在子线程内初始化 mss
        with mss() as sct:
            while self.running:
                try:
                    # 【修改点 2】关键修复：使用 sct.grab 而不是 self.sct.grab
                    # 因为 self.sct 在 __init__ 中没有定义，且 mss 不是线程安全的
                    img = np.array(sct.grab(self.monitor))

                    # 转换颜色 BGRA -> BGR
                    frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

                    # YOLO 推理
                    results = self.model(frame, stream=True, verbose=False)
                    for r in results:
                        frame = r.plot()

                    # 发送信号
                    self.change_pixmap_signal.emit(frame)

                except Exception as e:
                    print(f"Screen capture error: {e}")
                    self.running = False
                    break

    def stop(self):
        self.running = False
        self.wait()


# 独立测试代码
if __name__ == "__main__":
    import sys

    app = QApplication(sys.argv)

    # 注意：独立测试时需要传入一个模型实例
    # model = YOLO('yolov8n.pt')
    # detector = ScreenDetector(model)

    selector = ScreenRegionSelector()


    def on_selected(monitor):
        print(f"Selected Region: {monitor}")


    selector.selection_finished.connect(on_selected)
    selector.show()
    sys.exit(app.exec_())