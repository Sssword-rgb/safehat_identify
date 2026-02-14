import cv2
import time
import os
from ultralytics import YOLO
from PyQt5.QtCore import QThread, pyqtSignal


class FileDetector(QThread):
    change_pixmap_signal = pyqtSignal(object)

    def __init__(self, model):
        super().__init__()
        self.running = True
        self.model = model
        self.source_path = ""  # 文件路径

    def set_source(self, path):
        self.source_path = path

    def run(self):
        if not self.source_path or not os.path.exists(self.source_path):
            return

        self.running = True

        # 1. 判断文件类型
        img_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
        extension = os.path.splitext(self.source_path)[1].lower()

        if extension in img_extensions:
            # --- 处理图片逻辑 ---
            frame = cv2.imread(self.source_path)
            if frame is not None:
                # YOLO 推理
                results = self.model(frame, stream=True, verbose=False,classes=[0,1,2,3])
                for r in results:
                    frame = r.plot()
                # 发送信号显示
                self.change_pixmap_signal.emit(frame)
            self.running = False  # 图片处理完一次即停止

        else:
            # --- 处理视频逻辑 ---
            cap = cv2.VideoCapture(self.source_path)

            # 检查视频是否成功打开
            if not cap.isOpened():
                print(f"Error: 无法打开视频文件 {self.source_path}")
                self.running = False
                return

            while self.running:
                ret, frame = cap.read()
                if not ret:
                    break

                # YOLO 推理
                results = self.model(frame, stream=True, verbose=False,classes=[0,1,2,3])
                for r in results:
                    frame = r.plot()

                self.change_pixmap_signal.emit(frame)

                # 控制视频播放速度 (约 30 帧)
                time.sleep(0.03)

            cap.release()

    def stop(self):
        self.running = False
        self.wait()