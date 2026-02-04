import cv2
import time
from ultralytics import YOLO
from PyQt5.QtCore import QThread, pyqtSignal


class FileDetector(QThread):
    change_pixmap_signal = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.running = True
        self.model = YOLO('../models/yolov8m.pt')
        self.source_path = ""  # 文件路径

    def set_source(self, path):
        self.source_path = path

    def run(self):
        if not self.source_path:
            return

        self.running = True
        # 使用 OpenCV 读取视频或图片
        cap = cv2.VideoCapture(self.source_path)

        while self.running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                self.running = False  # 播放结束
                break

            results = self.model(frame, stream=True, verbose=False)
            for r in results:
                frame = r.plot()

            self.change_pixmap_signal.emit(frame)

            # 简单的帧率控制，避免视频播放太快
            time.sleep(0.02)

        cap.release()

    def stop(self):
        self.running = False
        self.wait()


# --- 单独运行测试代码 ---
if __name__ == "__main__":
    # 需要手动修改路径测试
    path = "test.mp4"
    try:
        model = YOLO('yolov8n.pt')
        results = model.predict(path, show=True)
    except:
        print("请提供有效的视频路径进行测试")