import cv2
import time
from ultralytics import YOLO
from PyQt5.QtCore import QThread, pyqtSignal


class CameraDetector(QThread):
    change_pixmap_signal = pyqtSignal(object)  # 用于传输图像信号

    def __init__(self,model):
        super().__init__()
        self.running = True
        self.model = model

    def run(self):
        self.running = True
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        while self.running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # YOLO 推理
            results = self.model(frame, stream=True, verbose=False,classes=[0,1,2,3])
            for r in results:
                frame = r.plot()

            # 发送信号给GUI
            self.change_pixmap_signal.emit(frame)
            time.sleep(0.01)  # 稍微休眠防止CPU占用过高

        cap.release()

    def stop(self):
        self.running = False
        self.wait()


# --- 单独运行测试代码 ---
if __name__ == "__main__":
    # 如果直接运行此文件，不通过GUI，使用简易方式测试
    model = YOLO('../models/yolov8m.pt')
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret: break
        results = model(frame)
        cv2.imshow("Standalone Camera", results[0].plot())
        if cv2.waitKey(1) == ord('q'): break
    cap.release()
    cv2.destroyAllWindows()