import cv2
import time
import pygame
from ultralytics import YOLO
from PyQt5.QtCore import QThread, pyqtSignal


class CameraDetector(QThread):
    change_pixmap_signal = pyqtSignal(object)
    alarm_status_signal = pyqtSignal(bool)

    def __init__(self, model):
        super().__init__()
        self.running = True
        self.model = model
        self.ALARM_CLASS_ID = 2
        self.last_alarm_time = 0
        self.alarm_cooldown = 3.0

        # --- 关键修复：初始化音频 ---
        try:
            pygame.mixer.init()
            self.alarm_sound = pygame.mixer.Sound("alarm.wav")  # 确保你有这个文件，没有也没关系
        except:
            self.alarm_sound = None

    def run(self):
        self.running = True
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.last_alarm_status = False

        while self.running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # --- 关键修复 1：每一帧开始前必须重置违规状态 ---
            has_violation = False

            # YOLO 推理
            results = self.model(frame, stream=True, verbose=False, classes=[0, 2])

            for r in results:
                if r.boxes:
                    classes = r.boxes.cls.cpu().numpy()
                    if self.ALARM_CLASS_ID in classes:
                        has_violation = True
                frame = r.plot()

            # --- 关键修复 2：逻辑判断 ---
            if has_violation:
                # 视觉报警
                h, w, _ = frame.shape
                cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 10)
                cv2.putText(frame, "WARNING: NO HELMET!", (50, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

                # 听觉报警
                current_time = time.time()
                if current_time - self.last_alarm_time > self.alarm_cooldown:
                    if self.alarm_sound:
                        self.alarm_sound.play()
                    else:
                        print("\a")  # 主机蜂鸣器响一声
                    self.last_alarm_time = current_time

            # 状态变化检测
            if has_violation != self.last_alarm_status:
                try:
                    self.alarm_status_signal.emit(has_violation)
                    self.last_alarm_status = has_violation
                except:
                    pass

            self.change_pixmap_signal.emit(frame)
            time.sleep(0.01)

        cap.release()

    def stop(self):
        self.running = False
        try:
            pygame.mixer.quit()
        except:
            pass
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