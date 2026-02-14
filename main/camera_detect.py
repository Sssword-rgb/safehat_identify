import cv2
import time

import winsound
from ultralytics import YOLO
from PyQt5.QtCore import QThread, pyqtSignal


class CameraDetector(QThread):
    change_pixmap_signal = pyqtSignal(object)  # 用于传输图像信号
    alarm_status_signal = pyqtSignal(bool)

    def __init__(self,model):
        super().__init__()
        self.running = True
        self.model = model

        # --- 报警配置参数 ---
        # 请根据你的 data.yaml 确认 NO-Hardhat 的索引，假设是 2
        self.ALARM_CLASS_ID = 2
        self.last_alarm_time = 0  # 记录上次响铃时间
        self.alarm_cooldown = 3.0  # 报警冷却时间（秒），防止声音过频



    def run(self):
        self.running = True
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        self.last_alarm_status = False

        while self.running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # YOLO 推理
            results = self.model(frame, stream=True, verbose=False,classes=[0,2])
            for r in results:
                if r.boxes:
                    # 获取所有检测到的类别索引列表
                    classes = r.boxes.cls.cpu().numpy()
                    if self.ALARM_CLASS_ID in classes:
                        has_violation = True
                frame = r.plot()

            if has_violation:
                # 执行视觉和听觉报警
                self.execute_alarm_logic(frame)
                self.alarm_status_signal.emit(True)
            else:
                self.alarm_status_signal.emit(False)

                # --- 关键修改：只有状态变化时才发送 GUI 信号 ---
            if has_violation != self.last_alarm_status:
                self.alarm_status_signal.emit(has_violation)
                self.last_alarm_status = has_violation

            # 发送信号给GUI
            self.change_pixmap_signal.emit(frame)
            time.sleep(0.01)  # 稍微休眠防止CPU占用过高

        cap.release()

    def stop(self):
        self.running = False
        self.wait()

    def execute_alarm_logic(self, frame):
        """执行具体的报警动作"""
        # A. 视觉效果：在画面四周画红色警告边框
        h, w, _ = frame.shape
        cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 15)

        # 添加警告文本
        cv2.putText(frame, "WARNING: NO HELMET!", (int(w * 0.1), 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)

        # B. 听觉效果：冷却机制处理
        current_time = time.time()
        if current_time - self.last_alarm_time > self.alarm_cooldown:
            # 播放系统预设的警告音 (异步播放，不阻塞检测)
            #winsound.PlaySound("SystemHand", winsound.SND_ASYNC | winsound.SND_ALIAS)

            # 如果你有自己的 wav 文件，可以使用：
            # winsound.PlaySound("path/to/alarm.wav", winsound.SND_ASYNC)

            self.last_alarm_time = current_time
            print(">>> [ALERT] 检测到未佩戴安全帽人员！")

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