import cv2
import time
import winsound  # 用于播放系统声音
from ultralytics import YOLO
from PyQt5.QtCore import QThread, pyqtSignal


class CameraDetector(QThread):
    change_pixmap_signal = pyqtSignal(object)  # 用于传输图像信号
    alarm_status_signal = pyqtSignal(bool)  # 新增：用于通知GUI是否处于报警状态

    def __init__(self, model):
        super().__init__()
        self.running = True
        self.model = model

        # --- 报警相关配置 ---
        self.alarm_class_id = 2  # 假设 2 是 "NO-Hardhat" 的类别ID
        self.last_alarm_time = 0  # 记录上一次响铃的时间戳
        self.alarm_cooldown = 3.0  # 报警冷却时间（秒），避免声音重叠刺耳

    def run(self):
        self.running = True
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        while self.running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # 1. YOLO 推理
            # 保持你原来的 classes=[0,1,2,3] 过滤
            results = self.model(frame, stream=True, verbose=False, classes=[0, 2])

            has_violation = False  # 标记本帧是否存在违规

            for r in results:
                # 检查是否存在违规类别 (NO-Hardhat)
                if r.boxes:
                    cls_list = r.boxes.cls.cpu().numpy()  # 获取检测到的所有类别ID
                    if self.alarm_class_id in cls_list:
                        has_violation = True

                # 绘制标准的 YOLO 框和标签
                frame = r.plot()

            # 2. 报警处理逻辑
            if has_violation:
                # --- 视觉报警：在画面上画红框和文字 ---
                h, w, _ = frame.shape
                cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 10)  # 红色边框
                cv2.putText(frame, "WARNING: NO HELMET!", (50, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

                # --- 听觉报警：冷却机制防止持续鸣叫 ---
                current_time = time.time()
                if current_time - self.last_alarm_time > self.alarm_cooldown:
                    # 使用异步播放，不会卡住画面检测
                    print("\a")
                    self.last_alarm_time = current_time

                self.alarm_status_signal.emit(True)  # 发送报警信号给主界面
            else:
                self.alarm_status_signal.emit(False)  # 发送正常信号

            # 3. 发送信号给GUI显示
            self.change_pixmap_signal.emit(frame)
            time.sleep(0.01)

        cap.release()

    def stop(self):
        self.running = False
        self.wait()


# --- 单独运行测试代码 ---
if __name__ == "__main__":
    # 注意：独立测试时也需要模拟报警逻辑
    model = YOLO('../models/yolov8m.pt')
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret: break
        results = model(frame)

        # 简单测试：如果检测到 ID 2 就打印警告
        res = results[0]
        if 2 in res.boxes.cls.cpu().numpy():
            print("Warning: No Helmet!")

        cv2.imshow("Standalone Camera", res.plot())
        if cv2.waitKey(1) == ord('q'): break
    cap.release()
    cv2.destroyAllWindows()