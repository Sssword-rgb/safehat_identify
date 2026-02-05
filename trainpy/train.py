from ultralytics import YOLO

def train_model():
    # 1. 加载模型
    model = YOLO("E:/safehat_identify/models/yolov8n.pt")

    # 2. 开始训练
    results = model.train(
        data="./safehat.yaml",
        epochs=100,
        imgsz=640,
        batch=8,
        workers=4,
        device=0,
        amp=True,
        project="safehat_project",
        name="v1_train"
    )

if __name__ == '__main__':
    # 必须在这一行之后运行训练逻辑
    train_model()