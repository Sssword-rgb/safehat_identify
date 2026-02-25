# safehat_identify
这是我的毕业设计作品《基于Yolo的工地人员安全隐患实时目标检测系统》，在这之前我做过很多有关图像识别的小项目，但是功能都不够完善，于是这次我希望我的项目可以覆盖到实际生产环境的多数安全隐患，如不带安全帽，不穿安全衣，未带口罩等情况，能够有实际应用价值

这个系统这个是一个模块化、多线程、基于计算机视觉的 GUI 应用程序。它将深度学习模型（YOLO）与实时流处理（OpenCV/MSS）以及用户交互界面（PyQt5）完美结合。
项目结构为

# safehat_identify/
# ├── dataset/                 # 数据集目录
# │ 
# ├── main/                    # 主要代码目录
# │   ├── alarm.wav            # 报警音效
│   ├── camera_detect.py     # 摄像头检测模块
│   ├── file_detect.py       # 文件检测模块
│   ├── main_gui.py          # 主界面
│   └── screen_detect.py     # 屏幕检测模块
├── models/                  # 模型目录
│   ├── yolov8m.pt           # YOLOv8中型模型
│   └── yolov8n.pt           # YOLOv8小型模型
├── test_media/              # 测试媒体文件
│  
└── trainpy/                 # 训练相关代码
    ├── runs/                # 训练运行结果
    ├── safehat.yaml         # 数据集配置文件
    ├── safehat_project/     # 训练项目目录
    │   ├── v1_train/        # 第一版训练结果
    │   └── v2_train/        # 第二版训练结果
    ├── train.py             # 训练脚本
    ├── trainV2.py           # 第二版训练脚本
    └── yolo11n.pt           # YOLO11小型模型
它的整体结构可分为三层：
GUI 表现层 (`main_gui.py`)：负责用户交互、显示视频画面、处理文件选择逻辑。
逻辑处理层 (`camera_detect.py`, `screen_detect.py`, `file_detect.py`)：每个文件是一个独立的检测引擎，通过 QThread（多线程） 运行，确保 UI 界面不假死。
模型算法层 (YOLOv8)：作为后台服务，负责核心的特征提取与目标定位。

具体功能如下：
1.实时检测十种检测目标：
# 0: Hardhat - 安全帽
# 1: Mask - 口罩
# 2: NO-Hardhat - 无安全帽
# 3: NO-Mask - 无口罩
# 4: NO-Safety Vest - 无安全背心
# 5: Person - 人
# 6: Safety Cone - 安全锥
# 7: Safety Vest - 安全背心
# 8: machinery - 机械(挖掘机)
# 9: vehicle - 车辆
实时检测出不符合安全规范的情况（不佩戴安全帽）屏幕会显示红色告警：警告！请佩戴安全防护用品并且发出蜂鸣器警告
2.多样的检测方式，支持屏幕检测，导入图片，视频检测
3.可以在后台计数当天违反安全规定的次数|
后续功能等待追加
# 快速开始指南
通过main/main_gui.py启动主程序，可以使用摄像头检测，点击即可；屏幕检测可以框选检测范围，点击后框选即可开始检测；文件检测点击后会弹出选择文件夹，test_media文件夹中有测试媒体文件，可以试用。
