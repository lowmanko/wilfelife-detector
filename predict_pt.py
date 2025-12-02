import cv2
import time
import os
from ultralytics import YOLO

# ========================== 配置项 (CONFIGURATION) ==========================
MODEL_PATH = "best.pt"
SOURCE_VIDEO = r"f:\chrome_download\857097-hd_1280_720_30fps.mp4"  # 您的视频路径
PROJECT_DIR = "runs"
NAME_FOLDER = "best_pt_fps_cpu"
DEVICE = 'cpu'  # 强制使用 CPU
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
IMG_SIZE = 640
LINE_WIDTH = 3


# ============================================================================

def process_video_with_fps():
    """加载模型，处理视频流，计算并显示实时FPS。"""

    # 1. 初始化模型
    try:
        model = YOLO(MODEL_PATH)
        print(f"✅ 模型 '{MODEL_PATH}' 已成功加载。")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 2. 初始化视频输入和输出
    cap = cv2.VideoCapture(SOURCE_VIDEO)
    if not cap.isOpened():
        print(f"❌ 无法打开视频文件: {SOURCE_VIDEO}")
        return

    # 获取视频属性
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_original = cap.get(cv2.CAP_PROP_FPS)
    print(f"ℹ️ 原始视频分辨率: {frame_width}x{frame_height}, 帧率: {fps_original:.2f} FPS")

    # 准备输出路径
    output_folder = os.path.join(PROJECT_DIR, NAME_FOLDER)
    os.makedirs(output_folder, exist_ok=True)
    output_video_path = os.path.join(output_folder, os.path.basename(SOURCE_VIDEO))

    # 初始化视频写入器 (使用原始视频属性，但实际FPS取决于推理速度)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 或 'XVID'
    out = cv2.VideoWriter(output_video_path, fourcc, fps_original, (frame_width, frame_height))

    # 3. 准备计时变量
    prev_time = time.time()

    # 4. 帧处理循环
    print(f"\n🚀 开始在 {DEVICE.upper()} 上进行推理...")
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # 计时开始
        curr_time = time.time()

        # 运行 YOLO 推理
        # verbose=False 阻止每次推理都打印结果到控制台，保持界面清爽
        results = model(
            frame,
            imgsz=IMG_SIZE,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            device=DEVICE,
            verbose=False,
            line_width=LINE_WIDTH
        )

        # 计时结束 & 计算 FPS
        inference_duration = curr_time - prev_time
        fps = 1 / inference_duration if inference_duration > 0 else 0
        prev_time = curr_time

        # 5. 绘制结果和 FPS
        # results[0].plot() 返回的是已经绘制了边界框的 NumPy 图像
        plotted_frame = results[0].plot(
            conf=True,  # 启用置信度显示
            labels=True  # 启用标签显示
        )

        # 绘制 FPS 文本
        fps_text = f"FPS: {fps:.2f} | Device: {DEVICE.upper()} | Frame: {frame_count}"
        cv2.putText(
            plotted_frame,
            fps_text,
            (10, 30),  # 位置
            cv2.FONT_HERSHEY_SIMPLEX,  # 字体
            1,  # 字体大小
            (0, 255, 0),  # 颜色 (绿色)
            2  # 线条粗细
        )

        # 6. 显示和保存
        # 实时弹窗
        cv2.imshow("YOLOv8 Real-Time Inference", plotted_frame)

        # 保存带框视频
        out.write(plotted_frame)

        # 按 'q' 退出循环
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 7. 资源释放
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print("\n完事！视频已保存到:")
    print(f" -> {output_video_path}")


if __name__ == "__main__":
    process_video_with_fps()