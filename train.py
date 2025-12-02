from ultralytics import YOLO
import torch

# ======================= 用户配置区 (已修改为通用野生动物) =======================
# 1. 数据配置：指向你下载的 RGB 野生动物数据集的 YAML 文件
# **请确保这个 YAML 文件的 nc: 和 names: 列表正确**
DATA_YAML_PATH = 'F:/chrome_download/Wild.v6i.yolov11/data.yaml'

# 2. 训练时长配置
TARGET_EPOCHS = 50
PATIENCE_EPOCHS = 15  # 连续 15 轮没有提升则提前停止

# 3. 硬件和模型配置
BASE_MODEL = 'yolo11n.pt'  # 使用 YOLOv11n 作为基础模型
IMG_SIZE = 640  # 极度重要：保持 512 避免 4GB 显存溢出
BATCH_SIZE = 6  # 极度重要：保持 Batch=4 (GTX 1650 的安全值)


# ==============================================================================


def train_yolov11n_wildlife_model():
    # --- 1. 环境检查 ---
    print("--- 1. 环境检查 ---")
    device_id = 'cpu'
    if torch.cuda.is_available():
        print(f"✅ GPU 检测成功: {torch.cuda.get_device_name(0)}")
        device_id = 0
    else:
        print("⚠️ 未检测到 GPU，将在 CPU 上训练，速度会非常慢。")

    # --- 2. 加载基础模型 ---
    try:
        model = YOLO(BASE_MODEL)
        print(f"✅ 成功加载基础模型: {BASE_MODEL}")
    except Exception as e:
        print(f"❌ 错误: 模型加载失败，请确保 {BASE_MODEL} 文件存在。错误信息: {e}")
        return

    print("\n--- 3. 启动 YOLOv11n 多类别野生动物训练 ---")
    print(f"配置: Epochs={TARGET_EPOCHS}, Batch={BATCH_SIZE}, ImgSize={IMG_SIZE}")

    # --- 4. 运行训练 ---
    results = model.train(
        # 数据和模型配置
        data=DATA_YAML_PATH,  # 指向数据集 YAML 文件
        model=BASE_MODEL,  # 基础模型

        # 性能和硬件限制
        imgsz=IMG_SIZE,  # 限制图像大小为 512x512
        batch=BATCH_SIZE,  # 限制 Batch Size 为 4
        device=device_id,  # 启用 GPU 或 CPU
        half=True,  # 尝试使用 FP16 减少显存占用

        # 训练周期
        epochs=TARGET_EPOCHS,  # 训练总周期
        patience=PATIENCE_EPOCHS,  # 提前停止设置

        # 其他设置
        name='yolov11n_rgb_wildlife',  # 结果文件夹名称 (已修正)
        exist_ok=True,
    )

    print("\n====================================")
    print("✅ 训练完成！")
    # 结果路径也会相应修正
    print(f"最佳模型保存在: runs/train/yolov11n_rgb_wildlife/weights/best.pt")
    print("====================================")


if __name__ == '__main__':
    train_yolov11n_wildlife_model()