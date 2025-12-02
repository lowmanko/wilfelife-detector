import torch
import os
from ultralytics import YOLO

# ========================== 配置项 (CONFIGURATION) ==========================
MODEL_PATH = "best.pt"  # 您的 YOLOv11/YOLOv8/YOLOv5 PyTorch 模型路径
OUTPUT_ENGINE_NAME = "best.engine"  # 导出的 TensorRT 引擎名称
IMG_SIZE = 640  # 图像尺寸，必须与训练时一致
BATCH_SIZE = 1  # 推理的批次大小，通常设为 1
FP16 = True  # 是否使用 FP16 精度 (推荐，速度更快，内存占用更低)


# ============================================================================

def export_to_tensorrt():
    """将 Ultralytics 格式的模型导出为 TensorRT 引擎格式。"""

    # 检查是否可使用 GPU
    if not torch.cuda.is_available():
        print("❌ 警告：未检测到 CUDA 设备。TensorRT 导出将失败，因为 TensorRT 需要 NVIDIA GPU。")
        return

    # 1. 初始化模型
    try:
        # Ultralytics 的 YOLO 类能够加载所有兼容的 .pt 模型
        model = YOLO(MODEL_PATH)
        print(f"✅ 模型 '{MODEL_PATH}' 已成功加载。")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 2. 导出为 TensorRT 格式
    print(f"\n🚀 正在开始导出模型到 TensorRT 引擎 ({OUTPUT_ENGINE_NAME})...")
    print(f"   配置: imgsz={IMG_SIZE}, batch={BATCH_SIZE}, FP16={FP16}")

    try:
        # 使用 ultralytics 提供的 export 方法
        model.export(
            format="engine",  # 目标格式：TensorRT 引擎
            imgsz=IMG_SIZE,  # 图像尺寸
            device=0,  # 使用第一个 GPU
            half=FP16,  # 使用 FP16 精度
            batch=BATCH_SIZE,  # 批次大小
        )

        # 导出后，ultralytics 会生成一个名为 MODEL_PATH(例如 best.engine) 的文件
        generated_file = os.path.splitext(MODEL_PATH)[0] + '.engine'

        if os.path.exists(generated_file):
            # 将生成的 engine 文件重命名为我们需要的名称
            os.rename(generated_file, OUTPUT_ENGINE_NAME)
            print(f"\n🎉 导出成功！TensorRT 引擎文件已保存为: {OUTPUT_ENGINE_NAME}")
        else:
            print(f"\n❌ 导出过程完成，但未找到预期的引擎文件: {generated_file}")

    except Exception as e:
        print(f"\n❌ TensorRT 导出失败。请确保您的环境已正确安装 CUDA、cuDNN 和 TensorRT。")
        print(f"   错误信息: {e}")


if __name__ == "__main__":
    export_to_tensorrt()