import torch
import numpy as np
import time
import os
from ultralytics import YOLO

# ========================== 配置项 (CONFIGURATION) ==========================
MODEL_PATH = "yolo_model.pt"  # 请替换为您的 PyTorch 模型路径
IMG_SIZE = 640  # 模型输入尺寸
WARMUP_ITERATIONS = 10  # 预热推理次数 (确保GPU运行时稳定)
BENCHMARK_ITERATIONS = 100  # 实际测试推理次数


# ============================================================================

def run_benchmark(model_instance, device_name, iterations, dummy_input):
    """
    在指定设备上运行模型推理并记录平均时间。

    Args:
        model_instance (YOLO): 已加载的模型实例。
        device_name (str): 设备名称 ('cuda' 或 'cpu')。
        iterations (int): 推理运行次数。
        dummy_input (torch.Tensor): 预处理好的输入张量。
    """
    is_cuda = device_name == 'cuda'
    timings = []

    print(f"\n--- 正在 {device_name.upper()} 上进行 {iterations} 次推理 ---")

    # 1. 预热 (Warming up)
    # 第一次运行时需要编译和初始化，预热确保计时准确性
    print(f"正在进行 {WARMUP_ITERATIONS} 次预热...")
    for _ in range(WARMUP_ITERATIONS):
        with torch.no_grad():
            _ = model_instance(dummy_input)

        if is_cuda:
            torch.cuda.synchronize()

    # 2. 正式计时 (Benchmarking)
    print("开始正式计时...")
    for _ in range(iterations):
        t0 = time.time()
        with torch.no_grad():
            # 使用 model() 或 model.predict() 都可以，这里使用 model() 更接近底层推理
            _ = model_instance(dummy_input)

        if is_cuda:
            # 确保所有GPU操作完成
            torch.cuda.synchronize()

        t1 = time.time()
        timings.append(t1 - t0)

    # 3. 计算结果
    avg_time_ms = np.mean(timings) * 1000
    fps = 1000 / avg_time_ms

    print(f"\n✅ {device_name.upper()} 平均推理时间: {avg_time_ms:.2f} ms")
    print(f"✅ {device_name.upper()} 平均 FPS (每秒帧数): {fps:.2f} 帧/秒")

    return avg_time_ms


def main():
    """主函数，负责初始化、设备检查和运行基准测试"""
    if not os.path.exists(MODEL_PATH):
        print(f"致命错误：模型文件 '{MODEL_PATH}' 不存在。请检查路径。")
        return

    # 1. 生成模拟输入数据
    # 创建一个模拟的 (1, 3, IMG_SIZE, IMG_SIZE) 图像张量
    dummy_input_np = np.random.rand(1, 3, IMG_SIZE, IMG_SIZE).astype(np.float32)
    dummy_input = torch.from_numpy(dummy_input_np)

    # 2. CPU 基准测试
    try:
        print("\n================== CPU 性能测试 ==================")
        # 加载模型到 CPU
        cpu_model = YOLO(MODEL_PATH).to('cpu')
        # 强制将模型切换到评估模式 (虽然YOLOv8默认在推理时会这么做)
        cpu_model.eval()

        cpu_time = run_benchmark(cpu_model, 'cpu', BENCHMARK_ITERATIONS, dummy_input)
    except Exception as e:
        print(f"❌ CPU 测试失败: {e}")
        cpu_time = None

    # 3. GPU 基准测试
    gpu_time = None
    if torch.cuda.is_available():
        try:
            print("\n================== GPU 性能测试 ==================")
            gpu_name = torch.cuda.get_device_name(0)
            print(f"检测到 GPU: {gpu_name}")

            # 移动输入数据到 GPU
            gpu_input = dummy_input.to('cuda')

            # 加载模型到 GPU
            gpu_model = YOLO(MODEL_PATH).to('cuda')
            gpu_model.eval()

            gpu_time = run_benchmark(gpu_model, 'cuda', BENCHMARK_ITERATIONS, gpu_input)

        except Exception as e:
            print(f"❌ GPU 测试失败。可能缺少 CUDA 依赖或驱动问题: {e}")
            gpu_time = None
    else:
        print("\n================== GPU 性能测试 ==================")
        print("未检测到可用的 CUDA GPU。跳过 GPU 基准测试。")

    # 4. 总结对比
    print("\n================== 性能对比总结 ==================")
    if cpu_time is not None and gpu_time is not None:
        speedup = cpu_time / gpu_time
        print(f"CPU 平均时间: {cpu_time:.2f} ms")
        print(f"GPU 平均时间: {gpu_time:.2f} ms")
        print(f"🚀 GPU 相比 CPU 加速倍数: {speedup:.2f}x")
    elif cpu_time is not None:
        print("仅完成 CPU 性能测试。")


if __name__ == "__main__":
    # 确保 PyTorch 不进行梯度计算，从而减少内存开销和提高速度
    with torch.no_grad():
        main()