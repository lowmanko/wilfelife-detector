import onnxruntime as ort
import numpy as np
import cv2
import time
import os
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, ttk, scrolledtext
from tkinter.constants import DISABLED, NORMAL, END

# ========================== 核心配置 (CORE CONFIGURATION) ==========================
# 模型的输出列数: 4 (xywh) + 13 (classes) = 17
EXPECTED_COLS = 17
# 640x640 输入时通常的 Proposals 数量
N_PROPOSALS = 8400
# 类别名称 (您的 13 个自定义类别)
CLASSES = ['Bear', 'Deer', 'Elephant', 'Fox', 'Leopard', 'Panther',
           'cat', 'cheetah', 'dog', 'hyena', 'lion', 'tiger', 'wolf']


# ========================================================================================

# ========================== 路径兼容性函数 (PYINSTALLER FIX) ==========================
def get_resource_path(relative_path):
    """获取资源文件的绝对路径，兼容 PyInstaller 打包后的环境。"""
    try:
        # PyInstaller 打包后的临时文件夹路径
        base_path = os.path.join(os.path.dirname(__file__), 'temp')  # PyInstaller uses this prefix for bundled files
    except Exception:
        # 非 PyInstaller 环境，使用当前文件路径
        base_path = os.path.abspath(".")

    return os.path.join(base_path, relative_path)


# ========================================================================================


def preprocess(image, target_size):
    """
    预处理: 调整图片大小并转换为 ONNX 所需的张量格式 [1, 3, H, W]。
    """
    # 调整大小
    resized = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    # HWC -> CHW (通道优先)
    chw_image = resized.transpose(2, 0, 1)
    # 归一化 (0-255 -> 0-1)
    chw_image = chw_image.astype(np.float32) / 255.0
    # 增加批次维度 [1, 3, H, W]
    tensor = np.expand_dims(chw_image, axis=0)
    return tensor


def postprocess(predictions, img_shape, input_size, conf_thres, iou_thres, class_names):
    """
    后处理: 解析 YOLO 模型输出 (17 列格式)，应用置信度过滤和 NMS。
    """
    if predictions.ndim == 3 and predictions.shape[0] == 1:
        predictions = predictions[0]

    N = predictions.shape[0]
    C = predictions.shape[1]

    # 检查 [C, N] 格式 (例如 [17, 8400])，如果需要则进行转置
    if N == EXPECTED_COLS and C == N_PROPOSALS:
        predictions = predictions.T
        N, C = predictions.shape[0], predictions.shape[1]

    if not (N == N_PROPOSALS and C == EXPECTED_COLS):
        raise ValueError(
            f"模型输出形状不匹配! 得到 {predictions.shape}。期望 [{N_PROPOSALS}, {EXPECTED_COLS}] 或 [{EXPECTED_COLS}, {N_PROPOSALS}]。")

    # 提取 17 列信息: 4 (xywh) + 13 (classes)
    boxes_xywh = predictions[:, :4]
    class_scores = predictions[:, 4:]

    # 获取最高类别分数和对应的类别 ID
    max_class_scores = np.max(class_scores, axis=1)
    class_ids = np.argmax(class_scores, axis=1)
    final_scores = max_class_scores

    # 根据置信度阈值过滤
    valid_mask = final_scores > conf_thres
    boxes_xywh = boxes_xywh[valid_mask]
    class_ids = class_ids[valid_mask]
    final_scores = final_scores[valid_mask]

    if boxes_xywh.size == 0:
        return []

    # 坐标转换: 从 [0, 640] 归一化到实际像素，并从 xywh 转换为 x1y1x2y2
    scale_x = img_shape[1] / input_size
    scale_y = img_shape[0] / input_size

    # 转换为 [x1, y1, x2, y2]
    boxes_xyxy = np.zeros_like(boxes_xywh, dtype=np.int32)
    boxes_xyxy[:, 0] = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2) * scale_x
    boxes_xyxy[:, 1] = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2) * scale_y
    boxes_xyxy[:, 2] = (boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2) * scale_x
    boxes_xyxy[:, 3] = (boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2) * scale_y

    # 转换为 NMSBoxes 所需的 [x, y, w, h] 格式
    boxes_for_nms = np.array([
        boxes_xyxy[:, 0],
        boxes_xyxy[:, 1],
        boxes_xyxy[:, 2] - boxes_xyxy[:, 0],  # width
        boxes_xyxy[:, 3] - boxes_xyxy[:, 1]  # height
    ]).T.tolist()

    # 执行非极大值抑制 (NMS)
    indices = cv2.dnn.NMSBoxes(boxes_for_nms, final_scores.tolist(), conf_thres, iou_thres)

    if len(indices) == 0:
        return []

    # 提取最终结果
    results = []
    for i in indices.flatten():
        box = boxes_xyxy[i]  # 原始的 x1y1x2y2 格式
        class_id = class_ids[i]
        confidence = final_scores[i]

        results.append({
            'box': box,
            'class_id': class_id,
            'class_name': class_names[class_id],
            'confidence': confidence
        })

    return results


def draw_detections(frame, detections):
    """在帧上绘制边界框和标签。"""
    for det in detections:
        box = det['box']
        name = det['class_name']
        conf = det['confidence']

        # 修复 1: 确保 class_id 是标准 int
        class_id = int(det['class_id'])

        # 修复 2: 确保颜色分量是标准 int，以避免 "Scalar value is not numeric" 错误
        color_base = int((class_id * 50) % 255)
        color = (color_base, int((color_base + 100) % 255), int((color_base + 200) % 255))

        # 确保所有坐标都是标准 int
        x_min, y_min, x_max, y_max = [int(i) for i in box]
        label = f"{name}: {conf:.2f}"

        # 使用明确的坐标点元组
        pt1 = (x_min, y_min)
        pt2 = (x_max, y_max)

        cv2.rectangle(frame, pt1, pt2, color, 2)
        cv2.putText(frame, label, (x_min, y_min - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return frame


class YoloGuiApp:
    def __init__(self, master):
        self.master = master
        master.title("YOLO ONNX 视频检测工具")

        # --- 变量 ---
        self.model_path = tk.StringVar()
        self.video_path = tk.StringVar()
        self.output_path = tk.StringVar(value="output_processed.avi")
        self.conf_thres = tk.DoubleVar(value=0.509)
        self.iou_thres = tk.DoubleVar(value=0.45)
        self.input_size = tk.IntVar(value=640)

        self.is_processing = False
        self.stop_event = threading.Event()

        # --- GUI 设置 ---
        self.setup_ui()

    def setup_ui(self):
        # 配置框架
        config_frame = ttk.LabelFrame(self.master, text="模型与视频配置", padding="10")
        config_frame.grid(row=0, column=0, padx=10, pady=10, sticky="ew")

        # 路径选择
        self._add_path_selector(config_frame, 0, "ONNX 模型路径:", self.model_path, "*.onnx", "选择模型")
        self._add_path_selector(config_frame, 1, "输入视频路径:", self.video_path, "*.mp4", "选择视频")
        self._add_path_selector(config_frame, 2, "输出视频路径:", self.output_path, "*.avi", "保存为...", save=True)

        # 阈值设置
        threshold_frame = ttk.Frame(config_frame, padding="5")
        threshold_frame.grid(row=3, column=0, columnspan=3, sticky="w", pady=10)

        ttk.Label(threshold_frame, text="置信度阈值 (Conf):").pack(side=tk.LEFT, padx=(0, 5))
        ttk.Entry(threshold_frame, textvariable=self.conf_thres, width=10).pack(side=tk.LEFT, padx=10)

        ttk.Label(threshold_frame, text="NMS 阈值 (IOU):").pack(side=tk.LEFT, padx=(20, 5))
        ttk.Entry(threshold_frame, textvariable=self.iou_thres, width=10).pack(side=tk.LEFT, padx=10)

        ttk.Label(threshold_frame, text="输入尺寸 (imgsz):").pack(side=tk.LEFT, padx=(20, 5))
        ttk.Entry(threshold_frame, textvariable=self.input_size, width=10).pack(side=tk.LEFT, padx=10)

        # 按钮
        button_frame = ttk.Frame(config_frame)
        button_frame.grid(row=4, column=0, columnspan=3, pady=20)

        self.process_button = ttk.Button(button_frame, text="开始处理视频", command=self.start_processing)
        self.process_button.pack(side=tk.LEFT, padx=10)

        self.stop_button = ttk.Button(button_frame, text="停止处理", command=self.stop_processing, state=DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=10)

        # 状态/日志框架
        log_frame = ttk.LabelFrame(self.master, text="状态与性能日志", padding="10")
        log_frame.grid(row=1, column=0, padx=10, pady=10, sticky="nsew")

        self.log_text = scrolledtext.ScrolledText(log_frame, width=80, height=20, state=DISABLED, font=('Consolas', 10))
        self.log_text.pack(expand=True, fill="both")

        self.master.columnconfigure(0, weight=1)
        self.master.rowconfigure(1, weight=1)

        # 绑定关闭事件，确保线程安全退出
        self.master.protocol("WM_DELETE_WINDOW", self.on_closing)

    def _add_path_selector(self, parent, row, label_text, var, filetypes, button_text, save=False):
        """辅助函数，用于添加文件选择控件组"""
        ttk.Label(parent, text=label_text).grid(row=row, column=0, sticky="w", pady=5)
        ttk.Entry(parent, textvariable=var, width=50).grid(row=row, column=1, padx=5, pady=5)
        ttk.Button(parent, text=button_text, command=lambda: self.select_file(var, filetypes, save=save)).grid(row=row,
                                                                                                               column=2,
                                                                                                               padx=5,
                                                                                                               pady=5)

    def select_file(self, var, filetypes, save=False):
        """文件选择对话框"""
        initialdir = os.path.expanduser("~")

        if save:
            filename = filedialog.asksaveasfilename(
                defaultextension=filetypes.split('.')[-1],
                filetypes=[("视频文件", filetypes), ("所有文件", "*.*")],
                initialdir=initialdir
            )
        else:
            filename = filedialog.askopenfilename(
                filetypes=[("ONNX 文件", "*.onnx"), ("视频文件", "*.mp4"), ("所有文件", "*.*")],
                initialdir=initialdir
            )
        if filename:
            var.set(filename)

    def update_log(self, message):
        """线程安全的日志更新"""
        self.master.after(0, self._perform_log_update, message)

    def _perform_log_update(self, message):
        """实际的日志更新操作"""
        self.log_text.config(state=NORMAL)
        self.log_text.insert(END, message + "\n")
        self.log_text.see(END)
        self.log_text.config(state=DISABLED)
        self.master.update_idletasks()

    def start_processing(self):
        """启动视频处理线程"""
        if self.is_processing:
            self.update_log("⚠️ 警告：视频处理正在进行中。")
            return

        self.log_text.config(state=NORMAL)
        self.log_text.delete(1.0, END)
        self.log_text.config(state=DISABLED)

        # 基础验证
        if not all([self.model_path.get(), self.video_path.get(), self.output_path.get()]):
            self.update_log("❌ 错误：请填写所有路径信息。")
            return

        self.is_processing = True
        self.stop_event.clear()

        # 立即在主线程中更新按钮状态
        self.process_button.config(text="正在处理...", state=DISABLED)
        self.stop_button.config(state=NORMAL)

        # 在单独的线程中开始处理
        thread = threading.Thread(target=self.process_video_thread)
        thread.daemon = True
        thread.start()
        self.current_thread = thread

    def stop_processing(self):
        """发出信号，请求停止处理线程"""
        if self.is_processing:
            self.stop_event.set()
            self.update_log("✋ 收到停止请求，正在等待当前帧处理完成...")
            self.stop_button.config(state=DISABLED)

    def process_video_thread(self):
        """视频处理核心逻辑"""
        cap, out = None, None
        try:
            # 1. 配置加载
            model_path = self.model_path.get()
            video_path = self.video_path.get()
            output_path = self.output_path.get()
            conf_thres = self.conf_thres.get()
            iou_thres = self.iou_thres.get()
            input_size = self.input_size.get()

            self.update_log(f"--- 启动检测，模型: {os.path.basename(model_path)} ---")

            # 2. ONNX Session 初始化 (CPU 优先)
            providers = ['CPUExecutionProvider', 'CUDAExecutionProvider']
            session = ort.InferenceSession(model_path, providers=providers)
            provider_used = session.get_providers()[0]
            self.update_log(f"✅ 模型加载成功，使用 {provider_used} 进行推理。")

            input_name = session.get_inputs()[0].name

            # 3. 视频 I/O 初始化
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise IOError(f"无法打开视频文件: {video_path}")

            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            self.update_log(f"🎥 视频参数: {frame_width}x{frame_height} @ {fps:.2f} FPS")

            # 编码器使用 DIVX 或 XVID，兼容性更好
            fourcc = cv2.VideoWriter_fourcc(*'DIVX')
            out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

            # 4. 性能计时器
            frame_count = 0
            total_end_to_end_time = 0

            self.update_log("--- 开始处理视频... ---")

            while cap.isOpened():
                if self.stop_event.is_set():
                    self.update_log("✅ 视频处理已手动停止。")
                    break

                start_e2e = time.time()

                # 4.1. 帧读取
                ret, frame = cap.read()
                if not ret: break

                # 4.2. 预处理 & 推理
                input_tensor = preprocess(frame, input_size)
                onnx_outputs = session.run(None, {input_name: input_tensor})

                # 4.3. 后处理和绘图
                detections = postprocess(onnx_outputs[0], frame.shape, input_size, conf_thres, iou_thres, CLASSES)
                output_frame = draw_detections(frame, detections)

                # 4.4. 帧写入
                out.write(output_frame)

                end_e2e = time.time()
                total_end_to_end_time += (end_e2e - start_e2e)
                frame_count += 1

                # 进度更新
                if frame_count % 50 == 0:
                    current_fps = frame_count / total_end_to_end_time if total_end_to_end_time > 0 else 0
                    progress_percent = (frame_count / total_frames) * 100 if total_frames > 0 else 0
                    self.update_log(
                        f"▶️ 进度: {frame_count}/{total_frames} 帧 ({progress_percent:.1f}%) | 实时 FPS: {current_fps:.2f}")

            # 5. 总结
            if frame_count > 0 and not self.stop_event.is_set():
                avg_e2e_fps = frame_count / total_end_to_end_time
                self.update_log("\n================== 性能总结 ==================")
                self.update_log(f"总处理帧数: {frame_count} 帧")
                self.update_log(f"🚀 平均端到端 FPS: {avg_e2e_fps:.2f} FPS")
                self.update_log("======================================================")
                self.update_log("✅ 视频处理完成！结果已保存到: " + output_path)
            elif frame_count == 0 and not self.stop_event.is_set():
                self.update_log("❌ 视频未处理或帧数为零。请检查输入视频。")


        except Exception as e:
            error_message = f"\n❌ 严重错误: {type(e).__name__}: {e}\n"
            error_message += "--- 完整错误回溯 (Full Traceback) ---\n"
            error_message += traceback.format_exc()
            error_message += "--------------------------------------"
            self.update_log(error_message)

        finally:
            if cap: cap.release()
            if out: out.release()
            self.is_processing = False
            self.stop_event.clear()
            # 确保在 GUI 主线程中更新按钮状态
            self.master.after(0, lambda: self._reset_buttons())

    def _reset_buttons(self):
        self.process_button.config(text="开始处理视频", state=NORMAL)
        self.stop_button.config(state=DISABLED)

    def on_closing(self):
        """窗口关闭时安全退出"""
        if self.is_processing:
            self.stop_event.set()
            try:
                if hasattr(self, 'current_thread'):
                    self.current_thread.join(timeout=5)
            except Exception:
                pass
        self.master.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    style = ttk.Style()
    style.theme_use('clam')
    app = YoloGuiApp(root)
    root.mainloop()