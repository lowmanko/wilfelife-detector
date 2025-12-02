import streamlit as st
from ultralytics import YOLO
import cv2
from PIL import Image
import tempfile
import os
import av
import torch
from fractions import Fraction
# 引入 webrtc 库用于实时摄像头流
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

# --- 页面配置 ---
st.set_page_config(
    page_title="野生动物智能监测系统",
    # page_icon="🦌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 修复: 使用标准的 PyTorch 方法检测设备
if torch.cuda.is_available():
    # 使用第一个 GPU
    device = 'cuda:0'
else:
    # 否则使用 CPU
    device = 'cpu'

# --- 侧边栏配置 ---
st.sidebar.title("⚙️ 设置")
model_path = "best.pt"
COCO_ANIMAL_CLASSES = [15, 16, 17, 18, 19, 20, 21, 22, 23, 24]

# 使用 session_state 存储 model_path
if 'model_path' not in st.session_state:
    st.session_state['model_path'] = model_path


@st.cache_resource
def load_model(path):
    # 检查文件是否存在，防止缓存错误
    if not os.path.exists(path):
        st.sidebar.error(f"模型文件未找到: {path}")
        return None
    try:
        # device=device 确保模型加载到正确的设备上
        return YOLO(path, verbose=False)
    except Exception as e:
        st.error(f"无法加载模型: {e}")
        return None


try:
    model = load_model(st.session_state['model_path'])
    if model:
        st.sidebar.success(f"模型加载成功！设备: {device.upper()}")
except Exception as e:
    st.sidebar.error(f"模型加载失败: {e}")

# 参数设置
st.sidebar.markdown("---")
st.sidebar.subheader("模型推理参数")
# conf_thres = st.sidebar.slider("置信度阈值 (Confidence)", 0.0, 1.0, 0.25, 0.05)
# iou_thres = st.sidebar.slider("NMS 阈值 (IoU)", 0.0, 1.0, 0.45, 0.05)
show_labels = st.sidebar.checkbox("显示标签", value=True)
show_conf = st.sidebar.checkbox("显示置信度", value=True)
conf_thres = 0.5
iou_thres = 0.5
# --- 实时视频处理类 (用于服务器端 YOLO 推理) ---
class YOLOVideoProcessor(VideoProcessorBase):
    """
    一个自定义的视频处理器，接收来自浏览器的帧，在服务器上运行 YOLO 模型，
    并将带有检测结果的帧发回浏览器。
    已移除 CLAHE 预处理。
    """

    def __init__(self, model, conf_thres, iou_thres, show_labels, show_conf, device,target_classes):
        self.model = model
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.show_labels = show_labels
        self.show_conf = show_conf
        self.device = device
        self.target_classes = target_classes
        # 移除 CLAHE 初始化
        st.info(f"YOLO 处理器初始化完成，使用设备: {device.upper()}。")

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        # 1. 将 PyAV frame 转换为 OpenCV BGR 格式 (YOLO 接受 numpy 数组)
        image = frame.to_ndarray(format="bgr24")

        # --- 图像增强预处理 (CLAHE) ---
        # 目标：改善低对比度/低光照环境下的画质
        # 移除 CLAHE 预处理代码，直接使用原始图像
        enhanced_image = image
        # -----------------------------------

        # 2. 运行 YOLO 推理 (使用原始图像)
        results = self.model.predict(
            enhanced_image,  # 使用原始图像进行预测
            conf=self.conf_thres,
            iou=self.iou_thres,
            verbose=False,
            device=self.device,
            classes=self.target_classes
        )

        # 3. 绘制结果 (results[0].plot 会在图像上绘制，并返回 BGR 格式的 numpy 数组)
        processed_image = results[0].plot(
            labels=self.show_labels,
            conf=self.show_conf
        )

        # 4. 将处理后的图像数组转回 PyAV VideoFrame，并返回给 webrtc_streamer
        return av.VideoFrame.from_ndarray(processed_image, format="bgr24")


# --- 主页面 ---
st.title("野生动物智能监测系统")
st.markdown("---")

# 更新检测模式选项，新增服务器端检测
mode = st.radio("选择检测模式:",
                ("图片检测", "视频检测", "实时摄像头检测 (服务器端)"),
                horizontal=True
                )

if mode == "图片检测":
    # (保持不变的代码，用于图片检测)
    uploaded_file = st.file_uploader("上传一张图片...", type=['jpg', 'jpeg', 'png', 'bmp', 'webp'])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("原始图片")
            st.image(image, use_container_width=True)
        if st.button("开始检测", type="primary"):
            if not model: st.stop()
            with st.spinner('正在分析...'):
                # 传入 device 参数
                results = model.predict(image, conf=conf_thres, iou=iou_thres, verbose=False, device=device)
                res_plotted = results[0].plot(labels=show_labels, conf=show_conf)
                # OpenCV 结果是 BGR，需要转换为 RGB
                res_image = Image.fromarray(res_plotted[..., ::-1])
                with col2:
                    st.subheader("检测结果")
                    st.image(res_image, use_container_width=True)

                # 统计部分
                boxes = results[0].boxes
                if len(boxes) > 0:
                    st.success(f"检测到 {len(boxes)} 个目标")
                else:
                    st.info("未检测到目标")

elif mode == "视频检测":
    # (保持不变的代码，用于视频文件检测)
    uploaded_video = st.file_uploader("上传一个视频文件...", type=['mp4', 'avi', 'mov', 'mkv'])

    if uploaded_video is not None:
        if not model: st.stop()

        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_video.read())
        tfile.close()

        st.subheader("原始视频预览")
        st.video(tfile.name)

        if st.button("开始视频分析", type="primary"):
            st.info("正在处理视频...")

            cap = cv2.VideoCapture(tfile.name)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)

            if fps <= 0: fps = 30.0

            try:
                fps_fraction = Fraction(fps).limit_denominator(1000)
            except Exception as e:
                st.error(f"帧率转换失败: {e}")
                cap.release()
                os.unlink(tfile.name)
                st.stop()

            output_filename = 'processed_video_av.mp4'

            try:
                output_container = av.open(output_filename, mode='w')
                stream = output_container.add_stream('h264', rate=fps_fraction)
                stream.width = width
                stream.height = height
                stream.pix_fmt = 'yuv420p'
            except Exception as e:
                st.error(f"PyAV 初始化失败: {e}")
                cap.release()
                os.unlink(tfile.name)
                st.stop()

            progress_bar = st.progress(0)
            status_text = st.empty()
            st_frame = st.empty()

            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            curr_frame = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break

                results = model.predict(frame, conf=conf_thres, iou=iou_thres, verbose=False, device=device)
                res_plotted = results[0].plot(labels=show_labels, conf=show_conf)

                frame_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)

                av_frame = av.VideoFrame.from_ndarray(frame_rgb, format='rgb24')
                for packet in stream.encode(av_frame):
                    output_container.mux(packet)

                curr_frame += 1

                if curr_frame % 5 == 0:
                    st_frame.image(res_plotted, channels="BGR", use_container_width=True,
                                   caption=f"实时处理帧 {curr_frame}/{frame_count}")

                if frame_count > 0:
                    progress_bar.progress(min(curr_frame / frame_count, 1.0))
                    status_text.text(f"处理中: {curr_frame}/{frame_count}")

            for packet in stream.encode():
                output_container.mux(packet)
            output_container.close()
            cap.release()

            os.unlink(tfile.name)

            progress_bar.empty()
            status_text.success("✅ 视频处理完成！")
            st_frame.empty()

            if os.path.exists(output_filename) and os.path.getsize(output_filename) > 0:
                st.subheader("处理结果预览 (H.264 编码)")
                st.video(output_filename)

                with open(output_filename, 'rb') as f:
                    st.download_button('📥 下载视频', f, file_name='wildlife_output.mp4', mime='video/mp4')

            else:
                st.error("⚠️ 视频生成失败或文件为空。")

elif mode == "实时摄像头检测 (服务器端)":
    st.subheader("使用自定义模型 (best.pt) 进行实时检测")
    # 更新提示信息，移除 CLAHE 相关描述
    # st.warning(f"💡 **当前推理设备:** {device.upper()}。已尝试请求高清视频流 (1280x720) 并**降低帧率 (10 FPS)**以提高单帧画质。")

    if not model:
        st.error("无法启动实时检测：模型未成功加载。")
    else:
        # 使用 webrtc_streamer 启动视频流
        webrtc_streamer(
            key="yolo_detection_stream",
            # 将自定义处理器传递给 webrtc_streamer
            video_processor_factory=lambda: YOLOVideoProcessor(
                model=model,
                conf_thres=conf_thres,
                iou_thres=iou_thres,
                show_labels=show_labels,
                show_conf=show_conf,
                device=device,
                target_classes=[15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
            ),
            # STUN 服务器配置，用于建立 P2P 连接
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            # --- 关键修改：显式请求低帧率 (10 FPS) 和高分辨率 (1280x720) ---
            media_stream_constraints={
                "video": {
                    # "width": {"ideal": 1280},
                    # "height": {"ideal": 720},
                    "frameRate": {"ideal": 20} # 目标 10 FPS，确保单帧有更多带宽预算
                },
                "audio": False
            },
            # ----------------------------------------------------
            async_processing=True,  # 允许异步处理，提高性能
        )
        st.info("请点击 Start/启动 按钮，并授予摄像头权限。")
        st.info("⚠️ 请注意：降低帧率会牺牲视频流畅度，但会显著提高单帧画质和检测准确性。")

st.markdown("---")
# st.markdown("© 2025 Wildlife Monitoring Team. 模型使用 YOLOv11n。")
