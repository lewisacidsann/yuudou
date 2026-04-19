import socket
import cv2
import numpy as np
import struct
import time
import pyrealsense2 as rs

#==========================================
#設定エリア（ここだけ書き換えてください）
#==========================================
#あなたの青パソコンのIPアドレス（169.254.x.x など）
TARGET_IP = "169.254.141.111"
TARGET_PORT = 5000
SOCKET_TIMEOUT_SEC = 5

#【先輩のPC】に繋ぐRealSenseのシリアルナンバー
CAMERA_SERIAL = "250772351683" 
#==========================================


def get_connected_realsense_devices():
    ctx = rs.context()
    devices = ctx.query_devices()
    serials = []
    for dev in devices:
        try:
            serials.append(dev.get_info(rs.camera_info.serial_number))
        except Exception:
            continue
    return serials


def get_device_by_serial(serial):
    ctx = rs.context()
    for dev in ctx.query_devices():
        try:
            if dev.get_info(rs.camera_info.serial_number) == serial:
                return dev
        except Exception:
            continue
    return None


def list_supported_video_profiles(device):
    profiles = []
    for sensor in device.sensors:
        for profile in sensor.get_stream_profiles():
            try:
                vsp = profile.as_video_stream_profile()
            except Exception:
                continue
            profiles.append(
                (
                    profile.stream_type(),
                    vsp.width(),
                    vsp.height(),
                    vsp.fps(),
                    profile.format(),
                )
            )
    return list(dict.fromkeys(profiles))


def choose_stream_profile(device, serial):
    # 優先順: color -> infrared -> depth
    preferred_sizes_fps = [
        (848, 480, 30),
        (640, 480, 15),
        (1280, 720, 30),
        (960, 540, 30),
    ]
    preferred_streams = [rs.stream.color, rs.stream.infrared, rs.stream.depth]
    preferred_formats_by_stream = {
        rs.stream.color: [rs.format.bgr8, rs.format.rgb8, rs.format.yuyv, rs.format.mjpeg],
        rs.stream.infrared: [rs.format.y8, rs.format.y16],
        rs.stream.depth: [rs.format.z16],
    }

    available_profiles = list_supported_video_profiles(device)

    ranked_candidates = []
    for stream_type in preferred_streams:
        for w, h, fps in preferred_sizes_fps:
            for fmt in preferred_formats_by_stream[stream_type]:
                cand = (stream_type, w, h, fps, fmt)
                if cand in available_profiles:
                    ranked_candidates.append(cand)
    for cand in available_profiles:
        if cand not in ranked_candidates:
            ranked_candidates.append(cand)

    for stream_type, w, h, fps, fmt in ranked_candidates:
        test_pipeline = rs.pipeline()
        test_config = rs.config()
        test_config.enable_device(serial)
        test_config.enable_stream(stream_type, w, h, fmt, fps)
        try:
            started = test_pipeline.start(test_config)
            started.get_device()
            test_pipeline.stop()
            return (stream_type, w, h, fps, fmt)
        except RuntimeError:
            try:
                test_pipeline.stop()
            except Exception:
                pass
            continue

    return None


connected_serials = get_connected_realsense_devices()
print(f"接続中のRealSense: {connected_serials if connected_serials else 'なし'}")

if not connected_serials:
    raise RuntimeError(
        "RealSenseが接続されていません。USB接続/電源/ドライバを確認してください。"
    )

# RealSenseの準備（指定シリアルが無ければ先頭デバイスにフォールバック）
selected_serial = CAMERA_SERIAL
if CAMERA_SERIAL not in connected_serials:
    selected_serial = connected_serials[0]
    print(
        f"警告: 指定シリアル {CAMERA_SERIAL} は未接続のため、"
        f"{selected_serial} を使用します。"
    )

pipeline = rs.pipeline()
config = rs.config()
config.enable_device(selected_serial)

device = get_device_by_serial(selected_serial)
if device is None:
    raise RuntimeError(f"指定シリアルのデバイス情報が取得できません: {selected_serial}")

selected_profile = choose_stream_profile(device, selected_serial)
if selected_profile is None:
    raise RuntimeError(
        "このRealSenseで開始可能な映像ストリームを見つけられませんでした。"
    )

selected_stream, selected_width, selected_height, selected_fps, selected_format = selected_profile
print(
    "使用するストリーム: "
    f"stream={selected_stream}, {selected_width}x{selected_height} @ {selected_fps}fps / {selected_format}"
)
config.enable_stream(
    selected_stream,
    selected_width,
    selected_height,
    selected_format,
    selected_fps,
)

pipeline_started = False
client_socket = None

try:
    pipeline.start(config)
    pipeline_started = True
except RuntimeError as e:
    raise RuntimeError(
        f"RealSenseの起動に失敗しました (serial={selected_serial}): {e}"
    )

# 通信の準備（カメラ起動成功後に接続）
client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client_socket.settimeout(SOCKET_TIMEOUT_SEC)
print(f"{TARGET_IP} に接続しています...")
try:
    client_socket.connect((TARGET_IP, TARGET_PORT))
except TimeoutError as e:
    raise TimeoutError(
        f"接続タイムアウト: {TARGET_IP}:{TARGET_PORT} に到達できません。"
        "受信側PCのIP/ポート/ファイアウォールを確認してください。"
    ) from e

client_socket.settimeout(None)
print("接続成功！映像の送信を開始します。")

try:
    while True:
        # 映像の取得
        frames = pipeline.wait_for_frames()
        frame_data = None

        if selected_stream == rs.stream.color:
            color_frame = frames.get_color_frame()
            if color_frame:
                frame_data = np.asanyarray(color_frame.get_data())

        elif selected_stream == rs.stream.infrared:
            ir_frame = frames.get_infrared_frame()
            if ir_frame:
                frame_data = np.asanyarray(ir_frame.get_data())

        elif selected_stream == rs.stream.depth:
            depth_frame = frames.get_depth_frame()
            if depth_frame:
                frame_data = np.asanyarray(depth_frame.get_data())

        if frame_data is None:
            continue

        # フォーマットを送信用BGR画像に正規化
        frame = frame_data
        if selected_format == rs.format.rgb8:
            frame = cv2.cvtColor(frame_data, cv2.COLOR_RGB2BGR)
        elif selected_format == rs.format.yuyv:
            frame = cv2.cvtColor(frame_data, cv2.COLOR_YUV2BGR_YUY2)
        elif selected_format == rs.format.y8:
            frame = cv2.cvtColor(frame_data, cv2.COLOR_GRAY2BGR)
        elif selected_format == rs.format.y16:
            normalized = cv2.convertScaleAbs(frame_data, alpha=255.0 / 65535.0)
            frame = cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)
        elif selected_format == rs.format.z16:
            frame = cv2.applyColorMap(
                cv2.convertScaleAbs(frame_data, alpha=0.03),
                cv2.COLORMAP_JET,
            )

        # 映像をJPEGに圧縮して送信
        result, encoded_frame = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
        if not result:
            continue
        data = np.array(encoded_frame).tobytes()

        client_socket.sendall(struct.pack(">L", len(data)) + data)
        time.sleep(0.05) # PCの負担を減らす

except Exception as e:
    print(f"エラー発生: {e}")
finally:
    if pipeline_started:
        pipeline.stop()
    if client_socket:
        client_socket.close()