import pyrealsense2 as rs
import numpy as np
import cv2

# 1. パイプラインと設定オブジェクトの作成
pipeline = rs.pipeline()
config = rs.config()

# 2. ストリームの設定 (解像度: 640x480, フレームレート: 30fps)
# カラー画像
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
# 深度(Depth)画像
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

# 3. ストリーミング開始
pipeline.start(config)

print("カメラを起動しました。ウィンドウ上で「q」キーを押すと終了します。")

try:
    while True:
        # 4. カメラからフレームのセットを取得
        frames = pipeline.wait_for_frames()
        
        # カラーフレームと深度フレームをそれぞれ抽出
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        # フレームが取得できなかった場合は次のループへ
        if not color_frame or not depth_frame:
            continue

        # 5. フレームデータをOpenCVで扱えるようにNumpy配列に変換
        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())

        # 6. 深度画像を見やすくするためにカラーマップ（擬似カラー）に変換
        # alphaの数値を調整することで、色の変化の距離感を変更できます
        depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)

        # 7. カラー画像と深度画像を横に連結
        images = np.hstack((color_image, depth_colormap))

        # 8. ウィンドウに表示
        cv2.imshow('RealSense Stream', images)

        # 'q'キーが押されたらループを抜ける
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    # 9. 終了処理 (カメラのストリーミングを停止し、ウィンドウを閉じる)
    pipeline.stop()
    cv2.destroyAllWindows()