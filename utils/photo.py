import os
import time
import numpy as np
import cv2
import pyrealsense2 as rs

os.makedirs("calib_imgs", exist_ok=True)

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

pipeline.start(config)

i = 0
try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue

        img = np.asanyarray(color_frame.get_data())
        cv2.imshow("RGB (RealSense)", img)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            filename = f"calib_imgs/img_{i:03d}.png"
            cv2.imwrite(filename, img)
            print("Sauvegardé:", filename)
            i += 1
        elif key == ord('q') or key == 27:
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
