# RealSense + ArUco + CNN (checkpoints/best_model.pth)
# Détection cube/cyl via CNN custom (présence + bbox) au lieu de YOLO.

from pathlib import Path
import numpy as np
import cv2 as cv
import pyrealsense2 as rs
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms

# =========================
# Chemins / modèle
# =========================
BASE_DIR = Path(__file__).resolve().parent.parent
CNN_WEIGHTS = BASE_DIR / "checkpoints" / "best_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# ArUco / Extrinsèques
# =========================
ARUCO_DICT = cv.aruco.DICT_6X6_250
MARKER_SIZE_M = 0.023
AXIS_LEN_M = 0.03
WORLD_MARKER_ID = 23

# =========================
# CNN params
# =========================
PRESENCE_THRESH = 0.5  # seuil sur sigmoid présence
CLASS_NAMES = {0: "cube", 1: "cylindre"}


def marker_object_points_centered(marker_size_m: float) -> np.ndarray:
    s = marker_size_m
    h = s / 2.0
    return np.array(
        [
            [-h, h, 0.0],
            [h, h, 0.0],
            [h, -h, 0.0],
            [-h, -h, 0.0],
        ],
        dtype=np.float64,
    )


def deproject_to_camera(rs_intr, u: int, v: int, depth_m: float) -> np.ndarray:
    X, Y, Z = rs.rs2_deproject_pixel_to_point(rs_intr, [float(u), float(v)], float(depth_m))
    return np.array([X, Y, Z], dtype=np.float64).reshape(3, 1)


def camera_to_world(Pc: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return R.T @ (Pc - t)


def fmt_point(p: np.ndarray) -> str:
    return f"({p[0,0]:.3f}, {p[1,0]:.3f}, {p[2,0]:.3f}) m"


def draw_text_block(img, x, y, lines, *, font=cv.FONT_HERSHEY_SIMPLEX, scale=0.52, thickness=2, pad=4):
    sizes = [cv.getTextSize(line, font, scale, thickness)[0] for line in lines]
    block_w = max(s[0] for s in sizes) + pad * 2
    line_h = max(s[1] for s in sizes) + pad
    block_h = line_h * len(lines) + pad

    H, W = img.shape[:2]
    x = max(0, min(x, W - block_w))
    y = max(block_h, min(y, H))

    cv.rectangle(img, (x, y - block_h), (x + block_w, y), (0, 0, 0), -1)

    yy = y - block_h + pad + line_h
    for line in lines:
        cv.putText(img, line, (x + pad, yy), font, scale, (255, 255, 255), thickness, cv.LINE_AA)
        yy += line_h


def rs_intrinsics_to_opencv(rs_intr: rs.intrinsics):
    K = np.array(
        [
            [rs_intr.fx, 0.0, rs_intr.ppx],
            [0.0, rs_intr.fy, rs_intr.ppy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist = np.array(rs_intr.coeffs[:5], dtype=np.float64).reshape(1, 5)
    return K, dist


class CNN(nn.Module):
    """
    Architecture identique à celle utilisée pour l'entraînement (5 conv + BN, fc_presence, fc_bboxes).
    Copiée depuis checkpoints/test_images.py pour éviter de déclencher l'entraînement de learning_model/cnn/CNN.py.
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2)

        self.conv5 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.pool5 = nn.MaxPool2d(2)

        flatten_size = 256 * 7 * 7

        self.fc_presence = nn.Sequential(
            nn.Linear(flatten_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
        )

        self.fc_bboxes = nn.Sequential(
            nn.Linear(flatten_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 8),
        )

    def forward(self, x):
        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool3(torch.relu(self.bn3(self.conv3(x))))
        x = self.pool4(torch.relu(self.bn4(self.conv4(x))))
        x = self.pool5(torch.relu(self.bn5(self.conv5(x))))
        x = x.view(x.size(0), -1)
        presence_logits = self.fc_presence(x)
        bboxes_flat = torch.sigmoid(self.fc_bboxes(x))
        bboxes = bboxes_flat.view(-1, 2, 4)
        return presence_logits, bboxes


def load_cnn(weights: Path, device: torch.device) -> CNN:
    """Charge le CNN entraîné en réutilisant l'architecture de learning_model/cnn/CNN.py."""
    if not weights.exists():
        raise FileNotFoundError(f"Checkpoint CNN introuvable: {weights}")
    model = CNN().to(device)
    state = torch.load(weights, map_location=device)
    state = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def cnn_transform():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )


def main():
    model = load_cnn(CNN_WEIGHTS, DEVICE)
    tfm = cnn_transform()
    obj_pts = marker_object_points_centered(MARKER_SIZE_M)

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)

    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    rs_intr = color_stream.get_intrinsics()
    K, dist = rs_intrinsics_to_opencv(rs_intr)

    aruco_dict = cv.aruco.getPredefinedDictionary(ARUCO_DICT)
    aruco_params = cv.aruco.DetectorParameters()
    detector = cv.aruco.ArucoDetector(aruco_dict, aruco_params)

    print("[INFO] ESC pour quitter.")
    try:
        while True:
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            frame = np.asanyarray(color_frame.get_data())
            H, W = frame.shape[:2]

            # Extrinsèques via ArUco
            corners, ids, _rej = detector.detectMarkers(frame)
            R = t = None
            if ids is not None and len(ids) > 0:
                cv.aruco.drawDetectedMarkers(frame, corners, ids)
                ids_flat = ids.flatten().tolist()
                if WORLD_MARKER_ID in ids_flat:
                    pick = ids_flat.index(WORLD_MARKER_ID)
                    img_pts = corners[pick].reshape(4, 2).astype(np.float64)
                    ok, rvec, tvec = cv.solvePnP(obj_pts, img_pts, K, dist, flags=cv.SOLVEPNP_IPPE_SQUARE)
                    if ok:
                        R, _ = cv.Rodrigues(rvec)
                        t = tvec.reshape(3, 1)
                        cv.drawFrameAxes(frame, K, dist, rvec, tvec, AXIS_LEN_M)

            # CNN inference
            pil_img = Image.fromarray(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
            x = tfm(pil_img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                presence_logits, bboxes = model(x)
                probs = torch.sigmoid(presence_logits).cpu().numpy()[0]  # [2]
                bboxes_np = bboxes.cpu().numpy()[0]  # [2,4] (cx,cy,w,h) norm

            for cid in (0, 1):
                conf = float(probs[cid])
                if conf < PRESENCE_THRESH:
                    continue
                cx, cy, bw, bh = bboxes_np[cid]
                # Convertit en pixels (frame 640x480)
                x1 = int((cx - bw / 2) * W)
                y1 = int((cy - bh / 2) * H)
                x2 = int((cx + bw / 2) * W)
                y2 = int((cy + bh / 2) * H)
                # Clamp
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W - 1, x2), min(H - 1, y2)
                u = int((x1 + x2) / 2)
                v = int((y1 + y2) / 2)

                z = depth_frame.get_distance(u, v)
                if z <= 0:
                    continue

                Pc = deproject_to_camera(rs_intr, u, v, z)
                Pw = camera_to_world(Pc, R, t) if (R is not None and t is not None) else None

                cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label_cls = CLASS_NAMES.get(cid, str(cid))
                label = f"{label_cls} ({conf:.2f})"
                lines = [
                    label,
                    f"Pc = {fmt_point(Pc)}",
                    f"Pw = {fmt_point(Pw)}" if Pw is not None else "Pw = n/a (Aruco non vu)",
                ]
                text_x = x1
                text_y = y1 - 6
                if text_y < 60:
                    text_y = y1 + 60
                draw_text_block(frame, text_x, text_y, lines)

            cv.imshow("CNN + Depth -> 3D cam & world", frame)
            if (cv.waitKey(1) & 0xFF) == 27:
                break
    finally:
        pipeline.stop()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
