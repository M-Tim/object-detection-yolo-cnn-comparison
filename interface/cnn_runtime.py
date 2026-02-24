from pathlib import Path

import cv2
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


class CNN(nn.Module):
    """CNN multi-objets (architecture identique a test_cam2.py)."""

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
            nn.Linear(128, 2 * 4),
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


CLASS_NAMES = ["Cube", "Cylindre"]
COLORS = [(0, 255, 0), (255, 0, 0)]
TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]
)


def load_cnn_model(weights_path: Path):
    """Charge le modèle CNN depuis un checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN().to(device)
    checkpoint = torch.load(str(weights_path), map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    return model, device


def annotate_frame(frame_rgb, model, device, threshold=0.6):
    """Applique l'inference CNN et retourne une frame BGR annotee."""
    h_orig, w_orig = frame_rgb.shape[:2]
    img_pil = Image.fromarray(frame_rgb)
    img_tensor = TRANSFORM(img_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_logits, pred_bboxes = model(img_tensor)
        pred_probs = torch.sigmoid(pred_logits)[0]
        pred_boxes = pred_bboxes[0]

    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

    for cls_idx in range(2):
        prob = pred_probs[cls_idx].item()
        if prob <= threshold:
            continue
        bbox = pred_boxes[cls_idx].cpu().numpy()
        x_c, y_c, w_box, h_box = bbox

        x1 = int((x_c - w_box / 2) * w_orig)
        y1 = int((y_c - h_box / 2) * h_orig)
        x2 = int((x_c + w_box / 2) * w_orig)
        y2 = int((y_c + h_box / 2) * h_orig)

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w_orig, x2)
        y2 = min(h_orig, y2)

        color = COLORS[cls_idx]
        label = f"{CLASS_NAMES[cls_idx]} ({prob:.2f})"

        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            frame_bgr,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    return frame_bgr
