import os
os.environ["QT_QPA_PLATFORM"] = "xcb"  # Fix pour Wayland/Hyprland

import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import threading
import time

class VideoStream:
    """
    Lecture vidéo dans un thread séparé pour éviter le lag (buffer buildup).
    Toujours avoir la 'dernière' frame disponible.
    """
    def __init__(self, src=1):
        self.stream = cv2.VideoCapture(src)
        self.stream.set(cv2.CAP_PROP_FPS, 30)
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False

    def start(self):
        # Démarrer le thread
        threading.Thread(target=self.update, args=()).start()
        return self

    def update(self):
        # Boucle infinie qui lit les frames
        while True:
            if self.stopped:
                return
            (self.grabbed, self.frame) = self.stream.read()

    def read(self):
        # Retourner la dernière frame lue
        return self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()

class CNN(nn.Module):
    """
    CNN Multi-Objets AMÉLIORÉ (5 couches + BatchNorm).
    Plus profond et plus stable.
    """
    
    def __init__(self):
        super(CNN, self).__init__()
        
        # Block 1: 3 -> 32
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2) # 224 -> 112
        
        # Block 2: 32 -> 64
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2) # 112 -> 56
        
        # Block 3: 64 -> 128
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2) # 56 -> 28
        
        # Block 4: 128 -> 256
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2) # 28 -> 14
        
        # Block 5 : 256 -> 256
        self.conv5 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.pool5 = nn.MaxPool2d(2) # 14 -> 7
        
        # Flatten size : 256 * 7 * 7
        flatten_size = 256 * 7 * 7
        
        # Head Présence
        self.fc_presence = nn.Sequential(
            nn.Linear(flatten_size, 256),
            nn.BatchNorm1d(256), # BN aussi ici
            nn.ReLU(),
            nn.Dropout(0.3),     # Un peu de dropout
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )
        
        # Head Bbox
        self.fc_bboxes = nn.Sequential(
            nn.Linear(flatten_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 2 * 4)
        )
        
    def forward(self, x):
        # Backbone avec BN + ReLU
        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool3(torch.relu(self.bn3(self.conv3(x))))
        x = self.pool4(torch.relu(self.bn4(self.conv4(x))))
        x = self.pool5(torch.relu(self.bn5(self.conv5(x))))
        
        x = x.view(x.size(0), -1)
        
        # Heads
        presence_logits = self.fc_presence(x)
        
        bboxes_flat = torch.sigmoid(self.fc_bboxes(x))
        bboxes = bboxes_flat.view(-1, 2, 4)
        
        return presence_logits, bboxes

# Charger les classes
class_names = ['Cube', 'Cylindre']
colors = [(0, 255, 0), (255, 0, 0)] # Vert, Bleu

# Initialiser le modèle
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CNN().to(device)

print("Chargement du modèle depuis checkpoints/best_model.pth...")
try:
    checkpoint = torch.load('checkpoints/best_model.pth', map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    print("Modèle chargé avec succès")
except Exception as e:
    print(f"Erreur de chargement : {e}")
    exit()

model.eval()

# Transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# Ouvrir la caméra avec VideoStream (Threaded)
print("Démarrage du flux vidéo... (Threaded)")
vs = VideoStream(src=1).start()
time.sleep(2.0) # Laisser le temps à la caméra de chauffer

print("Démarrage du flux vidéo. Appuyez sur 'q' pour quitter.")

while True:
    frame = vs.read()
    if frame is None:
        break
        
    h_orig, w_orig = frame.shape[:2]
    
    # Prétraitement
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    img_tensor = transform(img_pil).unsqueeze(0).to(device)
    
    # Inférence
    with torch.no_grad():
        pred_logits, pred_bboxes = model(img_tensor)
        
        pred_probs = torch.sigmoid(pred_logits)[0] # [2]
        pred_boxes = pred_bboxes[0] # [2, 4]
    
    # Affichage des détections
    for cls_idx in range(2):
        prob = pred_probs[cls_idx].item()
        bbox = pred_boxes[cls_idx].cpu().numpy()
        
        if prob > 0.6: # Seuil de confiance
            x_c, y_c, w_box, h_box = bbox
            
            # Conversion coord
            x1 = int((x_c - w_box/2) * w_orig)
            y1 = int((y_c - h_box/2) * h_orig)
            x2 = int((x_c + w_box/2) * w_orig)
            y2 = int((y_c + h_box/2) * h_orig)
            
            # Clamp coordinates
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(w_orig, x2); y2 = min(h_orig, y2)
            
            color = colors[cls_idx]
            label = f"{class_names[cls_idx]} ({prob:.2f})"
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.namedWindow('Detection Temps Reel (Cube+Cylindre)', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Detection Temps Reel (Cube+Cylindre)', 1280, 720)
    cv2.imshow('Detection Temps Reel (Cube+Cylindre)', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

vs.stop()
cv2.destroyAllWindows()
