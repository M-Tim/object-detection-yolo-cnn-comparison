"""
Script de test du CNN sur des images du dataset.
Permet de visualiser les prédictions vs les vraies labels.
"""
import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import glob
import numpy as np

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
        
        # Block 5 (NOUVEAU): 256 -> 256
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

# Charger le modèle
print("Chargement du modèle depuis checkpoints/best_model.pth...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CNN().to(device)

try:
    checkpoint = torch.load('checkpoints/best_model.pth', map_location=device)
    # Gérer les différences de sauvegarde
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    print("Modèle chargé avec succès.")
except Exception as e:
    print(f"Erreur de chargement: {e}")
    exit()

model.eval()

# Dataset de test
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

DATA_ROOT = "learning_model/data_output"
test_images = sorted(glob.glob(os.path.join(DATA_ROOT, "images", "test", "*.jpg")))[:20]

print(f"\nTest sur {len(test_images)} images...")
print("="*80)

for img_path in test_images:
    filename = os.path.basename(img_path)
    
    # Charger l'image
    img_pil = Image.open(img_path).convert('RGB')
    img_tensor = val_transform(img_pil).unsqueeze(0).to(device)
    
    # Prédiction
    with torch.no_grad():
        pred_logits, pred_bboxes = model(img_tensor)
        
        # Sigmoid sur la présence
        pred_probs = torch.sigmoid(pred_logits)[0] # [2]
        pred_boxes = pred_bboxes[0] # [2, 4]
    
    print(f"\n📸 {filename}")
    
    # VRAI LABELS (pour comparaison)
    label_path = os.path.join(DATA_ROOT, "labels", "test", filename.replace(".jpg", ".txt"))
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    coords = [float(x) for x in parts[1:5]]
                    print(f"   VRAI:  Classe={class_names[cls_id]} | Bbox=[{coords[0]:.3f}, {coords[1]:.3f}, {coords[2]:.3f}, {coords[3]:.3f}]")
    else:
        print("   VRAI:  (Pas de fichier label)")
    
    # Afficher les labels prédits
    img_cv = cv2.imread(img_path)
    if img_cv is None: continue
    
    # Récupérer les dimensions de l'image
    h, w, _ = img_cv.shape
    
    # Couleur : Cube (Vert), Cylindre (Bleu)
    colors = [(0, 255, 0), (255, 0, 0)]
    
    # Détection pour chaque classe
    detected_something = False
    for cls_idx in range(2):
        prob = pred_probs[cls_idx].item()
        bbox = pred_boxes[cls_idx].cpu().numpy() # [x, y, w, h]
        
        # Seuil de décision
        if prob > 0.5:
            detected_something = True
            cls_name = class_names[cls_idx]
            print(f"   🔹 PRÉD: {cls_name} (Conf: {prob:.2f}) | Bbox=[{bbox[0]:.3f}, {bbox[1]:.3f}, {bbox[2]:.3f}, {bbox[3]:.3f}]")
            
            # Convertir les coordonnées normalisées [x_center, y_center, width, height] en [x1, y1, x2, y2]
            x_c, y_c, box_w, box_h = bbox
            x1 = int((x_c - box_w / 2) * w)
            y1 = int((y_c - box_h / 2) * h)
            x2 = int((x_c + box_w / 2) * w)
            y2 = int((y_c + box_h / 2) * h)

            cv2.rectangle(img_cv, (x1, y1), (x2, y2), colors[cls_idx], 2)
            label_text = f"{cls_name}: {prob:.2f}"
            cv2.putText(img_cv, label_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[cls_idx], 2)
    
    if not detected_something:
        print("   ⚠️  Aucun objet détecté (probs < 0.5).")
        
    # Affichage de l'image
    cv2.imshow("Detection (Vert=Cube, Bleu=Cylindre) - [Espace] Suivant, [Q] Quitter", img_cv)
    key = cv2.waitKey(0)
    if key == ord('q'):
        print("Arrêt par l'utilisateur.")
        break

cv2.destroyAllWindows()
print("="*80)

if __name__ == "__main__":
    pass # The testing logic is now inline, no need for a function call here.
