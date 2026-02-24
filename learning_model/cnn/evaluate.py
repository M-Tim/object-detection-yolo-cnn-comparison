"""
evaluate.py
===========
Evaluation du CNN personnalise sur le jeu de test.

Objectif:
    Mesurer les performances du modele CNN entraine.
    Genere des metriques de classification et de localisation.

Metriques calculees:
    - Matrice de confusion par objet (cube/cylindre separes)
    - Precision, Recall, Accuracy par classe
    - IoU moyen (uniquement sur les True Positives)
    - Vitesse d'inference (FPS)
    - Courbes d'apprentissage (si training_logs.csv existe)

Sorties generees:
    - Affichage console des metriques
    - courbes_apprentissage.png (si logs disponibles)

Auteurs: Groupe 3 SAE
"""

# =============================================================================
# IMPORTS
# =============================================================================

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import glob
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Import des fonctions partagees pour eviter les incoherences
# Ces fonctions sont les memes que dans compare_models.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from utils.metrics_common import (
    compute_iou_xywh,
    compute_precision_recall_f1,
    mean_iou_tp_only
)


# =============================================================================
# CONFIGURATION
# =============================================================================

# Chemins vers les fichiers
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATA_ROOT = os.path.join(PROJECT_ROOT, "learning_model", "data_output")
CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "best_model.pth")
CSV_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "training_logs.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "evaluation")
os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# =============================================================================
# ARCHITECTURE CNN
# =============================================================================

class CNN(nn.Module):
    """
    Architecture du CNN personnalise.
    
    Structure:
        - 5 blocs convolutionnels (extraction des caracteristiques visuelles)
        - Chaque bloc: Conv2D -> BatchNorm -> ReLU -> MaxPool
        - 2 tetes de sortie:
            * fc_presence: 2 logits (probabilite cube, probabilite cylindre)
            * fc_bboxes: 8 valeurs (2 boites de 4 coordonnees chacune)
    
    Entree: image RGB de taille 224x224
    Sortie: (logits_presence, bboxes)
    """
    
    def __init__(self):
        super(CNN, self).__init__()
        
        # Bloc 1: 3 canaux RGB -> 32 filtres
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        # Bloc 2: 32 -> 64 filtres
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        # Bloc 3: 64 -> 128 filtres
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Bloc 4: 128 -> 256 filtres
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        # Bloc 5: 256 -> 256 filtres
        self.conv5 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        
        # Pooling commun a tous les blocs
        self.pool = nn.MaxPool2d(2)
        
        # Tete de classification (presence des objets)
        # Entree: 256 * 7 * 7 = 12544 (apres 5 poolings sur image 224x224)
        # Sortie: 2 logits (cube, cylindre)
        self.fc_presence = nn.Sequential(
            nn.Linear(256*7*7, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),  # Regularisation
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 2)  # 2 classes de presence
        )
        
        # Tete de localisation (boites englobantes)
        # Sortie: 8 valeurs = 2 boites x 4 coordonnees (x, y, w, h)
        self.fc_bboxes = nn.Sequential(
            nn.Linear(256*7*7, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 8)  # 2 x 4 coordonnees
        )
        
    def forward(self, x):
        """
        Passage avant du reseau.
        
        Parametres:
            x: tensor (batch, 3, 224, 224) - images RGB normalisees
        
        Retourne:
            tuple: (logits_presence, bboxes)
                - logits_presence: (batch, 2) - scores bruts avant sigmoid
                - bboxes: (batch, 2, 4) - coordonnees normalisees [0-1]
        """
        # Application des 5 blocs convolutionnels
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))  # 224 -> 112
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))  # 112 -> 56
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))  # 56 -> 28
        x = self.pool(torch.relu(self.bn4(self.conv4(x))))  # 28 -> 14
        x = self.pool(torch.relu(self.bn5(self.conv5(x))))  # 14 -> 7
        
        # Aplatissement: (batch, 256, 7, 7) -> (batch, 12544)
        x = x.view(x.size(0), -1)
        
        # Deux sorties independantes
        presence_logits = self.fc_presence(x)
        bboxes = torch.sigmoid(self.fc_bboxes(x)).view(-1, 2, 4)  # Normaliser entre 0-1
        
        return presence_logits, bboxes


# =============================================================================
# FONCTIONS UTILITAIRES
# =============================================================================

# NOTE: calc_iou utilise la fonction importee depuis utils/metrics_common.py
def calc_iou(pred, gt):
    """
    Calcule l'IoU entre deux boites au format YOLO (x, y, w, h normalise).
    Alias pour compute_iou_xywh pour compatibilite avec l'ancien code.
    """
    return compute_iou_xywh(pred, gt)


# =============================================================================
# SCRIPT PRINCIPAL
# =============================================================================

print("="*50)
print("EVALUATION CNN CUSTOM")
print("="*50)

# -----------------------------------------------------------------------------
# 1. CHARGEMENT DU MODELE
# -----------------------------------------------------------------------------

model = CNN().to(device)
ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()  # Mode evaluation (desactive dropout)

# Afficher l'IoU sauvegarde lors de l'entrainement
saved_iou = ckpt.get('val_iou', 'N/A')
if isinstance(saved_iou, float):
    print(f"Modele charge (IoU sauvegarde: {saved_iou:.3f})")
else:
    print(f"Modele charge (IoU sauvegarde: {saved_iou})")

# -----------------------------------------------------------------------------
# 2. INFORMATIONS SUR LE MODELE
# -----------------------------------------------------------------------------

params = sum(p.numel() for p in model.parameters())
print(f"\nPARAMETRES: {params:,}")

# Affichage des fonctions utilisees dans le modele
print(f"\nFONCTIONS UTILISEES:")
print(f"  Activation: ReLU + Sigmoid (bbox)")
print(f"  Perte: BCEWithLogitsLoss + SmoothL1Loss")

# -----------------------------------------------------------------------------
# 3. EVALUATION SUR LE JEU DE TEST
# -----------------------------------------------------------------------------

# Transformations identiques a l'entrainement
transform = transforms.Compose([
    transforms.Resize((224, 224)),           # Redimensionner
    transforms.ToTensor(),                    # Convertir en tenseur
    transforms.Normalize([0.5]*3, [0.5]*3)   # Normaliser [-1, 1]
])

# Charger les images de test
test_imgs = glob.glob(os.path.join(DATA_ROOT, "images/test/*.jpg"))
lbl_dir = os.path.join(DATA_ROOT, "labels/test")

# Dictionnaires pour stocker les resultats
# Matrice de confusion par objet (pas par image comme dans compare_models.py)
conf = {
    'cube': {'TP': 0, 'FP': 0, 'FN': 0, 'TN': 0},
    'cyl': {'TP': 0, 'FP': 0, 'FN': 0, 'TN': 0}
}

# Listes d'IoU (uniquement pour les True Positives)
ious = {'cube': [], 'cyl': []}
times = []

print(f"\nTEST SET: {len(test_imgs)} images")

# Seuil de decision pour la presence d'un objet
THRESHOLD = 0.5

with torch.no_grad():
    for img_path in test_imgs:
        # Charger et transformer l'image
        img = transform(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)
        
        # Charger la verite terrain (format YOLO)
        lbl_path = os.path.join(lbl_dir, os.path.basename(img_path).replace('.jpg', '.txt'))
        gt = {0: None, 1: None}  # 0 = cube, 1 = cylindre
        if os.path.exists(lbl_path):
            for line in open(lbl_path):
                p = line.strip().split()
                if len(p) >= 5:
                    gt[int(p[0])] = list(map(float, p[1:5]))  # x, y, w, h
        
        # Inference
        t0 = time.time()
        logits, bboxes = model(img)
        times.append(time.time() - t0)
        
        # Conversion logits -> probabilites
        probs = torch.sigmoid(logits)[0]
        boxes = bboxes[0].cpu().numpy()
        
        # Evaluation CUBE (classe 0)
        pred_cube = probs[0].item() > THRESHOLD  # Cube detecte ?
        gt_cube = gt[0] is not None               # Cube present dans GT ?
        
        if pred_cube and gt_cube:
            # True Positive: detection correcte
            conf['cube']['TP'] += 1
            # Calcul IoU uniquement pour les TP
            ious['cube'].append(calc_iou(boxes[0], gt[0]))
        elif pred_cube and not gt_cube:
            # False Positive: detection erronee (pas de cube reel)
            conf['cube']['FP'] += 1
        elif not pred_cube and gt_cube:
            # False Negative: cube manque
            conf['cube']['FN'] += 1
        else:
            # True Negative: correctement pas de detection
            conf['cube']['TN'] += 1
        
        # Evaluation CYLINDRE (classe 1)
        pred_cyl = probs[1].item() > THRESHOLD
        gt_cyl = gt[1] is not None
        
        if pred_cyl and gt_cyl:
            conf['cyl']['TP'] += 1
            ious['cyl'].append(calc_iou(boxes[1], gt[1]))
        elif pred_cyl and not gt_cyl:
            conf['cyl']['FP'] += 1
        elif not pred_cyl and gt_cyl:
            conf['cyl']['FN'] += 1
        else:
            conf['cyl']['TN'] += 1

# -----------------------------------------------------------------------------
# 4. AFFICHAGE DES RESULTATS
# -----------------------------------------------------------------------------

print("\n" + "="*50)
print("RESULTATS")
print("="*50)

print("\nMATRICE DE CONFUSION PAR OBJET:")
for name, c in [('Cube', conf['cube']), ('Cylindre', conf['cyl'])]:
    # Calcul des metriques avec la fonction partagee
    metrics = compute_precision_recall_f1(c['TP'], c['FP'], c['FN'])
    acc = (c['TP'] + c['TN']) / (c['TP'] + c['TN'] + c['FP'] + c['FN'])
    
    print(f"\n  {name}:")
    print(f"    TP={c['TP']} FP={c['FP']} FN={c['FN']} TN={c['TN']}")
    print(f"    Precision={metrics['precision']:.3f} Recall={metrics['recall']:.3f}")
    print(f"    F1-Score={metrics['f1']:.3f} Accuracy={acc:.3f}")

# IoU moyen (uniquement sur les True Positives)
print("\nIoU (True Positives uniquement):")
iou_cube = mean_iou_tp_only(ious['cube'])
iou_cyl = mean_iou_tp_only(ious['cyl'])
iou_total = mean_iou_tp_only(ious['cube'] + ious['cyl'])
print(f"  Cube: {iou_cube:.3f}")
print(f"  Cylindre: {iou_cyl:.3f}")
print(f"  TOTAL: {iou_total:.3f}")

# Vitesse d'inference
print("\nVITESSE:")
fps = 1 / np.mean(times)
print(f"  {fps:.1f} FPS ({np.mean(times)*1000:.2f} ms/image)")

# -----------------------------------------------------------------------------
# 5. COURBES D'APPRENTISSAGE
# -----------------------------------------------------------------------------

if os.path.exists(CSV_PATH):
    print("\nCOURBES D'APPRENTISSAGE:")
    df = pd.read_csv(CSV_PATH)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Courbe 1: Loss (train vs validation)
    axes[0].plot(df['epoch'], df['train_loss'], label='Train', color='orange')
    axes[0].plot(df['epoch'], df['val_loss'], label='Validation', color='blue')
    axes[0].set_title('Loss')
    axes[0].legend()
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].grid(True, alpha=0.3)
    
    # Courbe 2: Accuracy validation
    axes[1].plot(df['epoch'], df['val_acc'], color='green')
    axes[1].set_title('Accuracy Validation')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].grid(True, alpha=0.3)
    
    # Courbe 3: IoU validation
    axes[2].plot(df['epoch'], df['val_iou'], color='purple')
    axes[2].set_title('IoU Validation')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('IoU')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(OUTPUT_DIR, 'courbes_apprentissage.png')
    plt.savefig(output_path, dpi=150)
    print(f"  Sauvegarde: {output_path}")
else:
    print(f"\nCOURBES D'APPRENTISSAGE: fichier {CSV_PATH} introuvable")

# -----------------------------------------------------------------------------
# 6. RESUME FINAL
# -----------------------------------------------------------------------------

print("\n" + "="*50)
print("RESUME CNN CUSTOM")
print("="*50)
print(f"""
Parametres:     {params:,}
Architecture:   5 Conv + BatchNorm + 2 Heads (presence + bbox)
Image:          224x224

Classification (Accuracy par objet):
  Cube:         {(conf['cube']['TP']+conf['cube']['TN'])/len(test_imgs)*100:.1f}%
  Cylindre:     {(conf['cyl']['TP']+conf['cyl']['TN'])/len(test_imgs)*100:.1f}%

Localisation (IoU sur True Positives uniquement):
  Cube:         {iou_cube:.3f}
  Cylindre:     {iou_cyl:.3f}
  Total:        {iou_total:.3f}

Vitesse:        {fps:.1f} FPS ({np.mean(times)*1000:.2f} ms/image)
Device:         {device}
""")
print("="*50)
