"""
compare_models.py
=================
Compare les performances de YOLOv11 et du CNN personnalise sur le jeu de test.

Objectif:
    Evaluer les deux modeles sur les MEMES images pour une comparaison equitable.
    Aucun modele n'est re-entraine, on utilise les poids sauvegardes.

Metriques calculees:
    - Accuracy par image (4 classes: aucun/cube/cylindre/les deux)
    - IoU moyen pour la localisation (uniquement sur les True Positives)
    - Vitesse d'inference (ms/image et FPS)
    - Matrice de confusion

Sorties generees:
    - comparison_summary.csv : donnees brutes
    - comparison_summary.png : visualisation avec matrices de confusion

Auteurs: Groupe 3 SAE
"""

# =============================================================================
# IMPORTS
# =============================================================================

from pathlib import Path
import time
from collections import defaultdict
import sys
import os

import numpy as np
import yaml
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms
from ultralytics import YOLO

# Ignite pour les matrices de confusion (methode standard)
from ignite.metrics import ConfusionMatrix

# Matplotlib pour generer le PNG recapitulatif
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


# =============================================================================
# FONCTIONS DE CALCUL (definies localement pour eviter dependances externes)
# =============================================================================

def compute_iou_xyxy(box1, box2):
    """
    Calcule l'IoU entre deux boites au format xyxy (x1, y1, x2, y2).
    
    L'IoU (Intersection over Union) mesure le chevauchement:
        IoU = Aire_intersection / Aire_union
    
    Retourne une valeur entre 0 (aucun chevauchement) et 1 (identiques).
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h
    
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area
    
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def derive_image_class(has_cube, has_cyl):
    """
    Determine la classe d'une image selon les objets presents.
    
    Classes:
        0 = aucun objet
        1 = cube seul
        2 = cylindre seul
        3 = cube ET cylindre
    """
    if has_cube and has_cyl:
        return 3
    elif has_cube:
        return 1
    elif has_cyl:
        return 2
    else:
        return 0


def mean_iou_tp_only(iou_list):
    """
    Calcule l'IoU moyen sur les True Positives uniquement.
    Retourne 0.0 si la liste est vide.
    """
    if not iou_list:
        return 0.0
    return sum(iou_list) / len(iou_list)


def compute_precision_recall_f1(tp, fp, fn):
    """
    Calcule precision, recall et F1-score.
    
    Definitions:
        Precision = TP / (TP + FP)  -> parmi les predictions positives, combien sont correctes
        Recall = TP / (TP + FN)     -> parmi les positifs reels, combien sont detectes
        F1 = 2 * P * R / (P + R)    -> moyenne harmonique
    """
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {'precision': precision, 'recall': recall, 'f1': f1}
    print("[AVERTISSEMENT] matplotlib non installe, pas de PNG genere.")


# =============================================================================
# CONFIGURATION
# =============================================================================

# Chemins vers les fichiers (a adapter si necessaire)
YOLO_WEIGHTS = Path("learning_model/yolo/runs/detect/yolo11n_local/weights/best.pt")
YOLO_RUN_DIR = Path("learning_model/yolo/runs/detect/yolo11n_local")
DATASET_YAML = Path("learning_model/data_output/dataset.yaml")
CNN_CKPT = Path("checkpoints/best_model.pth")
OUT_CSV = Path("comparison_summary.csv")

# Identifiants des classes (convention YOLO)
CUBE_ID = 0      # Classe 0 = Cube
CYL_ID = 1       # Classe 1 = Cylindre

# Seuil de confiance pour les predictions CNN
# Une probabilite > 0.5 signifie "objet detecte"
CNN_THRESHOLD = 0.5

# Option W&B (Weights & Biases) pour le suivi d'experiences
USE_WANDB = False
WANDB_PROJECT = "compare-yolo-cnn"
WANDB_RUN_NAME = "comparison-test"


# =============================================================================
# FONCTIONS UTILITAIRES
# =============================================================================

# NOTE: derive_image_class est importe depuis utils/metrics_common.py
# On ne le redefinit plus ici pour eviter les incoherences


def labels_to_onehot(labels, num_classes):
    """
    Convertit des labels entiers en vecteurs one-hot.
    
    Exemple: label=2 avec 4 classes devient [0, 0, 1, 0]
    Utilise par Ignite pour calculer les matrices de confusion.
    """
    return torch.nn.functional.one_hot(labels, num_classes=num_classes).float()


def read_yolo_labels(label_path):
    """
    Lit un fichier de labels au format YOLO.
    
    Format YOLO: chaque ligne contient
        classe x_centre y_centre largeur hauteur
    
    Toutes les valeurs sont normalisees entre 0 et 1.
    
    Retourne:
        list: [(classe_id, [x, y, w, h]), ...]
    """
    if not label_path.exists():
        return []
    
    results = []
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            class_id = int(parts[0])
            box = list(map(float, parts[1:5]))
            results.append((class_id, box))
    
    return results


# NOTE: La conversion xywh_to_xyxy est importee depuis utils/metrics_common.py
# On garde yolo_to_xyxy comme alias pour compatibilite
def yolo_to_xyxy(box, w, h):
    """
    Alias pour xywh_to_xyxy (compatibilite avec l'ancien code).
    Convertit une boite YOLO en coordonnees pixels.
    """
    x, y, bw, bh = box
    x1 = (x - bw / 2) * w
    y1 = (y - bh / 2) * h
    x2 = (x + bw / 2) * w
    y2 = (y + bh / 2) * h
    return (x1, y1, x2, y2)


# NOTE: Le calcul IoU est importe depuis utils/metrics_common.py (compute_iou_xyxy)
# On garde 'iou' comme alias pour compatibilite avec l'ancien code
def iou(a, b):
    """
    Alias pour compute_iou_xyxy (compatibilite).
    Calcule l'Intersection over Union entre deux boites.
    
    L'IoU mesure le chevauchement entre deux rectangles:
        - IoU = 1.0 : boites identiques
        - IoU = 0.0 : aucun chevauchement
    
    Parametres:
        a, b: tuples (x1, y1, x2, y2) - coins des boites en pixels
    """
    return compute_iou_xyxy(a, b)


def load_test_paths(dataset_yaml):
    """
    Charge les chemins vers les images et labels de test.
    
    Lit le fichier dataset.yaml qui definit la structure du dataset.
    Convention YOLO: les labels sont dans un dossier parallele aux images.
    
    Retourne:
        tuple: (dossier_images, dossier_labels)
    """
    data = yaml.safe_load(dataset_yaml.read_text())
    
    # Chemin de base du dataset
    preferred_base = Path(data.get("path", dataset_yaml.parent))
    test_rel = Path(data.get("test", "images/test"))

    # Essayer plusieurs emplacements possibles
    candidates = [
        (preferred_base / test_rel).resolve(),
        (dataset_yaml.parent / test_rel).resolve(),
    ]

    images_dir = next((p for p in candidates if p.exists()), None)
    if images_dir is None:
        raise FileNotFoundError(
            f"Images test introuvables. Chemins essayés: {[str(p) for p in candidates]}"
        )

    # Convention YOLO: les labels sont dans un dossier parallele
    # images/test -> labels/test
    labels_dir = images_dir.parents[1] / "labels" / images_dir.name
    return images_dir, labels_dir


def list_images(images_dir):
    """
    Liste toutes les images d'un dossier.
    Extensions supportees: jpg, jpeg, png, bmp
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted([p for p in images_dir.iterdir() if p.suffix.lower() in exts])


def tp_fp_fn_tn_from_cm(cm):
    """
    Extrait TP/FP/FN/TN de la matrice de confusion pour chaque classe.
    
    Definitions:
        TP (True Positive): prediction correcte de la classe
        FP (False Positive): prediction incorrecte (on predit la classe mais ce n'est pas elle)
        FN (False Negative): on a manque la classe (c'etait elle mais on a predit autre chose)
        TN (True Negative): on a correctement rejete la classe
    
    Parametres:
        cm: matrice NxN (lignes = verite, colonnes = predictions)
    
    Retourne:
        dict: {classe_id: {'TP': x, 'FP': y, 'FN': z, 'TN': w}, ...}
    """
    n = cm.shape[0]
    total = cm.sum()
    out = {}
    for k in range(n):
        tp = cm[k, k]                    # Diagonale: bien classifie
        fp = cm[:, k].sum() - tp         # Colonne k sans diagonale
        fn = cm[k, :].sum() - tp         # Ligne k sans diagonale
        tn = total - tp - fp - fn        # Tout le reste
        out[k] = {"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}
    return out


def save_summary_png(cm_yolo, cm_cnn, metrics, outfile=Path("comparison_summary.png")):
    """
    Genere une image recapitulative avec les matrices de confusion et metriques.
    
    Organisation de l'image:
        - Haut gauche: matrice de confusion YOLO
        - Haut droit: matrice de confusion CNN
        - Bas gauche: metriques numeriques (accuracy, vitesse, IoU)
        - Bas droit: references aux fichiers de courbes
    """
    if plt is None:
        print("[AVERTISSEMENT] matplotlib non disponible, PNG non genere.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

    # Fonction interne pour dessiner une matrice de confusion
    def plot_cm(ax, cm, title):
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title)
        ax.set_xlabel("Prediction")
        ax.set_ylabel("Verite terrain")
        # Afficher les valeurs dans chaque cellule
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")
        return im

    im_y = plot_cm(axes[0, 0], cm_yolo, "YOLO Confusion (0 none, 1 cube, 2 cyl, 3 both)")
    im_c = plot_cm(axes[0, 1], cm_cnn, "CNN Confusion (0 none, 1 cube, 2 cyl, 3 both)")
    fig.colorbar(im_y, ax=[axes[0, 0], axes[0, 1]], shrink=0.6)

    axes[1, 0].axis("off")
    text_lines = [
        "YOLO",
        f" Acc: {metrics['acc_yolo']*100:.2f}%",
        f" Params: {metrics['yolo_total']:,} (trainable {metrics['yolo_trainable']:,})".replace(',', ' '),
        f" Speed: {metrics['ms_yolo']:.2f} ms/img | {metrics['fps_yolo']:.1f} FPS",
        f" IoU cube: {metrics['iou_yolo_cube']:.3f} | cyl: {metrics['iou_yolo_cyl']:.3f}",
        "",
        "CNN",
        f" Acc: {metrics['acc_cnn']*100:.2f}%",
        f" Params: {metrics['cnn_total']:,} (trainable {metrics['cnn_trainable']:,})".replace(',', ' '),
        f" Speed: {metrics['ms_cnn']:.2f} ms/img | {metrics['fps_cnn']:.1f} FPS",
        f" IoU cube: {metrics['iou_cnn_cube']:.3f} | cylindre: {metrics['iou_cnn_cyl']:.3f}",
    ]
    axes[1, 0].text(0.02, 0.95, "\n".join(text_lines), va="top", ha="left", fontsize=11,
                     fontfamily='monospace')

    # References aux fichiers de courbes
    axes[1, 1].axis("off")
    refs_text = (
        "Fichiers de courbes:\n"
        f"  YOLO results.csv : {metrics['yolo_results_csv']}\n"
        f"  YOLO results.png : {metrics['yolo_results_png']}\n"
        f"  CNN training_logs.csv : {metrics['cnn_history']}"
    )
    axes[1, 1].text(0.02, 0.95, refs_text, va="top", ha="left", fontsize=11)

    # Sauvegarde du fichier
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    print(f"[INFO] PNG recapitulatif genere: {outfile}")


# =============================================================================
# ARCHITECTURE CNN
# =============================================================================

class CNNInference(nn.Module):
    """
    Architecture du CNN personnalise pour l'inference.
    
    Structure:
        - 5 blocs convolutionnels (extraction des caracteristiques)
        - Chaque bloc: Conv2D -> BatchNorm -> ReLU -> MaxPool
        - 2 tetes de sortie:
            * fc_presence: 2 logits (probabilite cube, probabilite cylindre)
            * fc_bboxes: 8 valeurs (2 boites de 4 coordonnees)
    
    Cette architecture est IDENTIQUE a celle definie dans CNN.py.
    On la duplique ici pour permettre le chargement des poids.
    """

    def __init__(self):
        super().__init__()
        
        # Bloc 1: 3 canaux (RGB) -> 32 filtres
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2)  # 224 -> 112

        # Bloc 2: 32 -> 64 filtres
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)  # 112 -> 56

        # Bloc 3: 64 -> 128 filtres
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2)  # 56 -> 28

        # Bloc 4: 128 -> 256 filtres
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2)  # 28 -> 14

        # Bloc 5: 256 -> 256 filtres
        self.conv5 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.pool5 = nn.MaxPool2d(2)  # 14 -> 7

        # Taille apres aplatissement: 256 canaux x 7 x 7 pixels = 12544
        flatten_size = 256 * 7 * 7

        # Tete de classification (presence des objets)
        # Entree: 12544 -> Sortie: 2 logits (cube, cylindre)
        self.fc_presence = nn.Sequential(
            nn.Linear(flatten_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),  # Regularisation
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 2),  # 2 sorties: proba cube, proba cylindre
        )

        # Tete de localisation (boites englobantes)
        # Entree: 12544 -> Sortie: 8 valeurs (2 boites x 4 coordonnees)
        self.fc_bboxes = nn.Sequential(
            nn.Linear(flatten_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 8),  # 8 sorties: x,y,w,h pour cube + cylindre
        )

    def forward(self, x):
        """
        Passage avant du reseau.
        
        Entree: image RGB (batch, 3, 224, 224)
        Sortie: (logits_presence, bboxes)
            - logits_presence: (batch, 2) - scores bruts pour cube/cylindre
            - bboxes: (batch, 2, 4) - coordonnees normalisees [0-1]
        """
        # Blocs convolutionnels
        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool3(torch.relu(self.bn3(self.conv3(x))))
        x = self.pool4(torch.relu(self.bn4(self.conv4(x))))
        x = self.pool5(torch.relu(self.bn5(self.conv5(x))))

        # Aplatissement pour les couches fully-connected
        x = x.view(x.size(0), -1)

        # Deux sorties independantes
        presence_logits = self.fc_presence(x)
        bboxes_flat = torch.sigmoid(self.fc_bboxes(x))  # Normaliser entre 0 et 1
        bboxes = bboxes_flat.view(-1, 2, 4)  # Reshape: (batch, 2 objets, 4 coords)
        
        return presence_logits, bboxes


def load_cnn(checkpoint_path, device):
    """
    Charge le modele CNN depuis un fichier checkpoint.
    
    Le checkpoint contient:
        - model_state_dict: les poids du reseau
        - val_iou: meilleur IoU atteint pendant l'entrainement
    
    Retourne:
        tuple: (modele, informations)
    """
    raw = torch.load(checkpoint_path, map_location=device)
    
    # Extraction des poids (format peut varier)
    if isinstance(raw, dict) and "model_state_dict" in raw:
        state = raw["model_state_dict"]
    else:
        state = raw

    # Creation et chargement du modele
    model = CNNInference().to(device)
    model.load_state_dict(state, strict=False)
    model.eval()  # Mode evaluation (desactive dropout)

    # Comptage des parametres
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    info = {
        'cls_dim': 2,        # Nombre de classes de presence
        'bbox_dim': 8,       # Nombre de valeurs bbox
        'flatten_hw': 7,     # Taille spatiale apres convolutions
        'total': total,
        'trainable': trainable
    }
    
    return model, info


def cnn_transform_64():
    """
    Transformations appliquees aux images avant le CNN.
    
    Identique a l'entrainement:
        1. Redimensionner a 224x224 pixels
        2. Convertir en tenseur (valeurs 0-1)
        3. Normaliser avec moyenne=0.5 et ecart-type=0.5
    """
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])


def cnn_logits_to_4class(cls_logits, bbox_pred, thresh=0.5):
    """
    Convertit les 2 logits de presence en classe image (0-3).
    
    Le CNN sort 2 logits independants:
        - logit[0]: score pour "cube present"
        - logit[1]: score pour "cylindre present"
    
    On applique sigmoid pour obtenir des probabilites,
    puis un seuil pour decider si l'objet est present.
    
    Classes resultantes:
        0 = aucun objet detecte
        1 = cube uniquement
        2 = cylindre uniquement
        3 = cube ET cylindre
    
    Parametres:
        cls_logits: tensor de shape (1, 2) ou (2,)
        bbox_pred: non utilise ici (garde pour compatibilite)
        thresh: seuil de decision (defaut 0.5)
    
    Retourne:
        int: classe de l'image (0, 1, 2 ou 3)
    """
    logits = cls_logits.squeeze()

    # Cas special: si le CNN sort deja 4 logits
    if logits.numel() == 4:
        return int(torch.argmax(logits).item())

    # Cas normal: 2 logits de presence
    if logits.numel() == 2:
        probs = torch.sigmoid(logits)
        has_cube = probs[0].item() > thresh
        has_cyl = probs[1].item() > thresh
        return derive_image_class(has_cube, has_cyl)

    # Fallback de securite
    return 0


# =============================================================================
# FONCTION PRINCIPALE
# =============================================================================

def main():
    """
    Point d'entree principal du script de comparaison.
    
    Etapes:
        1. Charger les deux modeles (YOLO et CNN)
        2. Parcourir toutes les images de test
        3. Pour chaque image: predire, comparer avec verite terrain
        4. Calculer les metriques globales
        5. Generer les sorties (CSV, PNG)
    """
    
    # Initialisation W&B (optionnel)
    wandb = None
    run = None
    if USE_WANDB:
        try:
            import wandb as _wandb
            wandb = _wandb
            run = wandb.init(project=WANDB_PROJECT, name=WANDB_RUN_NAME, config={
                "yolo_weights": str(YOLO_WEIGHTS),
                "cnn_ckpt": str(CNN_CKPT),
                "dataset_yaml": str(DATASET_YAML),
            })
        except Exception as e:
            print(f"[WARN] W&B non dispo ({e}). On continue sans logging.")
            wandb = None
            run = None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    images_dir, labels_dir = load_test_paths(DATASET_YAML)
    images = list_images(images_dir)
    print(f"[INFO] {len(images)} images test détectées.")
    if not labels_dir.exists():
        print(f"[WARN] Dossier labels test introuvable: {labels_dir} (IoU ignoré)")

    # Load YOLO
    yolo = YOLO(str(YOLO_WEIGHTS))
    yolo_torch = yolo.model
    yolo_total = sum(p.numel() for p in yolo_torch.parameters())
    yolo_trainable = sum(p.numel() for p in yolo_torch.parameters() if p.requires_grad)
    print(f"[YOLO] Paramètres totaux: {yolo_total:,} | Entrainables: {yolo_trainable:,}".replace(",", " "))

    # Load CNN
    cnn, cnn_info = load_cnn(CNN_CKPT, device)
    tfm = cnn_transform_64()
    print(f"[CNN] Paramètres totaux: {cnn_info['total']:,} | Entrainables: {cnn_info['trainable']:,}".replace(",", " "))
    print(f"[CNN] cls_dim={cnn_info['cls_dim']} bbox_dim={cnn_info['bbox_dim']} flatten_hw={cnn_info['flatten_hw']}")

    # Warmup
    print("[INFO] Warmup (1 image YOLO + CNN)...")
    _ = yolo.predict(str(images[0]), conf=0.25, iou=0.45, verbose=False)[0]
    with torch.no_grad():
        _ = cnn(tfm(Image.open(images[0]).convert("RGB")).unsqueeze(0).to(device))

    y_true, y_pred_yolo, y_pred_cnn = [], [], []
    yolo_times, cnn_times = [], []
    ious_yolo = defaultdict(list)
    ious_cnn = defaultdict(list)

    for img_path in images:
        label_path = labels_dir / f"{img_path.stem}.txt"
        gt = read_yolo_labels(label_path)

        with Image.open(img_path) as im:
            im = im.convert("RGB")
            w, h = im.size

            # GT image-level
            has_cube = any(c == CUBE_ID for c, _ in gt)
            has_cyl = any(c == CYL_ID for c, _ in gt)
            y_true.append(derive_image_class(has_cube, has_cyl))

            # GT boxes xyxy
            gt_xyxy = [(c, yolo_to_xyxy(b, w, h)) for c, b in gt]

            # ---- YOLO predict
            t0 = time.perf_counter()
            r = yolo.predict(str(img_path), conf=0.25, iou=0.45, verbose=False)[0]
            t1 = time.perf_counter()
            yolo_times.append(t1 - t0)

            if r.boxes is None or len(r.boxes) == 0:
                cls_ids = np.array([], dtype=int)
                boxes_xyxy = np.empty((0, 4), dtype=float)
            else:
                cls_ids = r.boxes.cls.cpu().numpy().astype(int)
                boxes_xyxy = r.boxes.xyxy.cpu().numpy()

            pred_cube = bool((cls_ids == CUBE_ID).any())
            pred_cyl = bool((cls_ids == CYL_ID).any())
            y_pred_yolo.append(derive_image_class(pred_cube, pred_cyl))

            # Organiser les predictions YOLO par classe
            pred_by_class = defaultdict(list)
            for b, c in zip(boxes_xyxy, cls_ids):
                pred_by_class[int(c)].append(tuple(map(float, b)))

            # -----------------------------------------------------------
            # Calcul IoU YOLO (CORRIGE: uniquement sur les True Positives)
            # Coherent avec la methode de evaluate.py
            # On ne calcule l'IoU que si:
            #   1. Il y a un objet GT de cette classe
            #   2. Il y a une detection de la meme classe
            #   3. L'intersection est non nulle
            # -----------------------------------------------------------
            if labels_dir.exists():
                for c, gt_box in gt_xyxy:
                    candidates = pred_by_class.get(c, [])
                    # Seulement si une detection existe pour cette classe
                    if candidates:
                        best_iou = max(iou(gt_box, pb) for pb in candidates)
                        # Seulement si vraie intersection (True Positive)
                        if best_iou > 0:
                            ious_yolo[c].append(best_iou)
                    # Si pas de detection (FN), on N'AJOUTE PAS 0.0
                    # C'est la difference cle avec l'ancienne version

            # ---- Prediction CNN ----
            x = tfm(im).unsqueeze(0).to(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                cls_logits, bbox_pred = cnn(x)
            t1 = time.perf_counter()
            cnn_times.append(t1 - t0)

            # Conversion des 2 logits de presence en classe image (0-3)
            pred_class = cnn_logits_to_4class(cls_logits, bbox_pred, thresh=CNN_THRESHOLD)
            y_pred_cnn.append(pred_class)

            # -----------------------------------------------------------
            # Calcul IoU CNN (CORRIGE: comparaison en coordonnees normalisees)
            # 
            # IMPORTANT: Le CNN sort des boites normalisees [0-1] via sigmoid.
            # Les labels YOLO sont aussi en coordonnees normalisees [0-1].
            # On compare donc DIRECTEMENT en normalise, sans conversion pixels.
            # Cela evite les erreurs dues aux redimensionnements 224x224.
            # -----------------------------------------------------------
            if labels_dir.exists():
                bbox_np = bbox_pred.squeeze(0).detach().cpu().numpy()  # Shape: (2, 4)
                
                # Boites CNN en format normalise [0-1] (x_center, y_center, w, h)
                # Pas de conversion en pixels car on compare en normalise
                pred_norm = {}
                if bbox_np.shape == (2, 4):
                    pred_norm[CUBE_ID] = bbox_np[0]  # (x, y, w, h) normalise
                    pred_norm[CYL_ID] = bbox_np[1]
                elif bbox_np.size >= 4:
                    single_box = bbox_np.reshape(-1)[0:4]
                    if pred_class in (1, 3):
                        pred_norm[CUBE_ID] = single_box
                    if pred_class in (2, 3):
                        pred_norm[CYL_ID] = single_box

                # Probabilites de presence pour determiner les TP
                probs = torch.sigmoid(cls_logits).squeeze()
                pred_cube_cnn = probs[0].item() > CNN_THRESHOLD
                pred_cyl_cnn = probs[1].item() > CNN_THRESHOLD

                # Comparer en coordonnees normalisees (pas en pixels)
                for c, gt_xywh in gt:  # gt contient (classe, [x,y,w,h] normalise)
                    pb = pred_norm.get(c, None)
                    
                    # Verifier si c'est un True Positive
                    is_tp = False
                    if c == CUBE_ID and pred_cube_cnn and pb is not None:
                        is_tp = True
                    elif c == CYL_ID and pred_cyl_cnn and pb is not None:
                        is_tp = True
                    
                    # Ajouter IoU seulement pour les TP
                    # Utiliser compute_iou_xywh pour comparer en format YOLO
                    if is_tp:
                        # Convertir xywh -> xyxy pour calcul IoU (en normalise)
                        def xywh_to_xyxy_norm(box):
                            x, y, bw, bh = box
                            return (x - bw/2, y - bh/2, x + bw/2, y + bh/2)
                        
                        gt_xyxy_norm = xywh_to_xyxy_norm(gt_xywh)
                        pred_xyxy_norm = xywh_to_xyxy_norm(pb)
                        computed_iou = iou(gt_xyxy_norm, pred_xyxy_norm)
                        if computed_iou > 0:
                            ious_cnn[c].append(computed_iou)

    # =================================================================
    # CALCUL DES METRIQUES GLOBALES
    # =================================================================
    
    # Conversion en tenseurs pour Ignite
    y_true_t = torch.tensor(y_true, dtype=torch.long)
    y_pred_yolo_t = torch.tensor(y_pred_yolo, dtype=torch.long)
    y_pred_cnn_t = torch.tensor(y_pred_cnn, dtype=torch.long)

    # Matrices de confusion avec Ignite (methode standard)
    cm_metric = ConfusionMatrix(num_classes=4)

    cm_metric.reset()
    cm_metric.update((labels_to_onehot(y_pred_yolo_t, 4), y_true_t))
    cm_yolo = cm_metric.compute().cpu().numpy().astype(int)

    cm_metric.reset()
    cm_metric.update((labels_to_onehot(y_pred_cnn_t, 4), y_true_t))
    cm_cnn = cm_metric.compute().cpu().numpy().astype(int)

    # Accuracy globale (proportion d'images bien classifiees)
    acc_yolo = float((y_pred_yolo_t == y_true_t).float().mean().item())
    acc_cnn = float((y_pred_cnn_t == y_true_t).float().mean().item())

    # TP/FP/FN/TN par classe
    tp_fp_fn_tn_yolo = tp_fp_fn_tn_from_cm(cm_yolo)
    tp_fp_fn_tn_cnn = tp_fp_fn_tn_from_cm(cm_cnn)

    # Utilise la fonction importee depuis metrics_common.py
    def mean_iou(vals):
        return mean_iou_tp_only(vals)


    print("\n===== Image-level success rate (accuracy) =====")
    print(f"YOLO Accuracy : {acc_yolo*100:.2f}%")
    print(f"CNN  Accuracy : {acc_cnn*100:.2f}%")

    print("\n[YOLO] Confusion matrix (0 none, 1 cube, 2 cyl, 3 both) [Ignite]")
    print(cm_yolo)
    print("[YOLO] TP/FP/FN/TN par classe:", tp_fp_fn_tn_yolo)

    print("\n[CNN] Confusion matrix (0 none, 1 cube, 2 cyl, 3 both) [Ignite]")
    print(cm_cnn)
    print("[CNN] TP/FP/FN/TN par classe:", tp_fp_fn_tn_cnn)

    print("\n===== IoU moyen =====")
    print(f"YOLO IoU Cube: {mean_iou(ious_yolo[CUBE_ID]):.3f} | Cyl: {mean_iou(ious_yolo[CYL_ID]):.3f}")
    print(f"CNN  IoU Cube: {mean_iou(ious_cnn[CUBE_ID]):.3f} | Cyl: {mean_iou(ious_cnn[CYL_ID]):.3f}")

    ms_yolo = float(np.mean(yolo_times) * 1000)
    ms_cnn = float(np.mean(cnn_times) * 1000)
    fps_yolo = 1000.0 / ms_yolo if ms_yolo > 0 else 0.0
    fps_cnn = 1000.0 / ms_cnn if ms_cnn > 0 else 0.0

    print("\n===== Vitesse d'inférence =====")
    print(f"YOLO: {ms_yolo:.2f} ms/img | {fps_yolo:.1f} FPS")
    print(f"CNN : {ms_cnn:.2f} ms/img | {fps_cnn:.1f} FPS")

    metrics_for_png = {
        "acc_yolo": acc_yolo,
        "acc_cnn": acc_cnn,
        "yolo_total": yolo_total,
        "yolo_trainable": yolo_trainable,
        "cnn_total": cnn_info["total"],
        "cnn_trainable": cnn_info["trainable"],
        "ms_yolo": ms_yolo,
        "ms_cnn": ms_cnn,
        "fps_yolo": fps_yolo,
        "fps_cnn": fps_cnn,
        "iou_yolo_cube": mean_iou(ious_yolo[CUBE_ID]),
        "iou_yolo_cyl": mean_iou(ious_yolo[CYL_ID]),
        "iou_cnn_cube": mean_iou(ious_cnn[CUBE_ID]),
        "iou_cnn_cyl": mean_iou(ious_cnn[CYL_ID]),
        "yolo_results_csv": YOLO_RUN_DIR / "results.csv",
        "yolo_results_png": YOLO_RUN_DIR / "results.png",
        "cnn_history": Path("checkpoints/training_logs.csv"),
    }

    save_summary_png(cm_yolo, cm_cnn, metrics_for_png, outfile=Path("comparison_summary.png"))

    # Write summary CSV
    OUT_CSV.write_text(
        "model,total_params,trainable_params,ms_per_image,fps,accuracy,iou_cube,iou_cyl\n"
        f"yolo,{yolo_total},{yolo_trainable},{ms_yolo:.4f},{fps_yolo:.2f},{acc_yolo:.6f},{mean_iou(ious_yolo[CUBE_ID]):.6f},{mean_iou(ious_yolo[CYL_ID]):.6f}\n"
        f"cnn,{cnn_info['total']},{cnn_info['trainable']},{ms_cnn:.4f},{fps_cnn:.2f},{acc_cnn:.6f},{mean_iou(ious_cnn[CUBE_ID]):.6f},{mean_iou(ious_cnn[CYL_ID]):.6f}\n"
    )
    print(f"[INFO] Récap sauvegardé dans {OUT_CSV}")

    # Training curves pointers
    print("\n===== Courbes =====")
    print(f"YOLO results.csv : {YOLO_RUN_DIR / 'results.csv'} ({'OK' if (YOLO_RUN_DIR/'results.csv').exists() else 'absent'})")
    print(f"YOLO results.png : {YOLO_RUN_DIR / 'results.png'} ({'OK' if (YOLO_RUN_DIR/'results.png').exists() else 'absent'})")
    cnn_logs = Path("checkpoints/training_logs.csv")
    print(f"CNN training_logs.csv : {cnn_logs} ({'OK' if cnn_logs.exists() else 'absent'})")

    # W&B logging (optionnel)
    if wandb and run:
        wandb.log({
            "yolo/params_total": yolo_total,
            "cnn/params_total": cnn_info["total"],
            "yolo/accuracy": acc_yolo,
            "cnn/accuracy": acc_cnn,
            "yolo/ms_per_img": ms_yolo,
            "cnn/ms_per_img": ms_cnn,
            "yolo/iou_cube": mean_iou(ious_yolo[CUBE_ID]),
            "yolo/iou_cyl": mean_iou(ious_yolo[CYL_ID]),
            "cnn/iou_cube": mean_iou(ious_cnn[CUBE_ID]),
            "cnn/iou_cyl": mean_iou(ious_cnn[CYL_ID]),
        })
        run.finish()


if __name__ == "__main__":
    main()
