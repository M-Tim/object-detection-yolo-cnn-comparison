import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from torch.utils.data import random_split
import glob
import csv
from datetime import datetime 

# 1. Définir le Dataset pour Multi-Objets (Slots fixes : 0=Cube, 1=Cylindre)
class CustomDataset(Dataset):
    def __init__(self, img_dir, lbl_dir, transform=None, augment=False):
        self.img_dir = img_dir
        self.lbl_dir = lbl_dir
        self.transform = transform
        self.augment = augment
        #Je récupere toutes les images au format .jpg dans le dossier image
        self.image_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg"))) #Glob permet ici de récupérer une liste ordonnée de tous les fichiers image 

    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')

        filename = os.path.basename(img_path)
        label_filename = os.path.splitext(filename)[0]+ ".txt"
        label_path = os.path.join(self.lbl_dir, label_filename)
        
        # Slots fixes : [0] -> Cube, [1] -> Cylindre
        # [0,0] si pas de cube, [1,0] si cube, [0,1] si cylindre, [1,1] si les deux
        target_presence = torch.zeros(2, dtype=torch.float32)
        # créer un tableau de 2 ligne avec 4 colonne contenant leur coordonnée
        target_bboxes = torch.zeros((2, 4), dtype=torch.float32)

        #Pour ajouter dans une liste les coordonnées des objets
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    content = line.strip().split()
                    if len(content) >= 5:
                        cls_id = int(content[0]) # Récupere l'objet ( 0 ou 1) et le stock dans cls_id
                        coords = list(map(float, content[1:5])) # Récupere les coordonnée et le stock dans coords
                        
                        if 0 <= cls_id < 2: # Si l'objet est un cube ou un cylindre
                            target_presence[cls_id] = 1.0 # On met 1.0 dans le tableau presence 
                            target_bboxes[cls_id] = torch.tensor(coords, dtype=torch.float32) # On met les coordonnée dans le tableau bboxes

        # Augmentation : Flip Vertical (50% de chance)
        if self.augment and torch.rand(1).item() < 0.5:
            image = image.transpose(Image.FLIP_TOP_BOTTOM)
            # Inverser y_center : y_new = 1 - y_old
            for cls_id in range(2):
                if target_presence[cls_id] == 1.0:
                    target_bboxes[cls_id, 1] = 1.0 - target_bboxes[cls_id, 1]
        
        # Augmentation : Flip Horizontal (50% de chance)
        if self.augment and torch.rand(1).item() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            # Inverser x_center : x_new = 1 - x_old
            for cls_id in range(2):
                if target_presence[cls_id] == 1.0:
                    target_bboxes[cls_id, 0] = 1.0 - target_bboxes[cls_id, 0]

        if self.transform:
            image = self.transform(image)

        return image, target_presence, target_bboxes

# 3. Préparer les données
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), # modifier les couleurs aléatoirement
    transforms.ToTensor(), # Convertir l'image en tenseur pour PyTorch 
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(), 
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATA_ROOT = os.path.join(PROJECT_ROOT, "learning_model", "data_output") 

train_dataset = CustomDataset(
    img_dir=os.path.join(DATA_ROOT, "images", "train"),
    lbl_dir=os.path.join(DATA_ROOT, "labels", "train"), 
    transform=train_transform,
    augment=True
)
val_dataset = CustomDataset(
    img_dir=os.path.join(DATA_ROOT, "images", "val"),
    lbl_dir=os.path.join(DATA_ROOT, "labels", "val"),
    transform=val_transform,
    augment=False
)
test_dataset = CustomDataset(
    img_dir=os.path.join(DATA_ROOT, "images", "test"),
    lbl_dir=os.path.join(DATA_ROOT, "labels", "test"),
    transform=val_transform,
    augment=False
)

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
        
        # Init bbox centrée
        with torch.no_grad():
             self.fc_bboxes[6].bias.data = torch.tensor([0.0, 1.0, -1.5, -1.5, 0.0, 1.0, -1.5, -1.5])
        
    def forward(self, x):
        # Backbone avec BN + ReLU
        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool3(torch.relu(self.bn3(self.conv3(x))))
        x = self.pool4(torch.relu(self.bn4(self.conv4(x))))
        x = self.pool5(torch.relu(self.bn5(self.conv5(x))))
        
        x = x.view(x.size(0), -1) # flatten, garde le nombre d'images,supprime les dimensions spatiales
        
        # Heads
        presence_logits = self.fc_presence(x) # Recupere valeur pour presence
        
        bboxes_flat = torch.sigmoid(self.fc_bboxes(x)) # Recupere valeur pour bbox, transfrome en pourcentage 
        bboxes = bboxes_flat.view(-1, 2, 4) # sépare les bbox pour chaque objet (2 objets max) 4 coordonnée
        
        return presence_logits, bboxes

# Créer les DataLoaders
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

# Initialisation
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CNN().to(device)

# Loss functions
# Pour la présence : BCEWithLogitsLoss (Multi-label classification independent)
#Plus on est proche de la bonne réponse moins la loss est grande (entre 0 et 1)
criterion_presence = nn.BCEWithLogitsLoss()
# Pour la bbox : SmoothL1Loss

criterion_bbox = nn.SmoothL1Loss(reduction='none') # On va appliquer un masque manuellement
#coach adam qui permet de modifier les poids de chaque coordonnée indépendamment
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Pondération de la loss bbox 
LAMBDA_BOX = 30.0

CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, 'checkpoints')
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
best_val_iou = 0.0  # On sauvegarde le meilleur IoU

num_epochs = 300
patience_limit = 80  
patience_counter = 0
# Quand la loss ne diminue plus plus vraiment, alors on diminue 
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

# Fonction IoU pour l'évaluation
def calculate_batch_iou(pred_boxes, target_boxes, mask):
    """
    Calcule l'IoU moyen pour un batch.
    pred_boxes: [B, 2, 4] (cx, cy, w, h)
    target_boxes: [B, 2, 4]
    mask: [B, 2] (1 si objet présent)
    """
    # On calcule les coordonnées des coins des boîtes prédites et cibles 
    #
    pred_x1 = pred_boxes[..., 0] - pred_boxes[..., 2] / 2
    pred_y1 = pred_boxes[..., 1] - pred_boxes[..., 3] / 2
    pred_x2 = pred_boxes[..., 0] + pred_boxes[..., 2] / 2
    pred_y2 = pred_boxes[..., 1] + pred_boxes[..., 3] / 2

    target_x1 = target_boxes[..., 0] - target_boxes[..., 2] / 2
    target_y1 = target_boxes[..., 1] - target_boxes[..., 3] / 2
    target_x2 = target_boxes[..., 0] + target_boxes[..., 2] / 2
    target_y2 = target_boxes[..., 1] + target_boxes[..., 3] / 2

    #on cherche le rectangle commun
    #on prends le cote gauche , le plus à droite des deux boites
    #on prends le cote haut , le plus bas des deux boites
    #on prends le cote droit , le plus à gauche des deux boites
    #on prends le cote bas , le plus haut des deux boites
    inter_x1 = torch.max(pred_x1, target_x1)
    inter_y1 = torch.max(pred_y1, target_y1)
    inter_x2 = torch.min(pred_x2, target_x2)
    inter_y2 = torch.min(pred_y2, target_y2)
    #Tous les resultat négatif passe à 0, pour éviter de faire -3x-3=6 
    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)

    #Calcul la surface de ma prédiction
    pred_area = pred_boxes[..., 2] * pred_boxes[..., 3]
    #calcul la surface de ma cible 
    target_area = target_boxes[..., 2] * target_boxes[..., 3]
    #calcul la surface de l'union des deux boites
    union_area = pred_area + target_area - inter_area + 1e-6

    #Score de l'iou ( ex : 0.5 = 50% de l'union est bien prédit)
    iou = inter_area / union_area
    # pour verifier si une fome est bien présente, sinon on met à 0 mask 
    valid_iou = iou * mask 
    
    return valid_iou.sum(), mask.sum()

# Créer le fichier CSV pour les logs
CSV_LOG_PATH = os.path.join(CHECKPOINT_DIR, 'training_logs.csv')
with open(CSV_LOG_PATH, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['epoch', 'train_loss', 'val_loss', 'val_acc', 'val_iou', 'best_iou', 'timestamp'])
print(f"📁 Logs sauvegardés dans: {CSV_LOG_PATH}")

print(" Démarrage entraînement Multi-Objets (Cube + Cylindre)...")

for epoch in range(num_epochs):
    # --- TRAIN ---
    #on commennce l'entrainement 
    model.train()
    train_loss = 0.0
    
    for images, target_presence, target_bboxes in train_loader:
        #GPU
        images = images.to(device)
        target_presence = target_presence.to(device)
        target_bboxes = target_bboxes.to(device)

        #On envoie à l'ia de calculer la présence et la position des objets
        pred_presence_logits, pred_bboxes = model(images)

        #On compare sa reponse de la présence avec le resultat
        loss_pres = criterion_presence(pred_presence_logits, target_presence)
        
        # Masque : on ne calcule la loss bbox que pour les objets présents
        mask = target_presence.unsqueeze(-1)  # [B, 2, 1]
        loss_box_raw = criterion_bbox(pred_bboxes, target_bboxes)  # [B, 2, 4] contient toute les erreurs de position et de taille
        loss_box_sum = (loss_box_raw * mask).sum() # on multiplie par le masque pour esquiver les objets non présents
        # IMPORTANT: on divise par (nb_objets * 4 coordonnées) pour avoir une moyenne correcte
        loss_box = loss_box_sum / (mask.sum() * 4.0 + 1e-6)
        
        loss = loss_pres + LAMBDA_BOX * loss_box # Pour indiquer à notre ia que la position est plus important que la présence 
        
        optimizer.zero_grad() # on effance le tableau 
        loss.backward() # on remonte tout le réseau à l'envers , et il calcule pour chaque neurone pour voir comment il peut s'améliorer 
        optimizer.step() # on applique les modification ( on modifie légerement les poids pour plus faire les même erreurs)
        train_loss += loss.item()# on ajoute la loss à notre tableau 
        
    # --- VAL ---
    model.eval() # on se met en mode evaluation( on retourne pas les images,on arrête le drop out...)
    #on intiliasie tout à 0
    val_loss = 0.0
    correct_presence = 0
    total_samples = 0
    total_iou = 0.0
    total_objects = 0.0
    
    with torch.no_grad():
        for images, target_presence, target_bboxes in val_loader:
            #GPU
            images = images.to(device)
            target_presence = target_presence.to(device)
            target_bboxes = target_bboxes.to(device)

            #On envoie à l'ia de calculer la présence et la position des objets
            pred_logits, pred_bboxes = model(images)
        
            #On compare sa reponse de la présence avec le resultat
            loss_pres = criterion_presence(pred_logits, target_presence)
            # Même calcul que train pour que les courbes soient comparables
            mask = target_presence.unsqueeze(-1)
            loss_box_raw = criterion_bbox(pred_bboxes, target_bboxes) # contient toute les erreurs de position et de taille
            loss_box = (loss_box_raw * mask).sum() / (mask.sum() * 4.0 + 1e-6)  # on multiplie par le masque pour esquiver les objets non présents
            
            val_loss += (loss_pres + LAMBDA_BOX * loss_box).item() # on ajoute la loss à notre tableau 
            
            pred_probs = torch.sigmoid(pred_logits) # on traduit en pourcentage 
            pred_binary = (pred_probs > 0.5).float()
            correct_presence += (pred_binary == target_presence).all(dim=1).sum().item() # on vérifie si la prédiction est correcte
            total_samples += images.size(0) # on ajoute le nombre d'images qui passe dans le calcul
            
            # on calcule le recouvrement des boites
            batch_iou_sum, batch_obj_count = calculate_batch_iou(pred_bboxes, target_bboxes, target_presence)
            #calcul de la moyenne du recouvrement
            total_iou += batch_iou_sum.item()
            total_objects += batch_obj_count.item()
            
    train_loss /= len(train_loader) # on divise par le nombre de batch
    val_loss /= len(val_loader) # on divise par le nombre de batch 
    val_acc = 100 * correct_presence / total_samples # on multiplie par 100 pour avoir un pourcentage
    val_mean_iou = total_iou / (total_objects + 1e-6) # on divise par le nombre d'objets pour avoir la moyenne
    
    print(f"Epoch [{epoch+1}/{num_epochs}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1f}% | Val IoU: {val_mean_iou:.3f}")
    
    # Sauvegarder dans le CSV
    with open(CSV_LOG_PATH, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([epoch+1, f"{train_loss:.4f}", f"{val_loss:.4f}", f"{val_acc:.1f}", f"{val_mean_iou:.4f}", f"{best_val_iou:.4f}", datetime.now().strftime('%H:%M:%S')])
    
    scheduler.step(val_loss)
    
    # Sauvegarde basée sur le MEILLEUR IoU (pas la loss)
    if val_mean_iou > best_val_iou:
        best_val_iou = val_mean_iou
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_iou': val_mean_iou,
        }, os.path.join(CHECKPOINT_DIR, 'best_model.pth'))
        print(f"  ✓ Meilleur modèle sauvegardé! (IoU: {val_mean_iou:.3f})")
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience_limit:
            print(f"Arrêt (Patience atteinte). Meilleur IoU: {best_val_iou:.3f}")
            break

print("Entraînement terminé!")