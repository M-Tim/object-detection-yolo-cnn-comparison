import cv2
import os


def extraire_frames_crop_redimensionner(video_path, output_dir, intervalle=10,
                                        target_size=224):
    """
    Extrait, crop au centre en carré, puis redimensionne.
    ÉVITE la déformation en découpant l'image.

    Args:
        video_path: chemin vers la vidéo
        output_dir: dossier de sortie
        intervalle: extraire 1 frame tous les N frames
        target_size: taille finale du carré (ex: 224 pour 224×224)
    """
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"❌ Erreur : impossible d'ouvrir {video_path}")
        return

    # Obtenir les dimensions originales
    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"📹 Résolution originale : {original_width}×{original_height}")
    print(f"📐 Nouvelle résolution : {target_size}×{target_size} (carré)")
    print(f"✂️  Méthode : Crop au centre (pas de déformation)")

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % intervalle == 0:
            # ÉTAPE 1 : Crop au centre pour obtenir un carré
            h, w = frame.shape[:2]
            size = min(h, w)  # Prendre la plus petite dimension

            # Calculer les coordonnées du crop au centre
            start_y = (h - size) // 2
            start_x = (w - size) // 2

            # Découper le carré au centre
            cropped = frame[start_y:start_y + size, start_x:start_x + size]

            # ÉTAPE 2 : Redimensionner le carré à la taille souhaitée
            resized = cv2.resize(cropped, (target_size, target_size))

            # Sauvegarder
            output_path = os.path.join(output_dir, f'frame_{saved_count:05d}.jpg')
            cv2.imwrite(output_path, resized)
            saved_count += 1

        frame_count += 1

    cap.release()

    print(f"✓ {saved_count} frames extraites, croppées et redimensionnées")


# Exemple : extraire 1 frame/seconde en 224×224 (format standard CNN)
extraire_frames_crop_redimensionner('output.mp4', 'frames/',
                                    intervalle=30, target_size=224)
