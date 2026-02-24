from pathlib import Path
import numpy as np
import cv2 as cv
import pyrealsense2 as rs
from ultralytics import YOLO

YOLO_WEIGHTS = Path(__file__).resolve().parent.parent / "learning_model/yolo/runs/detect/yolo11n_local/weights/best.pt"


# ArUco / Extrinsèques

# Choisit le type de dictionnaire ArUco (forme des marqueurs)
ARUCO_DICT = cv.aruco.DICT_6X6_250
# Taille réelle du marqueur en mètres (ici 2.3 cm)
MARKER_SIZE_M = 0.023
# Longueur des axes dessinés à l’écran (juste pour visualiser)
AXIS_LEN_M = 0.03

# Un seul repère monde id=23
WORLD_MARKER_ID = 23


# YOLO params

# Seuil de confiance minimum pour garder une détection YOLO
CONF = 0.4
# Seuil IoU pour filtrer les boîtes qui se chevauchent trop
IOU = 0.45
CLASS_NAMES = {0: "cube", 1: "cylindre"}


#  fonction qui crée les points 3D des coins du marqueur (dans son propre repère)
def marker_object_points_centered(marker_size_m: float) -> np.ndarray:
    """
    Points 3D des coins du marqueur dans SON repère (Z=0), origine au centre.
    Ordre attendu par ArUco: TL, TR, BR, BL.
    """
    # Copie la taille du marqueur dans une variable courte
    s = marker_size_m
    h = s / 2.0
    # Retourne un tableau numpy avec les 4 coins en 3D (Z=0 car c’est plat)
    return np.array(
        [
            # Coin haut-gauche (Top-Left)
            [-h,  h, 0.0],  # TL
            # Coin haut-droit (Top-Right)
            [ h,  h, 0.0],  # TR
            # Coin bas-droit (Bottom-Right)
            [ h, -h, 0.0],  # BR
            # Coin bas-gauche (Bottom-Left)
            [-h, -h, 0.0],  # BL
        ],
        dtype=np.float64
    )


#fonction qui transforme (u,v,z) en point 3D dans le repère caméra (x,y,z)
def deproject_to_camera(rs_intr, u: int, v: int, depth_m: float) -> np.ndarray:
    X, Y, Z = rs.rs2_deproject_pixel_to_point(rs_intr, [float(u), float(v)], float(depth_m))
    return np.array([X, Y, Z], dtype=np.float64).reshape(3, 1)

#  fonction qui convertit un point caméra en point monde grâce à R et t
def camera_to_world(Pc: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    solvePnP renvoie rvec/tvec tels que: Xcam = R*Xobj + t
    Donc: Xobj = R^T * (Xcam - t)
    """
    # T = transposé en gros .../R == R^-1 == R^T
    return R.T @ (Pc - t)


# fonction qui transforme un point 3D en texte lisible
def fmt_point(p: np.ndarray) -> str:
    return f"({p[0,0]:.3f}, {p[1,0]:.3f}, {p[2,0]:.3f}) m"

#fonction qui dessine un bloc de texte lisible (plusieurs lignes) sur l’image
def draw_text_block(img, x, y, lines, *, font=cv.FONT_HERSHEY_SIMPLEX, scale=0.5, thickness=1, line_offset=16):
    """Affiche chaque ligne en texte blanc, sans fond, empilée verticalement."""
    yy = y
    for line in lines:
        cv.putText(img, line, (x, yy), font, scale, (255, 255, 255), thickness, cv.LINE_AA)
        yy += line_offset


# fonction pour convertir les intrinsèques RealSense en format OpenCV (K et dist)
def rs_intrinsics_to_opencv(rs_intr: rs.intrinsics):
    """
     Convertit intrinsics RealSense -> (K, dist) OpenCV.
    """
    # Construit la matrice caméra K (fx, fy, cx, cy) au format OpenCV
    K = np.array(
        [
            # Première ligne : fx, 0, cx
            [rs_intr.fx, 0.0,      rs_intr.ppx],
            # Deuxième ligne : 0, fy, cy
            [0.0,      rs_intr.fy, rs_intr.ppy],
            # Troisième ligne : 0, 0, 1
            [0.0,      0.0,        1.0],
        ],
        dtype=np.float64
    )
    # Récupère les 5 coefficients de distorsion (k1, k2, p1, p2, k3) et les met en forme 1x5
    dist = np.array(rs_intr.coeffs[:5], dtype=np.float64).reshape(1, 5)
    return K, dist


def main():
    # Charge le modèle YOLO avec les poids best.pt
    model = YOLO(str(YOLO_WEIGHTS))
    # Crée les points 3D des coins du marqueur ArUco (dans son repère)
    obj_pts = marker_object_points_centered(MARKER_SIZE_M)

    # Crée un pipeline RealSense (on allume la caméra)
    pipeline = rs.pipeline()
    # Crée une configuration RealSense (quels flux on active)
    config = rs.config()
    # Active le flux couleur en 640x480 à 30 FPS
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    # Active le flux profondeur en 640x480 à 30 FPS
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    # Démarre la caméra avec cette config et récupère le profil (infos des flux)
    profile = pipeline.start(config)

    # transforme l’image depth pour qu’elle soit calée sur l’image couleur.
    align = rs.align(rs.stream.color)

    # Intrinsics RealSense (couleur) pour solvePnP + déprojection
    # Récupère le flux couleur sous forme de profil vidéo
    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    # Récupère les intrinsèques de la caméra couleur (fx, fy, cx, cy…)
    rs_intr = color_stream.get_intrinsics()
    # Convertit ces intrinsèques Realsens en intrinseque (K, dist) utilisables par OpenCV
    K, dist = rs_intrinsics_to_opencv(rs_intr)

    # ArUco detector
    # Récupère le dictionnaire ArUco choisi (6x6_250)
    aruco_dict = cv.aruco.getPredefinedDictionary(ARUCO_DICT)
    # Crée les paramètres de détection ArUco (réglages)
    aruco_params = cv.aruco.DetectorParameters()
    # Crée le détecteur ArUco avec dictionnaire + paramètres
    detector = cv.aruco.ArucoDetector(aruco_dict, aruco_params)

    print("[INFO] ESC pour quitter.")
    try:
        #on traite les images en continu
        while True:
            # Attend la prochaine paire d’images (couleur + profondeur)
            frames = pipeline.wait_for_frames()
            # Aligne la profondeur sur l’image couleur
            frames = align.process(frames)

            # Récupère l’image couleur
            color_frame = frames.get_color_frame()
            # Récupère l’image profondeur
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            # Convertit l’image couleur en tableau numpy (image utilisable par OpenCV/YOLO)
            frame = np.asanyarray(color_frame.get_data())

            # Détecte les marqueurs ArUco dans l’image (coins + ids)
            corners, ids, _rej = detector.detectMarkers(frame)
            # Initialise R et t à None (si on ne voit pas le marqueur, on n’a pas de repère monde)
            R = t = None

            # Si on a trouvé au moins un marqueur
            if ids is not None and len(ids) > 0:
                # Dessine les marqueurs détectés sur l’image (visuel)
                cv.aruco.drawDetectedMarkers(frame, corners, ids)

                # Transforme le tableau ids en liste simple
                ids_flat = ids.flatten().tolist()
                # Vérifie si le marqueur “monde” (id=23) est présent
                if WORLD_MARKER_ID in ids_flat:
                    # Récupère l’index du marqueur 23 dans la liste
                    pick = ids_flat.index(WORLD_MARKER_ID)
                    # Récupère les 4 coins (en pixels) du marqueur 23 et les met au bon format
                    img_pts = corners[pick].reshape(4, 2).astype(np.float64)

                    # Résout le problème PnP pour obtenir la pose du marqueur (rotation + translation)
                    ok, rvec, tvec = cv.solvePnP(
                        # Points 3D connus des coins du marqueur (dans le repère marqueur)
                        objectPoints=obj_pts,
                        # Points 2D (pixels) observés dans l’image
                        imagePoints=img_pts,
                        # Intrinsèques caméra OpenCV
                        cameraMatrix=K,
                        # Distorsion caméra
                        distCoeffs=dist,
                        # Méthode adaptée aux carrés
                        flags=cv.SOLVEPNP_IPPE_SQUARE
                    )
                    if ok:
                        # R : matrice de rotation 3×3 qui décrit l’orientation de l'objet par rapport au repère caméra.
                        # Convertit rvec (rotation compacte) en matrice 3x3 R
                        R, _ = cv.Rodrigues(rvec)
                        # Met la translation tvec en forme colonne 3x1
                        # t : vecteur de translation 3×1 qui décrit la position de l'objet par rapport au repère caméra.
                        t = tvec.reshape(3, 1)
                        # Dessine les axes du repère sur l’image (pour visualiser la pose)
                        cv.drawFrameAxes(frame, K, dist, rvec, tvec, AXIS_LEN_M)

            # Lance YOLO sur l’image pour détecter des objets (avec conf/iou choisis)
            results = model.predict(frame, conf=CONF, iou=IOU, verbose=False)
            # Récupère les boîtes de détection
            boxes = results[0].boxes

            # Si on a au moins une détection
            if boxes is not None and len(boxes) > 0:
                # Récupère les rectangles (x1,y1,x2,y2) sous forme numpy
                xyxy = boxes.xyxy.cpu().numpy()
                # Récupère les ids de classes (cube/cylindre) sous forme d’int
                cls_ids = boxes.cls.cpu().numpy().astype(int)
                # Récupère la confiance de chaque boîte
                confs = boxes.conf.cpu().numpy()

                # Parcourt toutes les détections en même temps (bbox, classe, confiance)
                for (x1, y1, x2, y2), cid, conf in zip(xyxy, cls_ids, confs):
                    # Convertit les coordonnées de boîte en entiers (pixels)
                    x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                    # Calcule le pixel u du centre de la boîte (horizontal)
                    u = int((x1 + x2) / 2)
                    # Calcule le pixel v du centre de la boîte (vertical)
                    v = int((y1 + y2) / 2)

                    # Lit la profondeur (distance en mètres) au pixel (u,v)
                    z = depth_frame.get_distance(u, v)
                    # Si la profondeur n’est pas valide, on ignore cette détection
                    if z <= 0:
                        continue

                    # Convertit (u,v,z) en point 3D Pc dans le repère caméra
                    Pc = deproject_to_camera(rs_intr, u, v, z)
                    # Convertit Pc en Pw (repère monde) seulement si on a R et t (Aruco visible)
                    Pw = camera_to_world(Pc, R, t) if (R is not None and t is not None) else None

                    # Dessine la boîte autour de l’objet détecté
                    cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Récupère le nom de classe lisible (cube/cylindre) à partir de l’id
                    label_cls = CLASS_NAMES.get(cid, str(cid))
                    # Crée le texte “classe (confiance)”
                    label = f"{label_cls} ({conf:.2f})"

                    #  Affichage coordonnées 3D
                    # Prépare les lignes de texte à afficher
                    lines = [
                        # Ligne 1 : classe + confiance
                        f"{label}",
                        # Ligne 2 : position 3D dans le repère caméra
                        f"Pc = {fmt_point(Pc)}",
                        # Ligne 3 : position 3D dans le repère monde, ou “n/a” si ArUco pas détecté
                        f"Pw = {fmt_point(Pw)}" if Pw is not None else "Pw = n/a (Aruco 23 non vu)",
                    ]

                    # position initiale: au-dessus de la bbox si possible
                    # Place le bloc texte à gauche de la boîte
                    text_x = x1
                    # Essaye de placer le texte juste au-dessus de la boîte
                    text_y = y1 - 6
                    # Si c’est trop haut (risque de sortir de l’image), on le met en dessous
                    if text_y < 60:
                        text_y = y1 + 60

                    # Dessine le bloc de texte (fond noir + texte blanc)
                    draw_text_block(frame, text_x, text_y, lines)
                    # Affiche 3 lignes de texte à partir de (x, y)

            # Affiche la fenêtre OpenCV avec l’image annotée
            cv.imshow("YOLO + Depth -> 3D cam & world", frame)
            # Attend 1 ms et quitte si on appuie sur ESC (27)
            if (cv.waitKey(1) & 0xFF) == 27:
                break

    finally:
        pipeline.stop()
        cv.destroyAllWindows()

if __name__ == "__main__":
    main()
