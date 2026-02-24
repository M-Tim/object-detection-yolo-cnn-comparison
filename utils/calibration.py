"""
calibration.py
==============
Calibrage de la camera pour corriger les distorsions optiques.

Objectif:
    Calculer les parametres internes de la camera (matrice intrinseque
    et coefficients de distorsion) a partir d'images d'un damier.
    Ces parametres sont necessaires pour la vision 3D.

Methode:
    1. Prendre plusieurs photos d'un damier sous differents angles
    2. OpenCV detecte automatiquement les coins du damier
    3. L'algorithme calcule les parametres optiques de la camera

Termes importants:
    - Matrice intrinseque: contient la focale (champ de vision) et le
      centre optique (ou l'axe de la camera croise le capteur)
    - Coefficients de distorsion: corrigent les deformations de la lentille
      (effet oeil de poisson, bords etires, etc.)

Sortie:
    - calib_output/intrinsics.npz : fichier contenant tous les parametres
    - calib_output/undistorted.png : exemple d'image corrigee
"""

import numpy as np
import cv2 as cv
import glob
import os


# =============================================================================
# CONFIGURATION DU DAMIER
# =============================================================================

# Nombre de coins interieurs du damier (pas le nombre de cases)
# Un damier 10x7 cases a 9x6 coins interieurs
CHESSBOARD_SIZE = (9, 6)

# Taille d'une case du damier en millimetres
# Doit correspondre au damier imprime
SQUARE_SIZE = 24.0


# =============================================================================
# PREPARATION DE LA DETECTION
# =============================================================================

# Criteres d'arret pour l'algorithme de raffinement des coins
# L'algorithme s'arrete apres 30 iterations ou si la precision atteint 0.001 pixel
criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Creation des coordonnees 3D theoriques des coins du damier
# On suppose que le damier est plat (z=0) et on place les coins sur une grille
# Exemple pour un damier 9x6: points (0,0,0), (24,0,0), (48,0,0), ... en mm
objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

# Listes pour stocker les correspondances entre:
# - objpoints: les coordonnees 3D reelles des coins (en mm)
# - imgpoints: les coordonnees 2D des coins detectes dans l'image (en pixels)
objpoints = []
imgpoints = []


# =============================================================================
# DETECTION DES COINS DU DAMIER
# =============================================================================

# Charger toutes les images de calibrage
images = glob.glob('calib_imgs/*.*')
print(f"Images trouvees: {images}")

for fname in images:
    # Charger l'image et la convertir en niveaux de gris
    # (la detection des coins est plus fiable en noir et blanc)
    img = cv.imread(fname)
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # Detecter les coins du damier
    # ret = True si tous les coins sont trouves, False sinon
    ret, corners = cv.findChessboardCorners(gray, CHESSBOARD_SIZE, None)
    
    if ret == True:
        # Ajouter les coordonnees 3D theoriques
        objpoints.append(objp)

        # Raffiner la position des coins au sous-pixel pres
        # Ameliore la precision de quelques pixels a une fraction de pixel
        corners2 = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)

        # Afficher l'image avec les coins detectes (pour verification)
        cv.drawChessboardCorners(img, CHESSBOARD_SIZE, corners2, ret)
        cv.imshow('img', img)
        cv.waitKey(500)

cv.destroyAllWindows()


# =============================================================================
# CALCUL DES PARAMETRES DE LA CAMERA
# =============================================================================

# calibrateCamera calcule:
# - mtx: matrice intrinseque 3x3 contenant:
#        [fx  0  cx]   fx, fy = focales en pixels (champ de vision)
#        [0  fy  cy]   cx, cy = centre optique (ou l'axe croise le capteur)
#        [0   0   1]
#
# - dist: coefficients de distorsion (5 valeurs)
#        Corrigent les deformations de la lentille:
#        - Distorsion radiale (effet oeil de poisson)
#        - Distorsion tangentielle (lentille pas parfaitement alignee)
#
# - rvecs, tvecs: positions de la camera pour chaque image (pas utilises ici)
#
# - ret: erreur de reprojection en pixels (plus c'est bas, mieux c'est)
ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

print(f"Erreur de reprojection: {ret:.4f} pixels (ideal: < 0.5)")


# =============================================================================
# TEST: CORRIGER UNE IMAGE
# =============================================================================

# Charger une image pour tester la correction
img = cv.imread(images[-2])
h, w = img.shape[:2]

# Calculer une nouvelle matrice qui garde toute l'image apres correction
# (sans cette etape, les bords pourraient etre coupes)
newcameramtx, roi = cv.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))

# Appliquer la correction de distorsion
# L'image resultante n'a plus de deformations dues a la lentille
dst = cv.undistort(img, mtx, dist, None, newcameramtx)

# Recadrer l'image pour enlever les bords noirs
x, y, w, h = roi
dst = dst[y:y + h, x:x + w]


# =============================================================================
# SAUVEGARDE DES RESULTATS
# =============================================================================

os.makedirs("calib_output", exist_ok=True)

# Sauvegarder l'image corrigee (pour verification visuelle)
cv.imwrite("calib_output/undistorted.png", dst)

# Sauvegarder tous les parametres dans un fichier
# Ces parametres seront utilises par les autres scripts (localisation 3D, etc.)
np.savez(
    "calib_output/intrinsics.npz",
    mtx=mtx,                              # Matrice intrinseque
    dist=dist,                            # Coefficients de distorsion
    newcameramtx=newcameramtx,            # Matrice optimisee
    roi=np.array(roi),                    # Zone de recadrage
    image_size=np.array([w, h]),          # Taille de l'image
    rms=np.array(ret),                    # Erreur de reprojection
    chessboard_size=np.array(CHESSBOARD_SIZE),
    square_size=np.array(SQUARE_SIZE),
)

print("Calibrage termine. Fichiers sauvegardes dans calib_output/")