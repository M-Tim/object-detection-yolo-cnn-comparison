from pathlib import Path
import cv2
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR / "runs" / "detect"
RUN_NAME = "yolo11n_local"


def load_best_model(run_dir: Path = PROJECT_DIR / RUN_NAME) -> YOLO:
    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(
            f"best.pt introuvable : {best_weights}\n"
            "➡️ Lance l'entraînement avant (ou vérifie le nom du run)."
        )
    model = YOLO(str(best_weights))
    print(f"[INFO] Modèle best chargé : {best_weights}")
    return model


def predict_camera(
    model: YOLO,
    cam_id: int = 4,
    conf: float = 0.5,
    iou: float = 0.45,
    imgsz: int = 640,
):
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la caméra (id={cam_id}).")

    # (optionnel) réduire la taille pour gagner en FPS
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Inference live (device={device}). Quitter: touche 'q'.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame non lue, arrêt.")
            break

        # YOLO accepte directement une image numpy (BGR OpenCV)
        results = model.predict(
            source=frame,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )

        annotated = results[0].plot()  # image annotée (numpy)
        cv2.imshow("YOLO Live", annotated)

        # Quitter avec 'q'
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    model = load_best_model()
    predict_camera(model, cam_id=4)
