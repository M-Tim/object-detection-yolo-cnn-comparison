"""
Script YOLOv11 adapte a l'arborescence locale :
- utilise les poids presentes dans yolo/ (ex : yolo11n.pt)
- exploite le dataset custom defini dans yolo/data_yolo/dataset.yaml
- entraine 3 epochs par defaut, affiche les courbes si dispo, evalue, et fournit des helpers d'inference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from ultralytics import YOLO

# BASE_DIR = Path(__file__).resolve().parent
# DEFAULT_WEIGHTS = BASE_DIR / "yolo11n.pt"
# DATA_CONFIG = BASE_DIR / "data_output" / "dataset.yaml"
# PROJECT_DIR = BASE_DIR / "runs" / "detect"
# RUN_NAME = "yolo11n_local"
YOLO_DIR = Path(__file__).resolve().parent
BASE_DIR = YOLO_DIR.parent  # racine learning_model
DEFAULT_WEIGHTS = YOLO_DIR / "yolo11n.pt"
DATA_CONFIG = BASE_DIR / "data_output" / "dataset.yaml"
PROJECT_DIR = YOLO_DIR / "runs" / "detect"
RUN_NAME = "yolo11n_local"
BEST_WEIGHTS = YOLO_DIR / "runs" / "detect" / "yolo11n_local" / "weights" / "best.pt"

def load_model(weights: Path | str = DEFAULT_WEIGHTS) -> YOLO:
    """Charge un modele YOLOv11 a partir des poids locaux."""
    model = YOLO(str(weights))
    print(f"[INFO] Modele charge : {weights}")
    return model


def train_model(
    model: YOLO,
    data: Path | str = DATA_CONFIG,
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 4,
    device: int | str | None = None,
    project: Path | str = PROJECT_DIR,
    name: str = RUN_NAME,
    # patience=20,   # stop si pas d'amélioration pendant 20 epochs
):
    """Entrainement rapide sur le dataset local."""
    data_path = Path(data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset introuvable : {data_path}")

    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"

    # print(f"[INFO] Early stopping : patience={patience}")

    results = model.train(
        data=str(data_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(project),
        name=name,
        # patience=patience,
    )

    print(f"[INFO] Entrainement termine : {project}/{name}/")
    return results


def show_training_curves(run_dir: Path = PROJECT_DIR / RUN_NAME):
    """Affiche les courbes d'entrainement si le PNG existe."""
    results_png = run_dir / "results.png"
    if not results_png.exists():
        print(f"[WARN] Courbes non trouvees : {results_png}")
        return

    try:
        from IPython.display import Image, display  # type: ignore
    except ImportError:
        print(f"[INFO] Courbes disponibles dans : {results_png}")
        print("       Installez IPython pour un affichage inline.")
        return

    print("[INFO] Affichage des courbes d'entrainement")
    display(Image(filename=str(results_png)))


def evaluate_model(
    run_dir: Path = PROJECT_DIR / RUN_NAME,
    device: int | str | None = None,
    project: Path | str = PROJECT_DIR,
    name: str = f"{RUN_NAME}_val",
    split: str = "val",
):
    """Evalue le meilleur poids sur le set de validation local."""
    weights = run_dir / "weights" / "best.pt"
    if not weights.exists():
        print(f"[ERROR] Poids introuvables : {weights}")
        print("        Lancez l'entrainement avant l'evaluation.")
        return None

    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"

    model = YOLO(str(weights))
    print("[INFO] Modele charge pour evaluation.")
    metrics = model.val(data=str(DATA_CONFIG), device=device, project=str(project), name=name, split=split)
    print(f"[INFO] Evaluation sur split='{split}'")
    print(f"[METRIC] mAP@0.5      : {metrics.box.map50:.3f}")
    print(f"[METRIC] mAP@0.5:0.95 : {metrics.box.map:.3f}")
    print(f"[METRIC] Precision    : {metrics.box.mp:.3f}")
    print(f"[METRIC] Recall       : {metrics.box.mr:.3f}")
    return metrics


def predict_single(
    model: YOLO,
    source: Path | str,
    conf: float = 0.5,
    iou: float = 0.45,
    show: bool = False,
    save: bool = False,
):
    """Inference sur une image/flux/URL unique."""
    results = model.predict(
        source=str(source),
        conf=conf,
        iou=iou,
        show=show,
        save=save,
    )
    result = results[0]
    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()

    print(f"[INFO] {len(boxes)} objets detectes.")
    for idx, (box, conf_score, cls_id) in enumerate(zip(boxes, confs, classes), start=1):
        class_name = model.names[int(cls_id)]
        x1, y1, x2, y2 = box
        print(
            f"  Objet {idx}: {class_name} | conf={conf_score:.2f} | "
            f"bbox=({x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f})"
        )
    return results


def predict_folder(
    model: YOLO,
    source: Path | str,
    conf: float = 0.5,
    iou: float = 0.45,
    project: Path | str = PROJECT_DIR,
    name: str = "predictions",
):
    """Inference sur un dossier et sauvegarde des images annotees."""
    results = model.predict(
        source=str(source),
        conf=conf,
        iou=iou,
        save=True,
        project=str(project),
        name=name,
    )
    print(f"[INFO] Predictions sauvegardees dans {project}/{name}/")
    return results

def print_model_params(model: YOLO):
    """Affiche le nombre total de paramètres du modèle (PyTorch)."""
    try:
        torch_model = model.model  # modèle PyTorch interne Ultralytics
        total_params = sum(p.numel() for p in torch_model.parameters())
        trainable_params = sum(p.numel() for p in torch_model.parameters() if p.requires_grad)
        # Certains checkpoints Ultralytics peuvent marquer tous les params en requires_grad=False.
        # Si c'est le cas, on considère que tous les paramètres sont entraînables pour l'affichage.
        if trainable_params == 0:
            trainable_params = total_params
        print(f"[INFO] Parametres totaux      : {total_params:,}".replace(",", " "))
        print(f"[INFO] Parametres entrainables : {trainable_params:,}".replace(",", " "))
    except Exception as e:
        print(f"[WARN] Impossible d'afficher les paramètres : {e}")


def main(train: bool = True, run_eval: bool = True):
    """Pipeline par defaut : entrainement local puis evaluation."""
    model = load_model()
    print_model_params(model)

    if train:
        train_model(model)
        show_training_curves()

    if run_eval:
        evaluate_model(split="val", name=f"{RUN_NAME}_val")
        evaluate_model(split="test", name=f"{RUN_NAME}_test")

    # Exemples d'utilisation apres entrainement :
    # model = YOLO(str(BEST_WEIGHTS))
    # predict_single(model, BASE_DIR / "data_output" / "images" / "test" / "0a1fa814-image36.jpg")
    # predict_folder(model, BASE_DIR / "data_output" / "images" / "val")


if __name__ == "__main__":
    main()
