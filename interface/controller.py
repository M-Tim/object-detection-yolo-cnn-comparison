import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


class RealSenseStream:
    """Gestion du flux RealSense (couleur + profondeur) avec alignement."""
    def __init__(self):
        self.pipeline = None
        self.colorizer = rs.colorizer()
        self.started = False
        self.ctx = rs.context()
        self.align = rs.align(rs.stream.color)
        self.last_depth_frame = None
        self.last_intrinsics = None

    def has_device(self):
        """Vérifie si une caméra RealSense est détectée."""
        return len(self.ctx.query_devices()) > 0

    def start(self):
        """Démarre le pipeline RealSense et récupère les intrinsics."""
        if self.started:
            return
        if not self.has_device():
            raise RuntimeError("Aucune caméra RealSense détectée.")

        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        profile = self.pipeline.start(config)
        self.started = True
        try:
            color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
            self.last_intrinsics = color_stream.get_intrinsics()
        except Exception:
            self.last_intrinsics = None

        for _ in range(30):
            self.pipeline.wait_for_frames()

    def stop(self):
        """Arrête proprement le pipeline RealSense."""
        if not self.started or self.pipeline is None:
            return
        self.pipeline.stop()
        self.pipeline = None
        self.started = False

    def read_frames(self):
        """Lit une paire (couleur, profondeur) alignée en RGB."""
        if not self.started or self.pipeline is None:
            return None, None

        frames = self.pipeline.wait_for_frames()
        frames = self.align.process(frames)
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        if not color_frame or not depth_frame:
            return None, None

        color = np.asanyarray(color_frame.get_data())
        self.last_depth_frame = depth_frame
        depth_colorized = np.asanyarray(self.colorizer.colorize(depth_frame).get_data())

        color_rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
        depth_rgb = cv2.cvtColor(depth_colorized, cv2.COLOR_BGR2RGB)

        return color_rgb, depth_rgb


class Controller:
    """Orchestre le flux vidéo, les scripts externes et les overlays."""
    def __init__(self):
        self.stream = RealSenseStream()
        self.streaming = False
        self.current_process = None
        self.yolo_enabled = False
        self.yolo_model = None
        self.yolo_load_error = None
        self.localize_enabled = False
        self.localize_error = None
        self.cnn_enabled = False
        self.cnn_model = None
        self.cnn_device = None
        self.cnn_load_error = None

        self.root_dir = Path(__file__).resolve().parents[1]
        if str(self.root_dir) not in sys.path:
            sys.path.insert(0, str(self.root_dir))

        self.utils_dir = self.root_dir / "utils"
        self.yolo_dir = self.root_dir / "learning_model" / "yolo"
        self.cnn_dir = self.root_dir / "learning_model" / "cnn"
        self.setup_dir = self.root_dir / "learning_model" / "setup"

    def append_log(self, log_text, message):
        """Ajoute un message horodaté à la console."""
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {message}"
        return f"{line}\n{log_text}" if log_text else line

    def _resolve_script(self, primary, fallback=None):
        """Résout le script principal avec un fallback optionnel."""
        primary_path = Path(primary)
        if primary_path.exists():
            return primary_path, None
        if fallback:
            fallback_path = Path(fallback)
            if fallback_path.exists():
                return fallback_path, f"Script introuvable: {primary_path}. Utilisation de {fallback_path}."
        return primary_path, f"Script introuvable: {primary_path}."

    def run_script(self, label, primary, fallback, cwd, log_text):
        """Lance un script Python et stream les logs vers Gradio."""
        script_path, warning = self._resolve_script(primary, fallback)
        status = f"Action: {label} (démarrage)"
        if warning:
            log_text = self.append_log(log_text, warning)
            status = f"Action: {label} (script manquant)"
            yield status, log_text, log_text
            if not script_path.exists():
                return

        log_text = self.append_log(log_text, f"Lancement: {script_path}")
        yield status, log_text, log_text

        effective_cwd = Path(cwd) if cwd else script_path.parent
        if warning and script_path.exists() and effective_cwd != script_path.parent:
            effective_cwd = script_path.parent

        cmd = [sys.executable, "-u", str(script_path)]
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(effective_cwd) if effective_cwd else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except Exception as exc:
            status = f"Erreur: {label}"
            log_text = self.append_log(log_text, f"Erreur lancement: {exc}")
            yield status, log_text, log_text
            return

        self.current_process = proc
        if proc.stdout:
            for line in proc.stdout:
                cleaned = line.rstrip()
                if cleaned:
                    log_text = self.append_log(log_text, cleaned)
                    yield f"Action: {label} (en cours)", log_text, log_text

        return_code = proc.wait()
        if self.current_process is proc:
            self.current_process = None
        status = f"Action: {label} (terminée, code {return_code})"
        log_text = self.append_log(log_text, status)
        yield status, log_text, log_text

    def make_script_runner(self, label, primary, fallback, cwd):
        """Fabrique une fonction génératrice compatible Gradio."""
        def _runner(log_text):
            yield from self.run_script(label, primary, fallback, cwd, log_text)
        return _runner

    def stop_running_script(self, log_text):
        """Stoppe le dernier script lancé (équivalent Ctrl+C)."""
        if self.current_process is None:
            log_text = self.append_log(log_text, "Aucun script en cours.")
            return "Prêt", log_text, log_text
        try:
            self.current_process.terminate()
            self.current_process.wait(timeout=5)
            log_text = self.append_log(log_text, "Script arrêté par l'utilisateur.")
        except Exception as exc:
            log_text = self.append_log(log_text, f"Erreur arrêt script: {exc}")
        finally:
            self.current_process = None
        return "Script arrêté", log_text, log_text

    def get_yolo_model(self):
        """Charge et met en cache le modèle YOLO du projet."""
        if self.yolo_model is not None:
            return self.yolo_model
        if self.yolo_load_error:
            return None
        try:
            from learning_model.yolo import yolo as yolo_module
            best_weights = yolo_module.PROJECT_DIR / yolo_module.RUN_NAME / "weights" / "best.pt"
            weights = best_weights if best_weights.exists() else yolo_module.DEFAULT_WEIGHTS
            self.yolo_model = yolo_module.load_model(weights)
            return self.yolo_model
        except Exception as exc:
            self.yolo_load_error = exc
            return None

    def apply_yolo(self, frame_rgb):
        """Applique YOLO sur une frame RGB et retourne l'image annotée."""
        model = self.get_yolo_model()
        if model is None:
            return None
        try:
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            results = model.predict(source=frame_bgr, conf=0.5, iou=0.45, verbose=False)
            return results[0].plot()
        except Exception:
            return None

    def toggle_yolo(self, log_text):
        """Active/désactive l'overlay YOLO sur le flux."""
        self.yolo_enabled = not self.yolo_enabled
        if self.yolo_enabled:
            if self.get_yolo_model() is None:
                self.yolo_enabled = False
                msg = f"Impossible de charger YOLO: {self.yolo_load_error}"
                log_text = self.append_log(log_text, msg)
                return "YOLO indisponible", log_text, log_text
            msg = "YOLO activé sur le flux."
        else:
            msg = "YOLO désactivé."
        log_text = self.append_log(log_text, msg)
        return msg, log_text, log_text

    def toggle_localize(self, log_text):
        """Active/désactive la localisation 3D sur le flux."""
        self.localize_enabled = not self.localize_enabled
        if self.localize_enabled:
            msg = "Localisation activée sur le flux."
        else:
            msg = "Localisation désactivée."
        log_text = self.append_log(log_text, msg)
        return msg, log_text, log_text

    def get_cnn_model(self):
        """Charge et met en cache le modèle CNN du projet."""
        if self.cnn_model is not None:
            return self.cnn_model, self.cnn_device
        if self.cnn_load_error:
            return None, None
        try:
            import cnn_runtime
            weights = self.root_dir / "checkpoints" / "best_model.pth"
            if not weights.exists():
                raise FileNotFoundError(f"Checkpoint introuvable: {weights}")
            self.cnn_model, self.cnn_device = cnn_runtime.load_cnn_model(weights)
            return self.cnn_model, self.cnn_device
        except Exception as exc:
            self.cnn_load_error = exc
            return None, None

    def apply_cnn(self, frame_rgb):
        """Applique le CNN sur une frame RGB et retourne l'image annotée."""
        model, device = self.get_cnn_model()
        if model is None:
            return None
        try:
            import cnn_runtime
            return cnn_runtime.annotate_frame(frame_rgb, model, device)
        except Exception:
            return None

    def toggle_cnn(self, log_text):
        """Active/désactive l'overlay CNN sur le flux."""
        self.cnn_enabled = not self.cnn_enabled
        if self.cnn_enabled:
            model, _device = self.get_cnn_model()
            if model is None:
                self.cnn_enabled = False
                msg = f"Impossible de charger CNN: {self.cnn_load_error}"
                log_text = self.append_log(log_text, msg)
                return "CNN indisponible", log_text, log_text
            msg = "CNN activé sur le flux."
        else:
            msg = "CNN désactivé."
        log_text = self.append_log(log_text, msg)
        return msg, log_text, log_text

    def apply_localize(self, frame_rgb):
        """Applique la localisation 3D (Aruco + YOLO) sur une frame RGB."""
        try:
            from utils import localisation3d as loc
        except Exception:
            return None

        if self.stream.last_depth_frame is None or self.stream.last_intrinsics is None:
            return None

        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        try:
            aruco_dict = cv2.aruco.getPredefinedDictionary(loc.ARUCO_DICT)
            aruco_params = cv2.aruco.DetectorParameters()
            detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
        except Exception:
            return None

        K, dist = loc.rs_intrinsics_to_opencv(self.stream.last_intrinsics)
        obj_pts = loc.marker_object_points_centered(loc.MARKER_SIZE_M)

        corners, ids, _rej = detector.detectMarkers(frame_bgr)
        R = t = None

        if ids is not None and len(ids) > 0:
            cv2.aruco.drawDetectedMarkers(frame_bgr, corners, ids)
            ids_flat = ids.flatten().tolist()
            if loc.WORLD_MARKER_ID in ids_flat:
                pick = ids_flat.index(loc.WORLD_MARKER_ID)
                img_pts = corners[pick].reshape(4, 2).astype(np.float64)
                ok, rvec, tvec = cv2.solvePnP(
                    objectPoints=obj_pts,
                    imagePoints=img_pts,
                    cameraMatrix=K,
                    distCoeffs=dist,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE,
                )
                if ok:
                    R, _ = cv2.Rodrigues(rvec)
                    t = tvec.reshape(3, 1)
                    cv2.drawFrameAxes(frame_bgr, K, dist, rvec, tvec, loc.AXIS_LEN_M)

        model = self.get_yolo_model()
        if model is None:
            return frame_bgr

        results = model.predict(frame_bgr, conf=loc.CONF, iou=loc.IOU, verbose=False)
        boxes = results[0].boxes

        if boxes is None or len(boxes) == 0:
            return frame_bgr

        xyxy = boxes.xyxy.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()

        for (x1, y1, x2, y2), cid, conf in zip(xyxy, cls_ids, confs):
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            u = int((x1 + x2) / 2)
            v = int((y1 + y2) / 2)

            z = self.stream.last_depth_frame.get_distance(u, v)
            if z <= 0:
                continue

            Pc = loc.deproject_to_camera(self.stream.last_intrinsics, u, v, z)
            Pw = loc.camera_to_world(Pc, R, t) if (R is not None and t is not None) else None

            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label_cls = loc.CLASS_NAMES.get(cid, str(cid))
            label = f"{label_cls} ({conf:.2f})"

            lines = [
                f"{label}",
                f"Pc = {loc.fmt_point(Pc)}",
                f"Pw = {loc.fmt_point(Pw)}" if Pw is not None else "Pw = n/a (Aruco 23 non vu)",
            ]
            loc.draw_text_block(frame_bgr, x1, y1, lines)

        return frame_bgr

    def stream_frames(self):
        """Boucle principale de streaming Gradio (couleur + profondeur)."""
        try:
            self.stream.start()
            self.streaming = True
        except Exception as exc:
            status = f"Erreur démarrage: {exc}"
            return None, None, status, "**Résolution:** --"

        while self.streaming:
            try:
                color, depth = self.stream.read_frames()
                if color is None or depth is None:
                    time.sleep(0.05)
                    continue

                height, width = color.shape[:2]
                status = "Flux actif"
                display_color = color

                if self.localize_enabled:
                    status = "Flux actif · Localisation"
                    annotated = self.apply_localize(color)
                    if annotated is not None:
                        display_color = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                elif self.yolo_enabled:
                    status = "Flux actif · YOLO"
                    annotated = self.apply_yolo(color)
                    if annotated is not None:
                        display_color = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                elif self.cnn_enabled:
                    status = "Flux actif · CNN"
                    annotated = self.apply_cnn(color)
                    if annotated is not None:
                        display_color = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

                resolution = f"**Résolution:** {width} × {height} px"
                yield display_color, depth, status, resolution
                time.sleep(0.03)
            except Exception as exc:
                self.streaming = False
                self.stream.stop()
                status = f"Erreur flux: {exc}"
                yield None, None, status, "**Résolution:** --"
                break

    def stop_stream(self):
        """Arrête le flux caméra côté Gradio."""
        self.streaming = False
        try:
            self.stream.stop()
        except Exception:
            pass
        return None, None, "Caméra arrêtée", "**Résolution:** --"
