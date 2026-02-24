import inspect

import gradio as gr

from styles import THEME_CSS


def filter_kwargs(callable_obj, **kwargs):
    """Filtre les kwargs selon la signature de l'objet Gradio."""
    params = inspect.signature(callable_obj).parameters
    return {key: value for key, value in kwargs.items() if key in params}


def make_image(**kwargs):
    """Construit un gr.Image compatible avec la version installée."""
    return gr.Image(**filter_kwargs(gr.Image, **kwargs))


def build_app(controller):
    """Construit l'UI Gradio et relie les actions au contrôleur."""
    blocks_kwargs = {"title": "SAE Audit - RealSense D435i"}
    launch_kwargs = {"share": False, "server_name": "0.0.0.0"}

    blocks_params = inspect.signature(gr.Blocks).parameters
    launch_params = inspect.signature(gr.Blocks.launch).parameters

    if "theme" in blocks_params:
        blocks_kwargs["theme"] = gr.themes.Base()
    elif "theme" in launch_params:
        launch_kwargs["theme"] = gr.themes.Base()

    if "css" in blocks_params:
        blocks_kwargs["css"] = THEME_CSS
    elif "css" in launch_params:
        launch_kwargs["css"] = THEME_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        # Header
        with gr.Row(elem_classes=["hero"]):
            with gr.Column(scale=3):
                gr.Markdown("# SAE Audit · RealSense D435i", elem_classes=["hero-title"])
                gr.Markdown(
                    "Interface de contrôle pour flux vidéo couleur + profondeur et déclenchement d'actions YOLO/CNN",
                    elem_classes=["hero-sub"],
                )
            with gr.Column(scale=1, min_width=200, elem_classes=["status-container"]):
                status_md = gr.Markdown("Prêt", elem_classes=["status-pill"])

        # Main Content
        with gr.Row(elem_classes=["main-row"]):
            # Camera Feed Section
            with gr.Column(scale=3):
                with gr.Group(elem_classes=["card", "camera-card"]):
                    gr.Markdown("### Flux Caméra")
                    with gr.Row(elem_classes=["image-row"]):
                        color_out = make_image(
                            label="Flux Couleur",
                            show_label=True,
                            interactive=False,
                            height=600,
                        )
                        depth_out = make_image(
                            label="Flux Profondeur",
                            show_label=True,
                            interactive=False,
                            height=600,
                        )
                    resolution_md = gr.Markdown(
                        "**Résolution:** --",
                        elem_classes=["meta", "resolution"],
                    )

            # Control Panel Section
            with gr.Column(scale=2):
                with gr.Group(elem_classes=["card", "actions-card"]):

                    # Actions organized by category
                    with gr.Group(elem_classes=["actions-section"]):
                        with gr.Group(elem_classes=["action-category"]):
                            gr.Markdown("#### Contrôle")
                            with gr.Row(elem_classes=["button-row"]):
                                stop_script_btn = gr.Button("Stop Script", variant="secondary")

                        with gr.Group(elem_classes=["action-category"]):
                            gr.Markdown("#### Acquisition Caméra")
                            with gr.Row(elem_classes=["button-row"]):
                                scan_cam_btn = gr.Button("Tester la Caméra")
                                video_btn = gr.Button("Prendre une Vidéo")
                            with gr.Row(elem_classes=["button-row"]):
                                photo_btn = gr.Button("Prendre une Photo")

                        with gr.Group(elem_classes=["action-category"]):
                            gr.Markdown("#### Dataset")
                            with gr.Row(elem_classes=["button-row"]):
                                data_output_btn = gr.Button("Créer data_output")

                        with gr.Group(elem_classes=["action-category"]):
                            gr.Markdown("#### Calibration & Localisation")
                            with gr.Row(elem_classes=["button-row"]):
                                calibrate = gr.Button("Calibrate")
                                localize = gr.Button("Localize")

                        with gr.Group(elem_classes=["action-category"]):
                            gr.Markdown("#### YOLO Detection")
                            with gr.Row(elem_classes=["button-row"]):
                                train_yolo = gr.Button("Train YOLO")
                                test_yolo = gr.Button("Test YOLO")

                        with gr.Group(elem_classes=["action-category"]):
                            gr.Markdown("#### CNN Classification")
                            with gr.Row(elem_classes=["button-row"]):
                                train_cnn = gr.Button("Train CNN")
                                test_cnn = gr.Button("Test CNN")

                    # Console
                    with gr.Group(elem_classes=["console-section"]):
                        log_state = gr.State("")
                        console = gr.Textbox(
                            label="💻 Console de Logs",
                            value="",
                            lines=10,
                            interactive=False,
                            elem_classes=["console"],
                            placeholder="Les logs d'exécution apparaîtront ici...",
                        )

        # Event Handlers
        demo.load(
            controller.stream_frames,
            outputs=[color_out, depth_out, status_md, resolution_md],
        )

        stop_script_btn.click(
            controller.stop_running_script,
            inputs=[log_state],
            outputs=[status_md, log_state, console],
        )

        scan_cam_btn.click(
            controller.make_script_runner(
                "Tester la caméra",
                controller.utils_dir / "scan_cameras.py",
                None,
                controller.utils_dir,
            ),
            inputs=[log_state],
            outputs=[status_md, log_state, console],
        )

        video_btn.click(
            controller.make_script_runner(
                "Prendre une vidéo",
                controller.utils_dir / "test_cameras.py",
                controller.utils_dir / "test_camera.py",
                controller.utils_dir,
            ),
            inputs=[log_state],
            outputs=[status_md, log_state, console],
        )

        photo_btn.click(
            controller.make_script_runner(
                "Prendre une photo",
                controller.utils_dir / "photo.py",
                None,
                controller.utils_dir,
            ),
            inputs=[log_state],
            outputs=[status_md, log_state, console],
        )

        data_output_btn.click(
            controller.make_script_runner(
                "Créer data_output",
                controller.setup_dir / "data_loader.py",
                None,
                controller.setup_dir,
            ),
            inputs=[log_state],
            outputs=[status_md, log_state, console],
        )

        calibrate.click(
            controller.make_script_runner(
                "Calibrate",
                controller.utils_dir / "calibration.py",
                None,
                controller.utils_dir,
            ),
            inputs=[log_state],
            outputs=[status_md, log_state, console],
        )

        localize.click(
            controller.toggle_localize,
            inputs=[log_state],
            outputs=[status_md, log_state, console],
        )

        train_yolo.click(
            controller.make_script_runner(
                "Train YOLO",
                controller.yolo_dir / "yolo.py",
                None,
                controller.yolo_dir,
            ),
            inputs=[log_state],
            outputs=[status_md, log_state, console],
        )

        test_yolo.click(
            controller.toggle_yolo,
            inputs=[log_state],
            outputs=[status_md, log_state, console],
        )

        train_cnn.click(
            controller.make_script_runner(
                "Train CNN",
                controller.cnn_dir / "CNN.py",
                None,
                controller.cnn_dir,
            ),
            inputs=[log_state],
            outputs=[status_md, log_state, console],
        )

        test_cnn.click(
            controller.toggle_cnn,
            inputs=[log_state],
            outputs=[status_md, log_state, console],
        )

    return demo, launch_kwargs
