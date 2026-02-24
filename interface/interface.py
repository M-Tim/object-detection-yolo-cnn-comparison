from controller import Controller
from ui import build_app


def main():
    """Point d'entrée principal de l'interface Gradio."""
    controller = Controller()
    demo, launch_kwargs = build_app(controller)
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
