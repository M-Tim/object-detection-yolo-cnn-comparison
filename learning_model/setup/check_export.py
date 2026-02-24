import os


def verify_yolo_export(dataset_path):
    """Vérifie la structure d'un export YOLO."""

    images_dir = os.path.join(dataset_path, 'images')
    labels_dir = os.path.join(dataset_path, 'labels')
    classes_file = os.path.join(dataset_path, 'classes.txt')

    # Vérifier que les dossiers existent
    assert os.path.exists(images_dir), "❌ Dossier 'images/' manquant"
    assert os.path.exists(labels_dir), "❌ Dossier 'labels/' manquant"
    assert os.path.exists(classes_file), "❌ Fichier 'classes.txt' manquant"

    # Compter les fichiers
    images = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png'))]
    labels = [f for f in os.listdir(labels_dir) if f.endswith('.txt')]

    print(f"✅ Structure YOLO valide")
    print(f"   📁 Images : {len(images)}")
    print(f"   📁 Labels : {len(labels)}")

    # Charger les classes
    with open(classes_file, 'r') as f:
        classes = [line.strip() for line in f.readlines()]
    print(f"   📋 Classes ({len(classes)}) : {classes}")

    # Vérifier la correspondance images/labels
    missing_labels = []
    for img in images:
        label_name = os.path.splitext(img)[0] + '.txt'
        if label_name not in labels:
            missing_labels.append(img)

    if missing_labels:
        print(f"\n⚠️  {len(missing_labels)} images sans annotation :")
        for img in missing_labels[:5]:
            print(f"      - {img}")
    else:
        print(f"\n✅ Toutes les images ont leurs annotations")

    # Vérifier un fichier d'annotation
    if labels:
        sample_label = os.path.join(labels_dir, labels[0])
        with open(sample_label, 'r') as f:
            lines = f.readlines()
        print(f"\n📄 Exemple d'annotation ({labels[0]}) :")
        for line in lines[:3]:
            print(f"      {line.strip()}")


# 🎯 UTILISATION
verify_yolo_export('../dataset/')