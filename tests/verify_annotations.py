import cv2
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

IMAGE_DIR = Path("dataset/original")
ANNOTATION_FILE = Path("dataset/annotations/ground_truth.json")

# Charger les annotations
with open(ANNOTATION_FILE, "r", encoding="utf-8") as f:
    annotations = json.load(f)

# Selectionner trois types de documents
selected_images = [
    "datasheet001_frame_00000.png",
    "letter001_frame_00000.png",
    "magazine001_frame_00000.png"
]

fig, axes = plt.subplots(1, 3, figsize=(18, 7))

for ax, image_name in zip(axes, selected_images):

    image = cv2.imread(str(IMAGE_DIR / image_name))

    if image is None or image_name not in annotations:
        ax.set_title("Image ou annotation introuvable")
        ax.axis("off")
        continue

    corners = annotations[image_name]

    # Recuperer les quatre coins
    points = np.array([
        corners["tl"],
        corners["tr"],
        corners["br"],
        corners["bl"]
    ], dtype=np.float32)

    points = np.round(points).astype(np.int32)

    # Dessiner le contour du document
    cv2.polylines(
        image,
        [points],
        True,
        (0, 255, 0),
        5
    )

    # Dessiner et nommer les quatre coins
    labels = ["TL", "TR", "BR", "BL"]

    for point, label in zip(points, labels):

        x, y = point

        cv2.circle(image, (x, y), 12, (0, 0, 255), -1)

        cv2.putText(
            image,
            label,
            (x + 15, y - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    ax.imshow(image)
    ax.set_title(image_name)
    ax.axis("off")

plt.suptitle("Verification des annotations SmartDoc")
plt.tight_layout()

Path("outputs").mkdir(exist_ok=True)

plt.savefig(
    "outputs/verification_annotations.png",
    dpi=150
)

plt.show()