import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import time

from pathlib import Path
from itertools import permutations

from src.preprocessing import preprocess_image
from src.corner_detection import detect_document_corners
from src.perspective import correct_perspective
from src.straightening import straighten_document
from src.enhancement import enhance_document


# Dossiers
IMAGE_DIR = Path("dataset/original")

ANNOTATION_FILE = Path(
    "dataset/annotations/ground_truth.json"
)

OUTPUT_DIR = Path("outputs/evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Calcul de l'erreur moyenne des coins
def corner_error(predicted, ground_truth):

    errors = []

    for perm in permutations(predicted):

        ordered = np.array(perm)

        distances = np.linalg.norm(
            ordered - ground_truth,
            axis=1
        )

        errors.append(np.mean(distances))

    return float(min(errors))


# Calcul de l'IoU
def calculate_iou(predicted, ground_truth):

    predicted = cv2.convexHull(
        predicted.astype(np.float32)
    )

    ground_truth = cv2.convexHull(
        ground_truth.astype(np.float32)
    )

    intersection, _ = cv2.intersectConvexConvex(
        predicted,
        ground_truth
    )

    area_pred = cv2.contourArea(predicted)
    area_gt = cv2.contourArea(ground_truth)

    union = area_pred + area_gt - intersection

    if union <= 0:
        return 0.0

    return float(intersection / union)


# Charger les annotations officielles
with open(ANNOTATION_FILE, "r", encoding="utf-8") as f:
    annotations = json.load(f)


results = []

for image_name, annotation in annotations.items():

    image = cv2.imread(str(IMAGE_DIR / image_name))

    if image is None:

        print("Image introuvable :", image_name)

        results.append({
            "image": image_name,
            "type": image_name.split("_")[0],
            "detected": False,
            "success": False,
            "corner_error": np.nan,
            "iou": 0.0,
            "time_ms": np.nan
        })

        continue

    ground_truth = np.array([
        annotation["tl"],
        annotation["tr"],
        annotation["br"],
        annotation["bl"]
    ], dtype=np.float32)

    start_time = time.perf_counter()

    # Pretraitement
    gray, blurred, edges = preprocess_image(image)

    # Detection optimisee des coins : Canny + Otsu
    corners = detect_document_corners(edges, image)

    detected = corners is not None

    error = np.nan
    iou = 0.0
    success = False

    if detected:

        try:

            # Correction de perspective
            corrected, matrix = correct_perspective(
                image, corners
            )

            # Redressement
            straightened, angle = straighten_document(
                corrected
            )

            # Amelioration
            enhance_document(straightened)

            # Evaluation
            error = corner_error(corners, ground_truth)
            iou = calculate_iou(corners, ground_truth)

            success = iou >= 0.80

        except (ValueError, cv2.error) as e:

            print("Erreur de traitement :", e)

    elapsed_time = (
        time.perf_counter() - start_time
    ) * 1000

    results.append({
        "image": image_name,
        "type": image_name.split("_")[0],
        "detected": detected,
        "success": success,
        "corner_error": error,
        "iou": iou,
        "time_ms": elapsed_time
    })

    print(
        f"{image_name} | "
        f"Detection : {detected} | "
        f"IoU : {iou:.3f} | "
        f"Temps : {elapsed_time:.2f} ms"
    )


# Creation du DataFrame
df = pd.DataFrame(results)

# Sauvegarde CSV
df.to_csv(
    OUTPUT_DIR / "results.csv",
    index=False
)


# Statistiques globales
total = len(df)
detected_count = int(df["detected"].sum())
success_count = int(df["success"].sum())

detection_rate = df["detected"].mean() * 100
success_rate = df["success"].mean() * 100

mean_error = df["corner_error"].mean()
mean_iou = df["iou"].mean()
mean_time = df["time_ms"].mean()


print("\n========== RESULTATS GLOBAUX ==========")

print(f"Nombre total d'images : {total}")

print(f"Documents detectes : {detected_count}")

print(f"Documents correctement detectes : {success_count}")

print(f"Taux de detection : {detection_rate:.2f}%")

print(f"Taux de reussite : {success_rate:.2f}%")

print(f"Erreur moyenne des coins : {mean_error:.2f} pixels")

print(f"IoU moyen : {mean_iou:.4f}")

print(f"Temps moyen : {mean_time:.2f} ms")


# Graphiques
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Graphique 1 : detection
axes[0, 0].bar(
    ["Detectes", "Non detectes"],
    [detected_count, total - detected_count],
    color=["green", "red"]
)

axes[0, 0].set_title("Detection des documents")
axes[0, 0].set_ylabel("Nombre d'images")


# Graphique 2 : distribution IoU
axes[0, 1].hist(
    df["iou"],
    bins=10,
    range=(0, 1),
    color="royalblue",
    edgecolor="black"
)

axes[0, 1].set_title("Distribution de l'IoU")
axes[0, 1].set_xlabel("IoU")


# Graphique 3 : erreur des coins
axes[1, 0].hist(
    df["corner_error"].dropna(),
    bins=15,
    color="orange",
    edgecolor="black"
)

axes[1, 0].set_title("Erreur des quatre coins")
axes[1, 0].set_xlabel("Erreur en pixels")


# Graphique 4 : IoU par type de document
df.groupby("type")["iou"].mean().plot(
    kind="bar",
    ax=axes[1, 1],
    color="teal"
)

axes[1, 1].set_title("IoU moyen par type de document")
axes[1, 1].set_ylim(0, 1)
axes[1, 1].tick_params(axis="x", rotation=0)

plt.suptitle(
    "SmartDoc Scanner - Evaluation des performances"
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(
    OUTPUT_DIR / "evaluation_dashboard.png",
    dpi=150
)

plt.show()