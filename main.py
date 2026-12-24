import cv2
import matplotlib.pyplot as plt
from pathlib import Path

from src.preprocessing import preprocess_image

from src.corner_detection import (
    detect_hough_lines,
    detect_document_corners,
    draw_document_corners
)

from src.perspective import correct_perspective
from src.straightening import straighten_document
from src.enhancement import enhance_document

# Chargement de l'image
image_path = "dataset/original/datasheet001_frame_00000.png"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Image introuvable")

# Phase 1 : Pretraitement
gray, blurred, edges = preprocess_image(image)

# Phase 2 : Extraction des caracteristiques
hough_image, lines = detect_hough_lines(image, edges)

# Detection optimisee : Canny + Otsu
corners = detect_document_corners(edges, image)

if corners is None:
    raise ValueError("Aucun document detecte")

corner_image = draw_document_corners(image, corners)

# Phase 3 : Transformation de perspective
corrected, matrix = correct_perspective(image, corners)

# Phase 4 : Redressement automatique
straightened, angle = straighten_document(corrected)

# Amelioration de la qualite
gray_doc, contrast, sharpened, scanned = enhance_document(
    straightened
)

# Informations
print("Document detecte avec succes !")

print("\nMatrice d'homographie :")
print(matrix)

print(f"\nAngle de rotation applique : {angle:.2f} degres")

print("Dimensions originales :", image.shape)
print("Dimensions corrigees :", corrected.shape)

# Visualisation
fig, axes = plt.subplots(2, 4, figsize=(19, 10))

axes[0, 0].imshow(
    cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
)
axes[0, 0].set_title("1. Image originale")

axes[0, 1].imshow(edges, cmap="gray")
axes[0, 1].set_title("2. Canny")

axes[0, 2].imshow(
    cv2.cvtColor(hough_image, cv2.COLOR_BGR2RGB)
)
axes[0, 2].set_title("3. Hough")

axes[0, 3].imshow(
    cv2.cvtColor(corner_image, cv2.COLOR_BGR2RGB)
)
axes[0, 3].set_title("4. Coins detectes")

axes[1, 0].imshow(
    cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB)
)
axes[1, 0].set_title("5. Perspective corrigee")

axes[1, 1].imshow(
    cv2.cvtColor(straightened, cv2.COLOR_BGR2RGB)
)
axes[1, 1].set_title(f"6. Redressement ({angle:.2f}°)")

axes[1, 2].imshow(sharpened, cmap="gray")
axes[1, 2].set_title("7. Nettete amelioree")

axes[1, 3].imshow(scanned, cmap="gray")
axes[1, 3].set_title("8. Document scanne")

for ax in axes.ravel():
    ax.axis("off")

plt.suptitle("SmartDoc Scanner - Pipeline complet")

plt.tight_layout(rect=[0, 0, 1, 0.95])

# Sauvegarde des resultats
output_dir = Path("outputs/final")
output_dir.mkdir(parents=True, exist_ok=True)

cv2.imwrite(str(output_dir / "original.png"), image)
cv2.imwrite(str(output_dir / "canny.png"), edges)
cv2.imwrite(str(output_dir / "hough.png"), hough_image)
cv2.imwrite(str(output_dir / "corners.png"), corner_image)
cv2.imwrite(str(output_dir / "corrected.png"), corrected)
cv2.imwrite(str(output_dir / "straightened.png"), straightened)
cv2.imwrite(str(output_dir / "enhanced.png"), sharpened)
cv2.imwrite(str(output_dir / "scanned.png"), scanned)

plt.savefig(
    str(output_dir / "pipeline_complet.png"),
    dpi=150
)

plt.show()

print("Traitement complet termine avec succes !")