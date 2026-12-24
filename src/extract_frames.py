import cv2
from pathlib import Path

# Dossier contenant les vidéos SmartDoc
INPUT_DIR = Path(
    "dataset/public/sampleDataset/input_sample"
)

# Dossier de destination des images
OUTPUT_DIR = Path("dataset/original")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Une image toutes les 10 frames
FRAME_INTERVAL = 10

total_images = 0

for video_path in sorted(INPUT_DIR.rglob("*.avi")):

    print(f"\nTraitement : {video_path.name}")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Erreur : impossible d'ouvrir la video")
        continue

    frame_index = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        if frame_index % FRAME_INTERVAL == 0:

            filename = (
                f"{video_path.stem}_"
                f"frame_{frame_index:05d}.png"
            )

            output_path = OUTPUT_DIR / filename

            if cv2.imwrite(str(output_path), frame):
                saved_count += 1

        frame_index += 1

    cap.release()

    total_images += saved_count

    print(f"Frames totales : {frame_index}")
    print(f"Images extraites : {saved_count}")

print("\nExtraction terminee !")
print(f"Nombre total d'images : {total_images}")