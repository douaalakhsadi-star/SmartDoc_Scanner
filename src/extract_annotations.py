import xml.etree.ElementTree as ET
import json
from pathlib import Path

# Dossiers
XML_DIR = Path(
    "dataset/public/sampleDataset/input_sample_groundtruth"
)

IMAGE_DIR = Path("dataset/original")
OUTPUT_DIR = Path("dataset/annotations")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

annotations = {}

# Parcourir les fichiers XML
for xml_file in sorted(XML_DIR.rglob("*.gt.xml")):

    video_name = xml_file.name.replace(".gt.xml", "")

    print(f"\nTraitement : {xml_file.name}")

    tree = ET.parse(xml_file)
    root = tree.getroot()

    count = 0

    for frame in root.findall(".//frame"):

        # Ignorer les frames rejetees
        if frame.get("rejected") == "true":
            continue

        # XML commence a 1, OpenCV commence a 0
        frame_index = int(frame.get("index")) - 1

        image_name = (
            f"{video_name}_frame_{frame_index:05d}.png"
        )

        # Garder uniquement les images extraites
        if not (IMAGE_DIR / image_name).exists():
            continue

        points = {}

        for point in frame.findall("point"):

            name = point.get("name")

            x = float(point.get("x"))
            y = float(point.get("y"))

            points[name] = [x, y]

        # Verifier la presence des quatre coins
        if all(p in points for p in ["tl", "tr", "br", "bl"]):

            annotations[image_name] = {
                "tl": points["tl"],
                "tr": points["tr"],
                "br": points["br"],
                "bl": points["bl"]
            }

            count += 1

    print(f"Annotations extraites : {count}")

# Enregistrer le fichier JSON
output_file = OUTPUT_DIR / "ground_truth.json"

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(annotations, f, indent=4)

print("\nExtraction des annotations terminee !")
print(f"Nombre total : {len(annotations)}")
print(f"Fichier cree : {output_file}")