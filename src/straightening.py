import cv2
import numpy as np


def straighten_document(image):

    # Conversion en niveaux de gris
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detection des contours
    edges = cv2.Canny(gray, 50, 150)

    # Dimensions de l'image
    height, width = gray.shape

    # Detection des lignes
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=50,
        minLineLength=max(20, width // 4),
        maxLineGap=15
    )

    angles = []

    if lines is not None:

        for x1, y1, x2, y2 in lines.reshape(-1, 4):

            angle = np.degrees(
                np.arctan2(y2 - y1, x2 - x1)
            )

            # Normaliser l'angle
            angle = (angle + 90) % 180 - 90

            # Garder les lignes presque horizontales
            if abs(angle) <= 15:
                angles.append(angle)

    # Eviter une rotation non fiable
    if len(angles) < 3:
        return image.copy(), 0.0

    # Calcul de l'angle dominant
    angle = float(np.median(angles))

    # Ignorer les inclinaisons tres faibles
    if abs(angle) < 0.3:
        return image.copy(), 0.0

    center = (width / 2, height / 2)

    # Matrice de rotation
    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    # Calcul des dimensions pour eviter le decoupage
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])

    new_width = int(np.ceil(height * sin + width * cos))
    new_height = int(np.ceil(height * cos + width * sin))

    matrix[0, 2] += new_width / 2 - center[0]
    matrix[1, 2] += new_height / 2 - center[1]

    # Redressement du document
    straightened = cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    return straightened, angle