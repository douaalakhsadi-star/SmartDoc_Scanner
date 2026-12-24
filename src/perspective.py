import cv2
import numpy as np


def order_points(points):

    points = np.asarray(points, dtype=np.float32)

    rect = np.zeros((4, 2), dtype=np.float32)

    s = points.sum(axis=1)

    rect[0] = points[np.argmin(s)]
    rect[2] = points[np.argmax(s)]

    diff = np.diff(points, axis=1).ravel()

    rect[1] = points[np.argmin(diff)]
    rect[3] = points[np.argmax(diff)]

    return rect


def correct_perspective(image, corners):

    # Ordonner les quatre coins
    rect = order_points(corners)

    tl, tr, br, bl = rect

    # Calculer la largeur
    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)

    width = int(max(width_top, width_bottom))

    # Calculer la hauteur
    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)

    height = int(max(height_left, height_right))

    if width < 2 or height < 2:
        raise ValueError("Dimensions invalides")

    # Rectangle de destination
    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)

    # Calcul de la matrice d'homographie
    matrix = cv2.getPerspectiveTransform(
        rect,
        destination
    )

    # Correction de perspective
    corrected = cv2.warpPerspective(
        image,
        matrix,
        (width, height)
    )

    return corrected, matrix