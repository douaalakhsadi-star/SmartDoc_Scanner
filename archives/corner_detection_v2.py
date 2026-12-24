import cv2
import numpy as np


# 1. Detection des lignes avec Hough
def detect_hough_lines(image, edges):

    result = image.copy()

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=100,
        maxLineGap=20
    )

    if lines is not None:

        lines = lines.reshape(-1, 4)

        for x1, y1, x2, y2 in lines:

            cv2.line(
                result,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (0, 255, 0),
                3
            )

    return result, lines


# 2. Recherche du meilleur quadrilatere
def find_best_quadrilateral(edges, kernel_size):

    kernel = np.ones(
        (kernel_size, kernel_size),
        np.uint8
    )

    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    image_area = edges.shape[0] * edges.shape[1]

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < image_area * 0.02:
            continue

        if area > image_area * 0.90:
            continue

        perimeter = cv2.arcLength(contour, True)

        # Tester plusieurs valeurs d'epsilon
        for epsilon in [0.02, 0.015, 0.025, 0.03, 0.04]:

            approx = cv2.approxPolyDP(
                contour,
                epsilon * perimeter,
                True
            )

            if len(approx) != 4:
                continue

            if not cv2.isContourConvex(approx):
                continue

            quad_area = cv2.contourArea(approx)

            if quad_area <= 0:
                continue

            ratio = area / quad_area

            if not 0.80 <= ratio <= 1.20:
                continue

            return approx.reshape(4, 2).astype(np.float32)

    return None


# 3. Detection optimisee des quatre coins
def detect_document_corners(edges):

    # Tester plusieurs tailles de filtres
    for kernel_size in [5, 7, 9, 11, 15, 21]:

        corners = find_best_quadrilateral(
            edges,
            kernel_size
        )

        if corners is not None:
            return corners

    return None


# 4. Affichage des quatre coins
def draw_document_corners(image, corners):

    result = image.copy()

    if corners is None:
        return result

    points = corners.astype(np.int32)

    cv2.polylines(
        result,
        [points],
        True,
        (0, 255, 0),
        5
    )

    for i, point in enumerate(points):

        x, y = map(int, point)

        cv2.circle(
            result,
            (x, y),
            12,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            result,
            f"P{i + 1}",
            (x + 15, y - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

    return result