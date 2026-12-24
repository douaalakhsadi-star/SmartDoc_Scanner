import cv2


def preprocess_image(image):

    # 1. Conversion en niveaux de gris
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2. Lissage avec le filtre gaussien
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 3. Detection des contours avec Canny
    edges = cv2.Canny(blurred, 50, 150)

    return gray, blurred, edges