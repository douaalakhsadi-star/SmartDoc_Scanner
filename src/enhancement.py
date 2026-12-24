import cv2
import numpy as np


BLUR_THRESHOLD = 80.0


# 1. Evaluation de la nettete
def estimate_sharpness(image):

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape[:2]

    if h < 3 or w < 3:
        return 0.0

    scale = 1000.0 / max(h, w)

    new_w = max(3, round(w * scale))
    new_h = max(3, round(h * scale))

    gray = cv2.resize(
        gray,
        (new_w, new_h),
        interpolation=(
            cv2.INTER_AREA
            if scale < 1
            else cv2.INTER_LINEAR
        )
    )

    margin_y = int(new_h * 0.08)
    margin_x = int(new_w * 0.08)

    roi = gray[
        margin_y:new_h-margin_y,
        margin_x:new_w-margin_x
    ]

    return float(
        cv2.Laplacian(roi, cv2.CV_64F).var()
    )


# 2. Reduction du flou avec le filtre de Wiener
def wiener_deblur(gray, sigma=1.1, regularization=0.09):

    padding = 32

    padded = cv2.copyMakeBorder(
        gray,
        padding,
        padding,
        padding,
        padding,
        cv2.BORDER_REFLECT_101
    ).astype(np.float32)

    rows, cols = padded.shape

    fy = np.fft.fftfreq(rows).astype(np.float32)
    fx = np.fft.fftfreq(cols).astype(np.float32)

    frequency_squared = (
        fy[:, None] ** 2 + fx[None, :] ** 2
    )

    H = np.exp(
        -2 * np.pi ** 2 * sigma ** 2
        * frequency_squared
    )

    wiener_filter = H / (
        H ** 2 + regularization
    )

    wiener_filter *= 1 + regularization

    spectrum = cv2.dft(
        padded,
        flags=cv2.DFT_COMPLEX_OUTPUT
    )

    spectrum *= wiener_filter[:, :, None]

    restored = cv2.idft(
        spectrum,
        flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT
    )

    restored = np.clip(
        restored[padding:-padding, padding:-padding],
        0,
        255
    ).astype(np.uint8)

    return cv2.addWeighted(
        gray, 0.55,
        restored, 0.45,
        0
    )


# 3. Amelioration de la nettete
def sharpen_image(image):

    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        1.0
    )

    return cv2.addWeighted(
        image, 1.3,
        blurred, -0.3,
        0
    )


# 4. Correction de l'eclairage et des couleurs
def correct_illumination(image):

    h, w = image.shape[:2]

    scale = min(
        1.0,
        600.0 / max(h, w)
    )

    sw = max(1, round(w * scale))
    sh = max(1, round(h * scale))

    small = cv2.resize(
        image,
        (sw, sh),
        interpolation=cv2.INTER_AREA
    )

    # Estimation du fond du document
    size = max(
        3,
        round(min(sw, sh) * 0.16) | 1
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (size, size)
    )

    background = cv2.morphologyEx(
        small,
        cv2.MORPH_CLOSE,
        kernel,
        borderType=cv2.BORDER_REPLICATE
    )

    background = cv2.GaussianBlur(
        background,
        (0, 0),
        max(2.0, size / 2)
    )

    background = cv2.resize(
        background,
        (w, h),
        interpolation=cv2.INTER_LINEAR
    ).astype(np.float32)

    # Normalisation de l'eclairage pour chaque canal
    gain = np.clip(
        248.0 / np.maximum(background, 35.0),
        0.65,
        3.0
    )

    corrected = np.clip(
        image.astype(np.float32) * gain,
        0,
        255
    ).astype(np.uint8)

    # Conservation partielle des couleurs originales
    return cv2.addWeighted(
        corrected, 0.92,
        image, 0.08,
        0
    )


# 5. Amelioration en niveaux de gris
def enhance_document(image):

    if image.ndim == 3:
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )
    else:
        gray = image.copy()

    normalized = correct_illumination(gray)

    # Appliquer Wiener uniquement si l'image est floue
    if estimate_sharpness(gray) < BLUR_THRESHOLD:

        normalized = wiener_deblur(normalized)

    # Amelioration du contraste
    clahe = cv2.createCLAHE(
        clipLimit=1.5,
        tileGridSize=(8, 8)
    )

    contrast = clahe.apply(normalized)

    sharpened = sharpen_image(contrast)

    # Conversion en noir et blanc
    scanned = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10
    )

    return gray, contrast, sharpened, scanned


# 6. Amelioration du document en couleur
def enhance_color(image):

    # Correction des ombres et de la dominante rose
    normalized = correct_illumination(image)

    lab = cv2.cvtColor(
        normalized,
        cv2.COLOR_BGR2LAB
    )

    L, A, B = cv2.split(lab)

    if estimate_sharpness(image) < BLUR_THRESHOLD:

        L = wiener_deblur(L)

    # Amelioration de la luminosite
    clahe = cv2.createCLAHE(
        clipLimit=1.3,
        tileGridSize=(8, 8)
    )

    contrast = clahe.apply(L)

    sharpened = sharpen_image(contrast)

    enhanced_lab = cv2.merge(
        (sharpened, A, B)
    )

    return cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR
    )