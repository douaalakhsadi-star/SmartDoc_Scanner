import numpy as np

from scipy import ndimage as ndi
from PIL import Image


# =====================================================
# 1. SEGMENTATION DU DOCUMENT
# =====================================================

def mask_paper(image):

    h, w = image.shape[:2]

    a = image.astype(np.float32)

    # Luminosite
    g = ndi.gaussian_filter(
        a.mean(2),
        1.4
    )

    # Information chromatique bleu - rouge
    c = ndi.gaussian_filter(
        a[:, :, 0] - a[:, :, 2],
        1.4
    )

    y = max(1, h // 7)
    x = max(1, w // 7)

    corners = np.r_[
        c[:y, :x].ravel(),
        c[:y, -x:].ravel(),
        c[-y:, :x].ravel(),
        c[-y:, -x:].ravel()
    ]

    inner = np.median(
        c[h // 4:3 * h // 4, w // 3:2 * w // 3]
    )

    outer = np.median(corners)

    t = (inner + outer) / 2

    candidates = []

    # Segmentation chromatique
    if abs(inner - outer) > 3:

        sign = 1 if inner > outer else -1

        for offset in [-5, -2, 0, 2]:

            candidates.append(
                (sign * (c - t) > offset)
                & (g > max(45, np.percentile(g, 20)))
            )

    # Segmentation par luminosite
    for t in [
        np.percentile(g, p)
        for p in (25, 35, 45, 55)
    ]:

        candidates.append(g > t)

    best = None

    best_score = -np.inf

    for mask in candidates:

        pad = 6

        m = np.pad(
            mask,
            pad,
            mode="edge"
        )

        m = ndi.binary_closing(
            m,
            iterations=4
        )[pad:-pad, pad:-pad]

        ll, n = ndi.label(m)

        counts = np.bincount(ll.ravel())

        counts[0] = 0

        if not counts.max():
            continue

        # Garder la plus grande region
        m = ndi.binary_fill_holes(
            ll == counts.argmax()
        )

        area = m.mean()

        if not 0.28 < area < 0.93:
            continue

        if not m[h // 2, w // 2]:
            continue

        border = np.r_[
            m[0],
            m[-1],
            m[:, 0],
            m[:, -1]
        ].mean()

        if border > 0.45:
            continue

        inside = m & ~ndi.binary_erosion(
            m,
            iterations=5
        )

        outside = ndi.binary_dilation(
            m,
            iterations=5
        ) & ~m

        if not inside.any() or not outside.any():
            continue

        dc = abs(
            np.median(c[inside])
            - np.median(c[outside])
        )

        dg = abs(
            np.median(g[inside])
            - np.median(g[outside])
        )

        score = (
            2 * area
            + min(dc / 12, 1.5)
            + min(dg / 40, 1.0)
            - 2 * border
        )

        if score > best_score:

            best_score = score

            best = m

    return best


# =====================================================
# 2. RECHERCHE DE LA PLUS LONGUE SUITE
# =====================================================

def longest(v):

    changes = np.diff(
        np.r_[False, v, False].astype(int)
    )

    s = np.where(changes == 1)[0]

    e = np.where(changes == -1)[0]

    if not len(s):
        return None

    i = np.argmax(e - s)

    return s[i], e[i] - 1


# =====================================================
# 3. ESTIMATION DES COINS DU DOCUMENT COURBE
# =====================================================

def fit_corners(m):

    h, w = m.shape

    ys = np.where(m.any(1))[0]

    l = np.array([
        np.flatnonzero(m[y])[0]
        for y in ys
    ])

    r = np.array([
        np.flatnonzero(m[y])[-1]
        for y in ys
    ])

    s = int(0.27 * len(ys))

    e = int(0.78 * len(ys))

    pts = []

    for side in [l, r]:

        yy = ys[s:e]

        xx = side[s:e]

        # Ajustement robuste des bords
        for _ in range(3):

            a, b = np.polyfit(
                yy,
                xx,
                1
            )

            err = abs(
                xx - (a * yy + b)
            )

            keep = err < max(
                2.0,
                2.5 * np.median(err)
            )

            if keep.sum() < 10:
                break

            yy = yy[keep]

            xx = xx[keep]

        pred = a * ys + b

        ok = abs(side - pred) < max(
            4,
            w * 0.012
        )

        ok = ndi.binary_closing(
            np.pad(
                ok,
                5,
                mode="edge"
            ),
            structure=np.ones(9, bool)
        )[5:-5]

        run = longest(ok)

        if run is None:
            return None

        t, b = run

        if b - t < 0.5 * len(ys):
            return None

        pts.append([
            (pred[t], ys[t]),
            (pred[b], ys[b])
        ])

    q = np.array([
        pts[0][0],
        pts[1][0],
        pts[1][1],
        pts[0][1]
    ])

    return q


# =====================================================
# 4. CALCUL DE LA MATRICE D'HOMOGRAPHIE
# =====================================================

def homography(src, dst):

    rows = []

    values = []

    for (x, y), (u, v) in zip(src, dst):

        rows.extend([
            [x, y, 1, 0, 0, 0, -u*x, -u*y],
            [0, 0, 0, x, y, 1, -v*x, -v*y]
        ])

        values.extend([u, v])

    return np.r_[
        np.linalg.solve(rows, values),
        1.0
    ].reshape(3, 3)


# =====================================================
# 5. PROJECTION DES COORDONNEES
# =====================================================

def project(M, x, y):

    den = (
        M[2, 0] * x
        + M[2, 1] * y
        + M[2, 2]
    )

    X = (
        M[0, 0] * x
        + M[0, 1] * y
        + M[0, 2]
    ) / den

    Y = (
        M[1, 0] * x
        + M[1, 1] * y
        + M[1, 2]
    ) / den

    return X, Y


# =====================================================
# 6. CORRECTION COMPLETE DE LA COURBURE
# =====================================================

def dewarp_document(image):

    if (
        image is None
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 40
    ):
        return None

    h, w = image.shape[:2]

    scale = min(
        1.0,
        800 / max(h, w)
    )

    small = np.asarray(
        Image.fromarray(image).resize(
            (
                round(w * scale),
                round(h * scale)
            ),
            Image.Resampling.LANCZOS
        )
    )

    # Detection de la feuille
    m = mask_paper(small)

    if m is None:
        return None

    # Detection des coins
    q = fit_corners(m)

    if q is None:
        return None

    # Calcul des dimensions de sortie
    width = int(
        (
            np.linalg.norm(q[1] - q[0])
            + np.linalg.norm(q[2] - q[3])
        ) / 2
    )

    height = int(
        max(
            np.linalg.norm(q[3] - q[0]),
            np.linalg.norm(q[2] - q[1])
        )
    )

    pad = int(height * 0.4)

    dst = np.array([
        [0, pad],
        [width - 1, pad],
        [width - 1, pad + height - 1],
        [0, pad + height - 1]
    ], dtype=float)

    if min(width, height) < 30:
        return None

    try:

        M = homography(dst, q)

    except np.linalg.LinAlgError:

        return None

    yy, xx = np.mgrid[
        :height + 2 * pad,
        :width
    ]

    X, Y = project(
        M,
        xx,
        yy
    )

    if (
        not np.isfinite(X).all()
        or not np.isfinite(Y).all()
    ):
        return None

    warp = ndi.map_coordinates(
        m.astype(np.uint8),
        [Y, X],
        order=0,
        mode="constant",
        cval=0
    ) > 0

    # Recherche des bords superieur et inferieur
    t = np.full(width, np.nan)

    b = t.copy()

    for x in range(width):

        rows = np.flatnonzero(
            warp[:, x]
        )

        if len(rows) > 0.5 * height:

            t[x] = rows[0]

            b[x] = rows[-1]

    valid = (
        np.isfinite(t)
        & np.isfinite(b)
    )

    if valid.mean() < 0.85:
        return None

    u = np.arange(width)

    # Lissage de la courbe superieure
    t = ndi.gaussian_filter1d(
        np.interp(
            u,
            u[valid],
            t[valid]
        ),
        12
    )

    # Lissage de la courbe inferieure
    b = ndi.gaussian_filter1d(
        np.interp(
            u,
            u[valid],
            b[valid]
        ),
        8
    )

    # Dimensions finales
    oh = int(
        np.median(b - t) / scale
    )

    ow = int(width / scale)

    if (
        min(oh, ow) < 40
        or max(oh, ow) > 2 * max(h, w)
    ):
        return None

    xx = np.linspace(
        0,
        width - 1,
        ow
    )

    T = np.interp(
        xx,
        u,
        t
    )

    B = np.interp(
        xx,
        u,
        b
    )

    # Transformation non lineaire
    Y = (
        T[None, :]
        + np.linspace(
            0,
            1,
            oh
        )[:, None]
        * (B - T)[None, :]
    )

    X, Y = project(
        M,
        xx[None, :],
        Y
    )

    # Retour a la resolution originale
    X *= (
        (w - 1)
        / (small.shape[1] - 1)
    )

    Y *= (
        (h - 1)
        / (small.shape[0] - 1)
    )

    if (
        not np.isfinite(X).all()
        or not np.isfinite(Y).all()
    ):
        return None

    # Reconstruction de l'image aplatie
    output = np.stack(
        [
            ndi.map_coordinates(
                image[:, :, k],
                [Y, X],
                order=1,
                mode="nearest"
            )

            for k in range(3)
        ],
        axis=-1
    )

    return output