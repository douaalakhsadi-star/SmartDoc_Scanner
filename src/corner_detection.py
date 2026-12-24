import cv2
import numpy as np

from itertools import combinations
from PIL import Image

try:
    from scipy.ndimage import (
        gaussian_filter,
        maximum_filter,
        binary_closing,
        binary_fill_holes,
        label,
        find_objects
    )

    from scipy.spatial import ConvexHull, QhullError

except ImportError:
    gaussian_filter = maximum_filter = None


# 1. Detection des lignes de Hough
def detect_hough_lines(image, edges):

    result = image.copy()

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        80,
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


# 2. Organisation des quatre coins
def order_corners(points):

    pts = np.asarray(
        points,
        dtype=np.float32
    ).reshape(4, 2)

    center = pts.mean(axis=0)

    angles = np.arctan2(
        pts[:, 1] - center[1],
        pts[:, 0] - center[0]
    )

    pts = pts[np.argsort(angles)]

    return np.roll(
        pts,
        -np.argmin(pts.sum(axis=1)),
        axis=0
    )


# 3. Validation du quadrilatere
def valid_quad(quad, h, w):

    if not cv2.isContourConvex(quad):
        return False

    ratio = cv2.contourArea(quad) / (h * w)

    if not 0.16 <= ratio <= 0.97:
        return False

    sides = np.roll(quad, -1, axis=0) - quad

    lengths = np.linalg.norm(sides, axis=1)

    if lengths.min() < 0.1 * min(h, w):
        return False

    prev = np.roll(quad, 1, axis=0) - quad

    cosines = np.sum(
        prev * sides,
        axis=1
    ) / (
        np.linalg.norm(prev, axis=1)
        * lengths + 1e-6
    )

    return bool(
        np.all(np.abs(cosines) < 0.9)
    )


# 4. Recherche des contours candidats
def contour_candidates(binary):

    h, w = binary.shape[:2]

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    for c in contours[:30]:

        if cv2.contourArea(c) < 0.12 * h * w:
            continue

        for contour in (c, cv2.convexHull(c)):

            p = cv2.arcLength(contour, True)

            for eps in (0.012, 0.02, 0.035, 0.045):

                poly = cv2.approxPolyDP(
                    contour,
                    eps * p,
                    True
                )

                if len(poly) == 4:

                    quad = order_corners(poly)

                    if valid_quad(quad, h, w):

                        fit = (
                            cv2.contourArea(c)
                            / cv2.contourArea(quad)
                        )

                        if 0.76 <= fit <= 1.25:
                            yield quad


def find_quadrilateral(binary):

    return max(
        contour_candidates(binary),
        key=cv2.contourArea,
        default=None
    )


# 5. Calcul des angles et intersections
def angle_between(a, b):

    return np.degrees(
        np.arccos(
            np.clip(abs(np.dot(a, b)), 0, 1)
        )
    )


def intersection(a, b):

    p = np.cross(a, b)

    if abs(p[2]) < 1e-6:
        return None

    return p[:2] / p[2]


# 6. Recherche des quadrilateres avec Hough
def hough_candidates(maps, h, w):

    short = min(h, w)

    segments = []

    for edges in maps:

        raw = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            45,
            minLineLength=max(
                35, int(0.16 * short)
            ),
            maxLineGap=max(
                12, int(0.035 * short)
            )
        )

        if raw is not None:
            segments.extend(raw.reshape(-1, 4))

    segments.sort(
        key=lambda x: np.linalg.norm(
            x[2:] - x[:2]
        ),
        reverse=True
    )

    lines = []

    for s in segments:

        a = s[:2].astype(float)
        b = s[2:].astype(float)

        d = b - a

        length = np.linalg.norm(d)

        if length <= 0:
            continue

        d = d / length

        normal = np.array([-d[1], d[0]])

        mid = (a + b) / 2

        line = np.array([
            *normal,
            -np.dot(normal, a)
        ])

        if any(
            angle_between(d, old[1]) < 4
            and abs(
                np.dot(old[0][:2], mid)
                + old[0][2]
            ) < 9
            for old in lines
        ):
            continue

        lines.append(
            (line, d, mid, length)
        )

        if len(lines) >= 32:
            break

    pairs = []

    for a, b in combinations(lines, 2):

        if angle_between(a[1], b[1]) > 30:
            continue

        dist = abs(
            np.dot(a[0][:2], b[2]) + a[0][2]
        )

        dist2 = abs(
            np.dot(b[0][:2], a[2]) + b[0][2]
        )

        if min(dist, dist2) >= 0.2 * short:
            pairs.append((a, b))

    pairs.sort(
        key=lambda pair:
        pair[0][3] + pair[1][3],
        reverse=True
    )

    pairs = pairs[:90]

    for (a, b), (c, d) in combinations(pairs, 2):

        if not 55 <= angle_between(a[1], c[1]) <= 90:
            continue

        pts = [
            intersection(a[0], c[0]),
            intersection(a[0], d[0]),
            intersection(b[0], d[0]),
            intersection(b[0], c[0])
        ]

        if any(p is None for p in pts):
            continue

        q = np.asarray(
            pts,
            dtype=np.float32
        )

        if (
            q[:, 0].min() < -0.01 * w
            or q[:, 0].max() > 1.01 * w
            or q[:, 1].min() < -0.01 * h
            or q[:, 1].max() > 1.01 * h
        ):
            continue

        q[:, 0] = np.clip(q[:, 0], 0, w - 1)
        q[:, 1] = np.clip(q[:, 1], 0, h - 1)

        q = order_corners(q)

        if valid_quad(q, h, w):
            yield q


# 7. Echantillonnage
def sample(array, points):

    h, w = array.shape[:2]

    x = np.clip(
        np.rint(points[:, 0]).astype(int),
        0,
        w - 1
    )

    y = np.clip(
        np.rint(points[:, 1]).astype(int),
        0,
        h - 1
    )

    return array[y, x]


# 8. Evaluation des limites du document
def boundary_score(quad, lab, distances):

    h, w = lab.shape[:2]

    center = quad.mean(axis=0)

    support = []
    contrast = []

    for a, b in zip(
        quad,
        np.roll(quad, -1, axis=0)
    ):

        vec = b - a

        normal = np.array([
            -vec[1],
            vec[0]
        ]) / np.linalg.norm(vec)

        if np.dot(
            center - (a + b) / 2,
            normal
        ) < 0:
            normal = -normal

        points = (
            a
            + np.linspace(0.1, 0.9, 48)[:, None]
            * vec
        )

        support.append(
            np.mean(
                sample(distances, points) <= 5
            )
        )

        offset = max(
            5,
            min(15, 0.018 * min(h, w))
        )

        inside = points + offset * normal
        outside = points - offset * normal

        valid = np.all(
            (outside >= 0)
            & (outside < [w, h]),
            axis=1
        )

        if valid.sum() < 8:

            contrast.append(0.0)
            continue

        difference = (
            sample(lab, inside[valid])
            - sample(lab, outside[valid])
        )

        contrast.append(
            float(
                np.linalg.norm(
                    np.median(difference, axis=0)
                )
            )
        )

    return np.array(support), np.array(contrast)


# 9. Transformee de Hough chromatique
def _chromatic_hough(im):

    h, w = im.shape[:2]

    yy, xx = np.mgrid[:h, :w]

    xx = xx.ravel()
    yy = yy.ravel()

    im = im.astype(float)

    r, g, b = im.transpose(2, 0, 1)

    z = np.stack(
        (
            b - r,
            b - g,
            g - r,
            (r + g + b) / 3
        ),
        axis=-1
    )

    z = gaussian_filter(z, (2, 2, 0))

    gx = np.gradient(
        z, axis=1
    ).reshape(-1, 4)

    gy = np.gradient(
        z, axis=0
    ).reshape(-1, 4)

    d = int(np.ceil(np.hypot(w, h)))

    accum = np.zeros(
        (4, 180, 2 * d + 1)
    )

    for t in range(180):

        a = np.deg2rad(t)

        co = np.cos(a)
        si = np.sin(a)

        rho = np.rint(
            xx * co + yy * si
        ).astype(int) + d

        proj = gx * co + gy * si

        other = -gx * si + gy * co

        weight = np.abs(proj) / (
            np.abs(proj)
            + np.abs(other)
            + 0.01
        )

        for k in range(4):

            v = proj[:, k] * weight[:, k] ** 2

            pos = np.bincount(
                rho,
                weights=np.maximum(v, 0),
                minlength=2 * d + 1
            )

            neg = np.bincount(
                rho,
                weights=np.maximum(-v, 0),
                minlength=2 * d + 1
            )

            accum[k, t] = np.maximum(pos, neg)

    lines = []

    for k in range(4):

        ac = accum[k]

        peaks = np.argwhere(
            (ac == maximum_filter(ac, size=(5, 9)))
            & (ac > 0)
        )

        peaks = sorted(
            peaks,
            key=lambda p: ac[tuple(p)],
            reverse=True
        )

        for t, r in peaks[:30]:

            a = np.deg2rad(t)

            n = np.array([
                np.cos(a),
                np.sin(a)
            ])

            lines.append((
                n,
                float(r - d),
                float(ac[t, r]),
                int(t)
            ))

    return lines


# 10. Selection du meilleur contour
def _select_sheet(im, lines):

    h, w = im.shape[:2]

    short = min(h, w)

    unique = []

    for n, r, s, t in lines:

        if any(
            abs(t - tt) < 3
            and abs(r - rr) < 7
            for nn, rr, ss, tt in unique
        ):
            continue

        unique.append((n, r, s, t))

    if len(unique) < 4:
        return None

    n = np.array([x[0] for x in unique])
    r = np.array([x[1] for x in unique])

    angles = np.abs(n @ n.T)

    det = (
        n[:, 0, None] * n[None, :, 1]
        - n[:, 1, None] * n[None, :, 0]
    )

    safe = np.where(
        abs(det) > 1e-6,
        det,
        np.nan
    )

    ix = (
        r[:, None] * n[None, :, 1]
        - n[:, 1, None] * r[None, :]
    ) / safe

    iy = (
        n[:, 0, None] * r[None, :]
        - r[:, None] * n[None, :, 0]
    ) / safe

    inter = np.stack(
        [ix, iy],
        axis=-1
    )

    good = (
        (ix >= -0.015 * w)
        & (ix <= 1.015 * w)
        & (iy >= -0.015 * h)
        & (iy <= 1.015 * h)
        & (angles < 0.64)
    )

    mid = np.array([w / 2, h / 2])

    offsets = r - n @ mid

    off = np.abs(
        offsets[:, None]
        - np.sign(n @ n.T) * offsets[None, :]
    )

    pairs = np.argwhere(
        np.triu(
            (angles >= np.cos(np.deg2rad(26)))
            & (off > 0.19 * short),
            1
        )
    )

    if len(pairs) == 0:
        return None

    if len(pairs) > 1200:

        separation = off[
            pairs[:, 0],
            pairs[:, 1]
        ]

        pairs = pairs[
            np.argsort(separation)[-1200:]
        ]

    a, b = pairs.T

    m = (
        good[a[:, None], a[None, :]]
        & good[a[:, None], b[None, :]]
        & good[b[:, None], a[None, :]]
        & good[b[:, None], b[None, :]]
    )

    i, j = np.where(np.triu(m, 1))

    q = np.stack([
        inter[a[i], a[j]],
        inter[a[i], b[j]],
        inter[b[i], b[j]],
        inter[b[i], a[j]]
    ], axis=1)

    q = np.clip(
        q,
        [0, 0],
        [w - 1, h - 1]
    )

    sides = np.roll(q, -1, axis=1) - q

    cross = (
        sides[:, :, 0]
        * np.roll(sides, -1, axis=1)[:, :, 1]
        - sides[:, :, 1]
        * np.roll(sides, -1, axis=1)[:, :, 0]
    )

    areas = 0.5 * np.abs(
        np.sum(
            q[:, :, 0]
            * np.roll(q, -1, axis=1)[:, :, 1]
            - q[:, :, 1]
            * np.roll(q, -1, axis=1)[:, :, 0],
            axis=1
        )
    ) / (w * h)

    ok = (
        (
            (cross > 0).all(axis=1)
            | (cross < 0).all(axis=1)
        )
        & (areas > 0.18)
        & (areas < 0.94)
        & (
            np.linalg.norm(
                sides, axis=2
            ).min(axis=1) > 0.13 * short
        )
    )

    q = q[ok]
    areas = areas[ok]

    if len(q) == 0:
        return None

    sm = gaussian_filter(
        im.astype(float),
        (2, 2, 0)
    )

    def sample(x):

        p = np.rint(x).astype(int)

        p = np.clip(
            p,
            [0, 0],
            [w - 1, h - 1]
        )

        return sm[p[..., 1], p[..., 0]]

    best = None
    best_score = -np.inf

    for start in range(0, len(q), 256):

        v = q[start:start + 256]

        area = areas[start:start + 256]

        side = np.roll(v, -1, axis=1) - v

        centers = v.mean(axis=1)

        normals = np.stack([
            -side[:, :, 1],
            side[:, :, 0]
        ], axis=-1) / np.linalg.norm(
            side,
            axis=2
        )[..., None]

        normals *= np.where(
            np.sum(
                (
                    centers[:, None, :]
                    - (v + np.roll(v, -1, axis=1)) / 2
                ) * normals,
                axis=-1
            ) > 0,
            1,
            -1
        )[..., None]

        pts = (
            v[:, :, None, :]
            + np.linspace(
                0.08, 0.92, 48
            )[None, None, :, None]
            * side[:, :, None, :]
        )

        n = normals[:, :, None, :]

        inside = sample(pts + n * 5)
        outside = sample(pts - n * 5)

        far_in = sample(pts + n * 13)
        far_out = sample(pts - n * 13)

        diff = inside - outside

        step = diff - 0.5 * (
            far_in - inside
            + (outside - far_out)
        )

        valid = (
            (
                (pts - n * 5 >= 0)
                & (pts - n * 5 < [w, h])
            ).all(axis=-1)
            & (
                (pts + n * 5 >= 0)
                & (pts + n * 5 < [w, h])
            ).all(axis=-1)
        )

        step = np.where(
            valid[..., None],
            step,
            0
        )

        vector = np.median(step, axis=2)

        strength = np.linalg.norm(
            vector,
            axis=-1
        )

        proj = np.sum(
            step * vector[:, :, None, :],
            axis=-1
        ) / (
            strength[:, :, None] + 0.001
        )

        support = np.mean(
            proj > 2.5,
            axis=-1
        )

        score = (
            4 * area
            + 0.07 * np.minimum(
                strength, 18
            ).mean(axis=1)
            + 0.7 * support.mean(axis=1)
            + 0.045 * np.minimum(
                strength, 18
            ).min(axis=1)
        )

        eligible = (
            (np.min(strength, axis=1) >= 2.5)
            & (np.min(support, axis=1) >= 0.36)
            & (support.mean(axis=1) >= 0.6)
            & (area >= 0.22)
        )

        if eligible.any():

            k = np.argmax(
                np.where(
                    eligible,
                    score,
                    -np.inf
                )
            )

            if score[k] > best_score:

                best_score = score[k]
                best = v[k].copy()

    return best


# 11. Detection des documents de grande taille
def detect_paper_boundary(image):

    if gaussian_filter is None:
        return None

    h, w = image.shape[:2]

    if min(h, w) < 40:
        return None

    if image.ndim == 2:

        rgb = np.repeat(
            image[:, :, None],
            3,
            axis=2
        )

    else:

        rgb = image[:, :, ::-1]

    small = Image.fromarray(rgb)

    small.thumbnail(
        (480, 480),
        Image.Resampling.LANCZOS
    )

    arr = np.array(small)

    sh, sw = arr.shape[:2]

    if min(sh, sw) < 20:
        return None

    lines = _chromatic_hough(arr)

    quad = _select_sheet(arr, lines)

    if quad is None:
        return None

    quad = order_corners(quad)

    quad[:, 0] *= (w - 1) / (sw - 1)
    quad[:, 1] *= (h - 1) / (sh - 1)

    return quad.astype(np.float32)


# 12. Seuillage Otsu pour petits documents
def _small_otsu(a):

    hist = np.bincount(
        np.clip(
            np.rint(a),
            0,
            255
        ).astype(int).ravel(),
        minlength=256
    )

    w = np.cumsum(hist, dtype=float)

    s = np.cumsum(
        hist * np.arange(256),
        dtype=float
    )

    between = (
        s[-1] * w - s * w[-1]
    ) ** 2 / np.maximum(
        w * (w[-1] - w),
        1
    )

    return int(
        np.argmax(between[:-1])
    )


def _small_polygon_area(q):

    return abs(
        np.sum(
            q[:, 0] * np.roll(q[:, 1], -1)
            - q[:, 1] * np.roll(q[:, 0], -1)
        )
    ) / 2


def _small_simplify_hull(points):

    try:

        p = points[
            ConvexHull(points).vertices
        ].astype(float)

    except QhullError:

        return None

    if len(p) < 4:
        return None

    while len(p) > 4:

        a = p - np.roll(p, 1, axis=0)
        b = np.roll(p, -1, axis=0) - p

        cost = np.abs(
            a[:, 0] * b[:, 1]
            - a[:, 1] * b[:, 0]
        )

        p = np.delete(
            p,
            np.argmin(cost),
            axis=0
        )

    return order_corners(p)


# 13. Detection des petits documents
def detect_small_document(image):

    if (
        gaussian_filter is None
        or min(image.shape[:2]) < 40
    ):
        return None

    h, w = image.shape[:2]

    if image.ndim == 2:

        rgb = np.repeat(
            image[:, :, None],
            3,
            axis=2
        )

    else:

        rgb = image[:, :, ::-1]

    im = Image.fromarray(rgb)

    im.thumbnail(
        (900, 900),
        Image.Resampling.LANCZOS
    )

    arr = np.asarray(im).astype(float)

    H, W = arr.shape[:2]

    smooth = gaussian_filter(
        arr,
        (1.25, 1.25, 0)
    )

    r, g, b = smooth.transpose(2, 0, 1)

    channels = [
        (r + g + b) / 3,
        r,
        g,
        b,
        (r - b + 255) / 2,
        (r - g + 255) / 2
    ]

    best = None
    best_score = -np.inf

    def sample(pts):

        p = np.rint(pts).astype(int)

        p = np.clip(
            p,
            [0, 0],
            [W - 1, H - 1]
        )

        return smooth[p[:, 1], p[:, 0]]

    for ch in channels:

        t = _small_otsu(ch)

        for offset in (0, -12, 12, 24):

            for mask in (
                ch > t + offset,
                ch < t + offset
            ):

                m = binary_closing(
                    mask,
                    structure=np.ones((5, 5))
                )

                labs, count = label(m)

                counts = np.bincount(
                    labs.ravel()
                )

                ids = np.where(
                    (counts >= 0.02 * H * W)
                    & (counts <= 0.23 * H * W)
                )[0]

                boxes = find_objects(labs)

                for i in ids:

                    if i == 0:
                        continue

                    sl = boxes[i - 1]

                    m2 = binary_fill_holes(
                        labs[sl] == i
                    )

                    area = m2.sum() / (W * H)

                    if not 0.025 <= area <= 0.23:
                        continue

                    yy, xx = np.where(m2)

                    pts = np.column_stack([
                        xx + sl[1].start,
                        yy + sl[0].start
                    ])

                    if (
                        pts[:, 0].min() < 3
                        or pts[:, 1].min() < 3
                        or pts[:, 0].max() > W - 4
                        or pts[:, 1].max() > H - 4
                    ):
                        continue

                    try:

                        hull = ConvexHull(pts)
                        hp = pts[hull.vertices]

                    except QhullError:

                        continue

                    q = _small_simplify_hull(hp)

                    if q is None:
                        continue

                    qa = _small_polygon_area(q)

                    if (
                        qa <= 0
                        or abs(m2.sum() / qa - 1) > 0.17
                    ):
                        continue

                    sides = (
                        np.roll(q, -1, axis=0) - q
                    )

                    lengths = np.linalg.norm(
                        sides,
                        axis=1
                    )

                    if lengths.min() < 0.1 * min(W, H):
                        continue

                    if not 0.025 <= qa / (W * H) <= 0.23:
                        continue

                    strength = []
                    support = []

                    for p, d in zip(q, sides):

                        norm = np.array([
                            -d[1],
                            d[0]
                        ]) / np.linalg.norm(d)

                        if norm @ (q.mean(axis=0) - p) < 0:

                            norm = -norm

                        v = (
                            p
                            + np.linspace(
                                0.1, 0.9, 48
                            )[:, None] * d
                        )

                        diff = (
                            sample(v + norm * 5)
                            - sample(v - norm * 5)
                        )

                        step = diff - 0.5 * (
                            sample(v + norm * 13)
                            - sample(v + norm * 5)
                            + (
                                sample(v - norm * 5)
                                - sample(v - norm * 13)
                            )
                        )

                        med = np.median(step, axis=0)

                        s = np.linalg.norm(med)

                        strength.append(s)

                        support.append(
                            np.mean(
                                step @ med
                                / (s + 1e-6) > 5
                            )
                        )

                    strength = np.array(strength)
                    support = np.array(support)

                    if (
                        strength.min() < 10
                        or support.min() < 0.55
                        or np.median(strength) < 20
                    ):
                        continue

                    score = (
                        np.minimum(
                            strength, 80
                        ).mean()
                        + 0.6 * np.minimum(
                            strength, 80
                        ).min()
                        + 15 * support.mean()
                        - 50 * abs(m2.sum() / qa - 1)
                    )

                    score += 30.0 * qa / (W * H)

                    if score > best_score:

                        best = q.copy()
                        best_score = score

    if best is not None:

        best[:, 0] *= (w - 1) / (W - 1)
        best[:, 1] *= (h - 1) / (H - 1)

    return best


# 14. Fonction principale de detection
def detect_document_corners(edges, image=None):

    if image is None:

        if edges is not None:

            return find_quadrilateral(edges)

        return None

    # Methode 1 : petits documents du dataset
    small_paper = detect_small_document(image)

    if small_paper is not None:
        return small_paper

    # Methode 2 : Hough chromatique
    paper = detect_paper_boundary(image)

    if paper is not None:
        return paper

    # Methode 3 : contours + Canny + Otsu + Hough
    h, w = image.shape[:2]

    if min(h, w) < 40:
        return None

    scale = min(
        1.0,
        1100.0 / max(h, w)
    )

    nw = round(w * scale)
    nh = round(h * scale)

    small = cv2.resize(
        image,
        (nw, nh),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(
        small,
        cv2.COLOR_BGR2GRAY
    )

    lab = cv2.cvtColor(
        small,
        cv2.COLOR_BGR2LAB
    )

    hsv = cv2.cvtColor(
        small,
        cv2.COLOR_BGR2HSV
    )

    channels = [
        gray,
        lab[:, :, 1],
        lab[:, :, 2],
        hsv[:, :, 1]
    ]

    maps = []

    if edges is not None:

        maps.append(
            cv2.resize(
                edges,
                (nw, nh),
                interpolation=cv2.INTER_NEAREST
            )
        )

    for channel in channels:

        smooth = cv2.GaussianBlur(
            channel,
            (5, 5),
            0
        )

        maps.append(
            cv2.Canny(smooth, 12, 35)
        )

    maps.append(
        cv2.Canny(
            cv2.GaussianBlur(
                gray,
                (5, 5),
                0
            ),
            40,
            120
        )
    )

    union = np.maximum.reduce(maps)

    distances = cv2.distanceTransform(
        255 - union,
        cv2.DIST_L2,
        3
    )

    lab_float = cv2.GaussianBlur(
        lab,
        (5, 5),
        0
    ).astype(np.float32)

    masks = []

    for e in maps + [union]:

        for k in (5, 13, 23):

            masks.append(
                cv2.morphologyEx(
                    e,
                    cv2.MORPH_CLOSE,
                    np.ones((k, k), np.uint8)
                )
            )

    for channel in channels:

        _, mask = cv2.threshold(
            channel,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        for m in (mask, 255 - mask):

            masks.append(
                cv2.morphologyEx(
                    m,
                    cv2.MORPH_CLOSE,
                    np.ones((13, 13), np.uint8)
                )
            )

    best = None
    best_score = -1.0

    seen = set()

    def evaluate(q):

        nonlocal best, best_score

        key = tuple(
            np.rint(
                q.flatten() / 6
            ).astype(int)
        )

        if key in seen:
            return

        seen.add(key)

        area = cv2.contourArea(q) / (nh * nw)

        support, contrast = boundary_score(
            q,
            lab_float,
            distances
        )

        strong = np.count_nonzero(
            (support >= 0.22)
            & (contrast >= 4)
        ) >= 3

        large = (
            area >= 0.38
            and np.count_nonzero(contrast >= 3) >= 3
            and support.mean() >= 0.25
            and np.min(support) >= 0.08
        )

        if not (strong or large):
            return

        score = (
            3 * area
            + 0.6 * support.mean()
            + 0.5 * min(
                np.median(contrast) / 20,
                1
            )
        )

        if score > best_score:

            best = q.copy()
            best_score = score

    for mask in masks:

        for q in contour_candidates(mask):

            evaluate(q)

    for q in hough_candidates(
        maps + [union],
        nh,
        nw
    ):

        evaluate(q)

    if best is None:
        return None

    best[:, 0] *= (w - 1) / (nw - 1)
    best[:, 1] *= (h - 1) / (nh - 1)

    return best.astype(np.float32)


# 15. Compatibilite avec les anciens modules
def detect_document_corners_initial(
    edges,
    image=None
):

    return detect_document_corners(
        edges,
        image
    )


# 16. Affichage des quatre coins
def draw_document_corners(image, corners):

    result = image.copy()

    if corners is None:
        return result

    points = order_corners(
        corners
    ).astype(np.int32)

    cv2.polylines(
        result,
        [points],
        True,
        (0, 255, 0),
        5
    )

    for i, (x, y) in enumerate(points):

        x = int(x)
        y = int(y)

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