import hashlib
from io import BytesIO
from pathlib import Path

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import altair as alt

from PIL import Image, ImageOps

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
except ImportError:
    streamlit_image_coordinates = None

from src.preprocessing import preprocess_image

from src.corner_detection import (
    detect_hough_lines,
    detect_document_corners,
    draw_document_corners
)

from src.perspective import correct_perspective
from src.straightening import straighten_document
from src.dewarping import dewarp_document

from src.enhancement import (
    enhance_document,
    enhance_color,
    estimate_sharpness,
    BLUR_THRESHOLD
)


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="SmartDoc Scanner",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# DESIGN CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background: #EEF0F6;
    color: #292341;
}

[data-testid="stHeader"] {
    background: transparent !important;
    height: 2rem !important;
}

[data-testid="stToolbar"],
[data-testid="stDecoration"],
#MainMenu,
footer {
    display: none !important;
}

.block-container {
    max-width: 1450px !important;
    padding: 2rem 1.6rem 1.5rem !important;
}

[data-testid="stMainBlockContainer"] >
[data-testid="stVerticalBlock"] {
    gap: 0.9rem !important;
}

[data-testid="stHorizontalBlock"] {
    gap: 0.85rem;
}

[data-testid="stColumn"] {
    min-width: 0;
}

/* TITRES */

.stMain h1 {
    color: #292341;
    font-size: clamp(1.55rem, 2.3vw, 2.1rem) !important;
    letter-spacing: -0.045em;
    line-height: 1.2;
    padding: 0 0 0.3rem !important;
}

.stMain h2,
.stMain h3 {
    color: #292341;
    letter-spacing: -0.02em;
    padding: 0 0 0.25rem !important;
}

.stMain h3 {
    font-size: 1.1rem !important;
}

.stMain [data-testid="stCaptionContainer"] {
    color: #667085;
}

.stMain hr {
    margin: 0.6rem 0 !important;
}

/* MENU LATERAL */

section[data-testid="stSidebar"] {
    background: #292341 !important;
    border-right: 0 !important;
}

[data-testid="stSidebarHeader"] {
    min-height: 0 !important;
    padding: 0.2rem 0.7rem !important;
}

[data-testid="stSidebarUserContent"] {
    padding: 0.35rem 0.9rem 1rem !important;
}

section[data-testid="stSidebar"]
[data-testid="stVerticalBlock"] {
    gap: 0.45rem !important;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] button {
    color: #EAE5F7;
}

/* LOGO */

.brand {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.35rem 0.25rem 1.1rem;
}

.brand-name {
    color: #FFFFFF;
    font-size: 1.45rem;
    font-weight: 750;
    line-height: 1.2;
    letter-spacing: -0.06em;
}

.brand-sub {
    font-size: 0.72rem;
    color: #C7BDDF;
    margin-top: 0.15rem;
}

.logo {
    width: 44px;
    height: 44px;
    flex-shrink: 0;
    border-radius: 12px;
    background: #A38AFA;
    display: grid;
    place-items: center;
    position: relative;
}

.logo::before {
    content: "";
    position: absolute;
    width: 27px;
    height: 27px;

    background:
        linear-gradient(#292341,#292341)
            top left/9px 2px,
        linear-gradient(#292341,#292341)
            top left/2px 9px,
        linear-gradient(#292341,#292341)
            top right/9px 2px,
        linear-gradient(#292341,#292341)
            top right/2px 9px,
        linear-gradient(#292341,#292341)
            bottom left/9px 2px,
        linear-gradient(#292341,#292341)
            bottom left/2px 9px,
        linear-gradient(#292341,#292341)
            bottom right/9px 2px,
        linear-gradient(#292341,#292341)
            bottom right/2px 9px;

    background-repeat: no-repeat;
}

.logo::after {
    content: "";
    width: 13px;
    height: 17px;
    border: 1.5px solid #292341;
    border-radius: 2px;

    background: repeating-linear-gradient(
        0deg,
        transparent 0 4px,
        #292341 4px 5px
    );
}

/* NAVIGATION */

.st-key-nav_menu button {
    min-height: 2.85rem;
    width: 100%;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 0.45rem 0.8rem !important;
    border-radius: 9px;
    border: 1px solid transparent;
    background: transparent;
    color: #EAE5F7 !important;
}

.st-key-nav_menu button p {
    color: inherit !important;
    text-align: left !important;
}

.st-key-nav_menu button:hover {
    background: #41365F;
}

.st-key-nav_menu button[kind="primary"],
.st-key-nav_menu button[data-testid="stBaseButton-primary"] {
    background: #514078;
    box-shadow: inset 3px 0 #BBA9FF;
    color: white !important;
}

/* CARTES */

.st-key-panel_source,
.st-key-panel_export,
.st-key-panel_original,
.st-key-panel_corrected,
.st-key-panel_analysis,
.st-key-panel_detection,
.st-key-panel_iou,
.st-key-panel_results {
    background: #FCFCFE;
    border-radius: 12px;
}

.st-key-panel_source [data-testid="stVerticalBlock"],
.st-key-panel_export [data-testid="stVerticalBlock"],
.st-key-panel_original [data-testid="stVerticalBlock"],
.st-key-panel_corrected [data-testid="stVerticalBlock"] {
    gap: 0.45rem !important;
}

/* IMPORTATION */

[data-testid="stFileUploaderDropzone"] {
    background: #F2F0FA;
    border: 1px dashed #B6A9DC;
    border-radius: 9px;
    padding: 0.65rem;
}

/* BOUTONS */

.stMain button[kind="primary"],
.stMain button[data-testid="stBaseButton-primary"] {
    background: #6849D8;
    color: white;
    border-color: #6849D8;
    border-radius: 8px;
}

.stMain button[kind="primary"]:hover,
.stMain button[data-testid="stBaseButton-primary"]:hover {
    background: #5638C2;
}

/* INDICATEURS */

[data-testid="stMetric"] {
    background: #FCFCFE;
    border: 1px solid #DCE0EB;
    border-radius: 10px;
    padding: 0.7rem 0.85rem;
}

[data-testid="stMetricValue"] {
    color: #6245D0;
    font-weight: 750;
    font-size: clamp(1rem, 1.65vw, 1.45rem);
}

/* APERCUS VIDES */

.preview-empty {
    width: 100%;
    height: 280px;
    box-sizing: border-box;
    border-radius: 8px;
    background: #E9ECF4;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 12px;
    border: 1px dashed #C9CEDD;
    color: #626D82;
    text-align: center;
    font-size: 14px;
    padding: 15px;
}

.sheet {
    position: relative;
    width: 36px;
    height: 48px;
    border: 2px solid #A5ADC0;
    border-radius: 5px;
    background: #F9FAFC;
}

.sheet::after {
    content: "";
    display: block;
    margin: 10px 6px;
    height: 25px;
    background: repeating-linear-gradient(
        to bottom,
        #B0B7C8 0 2px,
        transparent 2px 7px
    );
}

/* MESSAGE DE SUCCES */

.status-ok {
    background: #E0F3EB;
    color: #17664F;
    padding: 0.5rem 0.75rem;
    border-radius: 8px;
    font-size: 0.85rem;
    font-weight: 600;
}

/* RESPONSIVE */

@media (max-width: 700px) {
    .block-container {
        padding: 2.4rem 0.75rem 1rem !important;
    }

    .preview-empty {
        height: 220px;
    }
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# FONCTIONS D'AFFICHAGE
# ==================================================

def to_rgb(image):

    if image.ndim == 3:
        return cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

    return image


def preview(image):

    picture = Image.fromarray(
        to_rgb(image)
    ).convert("RGB")

    picture.thumbnail(
        (760, 540),
        Image.Resampling.LANCZOS
    )

    canvas = Image.new(
        "RGB",
        (800, 560),
        "#E9ECF4"
    )

    x = (800 - picture.width) // 2
    y = (560 - picture.height) // 2

    canvas.paste(picture, (x, y))

    return canvas


def empty_preview(message):

    st.markdown(
        f"""
        <div class="preview-empty">
            <div class="sheet"></div>
            <div>{message}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# PIPELINE DE VISION ARTIFICIELLE
# ==================================================

def process(image, manual_corners=None, curved=False):

    # 1. Pretraitement

    gray, blurred, edges = preprocess_image(image)

    # 2. Detection des lignes de Hough

    hough, lines = detect_hough_lines(
        image,
        edges
    )

    # 3. Detection des coins

    if manual_corners is None:

        corners = detect_document_corners(
            edges,
            image
        )

        corner_method = "auto"

    else:

        corners = np.asarray(
            manual_corners,
            dtype=np.float32
        ).reshape(4, 2)

        corner_method = "manual"

    result = {
        "gray": gray,
        "blurred": blurred,
        "edges": edges,
        "hough": hough,
        "lines": lines,
        "corners": corners,
        "corner_method": corner_method
    }

    if corners is not None:

        result["corner_image"] = draw_document_corners(
            image,
            corners
        )

        # 4. Correction de perspective

        corrected, matrix = correct_perspective(
            image,
            corners
        )

        # 5. Correction de la courbure

        result["dewarped"] = False

        flattened = None

        if curved:

            flattened = dewarp_document(image)

        if flattened is not None:

            straightened = flattened

            angle = 0.0

            result["dewarped"] = True

        else:

            straightened, angle = straighten_document(
                corrected
            )

        # 6. Evaluation de la nettete

        sharpness = estimate_sharpness(
            straightened
        )

        # 7. Amelioration de l'image

        _, contrast, sharpened, scanned = enhance_document(
            straightened
        )

        result.update({
            "corrected": corrected,
            "matrix": matrix,
            "straightened": straightened,
            "sharpness": sharpness,
            "angle": angle,
            "contrast": contrast,
            "sharpened": sharpened,
            "scanned": scanned
        })

    return result


# ==================================================
# EXPORT PNG / JPEG / PDF
# ==================================================

def export_document(image, fmt):

    picture = Image.fromarray(
        to_rgb(image)
    )

    buffer = BytesIO()

    if fmt == "JPEG":

        picture.convert("RGB").save(
            buffer,
            format="JPEG",
            quality=95
        )

        return (
            buffer.getvalue(),
            "jpg",
            "image/jpeg"
        )

    if fmt == "PDF":

        picture.convert("RGB").save(
            buffer,
            format="PDF",
            resolution=150
        )

        return (
            buffer.getvalue(),
            "pdf",
            "application/pdf"
        )

    picture.save(
        buffer,
        format="PNG"
    )

    return (
        buffer.getvalue(),
        "png",
        "image/png"
    )


# ==================================================
# GESTION DE LA SESSION
# ==================================================

state = st.session_state

state.setdefault("page", "Scanner")
state.setdefault("upload_version", 0)
state.setdefault("active_source", "Image personnelle")
state.setdefault("render_mode", "Couleur")
state.setdefault("export_format", "PNG")


def go(page):

    state["page"] = page


def clear_document():

    for key in (
        "active_image",
        "active_name",
        "image_key",
        "manual_image_key",
        "manual_points",
        "manual_last_click",
        "result"
    ):
        state.pop(key, None)


def reset_document():

    clear_document()

    state["upload_version"] += 1

    state["active_source"] = "Image personnelle"

    state["source_widget"] = "Image personnelle"

    state.pop("dataset_widget", None)


def upload_changed():

    if state.get(
        f"uploaded_{state['upload_version']}"
    ) is None:

        clear_document()


# ==================================================
# MENU LATERAL
# ==================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">
            <div class="logo"></div>
            <div>
                <div class="brand-name">SmartDoc</div>
                <div class="brand-sub">
                    Scanner de documents
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.container(key="nav_menu"):

        navigation = [
            (
                "Scanner",
                "Scanner",
                ":material/document_scanner:"
            ),
            (
                "Analyse",
                "Analyse du document",
                ":material/analytics:"
            ),
            (
                "Performances",
                "Performances",
                ":material/bar_chart:"
            )
        ]

        for page_name, label, icon in navigation:

            st.button(
                label,
                icon=icon,
                width="stretch",
                key=f"nav_{page_name}",
                type=(
                    "primary"
                    if state["page"] == page_name
                    else "secondary"
                ),
                on_click=go,
                args=(page_name,)
            )


page = state["page"]


# ==================================================
# PAGE 1 : SCANNER
# ==================================================

if page == "Scanner":

    title_col, action_col = st.columns(
        [3, 1],
        vertical_alignment="center"
    )

    with title_col:

        st.title("Scanner un document")

        st.caption(
            "Correction de perspective et redressement automatique."
        )

    with action_col:

        st.button(
            "Nouveau document",
            icon=":material/add:",
            width="stretch",
            type="primary",
            on_click=reset_document
        )

    # ==================================================
    # IMPORTATION
    # ==================================================

    with st.container(
        border=True,
        key="panel_source"
    ):

        st.subheader("Importer un document")

        upload_col, source_col = st.columns(
            [2.2, 1],
            gap="medium"
        )

        with source_col:

            sources = [
                "Image personnelle",
                "Dataset SmartDoc"
            ]

            source = st.radio(
                "Source du document",
                sources,
                index=sources.index(
                    state["active_source"]
                ),
                key="source_widget"
            )

        if source != state["active_source"]:

            clear_document()

            state["upload_version"] += 1

            state["active_source"] = source

        with upload_col:

            if source == "Image personnelle":

                uploaded = st.file_uploader(
                    "Choisir une image",
                    type=["jpg", "jpeg", "png", "webp"],
                    key=f"uploaded_{state['upload_version']}",
                    on_change=upload_changed,
                    label_visibility="collapsed"
                )

                if uploaded is not None:

                    try:

                        uploaded.seek(0)

                        pil_image = ImageOps.exif_transpose(
                            Image.open(uploaded)
                        ).convert("RGB")

                        state["active_image"] = cv2.cvtColor(
                            np.array(pil_image),
                            cv2.COLOR_RGB2BGR
                        )

                        state["active_name"] = uploaded.name

                    except (
                        OSError,
                        ValueError,
                        cv2.error
                    ):

                        clear_document()

                        st.error(
                            "Impossible de lire cette image."
                        )

            else:

                paths = sorted(
                    p for p in (
                        ROOT / "dataset/original"
                    ).glob("*")

                    if p.is_file()

                    and p.suffix.lower() in {
                        ".png",
                        ".jpg",
                        ".jpeg",
                        ".webp"
                    }
                )

                if paths:

                    names = [
                        p.name for p in paths
                    ]

                    index = (
                        names.index(state["active_name"])
                        if state.get("active_name") in names
                        else 0
                    )

                    selected = st.selectbox(
                        "Image du dataset",
                        paths,
                        index=index,
                        format_func=lambda p: p.name,
                        key="dataset_widget"
                    )

                    loaded = cv2.imread(
                        str(selected)
                    )

                    if loaded is None:

                        clear_document()

                        st.error(
                            "Impossible de lire cette image."
                        )

                    else:

                        state["active_image"] = loaded

                        state["active_name"] = selected.name

                else:

                    clear_document()

                    st.warning(
                        "Dataset introuvable."
                    )

        image = state.get("active_image")

        if image is not None:

            st.caption(
                f"{state['active_name']} · "
                f"{image.shape[1]} × "
                f"{image.shape[0]} px"
            )

    # ==================================================
    # DEWARPING ACTIVE PAR DEFAUT
    # ==================================================

    curved_mode = st.checkbox(
        "Corriger les documents courbés",
        value=True,
        key="curved_mode_v2"
    )

    # Verification de la version de dewarping.py

    if curved_mode:

        from src import dewarping as dewarping_module

        if not hasattr(
            dewarping_module,
            "mask_paper"
        ):

            st.warning(
                "Ancienne version de dewarping.py détectée. "
                "Remplacez-la par la version contenant mask_paper."
            )

    # ==================================================
    # TRAITEMENT AUTOMATIQUE
    # ==================================================

    result = None

    failure = None

    if image is not None:

        image_key = (
            "dewarping-v2",

            image.shape,

            hashlib.sha256(
                image.tobytes()
            ).hexdigest(),

            curved_mode
        )

        try:

            if (
                state.get("image_key") != image_key

                or state.get("result") is None
            ):

                state.pop("result", None)

                with st.spinner(
                    "Correction du document..."
                ):

                    state["result"] = process(
                        image,
                        curved=curved_mode
                    )

                state["image_key"] = image_key

            result = state["result"]

            if result["corners"] is None:

                failure = (
                    "Détection automatique non concluante. "
                    "Sélectionnez les quatre coins manuellement."
                )

        except (
            ValueError,
            cv2.error
        ) as error:

            state.pop("result", None)

            failure = (
                f"Erreur de traitement : {error}"
            )

    # ==================================================
    # DIAGNOSTIC DU DEWARPING
    # ==================================================

    if image is not None:

        if not curved_mode:

            st.caption(
                "Dewarping désactivé : traitement standard."
            )

        elif failure is None and result is not None:

            if result.get("dewarped", False):

                dh, dw = result["straightened"].shape[:2]

                st.success(
                    f"Correction de la courbure appliquée : "
                    f"{dw} × {dh} px."
                )

            else:

                st.warning(
                    "Dewarping non concluant : "
                    "traitement standard conservé."
                )

    # ==================================================
    # SELECTION MANUELLE DES QUATRE COINS
    # ==================================================

    if image is not None:

        if state.get("manual_image_key") != image_key:

            state["manual_image_key"] = image_key

            state["manual_points"] = []

            state["manual_last_click"] = None

            state["manual_widget_version"] = (
                state.get("manual_widget_version", 0) + 1
            )

        with st.expander(
            "Ajuster manuellement les quatre coins",
            expanded=failure is not None
        ):

            if streamlit_image_coordinates is None:

                st.info(
                    "Installez streamlit-image-coordinates "
                    "pour sélectionner les coins."
                )

            else:

                st.caption(
                    "Cliquez dans l'ordre : "
                    "1. Haut gauche — "
                    "2. Haut droit — "
                    "3. Bas droit — "
                    "4. Bas gauche."
                )

                h, w = image.shape[:2]

                scale = min(
                    1.0,
                    640.0 / max(h, w)
                )

                pw = max(
                    1,
                    round(w * scale)
                )

                ph = max(
                    1,
                    round(h * scale)
                )

                display_image = cv2.resize(
                    image,
                    (pw, ph),
                    interpolation=cv2.INTER_AREA
                )

                points = state["manual_points"]

                pixels = np.array(
                    [
                        (
                            round(x * (pw - 1)),
                            round(y * (ph - 1))
                        )
                        for x, y in points
                    ],
                    dtype=np.int32
                ).reshape(-1, 2)

                if len(pixels) >= 2:

                    cv2.polylines(
                        display_image,
                        [pixels],
                        len(pixels) == 4,
                        (0, 220, 0),
                        2
                    )

                for i, (x, y) in enumerate(pixels):

                    cv2.circle(
                        display_image,
                        (int(x), int(y)),
                        6,
                        (0, 70, 255),
                        -1
                    )

                    cv2.putText(
                        display_image,
                        str(i + 1),
                        (
                            int(x) + 9,
                            max(12, int(y) - 9)
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 70, 255),
                        2
                    )

                clicked = streamlit_image_coordinates(
                    Image.fromarray(
                        to_rgb(display_image)
                    ),
                    key=(
                        f"manual_click_"
                        f"{state['manual_widget_version']}"
                    )
                )

                if clicked is not None and len(points) < 4:

                    token = (
                        clicked.get("time"),
                        clicked.get("x"),
                        clicked.get("y")
                    )

                    if token != state["manual_last_click"]:

                        state["manual_last_click"] = token

                        width = max(
                            1,
                            int(clicked.get("width") or pw)
                        )

                        height = max(
                            1,
                            int(clicked.get("height") or ph)
                        )

                        x = float(
                            np.clip(
                                clicked["x"]
                                / max(1, width - 1),
                                0,
                                1
                            )
                        )

                        y = float(
                            np.clip(
                                clicked["y"]
                                / max(1, height - 1),
                                0,
                                1
                            )
                        )

                        state["manual_points"] = (
                            points + [(x, y)]
                        )

                        st.rerun()

                st.caption(
                    f"Coins sélectionnés : {len(points)}/4"
                )

                reset_col, apply_col, auto_col = (
                    st.columns(3)
                )

                with reset_col:

                    if st.button(
                        "Effacer les points",
                        key="manual_reset"
                    ):

                        state["manual_points"] = []

                        state["manual_last_click"] = None

                        state["manual_widget_version"] += 1

                        st.rerun()

                with apply_col:

                    apply_manual = st.button(
                        "Corriger avec ces coins",
                        type="primary",
                        disabled=len(points) != 4,
                        key="manual_apply"
                    )

                with auto_col:

                    if st.button(
                        "Revenir en automatique",
                        key="manual_auto"
                    ):

                        state.pop("result", None)

                        state.pop("image_key", None)

                        state["manual_points"] = []

                        state["manual_last_click"] = None

                        state["manual_widget_version"] += 1

                        st.rerun()

                if apply_manual:

                    corners = np.array(
                        [
                            (
                                x * (w - 1),
                                y * (h - 1)
                            )
                            for x, y in points
                        ],
                        dtype=np.float32
                    )

                    if (
                        not cv2.isContourConvex(corners)

                        or abs(
                            cv2.contourArea(corners)
                        ) < 0.04 * h * w

                        or min(
                            np.linalg.norm(
                                np.roll(
                                    corners,
                                    -1,
                                    axis=0
                                ) - corners,
                                axis=1
                            )
                        ) < 5
                    ):

                        st.error(
                            "Les points ne forment pas "
                            "un document valide."
                        )

                    else:

                        try:

                            with st.spinner(
                                "Correction manuelle..."
                            ):

                                manual_result = process(
                                    image,
                                    manual_corners=corners,
                                    curved=curved_mode
                                )

                            if manual_result.get("corners") is None:

                                raise ValueError(
                                    "Les coins n'ont pas été acceptés."
                                )

                            state["result"] = manual_result

                            state["image_key"] = image_key

                            st.rerun()

                        except (
                            ValueError,
                            cv2.error
                        ) as error:

                            st.error(
                                f"Correction manuelle impossible : {error}"
                            )

                if (
                    result is not None

                    and result.get("corner_method") == "manual"
                ):

                    st.caption(
                        "Le résultat utilise les coins "
                        "sélectionnés manuellement."
                    )

    # ==================================================
    # MODE DE RENDU ET EXPORTATION
    # ==================================================

    with st.container(
        border=True,
        key="panel_export"
    ):

        render_col, format_col, download_col = st.columns(
            [2.4, 1, 1.35],
            gap="medium",
            vertical_alignment="bottom"
        )

        with render_col:

            modes = [
                "Couleur",
                "Niveaux de gris",
                "Noir et blanc"
            ]

            mode = st.radio(
                "Mode de rendu",
                modes,
                index=modes.index(
                    state["render_mode"]
                ),
                horizontal=True,
                format_func=lambda m: (
                    "Gris"
                    if m == "Niveaux de gris"
                    else m
                ),
                key="render_widget"
            )

            state["render_mode"] = mode

        with format_col:

            formats = [
                "PNG",
                "JPEG",
                "PDF"
            ]

            fmt = st.selectbox(
                "Format d'export",
                formats,
                index=formats.index(
                    state["export_format"]
                ),
                key="format_widget"
            )

            state["export_format"] = fmt

        final_image = None

        if result is not None and failure is None:

            if mode == "Couleur":

                if "enhanced_color" not in result:

                    result["enhanced_color"] = enhance_color(
                        result["straightened"]
                    )

                final_image = result["enhanced_color"]

            elif mode == "Niveaux de gris":

                final_image = result["sharpened"]

            else:

                final_image = result["scanned"]

        with download_col:

            if final_image is not None:

                data, extension, mime = export_document(
                    final_image,
                    fmt
                )

                st.download_button(
                    label=f"Télécharger {fmt}",
                    data=data,
                    file_name=f"document_corrige.{extension}",
                    mime=mime,
                    type="primary",
                    width="stretch",
                    icon=":material/download:"
                )

            else:

                st.button(
                    "Télécharger",
                    disabled=True,
                    width="stretch",
                    icon=":material/download:"
                )

    # ==================================================
    # MESSAGE DE RESULTAT
    # ==================================================

    if failure:

        st.warning(failure)

    elif final_image is not None:

        if "sharpness" not in result:

            result["sharpness"] = estimate_sharpness(
                result["straightened"]
            )

        sharpness = result["sharpness"]

        if sharpness < BLUR_THRESHOLD:

            st.warning(
                f"Document redressé, mais netteté faible "
                f"(score : {sharpness:.1f}). "
                "Reprenez la photo avec une meilleure mise au point."
            )

        else:

            st.markdown(
                '<div class="status-ok">'
                '✓ Document corrigé avec succès'
                '</div>',
                unsafe_allow_html=True
            )

            st.caption(
                f"Score indicatif de netteté : {sharpness:.1f}"
            )

    # ==================================================
    # AFFICHAGE AVANT / APRES
    # ==================================================

    original_col, corrected_col = st.columns(
        2,
        gap="medium"
    )

    with original_col:

        with st.container(
            border=True,
            key="panel_original"
        ):

            st.subheader("Image originale")

            if image is not None:

                st.image(
                    to_rgb(image),
                    width="stretch"
                )

            else:

                empty_preview(
                    "Importez une photo"
                )

    with corrected_col:

        with st.container(
            border=True,
            key="panel_corrected"
        ):

            st.subheader("Document corrigé")

            if final_image is not None:

                st.image(
                    to_rgb(final_image),
                    width="stretch"
                )

            else:

                empty_preview(
                    "Le résultat apparaîtra ici"
                )

    # ==================================================
    # INDICATEURS
    # ==================================================

    if final_image is not None:

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Coins détectés",
            len(result["corners"])
        )

        c2.metric(
            "Rotation",
            f"{result['angle']:.2f}°"
        )

        c3.metric(
            "Segments de Hough",
            0
            if result["lines"] is None
            else len(result["lines"])
        )

        c4.metric(
            "Résolution",
            f"{final_image.shape[1]} × "
            f"{final_image.shape[0]}"
        )

        st.button(
            "Voir les étapes du traitement",
            icon=":material/arrow_forward:",
            on_click=go,
            args=("Analyse",)
        )


# ==================================================
# PAGE 2 : ANALYSE DU DOCUMENT
# ==================================================

elif page == "Analyse":

    st.title("Analyse du document")

    result = state.get("result")

    if result is None:

        st.info(
            "Importez un document dans la page Scanner."
        )

        st.button(
            "Ouvrir le scanner",
            on_click=go,
            args=("Scanner",),
            type="primary"
        )

    else:

        st.caption(
            f"Document analysé : "
            f"{state.get('active_name', '')}"
        )

        tab1, tab2, tab3, tab4 = st.tabs([
            "1. Prétraitement",
            "2. Extraction des caractéristiques",
            "3. Transformation",
            "4. Redressement"
        ])

        # ==============================================
        # PRETRAITEMENT
        # ==============================================

        with tab1:

            with st.container(
                border=True,
                key="panel_analysis"
            ):

                st.caption(
                    "Lissage gaussien et détection "
                    "des contours par Canny."
                )

                col1, col2, col3 = st.columns(3)

                col1.image(
                    preview(result["gray"]),
                    caption="Niveaux de gris",
                    width="stretch"
                )

                col2.image(
                    preview(result["blurred"]),
                    caption="Gaussian Blur",
                    width="stretch"
                )

                col3.image(
                    preview(result["edges"]),
                    caption="Canny",
                    width="stretch"
                )

        # ==============================================
        # EXTRACTION DES CARACTERISTIQUES
        # ==============================================

        with tab2:

            st.caption(
                "Transformée de Hough et recherche "
                "du contour quadrilatère."
            )

            col1, col2 = st.columns(2)

            col1.image(
                preview(result["hough"]),
                caption="Segments de Hough",
                width="stretch"
            )

            if "corner_image" in result:

                col2.image(
                    preview(result["corner_image"]),
                    caption="Quatre coins du document",
                    width="stretch"
                )

                with st.expander(
                    "Coordonnées des quatre coins"
                ):

                    corners_df = pd.DataFrame(
                        np.asarray(
                            result["corners"]
                        ).reshape(4, 2),

                        index=[
                            "P1", "P2", "P3", "P4"
                        ],

                        columns=["X", "Y"]
                    )

                    st.dataframe(
                        corners_df,
                        width="stretch"
                    )

            else:

                col2.warning(
                    "Aucun quadrilatère détecté."
                )

        # ==============================================
        # TRANSFORMATION
        # ==============================================

        with tab3:

            if "corrected" in result:

                st.caption(
                    "Calcul de la matrice de transformation "
                    "projective et application de warpPerspective."
                )

                col1, col2 = st.columns(2)

                col1.image(
                    preview(state["active_image"]),
                    caption="Perspective originale",
                    width="stretch"
                )

                col2.image(
                    preview(result["corrected"]),
                    caption="Perspective corrigée",
                    width="stretch"
                )

                with st.expander(
                    "Matrice d'homographie"
                ):

                    st.latex(r"""
                    \lambda
                    \begin{bmatrix}
                    x'\\y'\\1
                    \end{bmatrix}
                    =
                    H
                    \begin{bmatrix}
                    x\\y\\1
                    \end{bmatrix}
                    """)

                    st.dataframe(
                        pd.DataFrame(
                            result["matrix"]
                        ),
                        width="stretch"
                    )

            else:

                st.warning(
                    "La transformation nécessite "
                    "quatre coins valides."
                )

        # ==============================================
        # REDRESSEMENT
        # ==============================================

        with tab4:

            if "straightened" in result:

                st.caption(
                    f"Rotation de correction : "
                    f"{result['angle']:.2f}°"
                )

                col1, col2 = st.columns(2)

                col1.image(
                    preview(result["corrected"]),
                    caption="Avant redressement",
                    width="stretch"
                )

                col2.image(
                    preview(result["straightened"]),
                    caption="Après redressement",
                    width="stretch"
                )

                with st.expander(
                    "Amélioration de la lisibilité",
                    expanded=True
                ):

                    col1, col2, col3 = st.columns(3)

                    col1.image(
                        preview(result["contrast"]),
                        caption="Wiener et CLAHE",
                        width="stretch"
                    )

                    col2.image(
                        preview(result["sharpened"]),
                        caption="Netteté améliorée",
                        width="stretch"
                    )

                    col3.image(
                        preview(result["scanned"]),
                        caption="Noir et blanc",
                        width="stretch"
                    )

            else:

                st.info(
                    "Aucun document corrigé disponible."
                )


# ==================================================
# PAGE 3 : EVALUATION DES PERFORMANCES
# ==================================================

elif page == "Performances":

    st.title("Évaluation des performances")

    st.caption(
        "Résultats mesurés sur l'échantillon SmartDoc."
    )

    results_path = (
        ROOT / "outputs/evaluation/results.csv"
    )

    graph_path = (
        ROOT / "outputs/evaluation/evaluation_dashboard.png"
    )

    if not results_path.exists():

        st.warning(
            "Exécutez le script evaluation.py "
            "pour générer les résultats."
        )

    else:

        df = pd.read_csv(results_path)

        required_columns = {
            "image",
            "detected",
            "success",
            "iou",
            "time_ms",
            "type",
            "corner_error"
        }

        if (
            df.empty

            or not required_columns.issubset(df.columns)
        ):

            st.error(
                "Fichier d'évaluation vide ou incompatible."
            )

            st.stop()

        success = (
            df["success"]
            .astype(str)
            .str.lower()
            .eq("true")
        )

        detected = (
            df["detected"]
            .astype(str)
            .str.lower()
            .eq("true")
        )

        total = len(df)

        count = int(detected.sum())

        good = int(success.sum())

        # ==============================================
        # INDICATEURS PRINCIPAUX
        # ==============================================

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Images évaluées",
            total
        )

        c2.metric(
            "Taux de réussite",
            f"{good / total:.2%}"
        )

        c3.metric(
            "IoU moyen",
            f"{df['iou'].mean():.3f}"
        )

        c4.metric(
            "Temps moyen",
            f"{df['time_ms'].mean():.2f} ms"
        )

        # ==============================================
        # GRAPHIQUES
        # ==============================================

        col1, col2 = st.columns(
            2,
            gap="medium"
        )

        with col1:

            with st.container(
                border=True,
                key="panel_detection"
            ):

                st.subheader(
                    "Résultats de la détection"
                )

                counts = pd.DataFrame({
                    "Statut": [
                        "Réussites",
                        "Échecs"
                    ],

                    "Images": [
                        good,
                        total - good
                    ]
                })

                donut = alt.Chart(
                    counts

                ).mark_arc(
                    innerRadius=55,
                    outerRadius=85

                ).encode(

                    theta=alt.Theta(
                        "Images:Q"
                    ),

                    color=alt.Color(
                        "Statut:N",

                        scale=alt.Scale(
                            domain=[
                                "Réussites",
                                "Échecs"
                            ],

                            range=[
                                "#15966B",
                                "#DC5663"
                            ]
                        ),

                        legend=alt.Legend(
                            orient="bottom",
                            title=None
                        )
                    ),

                    tooltip=[
                        "Statut:N",
                        "Images:Q"
                    ]
                )

                center = alt.Chart(

                    pd.DataFrame({
                        "text": [
                            f"{good / total:.1%}"
                        ]
                    })

                ).mark_text(
                    fontSize=22,
                    fontWeight="bold",
                    color="#24243A"

                ).encode(
                    text="text:N"
                )

                st.altair_chart(
                    (donut + center).properties(
                        height=200
                    ),
                    width="stretch",
                    theme=None
                )

                st.caption(
                    f"{good} réussites · "
                    f"{total - good} échec(s) · "
                    f"{count} documents détectés"
                )

        # IoU par type de document

        with col2:

            with st.container(
                border=True,
                key="panel_iou"
            ):

                st.subheader(
                    "IoU par type de document"
                )

                types = {
                    "datasheet001": "Fiches techniques",
                    "letter001": "Lettres",
                    "magazine001": "Magazines"
                }

                by_type = df.groupby(
                    "type",
                    as_index=False
                )["iou"].mean()

                by_type["Document"] = (
                    by_type["type"].replace(types)
                )

                chart = alt.Chart(

                    by_type

                ).mark_bar(
                    color="#7355D8",
                    cornerRadiusEnd=5

                ).encode(

                    x=alt.X(
                        "iou:Q",
                        title="IoU moyen",

                        scale=alt.Scale(
                            domain=[0, 1]
                        ),

                        axis=alt.Axis(
                            format="%"
                        )
                    ),

                    y=alt.Y(
                        "Document:N",
                        title=None
                    ),

                    tooltip=[
                        alt.Tooltip("Document:N"),

                        alt.Tooltip(
                            "iou:Q",
                            format=".2%"
                        )
                    ]

                ).properties(
                    height=200
                )

                st.altair_chart(
                    chart,
                    width="stretch"
                )

                st.caption(
                    "Recouvrement entre le contour détecté "
                    "et l'annotation réelle."
                )

        # ==============================================
        # INDICATEURS COMPLEMENTAIRES
        # ==============================================

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Taux de détection",
            f"{count / total:.2%}"
        )

        c2.metric(
            "Détections correctes",
            f"{good}/{total}"
        )

        c3.metric(
            "Erreur moyenne des coins",
            f"{df['corner_error'].mean():.2f} px"
        )

        # ==============================================
        # GRAPHIQUES DETAILLES
        # ==============================================

        if graph_path.exists():

            with st.expander(
                "Afficher les graphiques détaillés"
            ):

                st.image(
                    str(graph_path),
                    width="stretch"
                )

        # ==============================================
        # TABLEAU DES RESULTATS
        # ==============================================

        with st.container(
            border=True,
            key="panel_results"
        ):

            st.subheader(
                "Résultats détaillés"
            )

            col1, col2 = st.columns(2)

            with col1:

                filter_status = st.selectbox(
                    "Filtrer les résultats",
                    [
                        "Toutes les images",
                        "Réussites",
                        "Échecs"
                    ]
                )

            with col2:

                query = st.text_input(
                    "Rechercher une image"
                )

            filtered = df.copy()

            if filter_status == "Réussites":

                filtered = filtered.loc[success]

            elif filter_status == "Échecs":

                filtered = filtered.loc[~success]

            if query:

                filtered = filtered[
                    filtered["image"]
                    .astype(str)
                    .str.contains(
                        query,
                        case=False,
                        regex=False,
                        na=False
                    )
                ]

            st.dataframe(
                filtered,
                width="stretch",
                hide_index=True,

                column_config={
                    "image": "Image",

                    "type": "Type de document",

                    "detected": "Détecté",

                    "success": "Réussi",

                    "iou": st.column_config.NumberColumn(
                        "IoU",
                        format="%.3f"
                    ),

                    "corner_error": st.column_config.NumberColumn(
                        "Erreur (px)",
                        format="%.2f"
                    ),

                    "time_ms": st.column_config.NumberColumn(
                        "Temps (ms)",
                        format="%.2f"
                    )
                }
            )

            st.download_button(
                "Télécharger les résultats CSV",
                data=results_path.read_bytes(),
                file_name="evaluation_results.csv",
                mime="text/csv",
                type="primary",
                icon=":material/download:"
            )

        st.caption(
            "L'échantillon SmartDoc a également servi "
            "pendant l'optimisation de l'algorithme."
        )