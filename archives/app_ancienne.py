import streamlit as st
import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps

from src.preprocessing import preprocess_image
from src.corner_detection import (
    detect_hough_lines,
    detect_document_corners,
    draw_document_corners
)

from src.perspective import correct_perspective
from src.straightening import straighten_document
from src.enhancement import enhance_document


# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SmartDoc Scanner",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed"
)

ROOT = Path(__file__).resolve().parent


# ==========================================
# DESIGN LAVANDE ET VIOLET
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #E3E1EF;
    color: #29243D;
}

[data-testid="stHeader"] {
    background-color: #E3E1EF;
}

.block-container {
    max-width: 1600px;
    padding: 2rem 2.5rem;
}

/* Titres */

h1, h2, h3 {
    color: #29243D !important;
    letter-spacing: -0.8px;
    font-weight: 700;
}

h1 {
    font-size: 32px !important;
}

h2 {
    font-size: 23px !important;
}

h3 {
    font-size: 18px !important;
}

/* Logo */

.brand {
    font-size: 30px;
    font-weight: 800;
    color: #29243D;
    letter-spacing: -1px;
}

.brand span {
    color: #7554C6;
}

/* Cartes et panneaux */

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #F3F0FA;
    border: 1px solid #CEC8E1 !important;
    border-radius: 18px !important;
}

[class*="st-key-panel_"] {
    background-color: #F3F0FA;
    border-radius: 18px;
}

/* Cartes des indicateurs */

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #F3F0FA, #EAE4F7);
    border: 1px solid #CEC8E1;
    border-radius: 15px;
    padding: 20px;
    box-shadow: 0 4px 15px rgba(76, 48, 130, 0.08);
}

[data-testid="stMetricValue"] {
    color: #6843BA !important;
    font-size: 28px !important;
    font-weight: 750;
}

[data-testid="stMetricLabel"] {
    color: #5A526E;
}

/* Importation */

[data-testid="stFileUploaderDropzone"] {
    background-color: #E9E3F5;
    border: 1.5px dashed #A99BCF;
    border-radius: 12px;
    padding: 20px;
}

/* Boutons */

.stDownloadButton button {
    background-color: #6843BA !important;
    color: #FFFFFF !important;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 12px 20px;
    box-shadow: 0 3px 10px rgba(104, 67, 186, 0.16);
}

.stDownloadButton button:hover {
    background-color: #52339A !important;
}

/* Apercus */

.preview-empty {
    height: 350px;
    border: 1px solid #C9C0DF;
    border-radius: 12px;
    background-color: #DCD6ED;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    color: #655879;
    text-align: center;
}

.sheet {
    width: 70px;
    height: 95px;
    border: 2px solid #A697C3;
    border-radius: 6px;
    background-color: #F3F0FA;
    margin-bottom: 20px;
}

.sheet-lines {
    margin: 20px 12px;
    height: 55px;
    background: repeating-linear-gradient(
        to bottom,
        #B8ACD2 0px,
        #B8ACD2 2px,
        transparent 2px,
        transparent 11px
    );
}

[data-testid="stImage"] img {
    border-radius: 10px;
}

/* Progression */

.stProgress > div > div > div > div {
    background-color: #7554C6;
}

/* Separateurs */

hr {
    border-color: #CAC3DC !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# FONCTIONS UTILITAIRES
# ==========================================

def to_rgb(image):

    if image.ndim == 3:
        return cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

    return image


def create_preview(image):

    picture = Image.fromarray(
        to_rgb(image)
    ).convert("RGB")

    picture.thumbnail((660, 790))

    canvas = Image.new(
        "RGB",
        (700, 830),
        "#DCD6ED"
    )

    x = (700 - picture.width) // 2
    y = (830 - picture.height) // 2

    canvas.paste(picture, (x, y))

    return canvas


def empty_preview(message):

    st.markdown(f"""
    <div class="preview-empty">
        <div class="sheet">
            <div class="sheet-lines"></div>
        </div>
        {message}
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# NAVIGATION
# ==========================================

logo, navigation = st.columns([1, 2])

with logo:

    st.markdown(
        '<div class="brand"><span>▣</span> SmartDoc</div>',
        unsafe_allow_html=True
    )

with navigation:

    page = st.radio(
        "Navigation",
        ["Scanner", "Évaluation"],
        horizontal=True,
        label_visibility="collapsed"
    )

st.divider()


# ==========================================
# PAGE 1 : SCANNER
# ==========================================

if page == "Scanner":

    st.title("Scanner un document")

    st.caption(
        "Correction de perspective et amélioration de la lisibilité."
    )

    controls, workspace = st.columns(
        [1, 2.8],
        gap="large"
    )

    image = None
    image_name = None

    # ======================================
    # PARAMETRES DU SCANNER
    # ======================================

    with controls:

        with st.container(
            border=True,
            key="panel_document"
        ):

            st.subheader("Document")

            source = st.radio(
                "Source de l'image",
                [
                    "Image personnelle",
                    "Dataset SmartDoc"
                ]
            )

            if source == "Image personnelle":

                uploaded_file = st.file_uploader(
                    "Importer une image",
                    type=["jpg", "jpeg", "png", "webp"]
                )

                if uploaded_file is not None:

                    try:

                        pil_image = ImageOps.exif_transpose(
                            Image.open(uploaded_file)
                        ).convert("RGB")

                        image = cv2.cvtColor(
                            np.array(pil_image),
                            cv2.COLOR_RGB2BGR
                        )

                        image_name = uploaded_file.name

                    except (OSError, ValueError):

                        st.error("Image invalide.")

            else:

                images = sorted(
                    (ROOT / "dataset/original").glob("*.png")
                )

                if images:

                    selected = st.selectbox(
                        "Document SmartDoc",
                        images,
                        format_func=lambda path: path.name
                    )

                    image = cv2.imread(str(selected))

                    image_name = selected.name

                else:

                    st.warning("Dataset introuvable.")

        with st.container(
            border=True,
            key="panel_mode"
        ):

            st.subheader("Mode de rendu")

            mode = st.radio(
                "Mode",
                [
                    "Couleur",
                    "Niveaux de gris",
                    "Noir et blanc"
                ],
                label_visibility="collapsed"
            )

            show_steps = st.checkbox(
                "Afficher les étapes du traitement",
                value=False
            )

        if image is not None:

            with st.container(
                border=True,
                key="panel_info"
            ):

                st.subheader("Informations du fichier")

                st.write(image_name)

                st.caption(
                    f"{image.shape[1]} × {image.shape[0]} pixels"
                )

        else:

            st.caption(
                "Utilisez une photo nette avec les "
                "quatre coins du document visibles."
            )

    # ======================================
    # TRAITEMENT DU DOCUMENT
    # ======================================

    final_image = None
    failure = None

    if image is not None:

        with st.spinner("Correction du document..."):

            try:

                gray, blurred, edges = preprocess_image(
                    image
                )

                hough_image, lines = detect_hough_lines(
                    image,
                    edges
                )

                corners = detect_document_corners(
                    edges,
                    image
                )

                if corners is None:

                    failure = (
                        "Document non détecté. "
                        "Vérifiez que les quatre coins sont visibles."
                    )

                else:

                    corner_image = draw_document_corners(
                        image,
                        corners
                    )

                    corrected, matrix = correct_perspective(
                        image,
                        corners
                    )

                    straightened, angle = straighten_document(
                        corrected
                    )

                    gray_doc, contrast, sharpened, scanned = (
                        enhance_document(straightened)
                    )

                    if mode == "Couleur":

                        final_image = straightened

                    elif mode == "Niveaux de gris":

                        final_image = sharpened

                    else:

                        final_image = scanned

            except (ValueError, cv2.error) as error:

                failure = str(error)

    # ======================================
    # ESPACE DE TRAVAIL
    # ======================================

    with workspace:

        if failure:

            st.warning(failure)

        with st.container(
            border=True,
            key="panel_preview"
        ):

            title_col, download_col = st.columns([2, 1])

            with title_col:

                st.subheader("Aperçu du document")

                if final_image is not None:

                    st.caption("Correction terminée.")

            with download_col:

                if final_image is not None:

                    success, buffer = cv2.imencode(
                        ".png",
                        final_image
                    )

                    if success:

                        st.download_button(
                            "Télécharger PNG",
                            data=buffer.tobytes(),
                            file_name="document_corrige.png",
                            mime="image/png",
                            width="stretch"
                        )

                else:

                    st.button(
                        "Télécharger PNG",
                        disabled=True,
                        width="stretch"
                    )

            before, after = st.columns(2)

            with before:

                st.markdown("**Image originale**")

                if image is not None:

                    st.image(
                        create_preview(image),
                        width="stretch"
                    )

                else:

                    empty_preview(
                        "Aucune image importée"
                    )

            with after:

                st.markdown("**Document corrigé**")

                if final_image is not None:

                    st.image(
                        create_preview(final_image),
                        width="stretch"
                    )

                else:

                    empty_preview(
                        "Le résultat apparaîtra ici"
                    )

        # ==================================
        # INDICATEURS
        # ==================================

        if final_image is not None:

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Coins détectés",
                len(corners)
            )

            c2.metric(
                "Rotation",
                f"{angle:.2f}°"
            )

            c3.metric(
                "Segments Hough",
                0 if lines is None else len(lines)
            )

            c4.metric(
                "Résolution",
                f"{final_image.shape[1]} × "
                f"{final_image.shape[0]}"
            )

            # ==================================
            # VISUALISATION DES ETAPES
            # ==================================

            if show_steps:

                with st.container(
                    border=True,
                    key="panel_steps"
                ):

                    st.subheader("Étapes du traitement")

                    tab1, tab2, tab3, tab4 = st.tabs([
                        "Prétraitement",
                        "Extraction",
                        "Correction",
                        "Amélioration"
                    ])

                    with tab1:

                        a, b, c = st.columns(3)

                        a.image(
                            gray,
                            caption="Niveaux de gris"
                        )

                        b.image(
                            blurred,
                            caption="Gaussian Blur"
                        )

                        c.image(
                            edges,
                            caption="Canny"
                        )

                    with tab2:

                        a, b = st.columns(2)

                        a.image(
                            to_rgb(hough_image),
                            caption="Transformée de Hough"
                        )

                        b.image(
                            to_rgb(corner_image),
                            caption="Quatre coins détectés"
                        )

                    with tab3:

                        a, b = st.columns(2)

                        a.image(
                            to_rgb(corrected),
                            caption="Perspective corrigée"
                        )

                        b.image(
                            to_rgb(straightened),
                            caption="Redressement automatique"
                        )

                        with st.expander(
                            "Matrice d'homographie"
                        ):

                            st.write(matrix)

                    with tab4:

                        a, b, c = st.columns(3)

                        a.image(
                            contrast,
                            caption="Contraste CLAHE"
                        )

                        b.image(
                            sharpened,
                            caption="Netteté améliorée"
                        )

                        c.image(
                            scanned,
                            caption="Noir et blanc"
                        )


# ==========================================
# PAGE 2 : EVALUATION
# ==========================================

elif page == "Évaluation":

    st.title("Évaluation des performances")

    st.caption(
        "Analyse des résultats sur le dataset SmartDoc."
    )

    results_path = (
        ROOT / "outputs/evaluation/results.csv"
    )

    graph_path = (
        ROOT / "outputs/evaluation/evaluation_dashboard.png"
    )

    if results_path.exists():

        df = pd.read_csv(results_path)

        if df.empty:

            st.warning("Le fichier des résultats est vide.")

            st.stop()

        success = (
            df["success"].astype(str).str.lower() == "true"
        )

        detected = (
            df["detected"].astype(str).str.lower() == "true"
        )

        # INDICATEURS PRINCIPAUX

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Images évaluées",
            len(df)
        )

        c2.metric(
            "Taux de réussite",
            f"{success.mean() * 100:.2f}%"
        )

        c3.metric(
            "IoU moyen",
            f"{df['iou'].mean():.3f}"
        )

        c4.metric(
            "Temps moyen",
            f"{df['time_ms'].mean():.2f} ms"
        )

        # GRAPHIQUES

        chart1, chart2 = st.columns(2)

        with chart1:

            with st.container(
                border=True,
                key="panel_detection"
            ):

                st.subheader("Détection des documents")

                total = len(df)

                detected_count = int(detected.sum())

                failed_count = total - detected_count

                detection_rate = (
                    detected_count / total * 100
                )

                failure_rate = (
                    failed_count / total * 100
                )

                st.markdown(
                    f"**Documents détectés : "
                    f"{detected_count}/{total} "
                    f"({detection_rate:.2f}%)**"
                )

                st.progress(detected_count / total)

                st.markdown(
                    f"**Documents non détectés : "
                    f"{failed_count}/{total} "
                    f"({failure_rate:.2f}%)**"
                )

                st.progress(failed_count / total)

        with chart2:

            with st.container(
                border=True,
                key="panel_iou"
            ):

                st.subheader("IoU par type de document")

                iou_data = df.groupby("type")[
                    "iou"
                ].mean()

                iou_data = iou_data.rename(index={
                    "datasheet001": "Fiches techniques",
                    "letter001": "Lettres",
                    "magazine001": "Magazines"
                })

                st.bar_chart(
                    iou_data,
                    color="#7554C6",
                    height=250
                )

        # INDICATEURS COMPLEMENTAIRES

        c1, c2 = st.columns(2)

        c1.metric(
            "Détections correctes",
            int(success.sum())
        )

        c2.metric(
            "Erreur moyenne des coins",
            f"{df['corner_error'].mean():.2f} px"
        )

        # GRAPHIQUES COMPLETS

        with st.expander(
            "Afficher les graphiques détaillés"
        ):

            if graph_path.exists():

                st.image(
                    str(graph_path),
                    width="stretch"
                )

        # TABLEAU DES RESULTATS

        with st.container(
            border=True,
            key="panel_results"
        ):

            st.subheader("Résultats détaillés")

            st.dataframe(
                df,
                width="stretch",
                hide_index=True
            )

            st.download_button(
                "Télécharger les résultats CSV",
                data=results_path.read_bytes(),
                file_name="evaluation_results.csv",
                mime="text/csv"
            )

        st.caption(
            "Ces performances concernent l'échantillon SmartDoc "
            "utilisé pendant l'optimisation de l'algorithme."
        )

    else:

        st.warning(
            "Exécutez le programme d'évaluation."
        )


# ==========================================
# PIED DE PAGE
# ==========================================

st.divider()

st.caption(
    "SmartDoc — Vision artificielle — Sujet 11"
)