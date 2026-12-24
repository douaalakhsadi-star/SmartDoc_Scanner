# SmartDoc Scanner

## Présentation du projet

SmartDoc Scanner est une application intelligente de numérisation
de documents basée sur les techniques de vision artificielle
et de traitement d'images.

Elle permet de transformer une photographie de document en
un document numérique corrigé, redressé et amélioré.

Ce projet est réalisé dans le cadre du module Vision Artificielle
à l'École Marocaine des Sciences de l'Ingénieur (EMSI).

Année universitaire : 2026-2027
Niveau : 5IAD G2
Encadrante : Mme Houda HARKAT

## Objectifs

- Détecter automatiquement les quatre coins d'un document.
- Corriger les déformations de perspective.
- Redresser les documents inclinés.
- Atténuer les déformations des feuilles courbées.
- Améliorer le contraste et la lisibilité.
- Exporter les documents numérisés.
- Évaluer les performances de l'algorithme.

## Fonctionnalités

- Importation d'images personnelles.
- Utilisation du dataset SmartDoc.
- Détection automatique des contours.
- Ajustement manuel des quatre coins.
- Correction de perspective.
- Correction de la rotation.
- Correction des documents courbés (dewarping).
- Amélioration de la netteté.
- Réduction des effets d'éclairage.
- Modes couleur, niveaux de gris et noir et blanc.
- Exportation aux formats PNG, JPEG et PDF.
- Visualisation des étapes de traitement.
- Tableau de bord des performances.

## Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Langage de programmation |
| OpenCV | Traitement d'images |
| NumPy | Calcul matriciel |
| SciPy | Traitement numérique et géométrique |
| Streamlit | Interface utilisateur |
| Pandas | Analyse des résultats |
| Matplotlib | Visualisation des performances |
| Pillow | Manipulation et exportation des images |
| Altair | Graphiques interactifs |

## Architecture du projet

```text
SmartDoc_Scanner/
│
├── .streamlit/
│   └── config.toml
│
├── dataset/
│   ├── original/
│   ├── public/
│   ├── synthetic/
│   └── annotations/
│       └── ground_truth.json
│
├── src/
│   ├── preprocessing.py
│   ├── corner_detection.py
│   ├── perspective.py
│   ├── straightening.py
│   ├── enhancement.py
│   └── evaluation.py
│
├── outputs/
│   └── evaluation/
│
├── tests/
│   └── verify_annotations.py
│
├── archives/
├── app.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Chaîne de traitement

1. Acquisition de l'image originale.
2. Prétraitement et conversion en niveaux de gris.
3. Filtrage gaussien.
4. Détection des contours avec Canny.
5. Détection des lignes avec la transformée de Hough.
6. Recherche et validation des quatre coins.
7. Transformation de perspective par homographie.
8. Correction de la rotation.
9. Correction de la courbure si nécessaire.
10. Amélioration du contraste et de la netteté.
11. Exportation du document final.

## Installation

### Cloner le repository

```bash
git clone https://github.com/douaalakhsadi-star/SmartDoc_Scanner.git
cd SmartDoc_Scanner
```

### Créer un environnement virtuel

```bash
python -m venv .venv
```

### Activer l'environnement sous Windows

```powershell
.\.venv\Scripts\Activate.ps1
```

### Installer les dépendances

```bash
python -m pip install -r requirements.txt
```

## Lancement de l'application

```bash
streamlit run app.py
```

L'application est accessible à l'adresse :

http://localhost:8501

## Interface utilisateur

L'application contient trois pages principales :

### Scanner

Importation, correction, amélioration et exportation
des documents numérisés.

### Analyse du document

Visualisation des différentes étapes de traitement
et des transformations appliquées à l'image.

### Performances

Présentation des résultats expérimentaux,
des indicateurs de qualité et des graphiques d'évaluation.

## Évaluation des performances

L'algorithme a été évalué sur un échantillon de 60 images
annotées du dataset SmartDoc, comprenant des lettres,
des magazines et des fiches techniques.

### Résultats expérimentaux de référence

| Indicateur | Résultat |
|---|---:|
| Nombre d'images évaluées | 60 |
| Documents détectés | 60 |
| Détections correctes | 60/60 |
| Taux de détection | 100 % |
| Taux de réussite | 100 % |
| IoU moyen | 0.969 |
| Erreur moyenne des coins | 6.39 pixels |
| Temps moyen de traitement | 1576.44 ms |

Une détection est considérée comme correcte lorsque
son IoU est supérieur ou égal à 0.80 et que le traitement
s'exécute sans erreur.

Ces résultats concernent uniquement l'échantillon évalué.
Le temps d'exécution dépend de la configuration matérielle.

### Graphiques d'évaluation

![Evaluation des performances](outputs/evaluation/evaluation_dashboard.png)

### Exécuter l'évaluation

```bash
python -m src.evaluation
```

Les résultats sont enregistrés dans :

- outputs/evaluation/results.csv
- outputs/evaluation/evaluation_dashboard.png

## Limites

- Les images fortement floues peuvent rester illisibles.
- Les ombres importantes peuvent perturber la détection.
- Les documents fortement courbés peuvent nécessiter
  une correction manuelle.
- Une partie du document située hors de l'image
  ne peut pas être récupérée.
- Des tests sur un jeu de données indépendant sont
  nécessaires pour confirmer la généralisation des résultats.

## Perspectives

- Intégration de la reconnaissance de caractères (OCR).
- Extraction automatique des informations.
- Classification des documents.
- Numérisation de plusieurs pages.
- Développement d'une application mobile.
- Optimisation du temps de traitement.
- Évaluation sur un dataset indépendant plus large.

## Conclusion

SmartDoc Scanner propose une solution de numérisation
automatique de documents utilisant les méthodes classiques
de vision artificielle.

Les résultats expérimentaux montrent une bonne précision
de détection sur l'échantillon étudié ainsi qu'une amélioration
visuelle des documents traités.

Ce projet illustre l'application pratique des techniques
de traitement d'images à la digitalisation des documents.