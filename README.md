# SetFit – French Sentiment Analysis

## 1. Présentation du projet

Ce projet porte sur la classification des sentiments de critiques de films en français à l'aide de **SetFit (Sentence Transformer Fine-tuning)**.

L'objectif est d'étudier les performances de SetFit dans un contexte de *Few-Shot Learning*, c'est-à-dire avec un nombre limité d'exemples annotés pour l'entraînement.

Le projet utilise le dataset **Allociné**, composé de critiques de films positives et négatives.

## 2. Technologies utilisées

- Python
- SetFit
- Sentence Transformers
- PyTorch
- Hugging Face Datasets
- Scikit-learn
- Pandas, NumPy, Matplotlib
- Jupyter Notebook
- VS Code

## 3. Dataset

Le dataset utilisé contient des critiques de films en français avec deux classes :

| Label | Sentiment |
|---|---|
| 0 | Négatif |
| 1 | Positif |

Le dataset est réparti en trois ensembles :

- **Train** : 7,996 exemples après nettoyage.
- **Development (Dev)** : 2,000 exemples.
- **Test** : 4,000 exemples.

Un nettoyage des données a été effectué afin d'éviter les doublons exacts entre les ensembles d'entraînement et de test.

## 4. Méthodologie

Le projet utilise SetFit, une approche de Few-Shot Learning qui combine deux étapes :

1. **Fine-tuning contrastif** : adaptation d'un Sentence Transformer à partir de paires de phrases.
2. **Classification** : entraînement d'une tête de classification sur les représentations vectorielles obtenues.

### Modèle pré-entraîné

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

### Expériences Few-Shot

Cinq tailles d'échantillons ont été testées :

- 8 exemples par classe
- 16 exemples par classe
- 32 exemples par classe
- 64 exemples par classe
- 256 exemples par classe

Les ensembles d'entraînement sont équilibrés entre les deux classes.

## 5. Configuration expérimentale

Les expériences ont été réalisées avec :

- **Environnement** : VS Code et Jupyter Notebook
- **GPU** : NVIDIA GeForce GTX 1650 (4 GB VRAM)
- **Nombre d'époques** : 1
- **Nombre d'itérations** : 20
- **Longueur maximale des séquences** : 256 tokens
- **Seed** : 42

## 6. Résultats

Les performances finales sur l'ensemble de test sont présentées ci-dessous.

| Exemples par classe | Accuracy | Precision | Recall | F1-score |
|---:|---:|---:|---:|---:|
| 8 | 81.50% | 84.81% | 76.75% | 80.58% |
| 16 | 81.55% | 84.18% | 77.70% | 80.81% |
| 32 | 82.22% | 88.66% | 73.90% | 80.61% |
| 64 | 82.38% | 86.94% | 76.20% | 81.22% |
| 256 | **84.82%** | **89.11%** | **79.35%** | **83.95%** |

Le meilleur résultat est obtenu avec **256 exemples par classe**, avec une accuracy de 84.82% et un F1-score de 83.95%.

Les graphiques de comparaison sont disponibles dans le dossier `notebooks/`.

## 7. Structure du projet

```text
SetFit-French-Sentiment-Analysis/
│
├── data/
│   ├── train.csv
│   ├── dev.csv
│   └── test.csv
│
├── notebooks/
│   ├── SetFit_Sentiment_Classification.ipynb
│   ├── accuracy_comparison.png
│   ├── f1_comparison.png
│   ├── final_results.csv
│   └── setfit_results.csv
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 8. Installation et exécution

### Prérequis

- Python 3.10 ou version compatible avec les dépendances du projet.
- Git.
- Jupyter Notebook.

### Cloner le dépôt

```bash
git clone https://github.com/besmala-akr/SetFit-French-Sentiment-Analysis.git
cd SetFit-French-Sentiment-Analysis
```

### Installer les dépendances

```bash
pip install -r requirements.txt
```

### Lancer le notebook

Ouvrir le projet dans VS Code, sélectionner un environnement Python compatible, puis ouvrir :

`notebooks/SetFit_Sentiment_Classification.ipynb`

Exécuter les cellules dans l'ordre pour reproduire les expériences.

**Remarque :** Les modèles entraînés et les checkpoints ne sont pas inclus dans ce dépôt en raison de leur taille. L'exécution des expériences nécessite donc de réentraîner les modèles.

## 9. Analyse des erreurs

Une analyse qualitative d'exemples mal classifiés a permis d'observer plusieurs difficultés :

- Les critiques contenant des sentiments mixtes.
- L'ironie et le sarcasme.
- La dépendance au contexte.
- Les critiques longues avec une polarité exprimée principalement à la fin.

## 10. Conclusion

Ce projet montre que SetFit permet d'obtenir de bonnes performances pour la classification de sentiments en français avec un nombre limité d'exemples annotés.

Les résultats indiquent une amélioration globale lorsque la taille de l'échantillon d'entraînement augmente, avec les meilleures performances obtenues à 256 exemples par classe.

## Références

Tunstall et al. (2022). *Efficient Few-Shot Learning Without Prompts*.  
https://arxiv.org/abs/2209.11055

**Dataset :** Allociné – French movie reviews.
