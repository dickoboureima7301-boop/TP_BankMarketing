# TP – Streamlit et Machine Learning : Bank Marketing

Application web interactive qui analyse les données d'une campagne marketing bancaire,
entraîne trois modèles de classification et prédit la souscription d'un client
à un dépôt bancaire à terme.

- **Parcours** : Ingénierie de données / Intelligence artificielle (IA)
- **Enseignant** : Solemane COULIBALY
- **Auteur** : Boureïma Dicko

## Contenu du dépôt

```text
TP_BankMarketing/
|-- app.py                  # Application Streamlit (6 pages)
|-- bank_classes.py         # Classes BankDataset, DataVisualizer, BankModel (bonus POO)
|-- TP_BankMarketing.ipynb  # Notebook : réponses aux questions de la fiche de TP
|-- data/
|   `-- bank-full.csv       # Jeu de données (UCI)
|-- captures/               # Captures d'écran de l'application
|-- requirements.txt
`-- README.md
```

## Où trouver les réponses aux questions ?

Dans le notebook **[`TP_BankMarketing.ipynb`](TP_BankMarketing.ipynb)** : une section par exercice,
avec les questions de la fiche, le code, les résultats et les captures de l'application.

## Résultats principaux

| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression (`C=1`) | 0,883 | 0,000 | 0,000 | 0,000 |
| Decision Tree (`max_depth=6`) | 0,883 | 0,286 | 0,002 | 0,004 |
| **Random Forest** (`n_estimators=200`) | 0,877 | 0,456 | 0,261 | **0,332** |

- Seuls **11,7 %** des clients souscrivent : les classes sont **déséquilibrées**.
- L'accuracy est trompeuse : la régression logistique obtient la meilleure accuracy sans détecter aucun souscripteur.
- Modèle retenu : **Random Forest** (meilleur F1-score, stable en validation croisée : 0,307 ± 0,014).

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (PowerShell)
# source .venv/bin/activate       # macOS / Linux
python -m pip install -r requirements.txt
```

## Lancer l'application

Depuis le dossier du projet :

```bash
python -m streamlit run app.py
```

(ou `streamlit run app.py` si la commande est reconnue). L'application s'ouvre sur <http://localhost:8501>.

Parcours conseillé : **Données** → **Visualisation** → **Apprentissage** (cliquer sur
« Entraîner les 3 modèles ») → **Évaluation** → **Prédiction**.

## Ouvrir le notebook

Dans VS Code : ouvrir `TP_BankMarketing.ipynb`, choisir le noyau du `.venv`, puis « Run All ».
Le notebook doit être exécuté **depuis ce dossier** (le chemin des données est relatif : `data/bank-full.csv`).

## Pages de l'application

| Page | Contenu |
|---|---|
| Accueil | Présentation, indicateurs clés |
| Données | Aperçu, dimensions, statistiques, valeurs manquantes, filtre sur l'âge |
| Visualisation | Quatre graphiques Plotly |
| Apprentissage | Choix du modèle et de son hyperparamètre, entraînement |
| Évaluation | Tableau des performances, comparaison graphique, matrice de confusion |
| Prédiction | Formulaire (`st.form`) : classe prédite et probabilité |

## Choix méthodologiques

- Découpage 80 % / 20 % stratifié, `random_state=42`.
- `Pipeline` : `StandardScaler` (variables numériques) + `OneHotEncoder(handle_unknown="ignore")` (variables catégorielles).
- Le prétraitement est ajusté **uniquement sur l'entraînement** (pas de fuite d'information).
- La modalité `unknown` est conservée comme une modalité à part entière.
- Hyperparamètres : `C` (régression logistique), `max_depth` (arbre), `n_estimators` (forêt).

## Données

Moro, S., Rita, P. & Cortez, P. (2014). *Bank Marketing*. UCI Machine Learning Repository.
<https://archive.ics.uci.edu/dataset/222/bank+marketing>
(45 211 observations, 17 variables ; 7 variables explicatives retenues pour le TP : `age`, `job`, `marital`, `education`, `balance`, `housing`, `loan` ; cible : `y`).
