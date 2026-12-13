"""
app.py – Bank Marketing : Machine Learning Dashboard
====================================================
TP « Streamlit et Machine Learning » – Solemane COULIBALY

Lancer l'application depuis le dossier TP_BankMarketing :
    streamlit run app.py

Structure attendue :
    TP_BankMarketing/
    |-- app.py
    |-- bank_classes.py      (classes BankDataset, DataVisualizer, BankModel)
    |-- data/bank-full.csv
    |-- requirements.txt
    `-- README.md
"""

import io
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from bank_classes import (
    FEATURES,
    MODEL_NAMES,
    BankDataset,
    BankModel,
    DataVisualizer,
    make_estimator,
)

# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
st.set_page_config(page_title="Bank Marketing – ML", page_icon="🏦", layout="wide")

# Chemin RELATIF à app.py : fonctionne sur n'importe quelle machine.
DATA_PATH = Path(__file__).parent / "data" / "bank-full.csv"

DEFAULT_PARAMS = {"C": 1.0, "max_depth": 6, "n_estimators": 200}
# Hyperparamètre configurable pour chaque modèle (tableau de l'exercice 5)
PARAM_OF = {"Logistic Regression": "C", "Decision Tree": "max_depth",
            "Random Forest": "n_estimators"}

# Libellés français pour l'affichage (le modèle, lui, garde les codes anglais du fichier).
LABELS = {
    "job": {
        "admin.": "Administratif", "blue-collar": "Ouvrier", "entrepreneur": "Entrepreneur",
        "housemaid": "Employé de maison", "management": "Cadre", "retired": "Retraité",
        "self-employed": "Indépendant", "services": "Services", "student": "Étudiant",
        "technician": "Technicien", "unemployed": "Sans emploi", "unknown": "Inconnu",
    },
    "marital": {"divorced": "Divorcé(e)", "married": "Marié(e)", "single": "Célibataire"},
    "education": {
        "primary": "Primaire", "secondary": "Secondaire", "tertiary": "Supérieur",
        "unknown": "Inconnu",
    },
    "yesno": {"yes": "Oui", "no": "Non"},
}

# Profils prédéfinis pour tester rapidement (le sujet demande au moins trois profils)
PROFILS = {
    "Personnalisé": None,
    "P1 – Technicien (exemple du sujet)": dict(
        age=35, job="technician", marital="married", education="tertiary",
        balance=2500, housing="no", loan="no"),
    "P2 – Étudiant": dict(
        age=22, job="student", marital="single", education="secondary",
        balance=300, housing="no", loan="no"),
    "P3 – Retraité": dict(
        age=67, job="retired", marital="married", education="secondary",
        balance=8000, housing="no", loan="no"),
    "P4 – Ouvrier endetté": dict(
        age=45, job="blue-collar", marital="married", education="primary",
        balance=-200, housing="yes", loan="yes"),
}


# ----------------------------------------------------------------------
# OUTILS D'AFFICHAGE (compatibles avec plusieurs versions de Streamlit)
# ----------------------------------------------------------------------
def show_df(data, **kwargs):
    """Affiche un tableau en pleine largeur (gère les anciennes et nouvelles versions)."""
    try:
        st.dataframe(data, width="stretch", **kwargs)
    except Exception:
        st.dataframe(data, use_container_width=True, **kwargs)


def show_fig(fig):
    """Affiche un graphique Plotly en pleine largeur."""
    try:
        st.plotly_chart(fig, width="stretch")
    except Exception:
        st.plotly_chart(fig, use_container_width=True)


def fmt_int(n) -> str:
    """45211 -> '45 211' (format français)."""
    return f"{int(n):,}".replace(",", " ")


# ----------------------------------------------------------------------
# CHARGEMENT DES DONNÉES
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement des données…")
def get_dataset(path_or_name: str, content: Optional[bytes] = None) -> BankDataset:
    """Charge le jeu de données une seule fois (mis en cache)."""
    source = io.BytesIO(content) if content is not None else path_or_name
    return BankDataset(source).load()


if DATA_PATH.exists():
    dataset = get_dataset(str(DATA_PATH))
else:
    # Plan B : téléversement du fichier (st.file_uploader, cité dans les indications du TP)
    st.title("🏦 Bank Marketing – Machine Learning")
    st.warning(
        f"Fichier introuvable : `{DATA_PATH}`.\n\n"
        "Placez `bank-full.csv` dans le dossier `data/` ou téléversez-le ci-dessous."
    )
    uploaded = st.file_uploader("Téléverser bank-full.csv", type="csv")
    if uploaded is None:
        st.stop()
    try:
        dataset = get_dataset(uploaded.name, uploaded.getvalue())
    except Exception as err:  # fichier invalide (mauvais séparateur, colonnes absentes…)
        st.error(f"Fichier invalide : {err}")
        st.stop()

df = dataset.df
dataset_key = f"{len(df)}-{dataset.raw_shape}"

# Découpage train/test : calculé une fois, conservé entre les pages
if st.session_state.get("split_key") != dataset_key:
    st.session_state["split"] = dataset.prepare(test_size=0.2, random_state=42)
    st.session_state["split_key"] = dataset_key
    st.session_state["models"] = {}  # nouvelles données => anciens modèles invalides
X_train, X_test, y_train, y_test = st.session_state["split"]

viz = DataVisualizer(df, dataset.target)

# ----------------------------------------------------------------------
# EN-TÊTE ET MENU LATÉRAL
# ----------------------------------------------------------------------
st.title("🏦 Bank Marketing – Machine Learning")
st.header("Machine Learning Dashboard")

menu = st.sidebar.radio(
    "Navigation",
    ["Accueil", "Données", "Visualisation", "Apprentissage", "Évaluation", "Prédiction"],
)

if "models" not in st.session_state:
    st.session_state["models"] = {}
trained = st.session_state["models"]
st.sidebar.divider()
st.sidebar.caption(f"Modèles entraînés : {len(trained)} / {len(MODEL_NAMES)}")

# ----------------------------------------------------------------------
# PAGE 1 – ACCUEIL
# ----------------------------------------------------------------------
if menu == "Accueil":
    st.subheader("Bienvenue dans l'application")
    st.write(
        "Application d'analyse et de prédiction des souscriptions bancaires : "
        "un client va-t-il souscrire à un dépôt bancaire à terme ?"
    )

    col1, col2 = st.columns(2)
    col1.metric("Clients", fmt_int(len(df)))
    col2.metric("Variables retenues", len(FEATURES) + 1)  # 7 explicatives + la cible

    st.markdown(
        """
        ### Parcours conseillé
        1. **Données** : explorer le jeu de données.
        2. **Visualisation** : lire les graphiques.
        3. **Apprentissage** : entraîner les modèles.
        4. **Évaluation** : comparer les performances.
        5. **Prédiction** : tester un nouveau client.
        """
    )

    st.markdown("### Variables retenues")
    show_df(pd.DataFrame({
        "Variable": ["age", "job", "marital", "education", "balance", "housing", "loan", "y"],
        "Description": [
            "Âge du client", "Profession", "Situation matrimoniale", "Niveau d'études",
            "Solde bancaire moyen", "Crédit immobilier", "Prêt personnel",
            "Souscription bancaire (cible)",
        ],
        "Type": ["Numérique", "Catégorielle", "Catégorielle", "Catégorielle",
                 "Numérique", "Catégorielle", "Catégorielle", "Cible"],
    }), hide_index=True)

# ----------------------------------------------------------------------
# PAGE 2 – DONNÉES  (Exercice 2)
# ----------------------------------------------------------------------
elif menu == "Données":
    st.subheader("Exploration des données")

    st.markdown("#### Aperçu des 10 premières observations")
    show_df(df.head(10))

    n_lignes, n_colonnes = df.shape
    c1, c2 = st.columns(2)
    c1.metric("Lignes (clients)", fmt_int(n_lignes))
    c2.metric("Colonnes", n_colonnes)
    st.caption(
        f"Fichier d'origine : {fmt_int(dataset.raw_shape[0])} lignes × "
        f"{dataset.raw_shape[1]} colonnes. Seules 8 colonnes sont retenues pour le TP."
    )

    st.markdown("#### Statistiques descriptives")
    st.write("**Variables numériques**")
    show_df(df[dataset.numerical_features].describe())
    st.write("**Variables catégorielles** (`top` = modalité la plus fréquente)")
    show_df(df[dataset.categorical_features + [dataset.target]].describe().astype(str))

    st.markdown("#### Valeurs manquantes")
    manquantes = df.isnull().sum().rename("Valeurs manquantes").to_frame()
    c1, c2 = st.columns(2)
    with c1:
        show_df(manquantes)
        st.caption(f"Total de valeurs manquantes (NaN) : {int(manquantes.iloc[:, 0].sum())}")
    with c2:
        st.write("**Attention : `unknown` n'est pas un NaN.**")
        st.caption("`isnull()` ne détecte pas la modalité texte « unknown ». La voici :")
        show_df(dataset.unknown_counts())

    st.markdown("#### Filtrer par âge")
    age_min, age_max = int(df["age"].min()), int(df["age"].max())
    tranche = st.slider("Tranche d'âge", age_min, age_max, (age_min, age_max))
    filtre = df[df["age"].between(tranche[0], tranche[1])]
    st.write(f"**{fmt_int(len(filtre))}** clients ({len(filtre) / len(df):.1%} du total).")
    show_df(filtre)

    st.divider()
    st.markdown("#### Réponses aux questions Q1 à Q3")
    n_oui = int((df[dataset.target] == "yes").sum())
    q1, q2, q3 = st.columns(3)
    q1.metric("Q1 – Clients", fmt_int(len(df)))
    q2.metric("Q2 – Numériques / catégorielles",
              f"{len(dataset.numerical_features)} / {len(dataset.categorical_features)}")
    q3.metric("Q3 – Ayant souscrit", f"{dataset.positive_rate:.2%}",
              help=f"{fmt_int(n_oui)} clients sur {fmt_int(len(df))}")
    st.write(f"- **Numériques** : {', '.join(dataset.numerical_features)}")
    st.write(f"- **Catégorielles** : {', '.join(dataset.categorical_features)}")

# ----------------------------------------------------------------------
# PAGE 3 – VISUALISATION  (Exercice 3)
# ----------------------------------------------------------------------
elif menu == "Visualisation":
    st.subheader("Analyse graphique")

    taux_job = dataset.rate_by("job")
    solde = dataset.balance_summary()

    col_a, col_b = st.columns(2)
    with col_a:
        show_fig(viz.pie())
        repartition = df[dataset.target].value_counts()
        st.write(
            f"**Q4 – Classe majoritaire** : « {repartition.idxmax()} » "
            f"({repartition.max() / len(df):.1%} des clients)."
        )
    with col_b:
        show_fig(viz.histogram("age", nbins=30))
        st.write(
            f"Âge moyen : **{df['age'].mean():.1f} ans** — "
            f"médian : **{df['age'].median():.0f} ans**."
        )

    show_fig(viz.bar_rate_by(taux_job))
    top3 = taux_job.head(3)
    st.write("**Q5 – Professions au taux de souscription le plus élevé** : " + " ; ".join(
        f"{r.job} ({r.taux:.1f} %, {fmt_int(r.effectif)} clients)" for r in top3.itertuples()))
    with st.expander("Voir le tableau complet des taux par profession"):
        show_df(taux_job, hide_index=True)

    show_fig(viz.boxplot("balance"))
    st.write(
        f"**Q6 – Solde bancaire** : médiane de **{solde.loc['yes', 'Médiane']:,.0f}** chez les "
        f"souscripteurs contre **{solde.loc['no', 'Médiane']:,.0f}** chez les non-souscripteurs."
    )
    show_df(solde)
    st.caption("L'axe est zoomé entre les percentiles 1 et 99 pour la lisibilité ; "
               "aucune donnée n'est supprimée.")

# ----------------------------------------------------------------------
# PAGE 4 – APPRENTISSAGE  (Exercices 4 et 5)
# ----------------------------------------------------------------------
elif menu == "Apprentissage":
    st.subheader("Apprentissage automatique")

    st.markdown("#### Prétraitement (Exercice 4)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Entraînement (80 %)", fmt_int(len(X_train)))
    c2.metric("Test (20 %)", fmt_int(len(X_test)))
    c3.metric("Part de « oui » (train / test)",
              f"{y_train.mean():.1%} / {y_test.mean():.1%}")
    with st.expander("Que fait le prétraitement ?"):
        st.markdown(
            """
            - **Cible** : `no` → 0, `yes` → 1.
            - **Variables numériques** (`age`, `balance`) : `StandardScaler` (moyenne 0, écart-type 1).
            - **Variables catégorielles** : `OneHotEncoder(handle_unknown="ignore")`.
            - **Découpage** : `test_size=0.2`, `random_state=42`, `stratify=y`.
            - Le prétraitement est **ajusté sur l'entraînement uniquement** (le `Pipeline` le garantit),
              afin d'éviter toute **fuite d'information** (*data leakage*).
            """
        )

    st.markdown("#### Configuration de l'apprentissage (Exercice 5)")
    algo = st.selectbox("Algorithme", MODEL_NAMES)

    if algo == "Logistic Regression":
        value = st.select_slider(
            "C (inverse de la régularisation : petit C = modèle plus contraint)",
            options=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0], value=DEFAULT_PARAMS["C"])
        params = {"C": value}
    elif algo == "Decision Tree":
        value = st.slider("max_depth (profondeur maximale)", 2, 30, DEFAULT_PARAMS["max_depth"])
        params = {"max_depth": value}
    else:
        value = st.slider("n_estimators (nombre d'arbres)", 50, 500,
                          DEFAULT_PARAMS["n_estimators"], step=50)
        params = {"n_estimators": value}

    def train_model(name: str, hyperparams: dict) -> float:
        model = BankModel(name, make_estimator(name, **hyperparams),
                          dataset.numerical_features, dataset.categorical_features,
                          params=hyperparams)
        debut = time.perf_counter()
        model.train(X_train, y_train)
        model.train_seconds = time.perf_counter() - debut
        st.session_state["models"][name] = model
        return model.train_seconds

    col_btn1, col_btn2 = st.columns(2)
    if col_btn1.button("Valider la configuration et entraîner", type="primary"):
        with st.spinner(f"Entraînement de {algo}…"):
            duree = train_model(algo, params)
        st.success(f"{algo} entraîné en {duree:.1f} s avec {params}.")

    if col_btn2.button("Entraîner les 3 modèles (valeurs par défaut)"):
        with st.spinner("Entraînement des trois modèles…"):
            for nom in MODEL_NAMES:
                cle = PARAM_OF[nom]
                train_model(nom, {cle: DEFAULT_PARAMS[cle]})
        st.success("Les trois modèles sont entraînés (C=1, max_depth=6, n_estimators=200).")

    st.markdown("#### Modèles entraînés")
    if st.session_state["models"]:
        show_df(pd.DataFrame([
            {"Modèle": m.name, "Hyperparamètre": ", ".join(f"{k}={v}" for k, v in m.params.items()),
             "Durée (s)": round(m.train_seconds or 0, 2)}
            for m in st.session_state["models"].values()
        ]), hide_index=True)
        st.caption("Les modèles sont conservés (`st.session_state`) quand vous changez de page.")
    else:
        st.info("Aucun modèle entraîné pour l'instant.")

# ----------------------------------------------------------------------
# PAGE 5 – ÉVALUATION  (Exercice 6)
# ----------------------------------------------------------------------
elif menu == "Évaluation":
    st.subheader("Évaluation des modèles")

    if not trained:
        st.warning("Aucun modèle entraîné. Rendez-vous dans la page **Apprentissage**.")
    else:
        if len(trained) < len(MODEL_NAMES):
            manquants = [n for n in MODEL_NAMES if n not in trained]
            st.info("Pour comparer les trois modèles, entraînez aussi : " + ", ".join(manquants))

        results = pd.DataFrame([m.evaluate(X_test, y_test) for m in trained.values()])
        metriques = BankModel.METRICS
        baseline = 1 - y_test.mean()

        st.markdown("#### Table 3 – Synthèse des performances (ensemble de test)")
        show_df(
            results.style.format({c: "{:.3f}" for c in metriques})
            .highlight_max(subset=metriques, props="background-color: #2e7d32; color: white; font-weight: bold;"),
            hide_index=True,
        )
        st.caption(
            f"Référence : un modèle qui répond toujours « non » a une accuracy de {baseline:.3f}. "
            "Une accuracy proche de cette valeur n'est pas un bon signe."
        )
        st.download_button("Télécharger la table (CSV)", results.round(4).to_csv(index=False),
                           file_name="synthese_performances.csv", mime="text/csv")

        st.markdown("#### Comparaison graphique")
        show_fig(DataVisualizer.comparison(results))

        best_acc = results.loc[results["Accuracy"].idxmax(), "Modèle"]
        best_f1 = results.loc[results["F1-score"].idxmax(), "Modèle"]
        c1, c2 = st.columns(2)
        c1.metric("Q8 – Meilleure accuracy", best_acc)
        c2.metric("Q9 – Meilleur F1-score", best_f1)

        st.markdown("#### Matrice de confusion")
        choix = st.selectbox("Choisir un modèle", list(trained.keys()))
        cm = trained[choix].confusion(X_test, y_test)
        vn, fp, fn, vp = cm.ravel()

        col_cm, col_txt = st.columns([3, 2])
        with col_cm:
            show_fig(DataVisualizer.confusion(cm, f"Matrice de confusion – {choix}"))
        with col_txt:
            st.write("**Lecture**")
            show_df(pd.DataFrame({
                "Cas": ["Vrais négatifs (VN)", "Faux positifs (FP)",
                        "Faux négatifs (FN)", "Vrais positifs (VP)"],
                "Effectif": [vn, fp, fn, vp],
                "Sens": ["Non-souscripteur bien identifié", "Fausse alerte",
                         "Souscripteur manqué", "Souscripteur détecté"],
            }), hide_index=True)
            st.caption(f"Souscripteurs réels dans le test : {fmt_int(fn + vp)}.")

# ----------------------------------------------------------------------
# PAGE 6 – PRÉDICTION  (Exercice 7)
# ----------------------------------------------------------------------
elif menu == "Prédiction":
    st.subheader("Prédiction pour un nouveau client")

    if not trained:
        st.warning("Aucun modèle entraîné. Rendez-vous dans la page **Apprentissage**.")
    else:
        preset_name = st.selectbox("Profil prédéfini (pour tester rapidement)", list(PROFILS))
        base = PROFILS[preset_name] or PROFILS["P1 – Technicien (exemple du sujet)"]

        def options(column: str) -> list:
            return sorted(df[column].dropna().unique())

        def idx(column: str, value: str) -> int:
            return options(column).index(value)

        with st.form("form_prediction"):
            col1, col2 = st.columns(2)
            with col1:
                age = st.number_input("Âge", 18, 100, int(base["age"]))
                job = st.selectbox("Profession", options("job"), index=idx("job", base["job"]),
                                   format_func=lambda v: LABELS["job"].get(v, v))
                marital = st.selectbox("Situation matrimoniale", options("marital"),
                                       index=idx("marital", base["marital"]),
                                       format_func=lambda v: LABELS["marital"].get(v, v))
                education = st.selectbox("Niveau d'études", options("education"),
                                         index=idx("education", base["education"]),
                                         format_func=lambda v: LABELS["education"].get(v, v))
            with col2:
                balance = st.number_input("Solde bancaire (€)", value=int(base["balance"]), step=100)
                housing = st.selectbox("Crédit immobilier", options("housing"),
                                       index=idx("housing", base["housing"]),
                                       format_func=lambda v: LABELS["yesno"].get(v, v))
                loan = st.selectbox("Prêt personnel", options("loan"),
                                    index=idx("loan", base["loan"]),
                                    format_func=lambda v: LABELS["yesno"].get(v, v))
                model_name = st.selectbox("Modèle utilisé", list(trained.keys()))
            submitted = st.form_submit_button("Prédire la souscription", type="primary")

        if submitted:
            # Mêmes colonnes, dans le même ordre, que les données d'entraînement
            client = pd.DataFrame([{
                "age": age, "job": job, "marital": marital, "education": education,
                "balance": balance, "housing": housing, "loan": loan,
            }])[FEATURES]

            model = trained[model_name]
            classe = int(model.predict(client)[0])
            proba = float(model.predict_proba(client)[0][1])
            base_rate = dataset.positive_rate

            st.divider()
            if classe == 1:
                st.success("### Souscription : Oui")
            else:
                st.info("### Souscription : Non")

            c1, c2 = st.columns(2)
            c1.metric("Probabilité de souscription", f"{proba:.1%}")
            c2.metric("Taux moyen dans les données", f"{base_rate:.1%}",
                      delta=f"× {proba / base_rate:.1f} par rapport à la moyenne",
                      delta_color="off")
            st.progress(min(max(proba, 0.0), 1.0))
            st.caption(
                f"Modèle : {model_name}. La classe « Oui » n'est prédite que si la probabilité "
                "dépasse 50 %. Comme seuls ≈ 12 % des clients souscrivent, comparez aussi la "
                "probabilité au taux moyen."
            )

            with st.expander("Comparer avec les autres modèles entraînés"):
                show_df(pd.DataFrame([{
                    "Modèle": n,
                    "Classe prédite": "Oui" if int(m.predict(client)[0]) == 1 else "Non",
                    "P(souscription)": f"{m.predict_proba(client)[0][1]:.1%}",
                } for n, m in trained.items()]), hide_index=True)

# ----------------------------------------------------------------------
else:
    st.error("Page inconnue.")
