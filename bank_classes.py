"""
bank_classes.py
===============
Exercice bonus (POO) du TP « Streamlit et Machine Learning – Bank Marketing ».

Ce module regroupe la logique « métier » (données, graphiques, modèles).
L'interface Streamlit (app.py) ne fait qu'appeler ces classes.

    BankDataset     -> charger, décrire et préparer les données
    DataVisualizer  -> produire les graphiques Plotly
    BankModel       -> entraîner, prédire et évaluer un modèle

Pourquoi séparer ?
- Une classe = une responsabilité : le code est plus lisible et testable.
- Le même module est réutilisable dans le notebook ET dans l'application.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ----------------------------------------------------------------------
# Constantes du TP
# ----------------------------------------------------------------------
FEATURES = ["age", "job", "marital", "education", "balance", "housing", "loan"]
TARGET = "y"
RANDOM_STATE = 42
MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest"]


def make_estimator(name: str, **params):
    """Fabrique le classificateur demandé (non entraîné).

    Hyperparamètres du TP : C (régression), max_depth (arbre), n_estimators (forêt).
    """
    if name == "Logistic Regression":
        return LogisticRegression(C=params.get("C", 1.0), max_iter=1000)
    if name == "Decision Tree":
        return DecisionTreeClassifier(
            max_depth=params.get("max_depth", 6), random_state=RANDOM_STATE
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=params.get("n_estimators", 200),
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    raise ValueError(f"Modèle inconnu : {name}")


# ----------------------------------------------------------------------
# 1) Données
# ----------------------------------------------------------------------
class BankDataset:
    """Charge, décrit et prépare le jeu de données Bank Marketing."""

    def __init__(self, source, features=FEATURES, target=TARGET, sep=";"):
        # `source` : chemin du fichier OU objet fichier (ex. : téléversement Streamlit)
        self._source = source
        self._features = list(features)
        self._target = target
        self._sep = sep
        self._raw_shape = None
        self._df = None  # attribut « privé » : rempli par load()

    # --- accès contrôlé (encapsulation) ---
    @property
    def df(self) -> pd.DataFrame:
        if self._df is None:
            raise RuntimeError("Données non chargées : appelez d'abord load().")
        return self._df

    @property
    def features(self) -> list:
        return list(self._features)

    @property
    def target(self) -> str:
        return self._target

    @property
    def raw_shape(self) -> tuple:
        """Dimensions du fichier d'origine (avant sélection des colonnes)."""
        return self._raw_shape

    @property
    def numerical_features(self) -> list:
        return self.df[self._features].select_dtypes(include="number").columns.tolist()

    @property
    def categorical_features(self) -> list:
        return self.df[self._features].select_dtypes(exclude="number").columns.tolist()

    @property
    def positive_rate(self) -> float:
        """Part de clients ayant souscrit (entre 0 et 1)."""
        return float((self.df[self._target] == "yes").mean())

    # --- méthodes demandées par le sujet ---
    def load(self):
        if isinstance(self._source, (str, Path)) and not Path(self._source).exists():
            raise FileNotFoundError(f"Fichier introuvable : {self._source}")
        brut = pd.read_csv(self._source, sep=self._sep)
        self._raw_shape = brut.shape
        missing = [c for c in self._features + [self._target] if c not in brut.columns]
        if missing:
            raise ValueError(f"Colonnes absentes du fichier : {missing}")
        self._df = brut[self._features + [self._target]].copy()
        return self  # permet BankDataset(...).load()

    def describe(self) -> pd.DataFrame:
        return self.df.describe(include="all")

    def prepare(self, test_size: float = 0.2, random_state: int = RANDOM_STATE):
        """Sépare X / y, encode la cible (0/1) et découpe en train/test (stratifié)."""
        X = self.df[self._features]
        y = self.df[self._target].map({"no": 0, "yes": 1})
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

    # --- aides pour répondre aux questions du TP ---
    def unknown_counts(self) -> pd.DataFrame:
        """Nombre de modalités 'unknown' par variable catégorielle."""
        data = {c: int((self.df[c] == "unknown").sum()) for c in self.categorical_features
                if c != self._target}
        out = pd.Series(data, name="Modalités 'unknown'").to_frame()
        out["Pourcentage (%)"] = (out["Modalités 'unknown'"] / len(self.df) * 100).round(2)
        return out

    def rate_by(self, column: str) -> pd.DataFrame:
        """Taux de souscription (%) et effectif par modalité d'une variable."""
        return (
            self.df.assign(y_num=self.df[self._target].map({"no": 0, "yes": 1}))
            .groupby(column)["y_num"]
            .agg(taux="mean", effectif="size")
            .assign(taux=lambda t: (t["taux"] * 100).round(2))
            .sort_values("taux", ascending=False)
            .reset_index()
        )

    def balance_summary(self) -> pd.DataFrame:
        out = self.df.groupby(self._target)["balance"].agg(["count", "mean", "median"])
        out.columns = ["Effectif", "Moyenne", "Médiane"]
        return out


# ----------------------------------------------------------------------
# 2) Graphiques
# ----------------------------------------------------------------------
class DataVisualizer:
    """Produit les graphiques Plotly à partir d'un DataFrame."""

    COLORS = {"no": "#4C78A8", "yes": "#54A24B"}

    def __init__(self, df: pd.DataFrame, target: str = TARGET):
        self._df = df
        self._target = target

    def pie(self):
        fig = px.pie(
            self._df, names=self._target, hole=0.4,
            title="1. Distribution des souscriptions",
            color=self._target, color_discrete_map=self.COLORS,
        )
        fig.update_traces(textinfo="percent+label")
        return fig

    def histogram(self, column: str = "age", nbins: int = 30):
        fig = px.histogram(
            self._df, x=column, nbins=nbins,
            title="2. Distribution de l'âge des clients",
            labels={column: "Âge (années)"},
            color_discrete_sequence=["#4C78A8"],
        )
        fig.update_layout(yaxis_title="Nombre de clients", bargap=0.05)
        return fig

    def bar_rate_by(self, rates: pd.DataFrame, column: str = "job"):
        fig = px.bar(
            rates, x=column, y="taux", text="taux",
            title="3. Taux de souscription par profession",
            labels={column: "Profession", "taux": "Taux de souscription (%)"},
            color_discrete_sequence=["#4C78A8"],
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(xaxis_tickangle=-35)
        return fig

    def boxplot(self, column: str = "balance"):
        # Zoom sur les percentiles 1-99 : aucune donnée supprimée, seulement la fenêtre.
        bas, haut = self._df[column].quantile([0.01, 0.99])
        fig = px.box(
            self._df, x=self._target, y=column, color=self._target, points=False,
            title="4. Distribution du solde bancaire selon la souscription",
            labels={column: "Solde moyen annuel", self._target: "Souscription"},
            color_discrete_map=self.COLORS,
        )
        fig.update_yaxes(range=[bas, haut])
        return fig

    @staticmethod
    def confusion(cm, title: str = "Matrice de confusion"):
        fig = px.imshow(
            cm, text_auto=True,
            x=["Non (0)", "Oui (1)"], y=["Non (0)", "Oui (1)"],
            labels=dict(x="Classe prédite", y="Classe réelle", color="Effectif"),
            color_continuous_scale="Blues", title=title,
        )
        fig.update_xaxes(side="top")
        return fig

    @staticmethod
    def comparison(results: pd.DataFrame):
        long = results.melt(id_vars="Modèle", var_name="Métrique", value_name="Score")
        return px.bar(
            long, x="Modèle", y="Score", color="Métrique", barmode="group",
            text_auto=".2f", range_y=[0, 1],
            title="Comparaison des modèles sur l'ensemble de test",
        )


# ----------------------------------------------------------------------
# 3) Modèle
# ----------------------------------------------------------------------
class BankModel:
    """Encapsule un Pipeline = prétraitement + classificateur."""

    METRICS = ["Accuracy", "Precision", "Recall", "F1-score"]

    def __init__(self, name: str, estimator, numerical, categorical, params=None):
        self.name = name
        self.params = dict(params or {})
        self._pipeline = Pipeline([
            ("preprocessing", ColumnTransformer([
                ("num", StandardScaler(), list(numerical)),
                ("cat", OneHotEncoder(handle_unknown="ignore"), list(categorical)),
            ])),
            ("model", estimator),
        ])
        self._is_trained = False
        self.train_seconds = None

    @property
    def is_trained(self) -> bool:
        return self._is_trained

    def train(self, X_train, y_train):
        # Le préprocesseur est ajusté UNIQUEMENT sur l'entraînement (pas de fuite).
        self._pipeline.fit(X_train, y_train)
        self._is_trained = True
        return self

    def _check_trained(self):
        if not self._is_trained:
            raise RuntimeError(f"« {self.name} » n'est pas entraîné : appelez train().")

    def predict(self, X):
        self._check_trained()
        return self._pipeline.predict(X)

    def predict_proba(self, X):
        self._check_trained()
        return self._pipeline.predict_proba(X)

    def evaluate(self, X_test, y_test) -> dict:
        y_pred = self.predict(X_test)
        return {
            "Modèle": self.name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-score": f1_score(y_test, y_pred, zero_division=0),
        }

    def confusion(self, X_test, y_test):
        return confusion_matrix(y_test, self.predict(X_test))

    def cross_validate(self, X, y, cv: int = 5, scoring: str = "f1"):
        """Validation croisée stratifiée (à faire sur l'entraînement uniquement).

        Un clone non entraîné du pipeline est utilisé : le modèle déjà entraîné
        n'est pas modifié.
        """
        folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
        return cross_val_score(clone(self._pipeline), X, y, cv=folds, scoring=scoring)
