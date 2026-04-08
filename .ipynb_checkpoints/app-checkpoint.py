"""
8INF436 — Interface utilisateur Streamlit
Détection de fraude par carte de crédit
Lancement : streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# ──────────────────────────────────────────────
# Configuration de la page
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Détection de fraude — 8INF436",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Détection de fraude par carte de crédit")
st.caption("Projet de groupe · 8INF436 Forage de données · UQAC Hiver 2026")

# ──────────────────────────────────────────────
# Chargement des modèles et artefacts
# ──────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    """Charge les modèles, le scaler et la config une seule fois."""
    errors = []

    # Config features
    if not os.path.exists("config.json"):
        st.error("Fichier config.json introuvable. Exécutez d'abord le notebook.")
        st.stop()
    with open("config.json") as f:
        config = json.load(f)

    # Scaler
    scaler = joblib.load("scaler.joblib") if os.path.exists("scaler.joblib") else None

    # Random Forest
    rf = joblib.load("model_rf.joblib") if os.path.exists("model_rf.joblib") else None
    if rf is None:
        errors.append("model_rf.joblib")

    # XGBoost
    xgb = joblib.load("model_xgb.joblib") if os.path.exists("model_xgb.joblib") else None
    if xgb is None:
        errors.append("model_xgb.joblib")

    # MLP (TensorFlow/Keras)
    mlp = None
    if os.path.exists("model_mlp.keras"):
        try:
            from tensorflow import keras
            mlp = keras.models.load_model("model_mlp.keras")
        except Exception as e:
            errors.append(f"model_mlp.keras ({e})")

    # Métriques
    metrics_df = None
    if os.path.exists("model_metrics.csv"):
        metrics_df = pd.read_csv("model_metrics.csv", index_col=0)

    if errors:
        st.warning(f"Modèles non trouvés : {', '.join(errors)}. Exécutez d'abord le notebook.")

    return config, scaler, rf, xgb, mlp, metrics_df

config, scaler, rf_model, xgb_model, mlp_model, metrics_df = load_artifacts()

SELECTED_FEATURES = config["selected_features"]
ALL_FEATURES = config["all_features"]

# ──────────────────────────────────────────────
# Sidebar — navigation
# ──────────────────────────────────────────────
st.sidebar.header("Navigation")
mode = st.sidebar.radio(
    "Mode",
    ["Classer une transaction", "Évaluation des modèles"],
    index=0
)

# ══════════════════════════════════════════════
# PAGE 1 — Classification d'une transaction
# ══════════════════════════════════════════════
if mode == "Classer une transaction":

    st.header("Classifier une nouvelle transaction")

    input_method = st.radio(
        "Méthode de saisie",
        ["Saisie manuelle", "Téléverser un fichier CSV"],
        horizontal=True
    )

    # ── Saisie manuelle ──────────────────────
    if input_method == "Saisie manuelle":
        st.subheader("Saisie des valeurs")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Informations générales**")
            amount = st.number_input("Amount (montant en $)", min_value=0.0,
                                     max_value=30000.0, value=150.0, step=0.01)
            time   = st.number_input("Time (secondes depuis première transaction)",
                                     min_value=0.0, max_value=200000.0,
                                     value=50000.0, step=1.0)

        with col2:
            st.markdown("**Features V (issues de la PCA Kaggle)**")
            st.caption("Entrez les valeurs V1–V28 si connues, ou laissez à 0.")

        v_values = {}
        cols = st.columns(4)
        for i in range(1, 29):
            col_idx = (i - 1) % 4
            with cols[col_idx]:
                v_values[f"V{i}"] = st.number_input(
                    f"V{i}", value=0.0, format="%.4f",
                    key=f"v{i}", label_visibility="visible"
                )

        input_row = {"Time": time, "Amount": amount}
        input_row.update(v_values)
        raw_df = pd.DataFrame([input_row])

    # ── Téléversement CSV ────────────────────
    else:
        st.subheader("Téléverser un fichier CSV")
        st.caption("Le CSV doit contenir les colonnes : Time, Amount, V1 … V28")

        uploaded = st.file_uploader("Choisir un fichier .csv", type=["csv"])
        if uploaded is None:
            st.info("En attente d'un fichier CSV…")
            st.stop()

        raw_df = pd.read_csv(uploaded)

        # Retirer la colonne Class si présente
        if "Class" in raw_df.columns:
            raw_df = raw_df.drop(columns=["Class"])

        st.success(f"{len(raw_df)} transaction(s) chargée(s).")
        st.dataframe(raw_df.head(5), use_container_width=True)

    # ── Prédiction ───────────────────────────
    if st.button("Analyser", type="primary", use_container_width=True):

        if scaler is None:
            st.error("scaler.joblib introuvable.")
            st.stop()

        # Prétraitement : normalisation Amount & Time
        processed = raw_df.copy()
        cols_to_scale = [c for c in ["Amount", "Time"] if c in processed.columns]
        if cols_to_scale:
            # Recréer un scaler mono-colonne pour éviter les erreurs de shape
            amount_time = processed[["Amount", "Time"]].values
            processed[["Amount", "Time"]] = scaler.transform(amount_time)

        # Sélection des features du modèle
        missing = [f for f in SELECTED_FEATURES if f not in processed.columns]
        if missing:
            for m in missing:
                processed[m] = 0.0

        X_input = processed[SELECTED_FEATURES].values

        # Prédictions
        results = []

        if rf_model:
            prob = rf_model.predict_proba(X_input)[:, 1]
            pred = (prob > 0.5).astype(int)
            results.append(("Random Forest", pred, prob))

        if xgb_model:
            prob = xgb_model.predict_proba(X_input)[:, 1]
            pred = (prob > 0.5).astype(int)
            results.append(("XGBoost", pred, prob))

        if mlp_model:
            prob = mlp_model.predict(X_input, verbose=0).ravel()
            pred = (prob > 0.5).astype(int)
            results.append(("MLP (réseau de neurones)", pred, prob))

        if not results:
            st.error("Aucun modèle disponible. Exécutez d'abord le notebook.")
            st.stop()

        st.divider()
        st.subheader("Résultats de classification")

        # Affichage multi-transactions ou transaction unique
        n_transactions = len(X_input)

        if n_transactions == 1:
            # Affichage carte par modèle
            cols = st.columns(len(results))
            for col, (name, pred, prob) in zip(cols, results):
                verdict = "FRAUDE" if pred[0] == 1 else "LÉGITIME"
                confidence = prob[0] * 100
                bg = "#FCEBEB" if pred[0] == 1 else "#EAF3DE"
                text_color = "#A32D2D" if pred[0] == 1 else "#3B6D11"
                icon = "🚨" if pred[0] == 1 else "✅"

                with col:
                    st.markdown(
                        f"""<div style="
                            background:{bg}; border-radius:12px; padding:20px;
                            text-align:center; border: 1px solid {text_color}33">
                            <div style="font-size:32px">{icon}</div>
                            <div style="font-weight:500; color:{text_color}; font-size:18px">
                                {verdict}</div>
                            <div style="color:{text_color}; font-size:13px; margin-top:6px">
                                {name}</div>
                            <div style="color:{text_color}; font-size:22px; font-weight:500;
                                margin-top:8px">{confidence:.1f}%</div>
                            <div style="color:{text_color}; font-size:11px">probabilité de fraude</div>
                        </div>""",
                        unsafe_allow_html=True
                    )

            # Graphique comparatif des probabilités
            st.markdown("#### Probabilité de fraude par modèle")
            fig, ax = plt.subplots(figsize=(6, 2.5))
            names = [r[0].replace(" (réseau de neurones)", "") for r in results]
            probs = [r[2][0] * 100 for r in results]
            bar_colors = ["#E24B4A" if p > 50 else "#639922" for p in probs]
            bars = ax.barh(names, probs, color=bar_colors, height=0.5)
            ax.axvline(50, color='gray', linestyle='--', lw=1, label='Seuil 50%')
            ax.set_xlim(0, 100)
            ax.set_xlabel("Probabilité de fraude (%)")
            for bar, p in zip(bars, probs):
                ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                        f"{p:.1f}%", va='center', fontsize=11)
            ax.legend(fontsize=9)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        else:
            # Tableau multi-transactions
            summary = raw_df.copy()
            for name, pred, prob in results:
                short = name.split(" ")[0]
                summary[f"{short}_prob"] = np.round(prob * 100, 2)
                summary[f"{short}_pred"] = ["FRAUDE" if p == 1 else "LÉGITIME"
                                             for p in pred]
            st.dataframe(summary, use_container_width=True)

            csv_out = summary.to_csv(index=False).encode("utf-8")
            st.download_button("Télécharger les résultats (CSV)", csv_out,
                               "resultats_classification.csv", "text/csv")

# ══════════════════════════════════════════════
# PAGE 2 — Évaluation des modèles
# ══════════════════════════════════════════════
else:
    st.header("Évaluation des modèles")

    if metrics_df is None:
        st.warning("Fichier model_metrics.csv introuvable. Exécutez d'abord le notebook.")
        st.stop()

    # Tableau des métriques
    st.subheader("Métriques de validation (test set)")
    st.dataframe(
        metrics_df.style.format("{:.4f}").highlight_max(
            subset=["Precision", "Recall", "F1-Score", "AUC-ROC"],
            color="#C0DD97"
        ),
        use_container_width=True
    )

    # Graphique barres groupées
    st.subheader("Comparaison visuelle")
    fig, ax = plt.subplots(figsize=(10, 4))
    metrics_df_plot = metrics_df[["Precision", "Recall", "F1-Score", "AUC-ROC"]]
    x = np.arange(len(metrics_df_plot.columns))
    width = 0.22
    bar_colors = ["#378ADD", "#7F77DD", "#1D9E75"]

    for i, (model_name, row) in enumerate(metrics_df_plot.iterrows()):
        offset = (i - 1) * width
        bars = ax.bar(x + offset, row.values, width, label=model_name,
                      color=bar_colors[i % len(bar_colors)])

    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df_plot.columns)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.legend()
    ax.set_title("Comparaison des métriques par modèle")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Images générées par le notebook
    st.subheader("Visualisations générées par le notebook")

    image_files = {
        "Matrice de confusion + ROC": "model_comparison.png",
        "Importance des features": "feature_importance.png",
        "Courbe d'apprentissage MLP": "mlp_training_curves.png",
        "Exploration initiale": "eda_overview.png",
    }

    for title, fname in image_files.items():
        if os.path.exists(fname):
            st.markdown(f"**{title}**")
            st.image(fname, use_column_width=True)
        else:
            st.caption(f"{fname} — non disponible (exécutez le notebook).")

    # Téléchargement CSV
    csv_bytes = metrics_df.to_csv().encode("utf-8")
    st.download_button(
        "Télécharger les métriques (CSV)",
        csv_bytes, "model_metrics.csv", "text/csv"
    )

# ──────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────
st.sidebar.divider()
st.sidebar.caption(
    "8INF436 · UQAC Hiver 2026\n\n"
    "Modèles disponibles :\n"
    f"- Random Forest : {'✅' if rf_model else '❌'}\n"
    f"- XGBoost : {'✅' if xgb_model else '❌'}\n"
    f"- MLP : {'✅' if mlp_model else '❌'}"
)
