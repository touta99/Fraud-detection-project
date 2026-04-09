"""
8INF436 — Interface utilisateur Streamlit
Détection de fraude par carte de crédit
Lancement : streamlit run app.py
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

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
    if not os.path.exists("config.json"):
        st.error("Fichier config.json introuvable. Exécutez d'abord le notebook.")
        st.stop()
    with open("config.json") as f:
        config = json.load(f)

    scaler = joblib.load("scaler.joblib") if os.path.exists("scaler.joblib") else None
    rf     = joblib.load("model_rf.joblib")  if os.path.exists("model_rf.joblib")  else None
    xgb    = joblib.load("model_xgb.joblib") if os.path.exists("model_xgb.joblib") else None
    lr     = joblib.load("model_lr.joblib")  if os.path.exists("model_lr.joblib")  else None

    metrics_df = None
    if os.path.exists("model_metrics.csv"):
        metrics_df = pd.read_csv("model_metrics.csv", index_col=0)

    missing = [n for n, m in [("model_rf.joblib", rf), ("model_xgb.joblib", xgb),
                               ("model_lr.joblib", lr)] if m is None]
    if missing:
        st.warning(f"Modèles non trouvés : {', '.join(missing)}. Exécutez d'abord le notebook.")

    return config, scaler, rf, xgb, lr, metrics_df

config, scaler, rf_model, xgb_model, lr_model, metrics_df = load_artifacts()
SELECTED_FEATURES = config["selected_features"]

# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
st.sidebar.header("Navigation")
mode = st.sidebar.radio(
    "Mode",
    ["Classer une transaction", "Évaluation des modèles"],
)

st.sidebar.divider()
st.sidebar.caption(
    "Modèles disponibles :\n\n"
    f"- Random Forest : {'✅' if rf_model else '❌'}\n"
    f"- XGBoost : {'✅' if xgb_model else '❌'}\n"
    f"- Logistic Regression : {'✅' if lr_model else '❌'}"
)

# ══════════════════════════════════════════════
# PAGE 1 — Classification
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
            time   = st.number_input("Time (secondes depuis 1ère transaction)",
                                     min_value=0.0, max_value=200000.0,
                                     value=50000.0, step=1.0)
        with col2:
            st.markdown("**Features V (issues de la PCA Kaggle)**")
            st.caption("Laissez à 0 si vous ne connaissez pas les valeurs.")

        v_values = {}
        cols = st.columns(4)
        for i in range(1, 29):
            with cols[(i - 1) % 4]:
                v_values[f"V{i}"] = st.number_input(f"V{i}", value=0.0,
                                                     format="%.4f", key=f"v{i}")

        input_row = {"Time": time, "Amount": amount}
        input_row.update(v_values)
        raw_df = pd.DataFrame([input_row])

    # ── Téléversement CSV ────────────────────
    else:
        st.subheader("Téléverser un fichier CSV")
        st.caption("Le CSV doit contenir : Time, Amount, V1 … V28")
        uploaded = st.file_uploader("Choisir un fichier .csv", type=["csv"])
        if uploaded is None:
            st.info("En attente d'un fichier CSV…")
            st.stop()
        raw_df = pd.read_csv(uploaded)
        if "Class" in raw_df.columns:
            raw_df = raw_df.drop(columns=["Class"])
        st.success(f"{len(raw_df)} transaction(s) chargée(s).")
        st.dataframe(raw_df.head(5), use_container_width=True)

    # ── Prédiction ───────────────────────────
    if st.button("Analyser", type="primary", use_container_width=True):

        if scaler is None:
            st.error("scaler.joblib introuvable.")
            st.stop()

        # Reconstruire un DataFrame avec toutes les colonnes attendues par le scaler
        all_features = config["all_features"]
        processed = pd.DataFrame(0.0, index=raw_df.index, columns=all_features)
        for col in raw_df.columns:
            if col in all_features:
                processed[col] = raw_df[col].values

        # Le scaler a été fit sur toutes les colonnes — on lui passe tout
        processed_scaled = pd.DataFrame(
            scaler.transform(processed),
            columns=all_features,
            index=processed.index
        )

        # Sélectionner uniquement les features retenues pour les modèles
        X_input = processed_scaled[SELECTED_FEATURES].values

        results = []
        if rf_model:
            prob = rf_model.predict_proba(X_input)[:, 1]
            results.append(("Random Forest", (prob > 0.5).astype(int), prob))
        if xgb_model:
            prob = xgb_model.predict_proba(X_input)[:, 1]
            results.append(("XGBoost", (prob > 0.5).astype(int), prob))
        if lr_model:
            prob = lr_model.predict_proba(X_input)[:, 1]
            results.append(("Logistic Regression", (prob > 0.5).astype(int), prob))

        if not results:
            st.error("Aucun modèle disponible. Exécutez d'abord le notebook.")
            st.stop()

        st.divider()
        st.subheader("Résultats de classification")

        if len(X_input) == 1:
            # Cartes par modèle
            cols = st.columns(len(results))
            for col, (name, pred, prob) in zip(cols, results):
                verdict = "FRAUDE" if pred[0] == 1 else "LÉGITIME"
                pct = prob[0] * 100
                bg   = "#FCEBEB" if pred[0] == 1 else "#EAF3DE"
                tc   = "#A32D2D" if pred[0] == 1 else "#3B6D11"
                icon = "🚨" if pred[0] == 1 else "✅"
                with col:
                    st.markdown(
                        f"""<div style="background:{bg};border-radius:12px;padding:20px;
                            text-align:center;border:1px solid {tc}33">
                            <div style="font-size:32px">{icon}</div>
                            <div style="font-weight:500;color:{tc};font-size:18px">{verdict}</div>
                            <div style="color:{tc};font-size:13px;margin-top:4px">{name}</div>
                            <div style="color:{tc};font-size:24px;font-weight:500;margin-top:8px">
                                {pct:.1f}%</div>
                            <div style="color:{tc};font-size:11px">probabilité de fraude</div>
                        </div>""",
                        unsafe_allow_html=True
                    )

            # Graphique comparatif
            st.markdown("#### Probabilité de fraude par modèle")
            fig, ax = plt.subplots(figsize=(6, 2.5))
            names  = [r[0] for r in results]
            probs  = [r[2][0] * 100 for r in results]
            bcolors = ["#E24B4A" if p > 50 else "#639922" for p in probs]
            bars = ax.barh(names, probs, color=bcolors, height=0.45)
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
                summary[f"{short}_prob_%"] = np.round(prob * 100, 2)
                summary[f"{short}_verdict"] = ["FRAUDE" if p == 1 else "LÉGITIME"
                                                for p in pred]
            st.dataframe(summary, use_container_width=True)
            csv_out = summary.to_csv(index=False).encode("utf-8")
            st.download_button("Télécharger les résultats (CSV)", csv_out,
                               "resultats_classification.csv", "text/csv")

# ══════════════════════════════════════════════
# PAGE 2 — Évaluation
# ══════════════════════════════════════════════
else:
    st.header("Évaluation des modèles")

    if metrics_df is None:
        st.warning("model_metrics.csv introuvable. Exécutez d'abord le notebook.")
        st.stop()

    st.subheader("Métriques de validation (test set)")
    st.dataframe(
        metrics_df.style.format("{:.4f}").highlight_max(
            subset=["Precision", "Recall", "F1-Score", "AUC-ROC"],
            color="#C0DD97"
        ),
        use_container_width=True
    )

    st.subheader("Comparaison visuelle")
    fig, ax = plt.subplots(figsize=(10, 4))
    cols_plot = ["Precision", "Recall", "F1-Score", "AUC-ROC"]
    x = np.arange(len(cols_plot))
    width = 0.22
    bar_colors = ["#378ADD", "#7F77DD", "#1D9E75"]

    for i, (model_name, row) in enumerate(metrics_df[cols_plot].iterrows()):
        ax.bar(x + (i - 1) * width, row.values, width,
               label=model_name, color=bar_colors[i % 3])

    ax.set_xticks(x)
    ax.set_xticklabels(cols_plot)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.legend()
    ax.set_title("Comparaison des métriques par modèle")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Visualisations du notebook")
    for title, fname in [
        ("Matrice de confusion + courbes ROC", "model_comparison.png"),
        ("Importance des features",             "feature_importance.png"),
        ("Exploration initiale (EDA)",          "eda_overview.png"),
    ]:
        if os.path.exists(fname):
            st.markdown(f"**{title}**")
            st.image(fname, use_column_width=True)
        else:
            st.caption(f"{fname} — non disponible (exécutez le notebook).")

    csv_bytes = metrics_df.to_csv().encode("utf-8")
    st.download_button("Télécharger les métriques (CSV)", csv_bytes,
                       "model_metrics.csv", "text/csv")
