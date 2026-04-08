# Détection de fraude par carte de crédit
### 8INF436 — Forage de données | UQAC Hiver 2026

Projet de classification supervisée visant à détecter les transactions
frauduleuses à partir du dataset Kaggle Credit Card Fraud Detection
(284 807 transactions, 0.17% de fraudes).

---

## Modèles utilisés
- Random Forest
- XGBoost
- Logistic Regression

## Pipeline
1. Vérification des valeurs manquantes et imputation par médiane
2. Détection des valeurs aberrantes (IQR) et extrêmes (Z-score)
3. Split stratifié train/test (80/20)
4. Normalisation StandardScaler (fit sur train uniquement)
5. Rééchantillonnage SMOTE (train uniquement)
6. Sélection des 20 meilleures features par importance Random Forest
7. Validation croisée Stratified K-Fold (k=5)
8. Évaluation : Precision · Recall · F1 · AUC-ROC · matrices de confusion

## Interface utilisateur
Application Streamlit permettant de saisir ou téléverser une transaction
et d'obtenir les prédictions des 3 modèles avec leurs probabilités et métriques.

## Structure du projet

├── creditcard.csv               # Dataset 

├── fraud_detection_models.ipynb # Notebook principal

├── app.py                       # Interface Streamlit

├── model_rf.joblib              # Modèle Random Forest sauvegardé

├── model_xgb.joblib             # Modèle XGBoost sauvegardé

├── model_lr.joblib              # Modèle Logistic Regression sauvegardé

├── scaler.joblib                # StandardScaler sauvegardé

└── config.json                  # Features sélectionnées


## Installation
pip install scikit-learn imbalanced-learn xgboost matplotlib seaborn joblib streamlit

## Utilisation
# 1. Exécuter toutes les cellules du notebook
jupyter notebook fraud_detection_models.ipynb

# 2. Lancer l'interface
streamlit run app.py

## Dataset
Kaggle — Credit Card Fraud Detection
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
À télécharger manuellement et placer dans le dossier racine sous le nom creditcard.csv.

## Résultats
| Modèle               | Precision | Recall | F1-Score | AUC-ROC |
|----------------------|-----------|--------|----------|---------|
| Random Forest        | ~0.99     | ~0.98  | ~0.99    | ~0.99   |
| XGBoost              | ~0.99     | ~0.99  | ~0.99    | ~1.00   |
| Logistic Regression  | ~0.97     | ~0.92  | ~0.94    | ~0.99   |

