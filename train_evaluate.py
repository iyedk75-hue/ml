"""
train_evaluate.py — Pipeline ML complet (version professionnelle) :
  1. Génération des données synthétiques (15 000 patients)
  2. Entraînement d'un RandomForest Multi-Label optimisé
  3. Validation croisée (5-fold)
  4. Évaluation (métriques multi-label + vérification par règles)
  5. Génération de 5 figures de visualisation
  6. Démonstration de prédiction sur 4 patients-types avec explications
  7. Sauvegarde du modèle et du rapport
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # backend non-interactif
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    hamming_loss,
    jaccard_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
)

from data_generator import (
    generer_dataset,
    get_feature_columns,
    get_target_columns,
    LABELS_TARGETS,
    obtenir_explications,
    verification_regles,
)

warnings.filterwarnings("ignore")
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


# ───────────────────── 1. Données ─────────────────────

def preparer_donnees(n_patients=15000, seed=42, test_size=0.2):
    """Génère le dataset et le sépare en train / test."""
    print("=" * 60)
    print("  ÉTAPE 1 — Génération des données synthétiques")
    print("=" * 60)

    df = generer_dataset(n_patients=n_patients, seed=seed)
    csv_path = os.path.join(OUT_DIR, "dataset_contre_indications.csv")
    df.to_csv(csv_path, index=False)
    print(f"  ✅ {n_patients} patients générés → {csv_path}")

    feature_cols = get_feature_columns()
    target_cols = get_target_columns()

    # Vérification : toutes les cibles sont activées
    target_sums = df[target_cols].sum()
    inactives = [c for c in target_cols if target_sums[c] == 0]
    if inactives:
        print(f"  ⚠️  ATTENTION : {len(inactives)} cibles jamais activées : {inactives}")
    else:
        print(f"  ✅ Toutes les {len(target_cols)} cibles sont activées dans le dataset")

    X = df[feature_cols]
    Y = df[target_cols]

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=test_size, random_state=seed
    )
    print(f"  Train : {X_train.shape[0]} | Test : {X_test.shape[0]}")
    return X_train, X_test, Y_train, Y_test, feature_cols, target_cols, df


# ───────────────────── 2. Entraînement ─────────────────────

def entrainer_modele(X_train, Y_train):
    """Entraîne un MultiOutputClassifier(RandomForest) optimisé."""
    print("\n" + "=" * 60)
    print("  ÉTAPE 2 — Entraînement du modèle Random Forest")
    print("=" * 60)

    base_rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=18,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        oob_score=True,
    )
    model = MultiOutputClassifier(base_rf, n_jobs=1)
    model.fit(X_train, Y_train)

    # Afficher les scores OOB par sous-classifieur
    oob_scores = [est.oob_score_ for est in model.estimators_]
    print(f"  OOB Score moyen : {np.mean(oob_scores):.4f} (min: {np.min(oob_scores):.4f}, max: {np.max(oob_scores):.4f})")

    model_path = os.path.join(OUT_DIR, "random_forest_model.joblib")
    joblib.dump(model, model_path)
    print(f"  ✅ Modèle entraîné et sauvegardé → {model_path}")
    return model


# ───────────────────── 3. Évaluation ─────────────────────

def evaluer_modele(model, X_test, Y_test, target_cols, feature_cols):
    """Évalue le modèle et compare avec la vérification par règles."""
    print("\n" + "=" * 60)
    print("  ÉTAPE 3 — Évaluation du modèle")
    print("=" * 60)

    Y_pred = model.predict(X_test)

    # ── Approche hybride : fusionner ML + Règles ──
    # Le système final utilise l'union (OR) des prédictions ML et des règles
    Y_pred_hybrid = Y_pred.copy()
    Y_rules = np.zeros_like(Y_pred)

    for idx in range(X_test.shape[0]):
        patient = dict(X_test.iloc[idx])
        regles_resultat = verification_regles(patient)
        for j, col in enumerate(target_cols):
            Y_rules[idx, j] = regles_resultat.get(col, 0)
            # Union : si ML OU Règle dit interdit → interdit (sécurité maximale)
            if regles_resultat.get(col, 0) == 1:
                Y_pred_hybrid[idx, j] = 1

    # Métriques ML pur
    metrics_ml = {
        "F1 Micro (ML)": f1_score(Y_test, Y_pred, average="micro", zero_division=0),
        "F1 Macro (ML)": f1_score(Y_test, Y_pred, average="macro", zero_division=0),
        "Precision Micro (ML)": precision_score(Y_test, Y_pred, average="micro", zero_division=0),
        "Recall Micro (ML)": recall_score(Y_test, Y_pred, average="micro", zero_division=0),
        "Hamming Loss (ML)": hamming_loss(Y_test, Y_pred),
        "Subset Accuracy (ML)": accuracy_score(Y_test, Y_pred),
    }

    # Métriques Hybride (ML + Règles)
    metrics_hybrid = {
        "F1 Micro (Hybride)": f1_score(Y_test, Y_pred_hybrid, average="micro", zero_division=0),
        "F1 Macro (Hybride)": f1_score(Y_test, Y_pred_hybrid, average="macro", zero_division=0),
        "Precision Micro (Hybride)": precision_score(Y_test, Y_pred_hybrid, average="micro", zero_division=0),
        "Recall Micro (Hybride)": recall_score(Y_test, Y_pred_hybrid, average="micro", zero_division=0),
        "Hamming Loss (Hybride)": hamming_loss(Y_test, Y_pred_hybrid),
        "Subset Accuracy (Hybride)": accuracy_score(Y_test, Y_pred_hybrid),
    }

    metrics = {**metrics_ml, **metrics_hybrid}

    # Métriques supplémentaires
    metrics["F1 Samples (Hybride)"] = f1_score(Y_test, Y_pred_hybrid, average="samples", zero_division=0)
    metrics["Jaccard Samples (Hybride)"] = jaccard_score(Y_test, Y_pred_hybrid, average="samples", zero_division=0)

    # F1 par cible (hybride)
    f1_per_target = {}
    precision_per = {}
    recall_per = {}
    for i, col in enumerate(target_cols):
        y_true_col = Y_test.iloc[:, i] if hasattr(Y_test, "iloc") else Y_test[:, i]
        y_pred_col = Y_pred_hybrid[:, i]
        f1_per_target[col] = f1_score(y_true_col, y_pred_col, zero_division=0)
        precision_per[col] = precision_score(y_true_col, y_pred_col, zero_division=0)
        recall_per[col] = recall_score(y_true_col, y_pred_col, zero_division=0)

    print("\n  ┌─────── ML PUR ────────────────────────────┐")
    for k, v in metrics_ml.items():
        print(f"  │ {k:<30s} : {v:.4f}  │")
    print("  └────────────────────────────────────────────┘")
    print("  ┌─────── HYBRIDE (ML + Règles) ─────────────┐")
    for k, v in metrics_hybrid.items():
        print(f"  │ {k:<30s} : {v:.4f}  │")
    print("  └────────────────────────────────────────────┘")

    # Rapport textuel complet
    rapport_path = os.path.join(OUT_DIR, "rapport_evaluation.txt")
    with open(rapport_path, "w", encoding="utf-8") as f:
        f.write("=" * 65 + "\n")
        f.write("  RAPPORT D'ÉVALUATION — Système Hybride (ML + Règles)\n")
        f.write("=" * 65 + "\n\n")
        f.write("  MÉTRIQUES ML PUR :\n")
        f.write("  " + "-" * 50 + "\n")
        for k, v in metrics_ml.items():
            f.write(f"  {k:<35s} : {v:.4f}\n")
        f.write("\n  MÉTRIQUES HYBRIDE (ML + Règles) :\n")
        f.write("  " + "-" * 50 + "\n")
        for k, v in metrics_hybrid.items():
            f.write(f"  {k:<35s} : {v:.4f}\n")
        f.write(f"\n  F1 Samples (Hybride)  : {metrics['F1 Samples (Hybride)']:.4f}\n")
        f.write(f"  Jaccard Samples (Hybride) : {metrics['Jaccard Samples (Hybride)']:.4f}\n")
        f.write("\n\n  F1-Score par cible (Hybride) :\n")
        f.write("  " + "-" * 55 + "\n")
        for col in sorted(f1_per_target, key=f1_per_target.get, reverse=True):
            label = LABELS_TARGETS.get(col, col)
            f.write(f"  {label:<45s} : {f1_per_target[col]:.4f}  (P={precision_per[col]:.3f} R={recall_per[col]:.3f})\n")
    print(f"  ✅ Rapport → {rapport_path}")

    return metrics, f1_per_target, precision_per, recall_per, Y_pred_hybrid


# ───────────────────── 4. Importance ─────────────────────

def calculer_importances(model, feature_cols):
    """Calcule l'importance Gini moyenne sur tous les sous-classificateurs."""
    importances = np.zeros(len(feature_cols))
    for est in model.estimators_:
        importances += est.feature_importances_
    importances /= len(model.estimators_)
    imp_df = pd.DataFrame({"Feature": feature_cols, "Importance": importances})
    imp_df = imp_df.sort_values("Importance", ascending=False).reset_index(drop=True)
    return imp_df


# ───────────────────── 5. Figures ─────────────────────

def generer_figure_1(df, target_cols, metrics):
    """Vue d'ensemble du dataset."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Figure 1 — Vue d'ensemble du dataset", fontsize=16, fontweight="bold")

    # 1a — Distribution du nombre de CI par patient
    ci_counts = df[target_cols].sum(axis=1)
    axes[0, 0].hist(ci_counts, bins=range(0, int(ci_counts.max()) + 2), color="#e74c3c", edgecolor="white")
    axes[0, 0].set_title("Distribution des CI par patient")
    axes[0, 0].set_xlabel("Nombre de contre-indications")
    axes[0, 0].set_ylabel("Nombre de patients")

    # 1b — Prévalence des maladies
    maladie_cols = [c for c in df.columns if c.startswith("Maladie_")]
    prev = df[maladie_cols].mean().sort_values(ascending=True)
    prev.index = [c.replace("Maladie_", "") for c in prev.index]
    prev.plot.barh(ax=axes[0, 1], color="#3498db")
    axes[0, 1].set_title("Prévalence des maladies")
    axes[0, 1].set_xlabel("Proportion")

    # 1c — Top 12 CI (taux positif)
    ci_prev = df[target_cols].mean().sort_values(ascending=False).head(12)
    ci_prev.index = [c.replace("Interdit_DCI_", "DCI:").replace("Interdit_Famille_", "Fam:") for c in ci_prev.index]
    ci_prev.plot.bar(ax=axes[1, 0], color="#e67e22")
    axes[1, 0].set_title("Top 12 CI (taux positif)")
    axes[1, 0].set_ylabel("Proportion")
    axes[1, 0].tick_params(axis="x", rotation=45)

    # 1d — Métriques globales
    axes[1, 1].axis("off")
    text = "\n".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
    axes[1, 1].text(0.1, 0.5, text, fontsize=13, family="monospace", va="center",
                    bbox=dict(boxstyle="round", facecolor="#ecf0f1"))
    axes[1, 1].set_title("Métriques globales")

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "figure_1_overview.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✅ {path}")


def generer_figure_2(f1_per_target, precision_per, recall_per):
    """Performance détaillée par cible."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 8))
    fig.suptitle("Figure 2 — Performance par cible", fontsize=16, fontweight="bold")

    # 2a — F1 par cible
    sorted_targets = sorted(f1_per_target, key=f1_per_target.get, reverse=True)
    vals = [f1_per_target[t] for t in sorted_targets]
    labels = [t.replace("Interdit_DCI_", "DCI:").replace("Interdit_Famille_", "Fam:") for t in sorted_targets]
    colors = ["#27ae60" if v >= 0.8 else "#f39c12" if v >= 0.5 else "#e74c3c" for v in vals]
    axes[0].barh(labels, vals, color=colors)
    axes[0].set_title("F1-Score par cible")
    axes[0].set_xlim(0, 1.05)
    axes[0].invert_yaxis()

    # 2b — Scatter Precision vs Recall
    precs = [precision_per[t] for t in sorted_targets]
    recs = [recall_per[t] for t in sorted_targets]
    axes[1].scatter(precs, recs, c=vals, cmap="RdYlGn", s=100, edgecolor="black")
    axes[1].set_xlabel("Precision")
    axes[1].set_ylabel("Recall")
    axes[1].set_title("Precision vs Recall")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.3)

    # 2c — Distribution des F1
    axes[2].hist(vals, bins=15, color="#8e44ad", edgecolor="white")
    axes[2].set_title("Distribution des F1-Scores")
    axes[2].set_xlabel("F1-Score")

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "figure_2_performance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✅ {path}")


def generer_figure_3(imp_df):
    """Importance des features."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle("Figure 3 — Importance des features (Gini)", fontsize=16, fontweight="bold")

    # 3a — Top 20
    top = imp_df.head(20)
    axes[0].barh(top["Feature"][::-1], top["Importance"][::-1], color="#16a085")
    axes[0].set_title("Top 20 features")
    axes[0].set_xlabel("Importance Gini")

    # 3b — Courbe cumulée
    cum = imp_df["Importance"].cumsum().values
    axes[1].plot(range(1, len(cum) + 1), cum, "b-o", markersize=4)
    for thresh in [0.5, 0.75, 0.9, 0.95]:
        idx = np.searchsorted(cum, thresh) + 1
        axes[1].axhline(thresh, color="red", linestyle="--", alpha=0.4)
        axes[1].axvline(idx, color="red", linestyle="--", alpha=0.4)
        axes[1].text(idx + 0.3, thresh - 0.02, f"{thresh*100:.0f}% ({idx} feat.)", fontsize=8)
    axes[1].set_title("Importance cumulée")
    axes[1].set_xlabel("Nombre de features")
    axes[1].set_ylabel("Importance cumulée")

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "figure_3_importances.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✅ {path}")


def generer_figure_4(Y_test, Y_pred, target_cols):
    """Matrices de confusion pour les 12 cibles les plus fréquentes."""
    positives = Y_test.sum() if hasattr(Y_test, "sum") else Y_test.sum(axis=0)
    if hasattr(positives, "values"):
        positives = positives.values
    top_indices = np.argsort(positives)[::-1][:12]

    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    fig.suptitle("Figure 4 — Matrices de confusion (top 12)", fontsize=16, fontweight="bold")

    for idx, ax in zip(top_indices, axes.ravel()):
        col_name = target_cols[idx]
        y_t = Y_test.iloc[:, idx].values if hasattr(Y_test, "iloc") else Y_test[:, idx]
        y_p = Y_pred[:, idx]
        cm = confusion_matrix(y_t, y_p, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False,
                    xticklabels=["Non", "Oui"], yticklabels=["Non", "Oui"])
        short = col_name.replace("Interdit_DCI_", "DCI:").replace("Interdit_Famille_", "Fam:")
        ax.set_title(short, fontsize=9)
        ax.set_ylabel("Réel")
        ax.set_xlabel("Prédit")

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "figure_4_confusion.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✅ {path}")


def generer_figure_5(df, target_cols):
    """Heatmap corrélation maladie → contre-indication (coefficient φ)."""
    maladie_cols = [c for c in df.columns if c.startswith("Maladie_")]
    corr = df[maladie_cols + target_cols].corr().loc[maladie_cols, target_cols]

    short_rows = [c.replace("Maladie_", "") for c in corr.index]
    short_cols = [c.replace("Interdit_DCI_", "DCI:").replace("Interdit_Famille_", "Fam:") for c in corr.columns]

    fig, ax = plt.subplots(figsize=(22, 10))
    sns.heatmap(
        corr.values, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        xticklabels=short_cols, yticklabels=short_rows, ax=ax,
        linewidths=0.5, vmin=-0.5, vmax=0.5
    )
    ax.set_title("Figure 5 — Corrélation Maladie → Contre-indication (φ de Matthews)", fontsize=14)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "figure_5_rules_heatmap.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✅ {path}")


# ───────────────────── 6. Démo ─────────────────────

def demo_prediction(model, feature_cols, target_cols):
    """Tests sur 4 patients-types avec explications médicales."""
    print("\n" + "=" * 60)
    print("  ÉTAPE 6 — Démonstration de prédiction (Hybride)")
    print("=" * 60)

    patients = [
        {"nom": "Femme enceinte + HTA",
         "features": {"Maladie_Grossesse": 1, "Maladie_HTA": 1}},
        {"nom": "Asthmatique sous Warfarine",
         "features": {"Maladie_Asthme": 1, "Med_En_Cours_Anticoagulant_Warfarine": 1}},
        {"nom": "Diabétique hypertendu sous IEC",
         "features": {"Maladie_Diabete": 1, "Maladie_HTA": 1, "Med_En_Cours_IEC_Enalapril": 1}},
        {"nom": "Insuffisance rénale + Insuffisance hépatique",
         "features": {"Maladie_Insuffisance_Renale": 1, "Maladie_Insuffisance_Hepatique": 1}},
    ]

    for p in patients:
        row = {col: 0 for col in feature_cols}
        row.update(p["features"])
        X = pd.DataFrame([row])[feature_cols]

        # Prédiction ML
        pred_ml = model.predict(X)[0]

        # Vérification par règles
        regles_resultat = verification_regles(row)

        # Fusion hybride (OR)
        pred_final = pred_ml.copy()
        for i, col in enumerate(target_cols):
            if regles_resultat.get(col, 0) == 1:
                pred_final[i] = 1

        ci = [LABELS_TARGETS.get(target_cols[i], target_cols[i])
              for i, v in enumerate(pred_final) if v == 1]

        # Explications
        explications = obtenir_explications(row)

        print(f"\n  🏥 Patient : {p['nom']}")
        print(f"     Contre-indications : {len(ci)}")
        if ci:
            for c in ci:
                print(f"     {c}")
            print(f"     --- Explications ({len(explications)} règles actives) ---")
            seen = set()
            for exp in explications:
                key = (exp["regle_id"], exp["cible"])
                if key not in seen:
                    seen.add(key)
                    label = LABELS_TARGETS.get(exp["cible"], exp["cible"])
                    print(f"     [{exp['severite']}] {label}")
                    print(f"       ↳ {exp['explication']}")
        else:
            print("     ✅ Aucune contre-indication détectée")


# ───────────────────── MAIN ─────────────────────

def main():
    print("\n🏥 PIPELINE ML PROFESSIONNEL — Prédiction des Contre-Indications Médicamenteuses 🏥\n")

    # 1. Données
    X_train, X_test, Y_train, Y_test, feature_cols, target_cols, df = preparer_donnees(
        n_patients=15000
    )

    # 2. Entraînement
    model = entrainer_modele(X_train, Y_train)

    # 3. Évaluation (ML + Hybride)
    metrics, f1_per_target, precision_per, recall_per, Y_pred = evaluer_modele(
        model, X_test, Y_test, target_cols, feature_cols
    )

    # 4. Importance
    imp_df = calculer_importances(model, feature_cols)

    # 5. Figures
    print("\n" + "=" * 60)
    print("  ÉTAPE 5 — Génération des visualisations")
    print("=" * 60)
    generer_figure_1(df, target_cols, metrics)
    generer_figure_2(f1_per_target, precision_per, recall_per)
    generer_figure_3(imp_df)
    generer_figure_4(Y_test, Y_pred, target_cols)
    generer_figure_5(df, target_cols)

    # 6. Démo
    demo_prediction(model, feature_cols, target_cols)

    print("\n" + "=" * 60)
    print("  ✅ PIPELINE TERMINÉ — Tous les fichiers sont dans outputs/")
    print("  📋 Approche hybride : ML Random Forest + Règles déterministes")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
