"""
app.py — Interface web Flask professionnelle pour la prédiction
des contre-indications médicamenteuses.

Approche hybride (ML + Règles déterministes) :
  - Le modèle Random Forest prédit les probabilités
  - Les règles médicales vérifient et complètent les prédictions
  - Le résultat final est l'UNION des deux (sécurité maximale)
  - Chaque contre-indication est accompagnée d'une explication médicale
"""

import os
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

from data_generator import (
    get_feature_columns,
    get_target_columns,
    LABELS_MALADIES,
    LABELS_MEDICAMENTS,
    LABELS_TARGETS,
    MALADIES,
    MEDICAMENTS_EN_COURS,
    obtenir_explications,
    verification_regles,
)

app = Flask(__name__)

# ── Chargement du modèle au démarrage ──
MODEL_PATH = os.path.join("outputs", "random_forest_model.joblib")
model = None
feature_cols = get_feature_columns()
target_cols = get_target_columns()


def load_model():
    """Charge le modèle si disponible."""
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print(f"  ✅ Modèle chargé depuis {MODEL_PATH}")
    else:
        print(f"  ⚠️  Modèle non trouvé ({MODEL_PATH}). Lancez d'abord train_evaluate.py")


# ── Routes ──

@app.route("/")
def index():
    """Page d'accueil avec le formulaire de saisie patient."""
    return render_template(
        "index.html",
        maladies=MALADIES,
        medicaments=MEDICAMENTS_EN_COURS,
        labels_maladies=LABELS_MALADIES,
        labels_medicaments=LABELS_MEDICAMENTS,
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Reçoit le formulaire, prédit avec approche hybride et renvoie les résultats."""
    if model is None:
        return render_template("result.html", error="Modèle non chargé. Lancez train_evaluate.py d'abord.")

    # Construire le vecteur patient
    patient = {col: 0 for col in feature_cols}

    # Récupérer les maladies cochées
    selected_maladies = request.form.getlist("maladies")
    for m in selected_maladies:
        if m in patient:
            patient[m] = 1

    # Récupérer les médicaments cochés
    selected_meds = request.form.getlist("medicaments")
    for m in selected_meds:
        if m in patient:
            patient[m] = 1

    # ── Prédiction ML ──
    X = pd.DataFrame([patient])[feature_cols]
    pred_ml = model.predict(X)[0]

    # ── Vérification par règles déterministes ──
    regles_resultat = verification_regles(patient)

    # ── Fusion hybride (OR : ML ∪ Règles) ──
    pred_final = pred_ml.copy()
    for i, col in enumerate(target_cols):
        if regles_resultat.get(col, 0) == 1:
            pred_final[i] = 1

    # ── Explications médicales ──
    explications_list = obtenir_explications(patient)
    # Organiser par cible
    explications_par_cible = {}
    for exp in explications_list:
        cible = exp["cible"]
        if cible not in explications_par_cible:
            explications_par_cible[cible] = []
        explications_par_cible[cible].append(exp)

    # Extraire les probabilités si disponible
    probas = {}
    try:
        proba_list = model.predict_proba(X)
        for i, col in enumerate(target_cols):
            if len(proba_list[i][0]) == 2:
                probas[col] = float(proba_list[i][0][1])
            else:
                probas[col] = float(pred_ml[i])
    except Exception:
        for i, col in enumerate(target_cols):
            probas[col] = float(pred_ml[i])

    # Séparer DCI et Familles avec explications
    ci_dci = []
    ci_famille = []
    safe_dci = []
    safe_famille = []

    for i, col in enumerate(target_cols):
        label = LABELS_TARGETS.get(col, col)
        proba = probas.get(col, 0.0)

        # Source de la détection
        source_ml = int(pred_ml[i]) == 1
        source_regle = regles_resultat.get(col, 0) == 1
        if source_ml and source_regle:
            source = "ML + Règle"
        elif source_regle:
            source = "Règle"
        elif source_ml:
            source = "ML"
        else:
            source = ""

        # Obtenir explications pour cette cible
        cible_explications = explications_par_cible.get(col, [])
        expl_texts = [exp["explication"] for exp in cible_explications]
        severite = cible_explications[0]["severite"] if cible_explications else "MOYENNE"

        entry = {
            "col": col,
            "label": label,
            "proba": round(proba * 100, 1),
            "interdit": int(pred_final[i]),
            "source": source,
            "severite": severite,
            "explications": expl_texts,
        }

        if col.startswith("Interdit_DCI_"):
            if pred_final[i] == 1:
                ci_dci.append(entry)
            else:
                safe_dci.append(entry)
        else:
            if pred_final[i] == 1:
                ci_famille.append(entry)
            else:
                safe_famille.append(entry)

    # Trier par sévérité puis probabilité
    severite_order = {"ÉLEVÉE": 0, "MOYENNE": 1, "FAIBLE": 2}
    ci_dci.sort(key=lambda x: (severite_order.get(x["severite"], 9), -x["proba"]))
    ci_famille.sort(key=lambda x: (severite_order.get(x["severite"], 9), -x["proba"]))

    # Résumé patient
    patient_summary = []
    for m in selected_maladies:
        patient_summary.append(("maladie", LABELS_MALADIES.get(m, m)))
    for m in selected_meds:
        patient_summary.append(("medicament", LABELS_MEDICAMENTS.get(m, m)))

    total_ci = len(ci_dci) + len(ci_famille)
    n_regles_actives = len(set(exp["regle_id"] for exp in explications_list))

    return render_template(
        "result.html",
        error=None,
        patient_summary=patient_summary,
        ci_dci=ci_dci,
        ci_famille=ci_famille,
        safe_dci=safe_dci,
        safe_famille=safe_famille,
        total_ci=total_ci,
        total_targets=len(target_cols),
        n_regles_actives=n_regles_actives,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """API JSON pour intégration externe — approche hybride."""
    if model is None:
        return jsonify({"error": "Modèle non chargé"}), 503

    data = request.get_json(force=True)
    patient = {col: 0 for col in feature_cols}
    for key, val in data.items():
        if key in patient:
            patient[key] = int(val)

    # ML
    X = pd.DataFrame([patient])[feature_cols]
    pred_ml = model.predict(X)[0]

    # Règles
    regles_resultat = verification_regles(patient)

    # Fusion
    pred_final = pred_ml.copy()
    for i, col in enumerate(target_cols):
        if regles_resultat.get(col, 0) == 1:
            pred_final[i] = 1

    # Explications
    explications_list = obtenir_explications(patient)

    ci = []
    for i, col in enumerate(target_cols):
        if pred_final[i] == 1:
            cible_explications = [e for e in explications_list if e["cible"] == col]
            ci.append({
                "cible": col,
                "label": LABELS_TARGETS.get(col, col),
                "source": "ML+Règle" if pred_ml[i] == 1 and regles_resultat.get(col, 0) == 1
                          else "Règle" if regles_resultat.get(col, 0) == 1
                          else "ML",
                "explications": [e["explication"] for e in cible_explications],
            })

    return jsonify({
        "contre_indications": ci,
        "total": len(ci),
        "methode": "hybride (ML + Règles)",
    })


# ── Main ──

if __name__ == "__main__":
    load_model()
    print("\n🏥 Interface web professionnelle disponible sur http://127.0.0.1:5000")
    print("   Approche hybride : Random Forest + Règles médicales déterministes\n")
    app.run(debug=True, host="127.0.0.1", port=5000)
