"""Tests de validation de la logique médicale (sans serveur Flask)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_generator import (
    verification_regles, obtenir_explications,
    get_target_columns, get_feature_columns, LABELS_TARGETS
)
import joblib
import pandas as pd

model = joblib.load(os.path.join(os.path.dirname(__file__), "outputs", "random_forest_model.joblib"))
fc = get_feature_columns()
tc = get_target_columns()


def test_patient(nom, features):
    patient = {c: 0 for c in fc}
    patient.update(features)
    X = pd.DataFrame([patient])[fc]
    pred_ml = model.predict(X)[0]
    regles = verification_regles(patient)
    pred_final = pred_ml.copy()
    for i, col in enumerate(tc):
        if regles.get(col, 0) == 1:
            pred_final[i] = 1
    ci = [LABELS_TARGETS.get(tc[i], tc[i]) for i, v in enumerate(pred_final) if v == 1]
    print(f"\n=== {nom} === ({len(ci)} CI)")
    for c in ci:
        print(f"  {c}")
    return ci


passed = 0
total = 7

# Test 1: Aucune maladie -> 0 CI
ci = test_patient("Aucune maladie", {})
assert len(ci) == 0, f"ECHEC: 0 CI attendu, {len(ci)} obtenu"
print("  -> OK"); passed += 1

# Test 2: Grossesse -> >= 10 CI
ci = test_patient("Grossesse", {"Maladie_Grossesse": 1})
assert len(ci) >= 10, f"Grossesse: >=10 CI attendu, {len(ci)} obtenu"
print("  -> OK"); passed += 1

# Test 3: Asthme + Warfarine -> beta-bloquants interdits
ci = test_patient("Asthme+Warfarine", {
    "Maladie_Asthme": 1,
    "Med_En_Cours_Anticoagulant_Warfarine": 1
})
assert any("bloquant" in c.lower() for c in ci), "Asthme doit interdire beta-bloquants"
print("  -> OK"); passed += 1

# Test 4: Allergie Penicilline -> exactement 1 CI (Penicilline)
ci = test_patient("Allergie Penicilline", {"Maladie_Allergie_Penicilline": 1})
assert any("nicilline" in c for c in ci), "Allergie doit interdire Penicilline"
assert len(ci) == 1, f"Allergie penicilline: 1 CI attendue, {len(ci)} obtenu"
print("  -> OK"); passed += 1

# Test 5: HTA -> AINS interdit
ci = test_patient("HTA", {"Maladie_HTA": 1})
assert any("AINS" in c for c in ci), "HTA doit interdire AINS"
print("  -> OK"); passed += 1

# Test 6: Insuffisance Renale -> Metformine interdite
ci = test_patient("Insuf Renale", {"Maladie_Insuffisance_Renale": 1})
assert any("Metformine" in c for c in ci), "IR doit interdire Metformine"
print("  -> OK"); passed += 1

# Test 7: Diabete + HTA + IEC -> Corticoides interdits
ci = test_patient("Diabete+HTA+IEC", {
    "Maladie_Diabete": 1,
    "Maladie_HTA": 1,
    "Med_En_Cours_IEC_Enalapril": 1
})
assert any("Cortico" in c for c in ci), "Diabete doit interdire Corticoides"
print("  -> OK"); passed += 1

print(f"\n{'='*50}")
print(f"TOUS LES {passed}/{total} TESTS PASSENT - LOGIQUE MEDICALE OK")
print(f"{'='*50}")
