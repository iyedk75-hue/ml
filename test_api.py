"""Tests automatisés de l'API de prédiction."""
import urllib.request
import json

BASE = "http://127.0.0.1:5000/api/predict"

def test(nom, payload):
    data_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE, data=data_bytes, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())
    print(f"\n=== {nom} ===")
    print(f"Total CI: {data['total']} | Méthode: {data['methode']}")
    for ci in data["contre_indications"]:
        expl = ci["explications"][0] if ci["explications"] else ""
        print(f"  {ci['label']} [{ci['source']}]")
        if expl:
            print(f"    -> {expl[:100]}")
    return data

# Test 1: Grossesse seule
d = test("Grossesse", {"Maladie_Grossesse": 1})
assert d["total"] >= 10, "Grossesse devrait avoir beaucoup de CI"

# Test 2: Asthme + Warfarine
d = test("Asthme + Warfarine", {"Maladie_Asthme": 1, "Med_En_Cours_Anticoagulant_Warfarine": 1})
labels = [c["label"] for c in d["contre_indications"]]
assert any("Bêta-bloquant" in l for l in labels), "Asthme doit interdire bêta-bloquants"
assert any("Aspirine" in l for l in labels), "Warfarine doit interdire aspirine"

# Test 3: Aucune maladie
d = test("Aucune maladie", {})
assert d["total"] == 0, f"Aucune maladie devrait = 0 CI, mais {d['total']}"

# Test 4: Allergie pénicilline
d = test("Allergie Pénicilline", {"Maladie_Allergie_Penicilline": 1})
labels = [c["label"] for c in d["contre_indications"]]
assert any("Pénicilline" in l for l in labels), "Doit interdire pénicilline"

# Test 5: HTA (nouvelle règle)
d = test("HTA seule", {"Maladie_HTA": 1})
labels = [c["label"] for c in d["contre_indications"]]
assert any("AINS" in l for l in labels), "HTA doit interdire les AINS"

# Test 6: Insuffisance rénale
d = test("Insuffisance rénale", {"Maladie_Insuffisance_Renale": 1})
labels = [c["label"] for c in d["contre_indications"]]
assert any("Metformine" in l for l in labels), "IR doit interdire metformine"
assert any("Aminoglycoside" in l for l in labels), "IR doit interdire aminoglycosides"

# Test 7: Diabète + HTA + IEC
d = test("Diabète+HTA+IEC", {
    "Maladie_Diabete": 1, "Maladie_HTA": 1, "Med_En_Cours_IEC_Enalapril": 1
})
labels = [c["label"] for c in d["contre_indications"]]
assert any("Corticoïde" in l for l in labels), "Diabète doit interdire corticoïdes"

print("\n" + "=" * 50)
print("✅ TOUS LES TESTS PASSENT — Résultats logiques !")
print("=" * 50)
