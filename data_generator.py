"""
data_generator.py — Génération de données synthétiques pour la prédiction
des contre-indications médicamenteuses.

Contient 20+ règles médicales issues de la pharmacologie clinique,
encodées sous forme de fonctions déterministes + bruit contrôlé (1 %).

Version professionnelle avec :
  - Règles médicales complètes et vérifiées
  - Explications / justifications pour chaque contre-indication
  - Approche hybride : règles déterministes + modèle ML
"""

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────
# Colonnes features (entrées)
# ──────────────────────────────────────────────

MALADIES = [
    "Maladie_Diabete",
    "Maladie_Asthme",
    "Maladie_HTA",
    "Maladie_Grossesse",
    "Maladie_Insuffisance_Renale",
    "Maladie_Insuffisance_Hepatique",
    "Maladie_Ulcere_Gastrique",
    "Maladie_Epilepsie",
    "Maladie_Depression",
    "Maladie_Insuffisance_Cardiaque",
    "Maladie_Glaucome",
    "Maladie_Thrombose",
    "Maladie_Infection_Bacterienne",
    "Maladie_Allergie_Penicilline",
]

MEDICAMENTS_EN_COURS = [
    "Med_En_Cours_Aspirine",
    "Med_En_Cours_Anticoagulant_Warfarine",
    "Med_En_Cours_Metformine",
    "Med_En_Cours_Insuline",
    "Med_En_Cours_ISRS_Fluoxetine",
    "Med_En_Cours_Lithium",
    "Med_En_Cours_Corticoide",
    "Med_En_Cours_Diuretique_Furosemide",
    "Med_En_Cours_BetaBloquant_Atenolol",
    "Med_En_Cours_IEC_Enalapril",
    "Med_En_Cours_Aminoglycoside_Gentamicine",
    "Med_En_Cours_Macrolide_Erythromycine",
    "Med_En_Cours_Tetracycline",
]

FEATURE_COLUMNS = MALADIES + MEDICAMENTS_EN_COURS

# ──────────────────────────────────────────────
# Colonnes cibles (sorties)
# ──────────────────────────────────────────────

DCI_INTERDITES = [
    "Interdit_DCI_Ibuprofene",
    "Interdit_DCI_Aspirine",
    "Interdit_DCI_AINS_Naproxene",
    "Interdit_DCI_Metformine",
    "Interdit_DCI_Warfarine",
    "Interdit_DCI_Corticoide",
    "Interdit_DCI_Tetracycline",
    "Interdit_DCI_Fluoroquinolone",
    "Interdit_DCI_Methotrexate",
    "Interdit_DCI_Lithium",
    "Interdit_DCI_Aminoglycoside",
    "Interdit_DCI_Macrolide_Erythromycine",
    "Interdit_DCI_Penicilline",
]

FAMILLES_INTERDITES = [
    "Interdit_Famille_AINS",
    "Interdit_Famille_BetaBloquant",
    "Interdit_Famille_ISRS",
    "Interdit_Famille_Diuretique_Thiazidique",
    "Interdit_Famille_Tetracycline",
    "Interdit_Famille_Aminoglycoside",
    "Interdit_Famille_Macrolide",
    "Interdit_Famille_Fluoroquinolone",
    "Interdit_Famille_Corticoide",
    "Interdit_Famille_Anticoagulant",
    "Interdit_Famille_IEC",
]

TARGET_COLUMNS = DCI_INTERDITES + FAMILLES_INTERDITES


def get_feature_columns():
    """Retourne la liste des colonnes features."""
    return list(FEATURE_COLUMNS)


def get_target_columns():
    """Retourne la liste des colonnes cibles."""
    return list(TARGET_COLUMNS)


# ══════════════════════════════════════════════
# DICTIONNAIRE DES RÈGLES MÉDICALES
# Chaque règle: condition → {cible: explication}
# ══════════════════════════════════════════════

REGLES_MEDICALES = {
    # ── R01 : Asthme ──
    "R01": {
        "nom": "Asthme — Bêta-bloquants et AINS",
        "severite": "ÉLEVÉE",
        "conditions": [("Maladie_Asthme", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_Famille_BetaBloquant": "Les bêta-bloquants provoquent un bronchospasme sévère chez l'asthmatique (blocage des récepteurs β2 bronchiques).",
            "Interdit_DCI_Aspirine": "L'aspirine peut déclencher une crise d'asthme par inhibition des COX (syndrome de Widal / asthme aspirinique).",
            "Interdit_DCI_AINS_Naproxene": "Le naproxène (AINS) peut déclencher un bronchospasme chez l'asthmatique.",
            "Interdit_Famille_AINS": "Les AINS inhibent les COX et dévient le métabolisme de l'acide arachidonique vers les leucotriènes bronchoconstricteurs.",
        },
    },
    # ── R02 : Ulcère gastrique ──
    "R02": {
        "nom": "Ulcère gastrique — AINS et Corticoïdes",
        "severite": "ÉLEVÉE",
        "conditions": [("Maladie_Ulcere_Gastrique", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_Famille_AINS": "Les AINS inhibent la synthèse des prostaglandines cytoprotectrices de la muqueuse gastrique.",
            "Interdit_DCI_Ibuprofene": "L'ibuprofène aggrave les lésions ulcéreuses par inhibition de la COX-1 gastrique.",
            "Interdit_DCI_Aspirine": "L'aspirine est un irritant direct de la muqueuse gastrique et inhibe les COX.",
            "Interdit_DCI_AINS_Naproxene": "Le naproxène est un AINS avec toxicité gastrique significative.",
            "Interdit_DCI_Corticoide": "Les corticoïdes augmentent le risque d'hémorragie digestive et retardent la cicatrisation.",
            "Interdit_Famille_Corticoide": "Les corticoïdes augmentent la sécrétion acide gastrique et réduisent la production de mucus protecteur.",
        },
    },
    # ── R03 : Insuffisance rénale ──
    "R03": {
        "nom": "Insuffisance rénale — Néphrotoxiques",
        "severite": "ÉLEVÉE",
        "conditions": [("Maladie_Insuffisance_Renale", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_DCI_Metformine": "La metformine s'accumule en insuffisance rénale → risque d'acidose lactique potentiellement mortelle.",
            "Interdit_DCI_Ibuprofene": "L'ibuprofène réduit la perfusion rénale par inhibition des prostaglandines vasodilatatrices rénales.",
            "Interdit_DCI_AINS_Naproxene": "Le naproxène est néphrotoxique, réduit le débit de filtration glomérulaire.",
            "Interdit_DCI_Aminoglycoside": "Les aminoglycosides sont néphrotoxiques (toxicité tubulaire directe).",
            "Interdit_DCI_Lithium": "Le lithium est éliminé par voie rénale, risque d'accumulation et de toxicité.",
            "Interdit_Famille_AINS": "Les AINS altèrent l'hémodynamique rénale et aggravent l'insuffisance rénale.",
            "Interdit_Famille_Aminoglycoside": "Les aminoglycosides nécessitent une fonction rénale normale pour leur élimination.",
        },
    },
    # ── R04 : Grossesse ──
    "R04": {
        "nom": "Grossesse — Tératogènes et fœtotoxiques",
        "severite": "ÉLEVÉE",
        "conditions": [("Maladie_Grossesse", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_DCI_Tetracycline": "Les tétracyclines provoquent une dyschromie dentaire et un retard de croissance osseuse fœtale.",
            "Interdit_DCI_Fluoroquinolone": "Les fluoroquinolones endommagent le cartilage articulaire fœtal (arthropathie).",
            "Interdit_DCI_Methotrexate": "Le méthotrexate est un tératogène puissant (antifolate) → malformations congénitales graves.",
            "Interdit_DCI_Ibuprofene": "L'ibuprofène provoque une fermeture prématurée du canal artériel au 3e trimestre.",
            "Interdit_DCI_AINS_Naproxene": "Le naproxène est contre-indiqué pendant la grossesse (risque fœtal cardiovasculaire).",
            "Interdit_DCI_Warfarine": "La warfarine traverse la barrière placentaire → embryopathie warfarinique (malformations nasales, osseuses).",
            "Interdit_DCI_Corticoide": "Les corticoïdes au long cours augmentent le risque de fente palatine et de retard de croissance intra-utérin.",
            "Interdit_Famille_AINS": "Tous les AINS sont contre-indiqués dès le 6e mois (fermeture canal artériel, oligoamnios).",
            "Interdit_Famille_Tetracycline": "Toute la famille des tétracyclines est tératogène.",
            "Interdit_Famille_Fluoroquinolone": "Toutes les fluoroquinolones sont tératogènes (toxicité cartilagineuse).",
            "Interdit_Famille_Anticoagulant": "Les anticoagulants oraux (AVK) sont tératogènes au 1er trimestre et hémorragiques au 3e.",
            "Interdit_Famille_IEC": "Les IEC sont fœtotoxiques : insuffisance rénale fœtale, oligoamnios, hypoplasie pulmonaire.",
        },
    },
    # ── R05 : Diabète ──
    "R05": {
        "nom": "Diabète — Hyperglycémiants",
        "severite": "MOYENNE",
        "conditions": [("Maladie_Diabete", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_DCI_Corticoide": "Les corticoïdes provoquent une hyperglycémie par néoglucogenèse hépatique et insulinorésistance.",
            "Interdit_Famille_Diuretique_Thiazidique": "Les thiazidiques réduisent la sécrétion d'insuline et aggravent l'hyperglycémie.",
            "Interdit_Famille_Corticoide": "Tous les corticoïdes déstabilisent l'équilibre glycémique du diabétique.",
        },
    },
    # ── R06 : HTA (Hypertension artérielle) ──
    "R06": {
        "nom": "HTA — AINS et Corticoïdes",
        "severite": "MOYENNE",
        "conditions": [("Maladie_HTA", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_Famille_AINS": "Les AINS réduisent l'efficacité des antihypertenseurs et provoquent une rétention hydrosodée.",
            "Interdit_DCI_Ibuprofene": "L'ibuprofène augmente la pression artérielle par rétention sodée et inhibition des prostaglandines rénales.",
            "Interdit_DCI_AINS_Naproxene": "Le naproxène augmente la pression artérielle et réduit l'effet des antihypertenseurs.",
            "Interdit_Famille_Corticoide": "Les corticoïdes provoquent une rétention hydrosodée et augmentent la pression artérielle.",
            "Interdit_DCI_Corticoide": "Les corticoïdes aggravent l'HTA par effet minéralocorticoïde.",
        },
    },
    # ── R07 : Insuffisance hépatique ──
    "R07": {
        "nom": "Insuffisance hépatique — Hépatotoxiques",
        "severite": "ÉLEVÉE",
        "conditions": [("Maladie_Insuffisance_Hepatique", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_DCI_Methotrexate": "Le méthotrexate est hépatotoxique (fibrose hépatique, cirrhose).",
            "Interdit_DCI_Macrolide_Erythromycine": "L'érythromycine est hépatotoxique (hépatite cholestatique).",
            "Interdit_DCI_Warfarine": "La warfarine dépend du métabolisme hépatique et du foie pour la synthèse des facteurs de coagulation.",
            "Interdit_Famille_Macrolide": "Les macrolides sont métabolisés par le foie et peuvent provoquer une hépatotoxicité.",
            "Interdit_Famille_Anticoagulant": "Les AVK nécessitent un foie fonctionnel pour leur métabolisme et l'effet anticoagulant est imprévisible.",
        },
    },
    # ── R08 : Épilepsie ──
    "R08": {
        "nom": "Épilepsie — Médicaments épileptogènes",
        "severite": "ÉLEVÉE",
        "conditions": [("Maladie_Epilepsie", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_DCI_Fluoroquinolone": "Les fluoroquinolones abaissent le seuil épileptogène (antagonisme GABA).",
            "Interdit_Famille_Fluoroquinolone": "Toutes les fluoroquinolones peuvent déclencher des convulsions chez l'épileptique.",
        },
    },
    # ── R09 : Insuffisance cardiaque ──
    "R09": {
        "nom": "Insuffisance cardiaque — AINS et Corticoïdes",
        "severite": "ÉLEVÉE",
        "conditions": [("Maladie_Insuffisance_Cardiaque", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_Famille_AINS": "Les AINS provoquent une rétention hydrosodée qui aggrave l'insuffisance cardiaque.",
            "Interdit_DCI_Ibuprofene": "L'ibuprofène aggrave la surcharge volumique et la rétention sodée en insuffisance cardiaque.",
            "Interdit_DCI_AINS_Naproxene": "Le naproxène augmente le risque de décompensation cardiaque.",
            "Interdit_Famille_Corticoide": "Les corticoïdes aggravent la rétention hydrosodée et la décompensation cardiaque.",
            "Interdit_DCI_Corticoide": "Les corticoïdes provoquent une surcharge volumique dangereuse en insuffisance cardiaque.",
        },
    },
    # ── R10 : Glaucome ──
    "R10": {
        "nom": "Glaucome — Corticoïdes",
        "severite": "MOYENNE",
        "conditions": [("Maladie_Glaucome", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_DCI_Corticoide": "Les corticoïdes augmentent la pression intraoculaire (PIO) et aggravent le glaucome.",
            "Interdit_Famille_Corticoide": "Tous les corticoïdes peuvent augmenter la PIO et endommager le nerf optique.",
        },
    },
    # ── R11 : Thrombose ──
    "R11": {
        "nom": "Thrombose — Interactions anticoagulants",
        "severite": "ÉLEVÉE",
        "conditions": [("Maladie_Thrombose", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_DCI_Aspirine": "L'aspirine potentialise l'effet anticoagulant → risque hémorragique majeur chez le patient sous anticoagulant.",
            "Interdit_Famille_AINS": "Les AINS augmentent le risque hémorragique chez le patient thrombotique sous anticoagulant.",
            "Interdit_DCI_Ibuprofene": "L'ibuprofène potentialise le risque hémorragique en cas de thrombose traitée.",
        },
    },
    # ── R12 : Allergie pénicilline ──
    "R12": {
        "nom": "Allergie pénicilline — Pénicillines",
        "severite": "ÉLEVÉE",
        "conditions": [("Maladie_Allergie_Penicilline", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_DCI_Penicilline": "Réaction allergique croisée → risque de choc anaphylactique potentiellement mortel.",
        },
    },
    # ── R13 : Anticoagulant Warfarine en cours ──
    "R13": {
        "nom": "Warfarine en cours — Risque hémorragique",
        "severite": "ÉLEVÉE",
        "conditions": [("Med_En_Cours_Anticoagulant_Warfarine", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_DCI_Ibuprofene": "L'ibuprofène potentialise l'effet de la warfarine → risque hémorragique majeur.",
            "Interdit_DCI_Aspirine": "L'aspirine ajoutée à la warfarine augmente considérablement le risque de saignement.",
            "Interdit_DCI_AINS_Naproxene": "Le naproxène potentialise l'effet anticoagulant de la warfarine.",
            "Interdit_Famille_AINS": "Tous les AINS augmentent le risque hémorragique sous warfarine (inhibition plaquettaire + gastrotoxicité).",
        },
    },
    # ── R14 : ISRS + Lithium en cours → syndrome sérotoninergique ──
    "R14": {
        "nom": "ISRS + Lithium — Syndrome sérotoninergique",
        "severite": "ÉLEVÉE",
        "conditions": [("Med_En_Cours_ISRS_Fluoxetine", 1), ("Med_En_Cours_Lithium", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_DCI_Lithium": "Association ISRS + Lithium → risque de syndrome sérotoninergique (hyperthermie, myoclonies, confusion).",
            "Interdit_Famille_ISRS": "Le cumul d'agents sérotoninergiques augmente le risque de toxicité sérotoninergique.",
        },
    },
    # ── R15 : Aminoglycoside en cours ──
    "R15": {
        "nom": "Aminoglycoside en cours — Néphro/ototoxicité",
        "severite": "ÉLEVÉE",
        "conditions": [("Med_En_Cours_Aminoglycoside_Gentamicine", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_Famille_Aminoglycoside": "Ne pas cumuler les aminoglycosides : risque de néphrotoxicité et ototoxicité additives.",
            "Interdit_DCI_Aminoglycoside": "Risque de surdosage néphrotoxique et ototoxique par accumulation.",
        },
    },
    # ── R16 : IEC en cours → AINS interdits ──
    "R16": {
        "nom": "IEC en cours — AINS réduisent efficacité",
        "severite": "MOYENNE",
        "conditions": [("Med_En_Cours_IEC_Enalapril", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_Famille_AINS": "Les AINS réduisent l'effet néphroprotecteur et antihypertenseur des IEC.",
            "Interdit_DCI_Ibuprofene": "L'ibuprofène antagonise l'effet des IEC et augmente le risque d'insuffisance rénale aiguë.",
            "Interdit_DCI_AINS_Naproxene": "Le naproxène réduit l'efficacité de l'énalapril et augmente le risque rénal.",
        },
    },
    # ── R17 : Lithium en cours → AINS interdits ──
    "R17": {
        "nom": "Lithium en cours — AINS augmentent lithémie",
        "severite": "ÉLEVÉE",
        "conditions": [("Med_En_Cours_Lithium", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_Famille_AINS": "Les AINS réduisent la clairance rénale du lithium → risque de surdosage toxique.",
            "Interdit_DCI_Ibuprofene": "L'ibuprofène augmente la lithémie de 15-20% → risque de toxicité (tremblements, confusion).",
            "Interdit_DCI_AINS_Naproxene": "Le naproxène augmente la concentration plasmatique du lithium.",
        },
    },
    # ── R18 : Corticoïde en cours → AINS interdits ──
    "R18": {
        "nom": "Corticoïde en cours — Risque GI additif",
        "severite": "MOYENNE",
        "conditions": [("Med_En_Cours_Corticoide", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_Famille_AINS": "Association corticoïde + AINS → risque d'ulcère gastroduodénal et d'hémorragie digestive multiplié par 4.",
            "Interdit_DCI_Ibuprofene": "L'ibuprofène + corticoïde = risque gastro-intestinal très élevé.",
            "Interdit_DCI_AINS_Naproxene": "Le naproxène + corticoïde augmente le risque d'ulcère et de perforation digestive.",
            "Interdit_DCI_Aspirine": "L'aspirine + corticoïde augmente significativement le risque de saignement digestif.",
        },
    },
    # ── R19 : Diurétique en cours + Aminoglycoside → ototoxicité ──
    "R19": {
        "nom": "Diurétique + Aminoglycoside — Ototoxicité",
        "severite": "ÉLEVÉE",
        "conditions": [("Med_En_Cours_Diuretique_Furosemide", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_Famille_Aminoglycoside": "Le furosémide potentialise l'ototoxicité des aminoglycosides.",
            "Interdit_DCI_Aminoglycoside": "Association furosémide + aminoglycoside → risque d'ototoxicité irréversible.",
        },
    },
    # ── R20 : Macrolide + Warfarine → potentialisation anticoagulante ──
    "R20": {
        "nom": "Macrolide + Warfarine — Potentialisation",
        "severite": "ÉLEVÉE",
        "conditions": [("Med_En_Cours_Macrolide_Erythromycine", 1), ("Med_En_Cours_Anticoagulant_Warfarine", 1)],
        "operateur": "ET",
        "interdictions": {
            "Interdit_DCI_Macrolide_Erythromycine": "L'érythromycine inhibe le CYP3A4 et augmente l'effet de la warfarine → hémorragie.",
            "Interdit_Famille_Macrolide": "Les macrolides potentialisent l'effet anticoagulant de la warfarine par inhibition enzymatique.",
        },
    },
}


def appliquer_regles(row: dict) -> dict:
    """Applique toutes les règles médicales déterministes depuis le dictionnaire."""
    for regle_id, regle in REGLES_MEDICALES.items():
        conditions = regle["conditions"]
        operateur = regle.get("operateur", "ET")

        if operateur == "ET":
            active = all(row.get(cond, 0) == val for cond, val in conditions)
        else:
            active = any(row.get(cond, 0) == val for cond, val in conditions)

        if active:
            for cible in regle["interdictions"]:
                row[cible] = 1

    return row


def obtenir_explications(patient: dict) -> list:
    """
    Pour un vecteur patient donné, retourne la liste des explications
    pour chaque contre-indication activée par les règles.

    Returns
    -------
    list of dict
        [{"regle_id": "R01", "regle_nom": "...", "severite": "...",
          "cible": "Interdit_DCI_...", "explication": "..."}, ...]
    """
    explications = []
    for regle_id, regle in REGLES_MEDICALES.items():
        conditions = regle["conditions"]
        operateur = regle.get("operateur", "ET")

        if operateur == "ET":
            active = all(patient.get(cond, 0) == val for cond, val in conditions)
        else:
            active = any(patient.get(cond, 0) == val for cond, val in conditions)

        if active:
            for cible, explication in regle["interdictions"].items():
                explications.append({
                    "regle_id": regle_id,
                    "regle_nom": regle["nom"],
                    "severite": regle["severite"],
                    "cible": cible,
                    "explication": explication,
                })
    return explications


def verification_regles(patient: dict) -> dict:
    """
    Vérification déterministe par règles médicales.
    Retourne un dict {cible: 1/0} basé uniquement sur les règles.
    Utilisé comme filet de sécurité en complément du ML.
    """
    resultat = {col: 0 for col in TARGET_COLUMNS}
    row = dict(patient)  # copie
    row.update(resultat)
    row = appliquer_regles(row)
    return {col: row[col] for col in TARGET_COLUMNS}


# ──────────────────────────────────────────────
# Génération du dataset
# ──────────────────────────────────────────────

def generer_dataset(n_patients: int = 15000, seed: int = 42, bruit: float = 0.01) -> pd.DataFrame:
    """
    Génère un dataset de patients synthétiques avec contre-indications.

    Parameters
    ----------
    n_patients : int
        Nombre de patients à générer (15 000 par défaut pour un entraînement robuste).
    seed : int
        Graine pour la reproductibilité.
    bruit : float
        Taux de bruit aléatoire (flip) sur les cibles (1 % — réduit pour fiabilité médicale).

    Returns
    -------
    pd.DataFrame
        DataFrame avec 27 features + 24 targets.
    """
    rng = np.random.RandomState(seed)

    # Prévalence approximative des maladies (données épidémiologiques)
    prevalence_maladies = {
        "Maladie_Diabete": 0.20,
        "Maladie_Asthme": 0.15,
        "Maladie_HTA": 0.30,
        "Maladie_Grossesse": 0.08,
        "Maladie_Insuffisance_Renale": 0.10,
        "Maladie_Insuffisance_Hepatique": 0.07,
        "Maladie_Ulcere_Gastrique": 0.10,
        "Maladie_Epilepsie": 0.05,
        "Maladie_Depression": 0.15,
        "Maladie_Insuffisance_Cardiaque": 0.08,
        "Maladie_Glaucome": 0.06,
        "Maladie_Thrombose": 0.07,
        "Maladie_Infection_Bacterienne": 0.12,
        "Maladie_Allergie_Penicilline": 0.08,
    }

    prevalence_meds = {
        "Med_En_Cours_Aspirine": 0.15,
        "Med_En_Cours_Anticoagulant_Warfarine": 0.10,
        "Med_En_Cours_Metformine": 0.12,
        "Med_En_Cours_Insuline": 0.08,
        "Med_En_Cours_ISRS_Fluoxetine": 0.10,
        "Med_En_Cours_Lithium": 0.04,
        "Med_En_Cours_Corticoide": 0.08,
        "Med_En_Cours_Diuretique_Furosemide": 0.07,
        "Med_En_Cours_BetaBloquant_Atenolol": 0.10,
        "Med_En_Cours_IEC_Enalapril": 0.09,
        "Med_En_Cours_Aminoglycoside_Gentamicine": 0.05,
        "Med_En_Cours_Macrolide_Erythromycine": 0.06,
        "Med_En_Cours_Tetracycline": 0.04,
    }

    # Comorbidités réalistes : certaines maladies augmentent la probabilité d'autres
    comorbidites = {
        "Maladie_HTA": {"Maladie_Insuffisance_Cardiaque": 0.25, "Maladie_Insuffisance_Renale": 0.20},
        "Maladie_Diabete": {"Maladie_HTA": 0.40, "Maladie_Insuffisance_Renale": 0.15},
        "Maladie_Insuffisance_Cardiaque": {"Maladie_Insuffisance_Renale": 0.20},
        "Maladie_Depression": {"Maladie_Epilepsie": 0.08},
    }

    records = []
    for _ in range(n_patients):
        row = {}

        # Générer maladies
        for col in MALADIES:
            row[col] = int(rng.random() < prevalence_maladies[col])

        # Appliquer comorbidités réalistes
        for maladie_source, cibles in comorbidites.items():
            if row.get(maladie_source, 0) == 1:
                for maladie_cible, proba_supp in cibles.items():
                    if row.get(maladie_cible, 0) == 0 and rng.random() < proba_supp:
                        row[maladie_cible] = 1

        # Générer médicaments en cours (avec cohérence maladie→traitement)
        for col in MEDICAMENTS_EN_COURS:
            row[col] = int(rng.random() < prevalence_meds[col])

        # Cohérence médicale : patients diabétiques plus susceptibles d'être sous metformine
        if row["Maladie_Diabete"] and row["Med_En_Cours_Metformine"] == 0:
            if rng.random() < 0.50:
                row["Med_En_Cours_Metformine"] = 1
        if row["Maladie_HTA"] and row["Med_En_Cours_IEC_Enalapril"] == 0:
            if rng.random() < 0.35:
                row["Med_En_Cours_IEC_Enalapril"] = 1
        if row["Maladie_Thrombose"] and row["Med_En_Cours_Anticoagulant_Warfarine"] == 0:
            if rng.random() < 0.60:
                row["Med_En_Cours_Anticoagulant_Warfarine"] = 1
        if row["Maladie_Depression"] and row["Med_En_Cours_ISRS_Fluoxetine"] == 0:
            if rng.random() < 0.40:
                row["Med_En_Cours_ISRS_Fluoxetine"] = 1

        # Initialiser toutes les cibles à 0
        for col in TARGET_COLUMNS:
            row[col] = 0

        # Appliquer les règles médicales
        row = appliquer_regles(row)

        # Ajouter du bruit minimal (simule les cas limites / variabilité clinique)
        for col in TARGET_COLUMNS:
            if rng.random() < bruit:
                row[col] = 1 - row[col]  # flip

        records.append(row)

    df = pd.DataFrame(records)
    return df[FEATURE_COLUMNS + TARGET_COLUMNS]


# ──────────────────────────────────────────────
# Labels lisibles pour l'interface web
# ──────────────────────────────────────────────

LABELS_MALADIES = {
    "Maladie_Diabete": "Diabète",
    "Maladie_Asthme": "Asthme",
    "Maladie_HTA": "Hypertension artérielle (HTA)",
    "Maladie_Grossesse": "Grossesse",
    "Maladie_Insuffisance_Renale": "Insuffisance rénale",
    "Maladie_Insuffisance_Hepatique": "Insuffisance hépatique",
    "Maladie_Ulcere_Gastrique": "Ulcère gastrique",
    "Maladie_Epilepsie": "Épilepsie",
    "Maladie_Depression": "Dépression",
    "Maladie_Insuffisance_Cardiaque": "Insuffisance cardiaque",
    "Maladie_Glaucome": "Glaucome",
    "Maladie_Thrombose": "Thrombose",
    "Maladie_Infection_Bacterienne": "Infection bactérienne",
    "Maladie_Allergie_Penicilline": "Allergie à la pénicilline",
}

LABELS_MEDICAMENTS = {
    "Med_En_Cours_Aspirine": "Aspirine",
    "Med_En_Cours_Anticoagulant_Warfarine": "Anticoagulant (Warfarine)",
    "Med_En_Cours_Metformine": "Metformine",
    "Med_En_Cours_Insuline": "Insuline",
    "Med_En_Cours_ISRS_Fluoxetine": "ISRS (Fluoxétine)",
    "Med_En_Cours_Lithium": "Lithium",
    "Med_En_Cours_Corticoide": "Corticoïde",
    "Med_En_Cours_Diuretique_Furosemide": "Diurétique (Furosémide)",
    "Med_En_Cours_BetaBloquant_Atenolol": "Bêta-bloquant (Aténolol)",
    "Med_En_Cours_IEC_Enalapril": "IEC (Énalapril)",
    "Med_En_Cours_Aminoglycoside_Gentamicine": "Aminoglycoside (Gentamicine)",
    "Med_En_Cours_Macrolide_Erythromycine": "Macrolide (Érythromycine)",
    "Med_En_Cours_Tetracycline": "Tétracycline",
}

LABELS_TARGETS = {
    "Interdit_DCI_Ibuprofene": "⛔ DCI : Ibuprofène",
    "Interdit_DCI_Aspirine": "⛔ DCI : Aspirine",
    "Interdit_DCI_AINS_Naproxene": "⛔ DCI : AINS-Naproxène",
    "Interdit_DCI_Metformine": "⛔ DCI : Metformine",
    "Interdit_DCI_Warfarine": "⛔ DCI : Warfarine",
    "Interdit_DCI_Corticoide": "⛔ DCI : Corticoïde",
    "Interdit_DCI_Tetracycline": "⛔ DCI : Tétracycline",
    "Interdit_DCI_Fluoroquinolone": "⛔ DCI : Fluoroquinolone",
    "Interdit_DCI_Methotrexate": "⛔ DCI : Méthotrexate",
    "Interdit_DCI_Lithium": "⛔ DCI : Lithium",
    "Interdit_DCI_Aminoglycoside": "⛔ DCI : Aminoglycoside",
    "Interdit_DCI_Macrolide_Erythromycine": "⛔ DCI : Macrolide-Érythromycine",
    "Interdit_DCI_Penicilline": "⛔ DCI : Pénicilline",
    "Interdit_Famille_AINS": "⛔ Famille : AINS",
    "Interdit_Famille_BetaBloquant": "⛔ Famille : Bêta-bloquant",
    "Interdit_Famille_ISRS": "⛔ Famille : ISRS",
    "Interdit_Famille_Diuretique_Thiazidique": "⛔ Famille : Diurétique-Thiazidique",
    "Interdit_Famille_Tetracycline": "⛔ Famille : Tétracycline",
    "Interdit_Famille_Aminoglycoside": "⛔ Famille : Aminoglycoside",
    "Interdit_Famille_Macrolide": "⛔ Famille : Macrolide",
    "Interdit_Famille_Fluoroquinolone": "⛔ Famille : Fluoroquinolone",
    "Interdit_Famille_Corticoide": "⛔ Famille : Corticoïde",
    "Interdit_Famille_Anticoagulant": "⛔ Famille : Anticoagulant",
    "Interdit_Famille_IEC": "⛔ Famille : IEC",
}


if __name__ == "__main__":
    df = generer_dataset(n_patients=15000, seed=42)
    df.to_csv("outputs/dataset_contre_indications.csv", index=False)
    print(f"Dataset généré : {df.shape[0]} patients, {df.shape[1]} colonnes")
    print(f"  Features : {len(FEATURE_COLUMNS)}")
    print(f"  Targets  : {len(TARGET_COLUMNS)}")
    print(f"  Règles   : {len(REGLES_MEDICALES)}")

    # Vérification : chaque cible est activée au moins une fois
    target_sums = df[TARGET_COLUMNS].sum()
    for col in TARGET_COLUMNS:
        status = "✅" if target_sums[col] > 0 else "❌ JAMAIS ACTIVÉ"
        print(f"  {col}: {int(target_sums[col])} patients positifs {status}")
