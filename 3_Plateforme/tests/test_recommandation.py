"""PROLONGER demande que tous les contrôles passent ; sinon MODIFIER avec la raison."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from decision import INSUFFISANT  # noqa: E402
from recommandation import CLE, CREUX_COMPLETE, recommander  # noqa: E402

BON = {"officiel_decision": "PROLONGER", "officiel_episodes": 100, "officiel_mad": 1.0, "seuil_episodes": 60, "seuil_decision": "PROLONGER", "p_corrigee": 0.01}
POSTE = {"reference": "prudente", "version": CREUX_COMPLETE, "impact_mad": 1.0, "bas": 0.5, "haut": 2.0}


@pytest.mark.parametrize("ecart, stabilite, decision, statut", [
    ({}, "Robuste", "PROLONGER", "confirmé"),
    ({"seuil_decision": "MODIFIER"}, "Robuste", "MODIFIER", "à confirmer"),
    ({"seuil_episodes": 10}, "Robuste", "MODIFIER", "à confirmer"),
    ({"seuil_episodes": float("nan")}, "Robuste", "MODIFIER", "à confirmer"),
    ({"p_corrigee": 0.13}, "Robuste", "MODIFIER", "à confirmer"),
    ({}, "Fragile", "MODIFIER", "à confirmer"),
    ({"officiel_decision": "MODIFIER"}, "Robuste", "MODIFIER", "gain non démontré"),
    ({"officiel_decision": "ARRÊTER"}, "Robuste", "ARRÊTER", "perte mesurée"),
    ({}, "Non concluant", INSUFFISANT, "non concluant"),
])
def test_un_seul_controle_manque_et_la_promo_n_est_plus_prolongee(ecart, stabilite, decision, statut):
    cle = dict(zip(CLE, ("INDIRECT", "PRL", "DISCOUNT")))
    r = recommander(pd.DataFrame([{**cle, **BON, **ecart}]), pd.DataFrame([{**cle, "version": "sans_CUST000059", "stabilite": stabilite}]),
                    pd.DataFrame([{**cle, **POSTE, "decision": "PROLONGER"}])).iloc[0]
    assert (r.decision, r.statut) == (decision, statut)


def test_un_creux_complete_qui_efface_le_gain_met_la_promo_a_surveiller():
    cle = dict(zip(CLE, ("INDIRECT", "MNT", "DISCOUNT")))
    r = recommander(pd.DataFrame([{**cle, **BON}]), pd.DataFrame([{**cle, "version": "sans_CUST000059", "stabilite": "Robuste"}]),
                    pd.DataFrame([{**cle, **POSTE, "decision": "MODIFIER"}])).iloc[0]
    assert (r.decision, r.statut) == ("PROLONGER", "à surveiller")
