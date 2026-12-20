"""La règle des 5 clients s'applique aussi à la stabilité et aux groupes de clients."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from segments_clients import bootstrap  # noqa: E402
from stabilite import calculer  # noqa: E402


def impacts(clients_commande, autres=8):
    blocs = [pd.DataFrame({"id_client": [f"C{i % n}" for i in range(40)], "reference": ref, "impact_mad": 100.0})
             for ref, n in (("commande", clients_commande), ("semaine_moyenne", autres))]
    return pd.concat(blocs).assign(id_episode=lambda d: d.index, fenetre_apres=4, TYPE_CANAL="DIRECT", BRAND="VVR", mecanique="DISCOUNT")


def test_verdict_needs_five_clients_with_the_strict_reference():
    assert set(calculer(impacts(8)).stabilite) == {"Robuste"}
    t = calculer(impacts(4))
    assert set(t.stabilite) == {"Non concluant"}
    assert t[t.reference == "commande"].decision.isna().all()


def test_client_group_bootstrap_refuses_to_decide_under_five_clients():
    assert bootstrap(pd.Series([100.0] * 4))[3] == "DONNÉES INSUFFISANTES"
    assert bootstrap(pd.Series([100.0] * 5))[3] == "PROLONGER"
