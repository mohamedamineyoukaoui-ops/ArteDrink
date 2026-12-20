"""Le croisement par groupe de clients garde tous les épisodes et refuse de décider sous 5 clients."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from groupes_promo import EXCLU, croiser  # noqa: E402


def episodes(clients, groupe):
    return pd.DataFrame({"CodeClient": clients, "groupe": groupe, "TYPE_CANAL": "INDIRECT", "BRAND": "SLV", "mecanique": "DISCOUNT",
                         "reference": "commande", "impact_mad": [100.0 + i for i in range(len(clients))]})


def test_decision_par_groupe():
    d = pd.concat([episodes([f"C{i}" for i in range(6)], "opportunistes"), episodes(["D1", "D2", EXCLU], "dépendants")])

    t = croiser(d)

    tous = t[t.version == "tous"].set_index("groupe")
    assert tous.n_episodes.sum() == len(d)
    assert tous.decision["opportunistes"] == "PROLONGER"
    assert tous.decision["dépendants"] == "DONNÉES INSUFFISANTES"
    assert t[(t.version != "tous") & (t.groupe == "dépendants")].n_clients.item() == 2
