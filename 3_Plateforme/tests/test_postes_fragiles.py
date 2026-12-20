"""Le creux manquant est complété par la moyenne observée, et la version sans correction redonne le chiffre officiel."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
from postes_fragiles import SEMAINES, versions  # noqa: E402


def segment(**colonnes):
    n = 6
    base = {"CodeClient": [f"C{i}" for i in range(n)], "surplus": 100.0, "valeur_gratuit": 0.0, "cannibalisation": 10.0, "pertes_autres": 30.0,
            "partage_ca": 10.0, "partage_hausse": 10.0, "charge_entiere": 10.0, "impact_mad": 90.0, **{f"creux_{k}": 5.0 for k in SEMAINES}}
    return pd.DataFrame({**base, **colonnes}, index=range(n))


def test_creux_manquant_complete_par_la_moyenne_observee():
    x = segment(creux_4=[np.nan] * 3 + [5.0] * 3)
    v = {nom: total for nom, total, *_ in versions(x)}
    assert v["Sans correction"] == pytest.approx(540)
    assert v["Creux : référence retrouvée"] == pytest.approx(540 - 6 * 15 - 3 * 5)
    assert v["Creux : complété par la moyenne du segment"] == pytest.approx(540 - 6 * 20)
    assert v["Creux : complété par la moyenne du client"] == pytest.approx(540 - 6 * 20)


def test_pertes_seules_ignorent_les_gains():
    v = {nom: total for nom, total, *_ in versions(segment())}
    assert v["Autres marques : pertes seules, gains ignorés"] == pytest.approx(6 * 70)


@pytest.mark.skipif(not (RACINE / "results" / "postes_fragiles.parquet").exists(), reason="lancer run_all.py d'abord")
def test_version_sans_correction_egale_impact_officiel():
    cle = ["TYPE_CANAL", "BRAND", "mecanique"]
    t, i = (pd.read_parquet(RACINE / "results" / f"{n}.parquet") for n in ("postes_fragiles", "impact"))
    t = t[(t.version == "Sans correction") & (t.reference == "officielle") & (t.BRAND != "Tous")]
    i = i[(i.niveau == "canal_marque_mecanique") & (i.reference == "commande") & (i.fenetre_apres == 4) & (i.perimetre == "sans_CUST000059")]
    m = t.merge(i, on=cle, validate="1:1", suffixes=("", "_i"))
    assert len(m) == len(t) > 0
    assert np.allclose(m.impact_mad, m.total) and np.allclose(m.bas, m.total_bas, equal_nan=True) and np.allclose(m.haut, m.total_haut, equal_nan=True)
