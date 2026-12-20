import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline import MODELE, REGLE_1, REGLE_2, comparer, entrainer, lire_tabpfn, preparer, semaines_episodes, variables  # noqa: E402


def panel_simule(n=80, promos=(30, 31, 34), client="C1"):
    s = pd.date_range("2016-01-04", periods=n, freq="7D")
    iso = s.isocalendar()
    ca = np.where(np.arange(n) % 3 == 0, 100.0 + np.arange(n), 0.0)
    promo = np.isin(np.arange(n), promos)
    ca = np.where(promo, 999.0, ca)
    return pd.DataFrame({"CodeClient": client, "BRAND": "SLV", "semaine": s, "ca_net": ca, "flag_promo": promo,
                         "flag_achat": ca > 0, "TYPE_CANAL": "DIRECT", "semaine_iso": iso.week.to_numpy(int),
                         "annee_iso": iso.year.to_numpy(int), "jours_ramadan": 0, "flag_aid": False,
                         "flag_ete": False, "flag_mois_incomplet": False})


def episodes_de(p, bornes):
    return pd.DataFrame([{"id_episode": i, "CodeClient": "C1", "BRAND": "SLV", "semaine_debut": p.semaine[a],
                          "semaine_fin": p.semaine[b], "nb_semaines": b - a + 1} for i, (a, b) in enumerate(bornes, 1)])


@pytest.mark.parametrize("h", [1, 5])
def test_features_do_not_change_when_weeks_after_the_origin_change(h):
    p = panel_simule()
    cible = 60
    connu = p.index <= cible - h
    futur = p.assign(ca_net=p.ca_net.where(connu, 12345.0), flag_achat=p.flag_achat.where(connu, True),
                     flag_promo=p.flag_promo.where(connu, False))
    pd.testing.assert_frame_equal(variables(preparer(p), [cible], h), variables(preparer(futur), [cible], h))


def test_rules_use_last_week_and_last_four_weeks_without_promo():
    p = panel_simule()
    x = variables(preparer(p), [32], 1).iloc[0]
    assert x.e_ca_1 == 999.0  # semaine précédente, en promo
    assert x.e_np_moy4 == p.ca_net[[26, 27, 28, 29]].mean()  # saute les promos 30 et 31


def test_history_never_crosses_two_couples():
    p = preparer(pd.concat([panel_simule(), panel_simule(client="C2")]))
    assert variables(p, [80], 1).filter(like="e_").drop(columns="semaine_iso", errors="ignore").isna().all(axis=None)


def test_training_refuses_promo_weeks():
    with pytest.raises(ValueError):
        entrainer(preparer(panel_simule()), np.array([30]), {"objective": "l2"})


def test_each_episode_week_is_counted_once():
    p = preparer(panel_simule())
    s = semaines_episodes(p, episodes_de(p, [(30, 31), (34, 34)]))
    assert s.groupby("id_episode").size().to_dict() == {1: 6, 2: 5}
    comptees = s[s.compter]
    assert not comptees.duplicated("semaine").any()
    assert comptees.semaine.tolist() == p.semaine[30:39].tolist()
    assert s[s.phase == "pendant"].flag_promo.all()


def test_gap_is_method_minus_best_rule_and_zero_for_that_rule():
    e = np.array([1.0, -3.0, 2.0, 4.0])
    r = comparer({REGLE_1: 2 * e, REGLE_2: e, MODELE: 0.5 * e}, ["A", "A", "B", "B"]).set_index("methode")
    assert r.mae[REGLE_2] == 2.5 and r.ecart[REGLE_2] == r.ecart_bas[REGLE_2] == r.ecart_haut[REGLE_2] == 0
    assert r.ecart[MODELE] == -1.25 and r.ecart_haut[MODELE] < 0 < r.ecart_bas[REGLE_1]


def test_tabpfn_predictions_are_ignored_when_they_do_not_cover_the_panel():
    lignes = panel_simule()[["CodeClient", "BRAND", "semaine"]]
    tab = lignes.assign(usage="test", pred=1.0, pred_mediane=0.0)
    assert len(lire_tabpfn(tab, "test", lignes)) == len(lignes)
    assert lire_tabpfn(tab.iloc[1:], "test", lignes) is None and lire_tabpfn(None, "test", lignes) is None
