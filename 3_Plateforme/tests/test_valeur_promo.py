import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import valeur_promo as vp  # noqa: E402
from panel import construire_episodes  # noqa: E402


def panel_simule(n=130, promos=(20, 40, 60, 80, 100, 115)):
    """Un client, une marque, de 2015 à mi-2017 : un achat toutes les deux semaines, promos au triple du montant."""
    s = pd.date_range("2015-01-05", periods=n, freq="7D")
    i = np.arange(n)
    promo = np.isin(i, promos)
    ca = np.where(promo, 300.0, np.where(i % 2 == 1, 100.0 + i % 5, 0.0))
    iso = s.isocalendar()
    return pd.DataFrame({
        "CodeClient": "C1", "BRAND": "SLV", "semaine": s, "ca_net": ca, "flag_promo": promo, "flag_achat": ca > 0,
        "TYPE_CANAL": "INDIRECT", "BRANCH_CODE": 1, "semaine_iso": iso.week.to_numpy(int), "annee_iso": iso.year.to_numpy(int),
        "jours_ramadan": 0, "flag_aid": False, "flag_ete": False, "flag_ramadan": False, "flag_mois_incomplet": False,
        "code_promo": pd.Series(np.where(promo, "PP_SLV150>6_9%", None), dtype=object),
        "mecanique": pd.Series(np.where(promo, "DISCOUNT", None), dtype=object), "flag_promo_article": promo,
        "flag_promo_mix": False, "flag_promo_officielle": promo, "qte_pack": 1.0, "qte_gratuit": 0.0,
        "valeur_gratuit": 0.0, "remise": 0.0})


def test_planned_discount_and_threshold_are_read_from_the_code():
    codes = pd.Series(["PP_BRYZA150>6_9%", "PP_MNT_5L_10+1", "9925_91025_MNT5L>16U=11%", "PP_MNT50%", "REMISE_SANS_CODE"])
    r = vp.lire_code(codes)
    assert r.taux_prevu.round(4).tolist()[:3] == [0.09, 0.0909, 0.11] and r.taux_prevu[3:].isna().all()
    assert r.seuil_prevu.tolist()[:3] == [6, 10, 16] and r.seuil_prevu[3:].isna().all()


def test_features_ignore_everything_from_the_promo_start_onwards():
    p = panel_simule()
    ep = construire_episodes(p)
    debut = ep.semaine_debut[3]
    change = p.assign(ca_net=p.ca_net.where(p.semaine < debut, 9999.0), flag_achat=p.flag_achat | (p.semaine >= debut))
    avant, apres = vp.explicatives(p, ep), vp.explicatives(change, ep)
    pd.testing.assert_frame_equal(avant.iloc[:4], apres.iloc[:4])
    assert not avant.iloc[4:].equals(apres.iloc[4:])


def test_training_target_does_not_use_sales_from_the_test_period():
    p = panel_simule()
    ep = construire_episodes(p)
    change = p.assign(ca_net=p.ca_net.where(p.semaine < vp.DEBUT_TEST, 9999.0))
    a, b = vp.cible(p, ep, vp.DEBUT_TEST), vp.cible(change, ep, vp.DEBUT_TEST)
    assert len(a) > 0
    pd.testing.assert_series_equal(a, b)
    assert ep.set_index("id_episode").semaine_fin[a.index].max() + pd.Timedelta(weeks=vp.FENETRE) < vp.DEBUT_TEST


def test_unfinished_promo_does_not_change_the_previous_target():
    p = panel_simule(promos=(20, 40, 60, 80, 102))          # la promo 102 commence avant la coupure, son suivi la dépasse
    ep = construire_episodes(p)
    r = vp.cible(p, ep, vp.DEBUT_TEST)
    sans = p[p.semaine < ep.semaine_debut[4]]
    attendu = vp.cible(sans, ep.iloc[:4], vp.DEBUT_TEST)
    assert ep.semaine_debut[4] < vp.DEBUT_TEST and ep.id_episode[4] not in r.index
    assert r[ep.id_episode[3]] == pytest.approx(attendu[ep.id_episode[3]], rel=0.05)


def test_rule_falls_back_to_segment_then_type_for_an_unknown_client():
    train = pd.DataFrame({"CodeClient": ["A", "A", "B"], "TYPE_CANAL": "DIRECT", "BRAND": ["SLV", "SLV", "MNT"],
                          "mecanique": "DISCOUNT", "y": [10.0, 20.0, 60.0]})
    test = pd.DataFrame({"CodeClient": ["A", "C", "C"], "TYPE_CANAL": "DIRECT", "BRAND": ["SLV", "MNT", "PRL"], "mecanique": "DISCOUNT"})
    assert vp.predire_regle(train, test, ["CodeClient"], "mean").tolist() == [15.0, 60.0, 30.0]


def test_top_share_splits_ties_and_keeps_the_number_of_places():
    assert vp.poids_top(np.array([5.0, 4.0, 3.0, 2.0, 1.0])).tolist() == [1, 0, 0, 0, 0]
    assert vp.poids_top(np.ones(10)).tolist() == pytest.approx([0.2] * 10)


def test_ranking_scores_for_perfect_and_constant_predictions():
    y, c = np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array(list("AABBB"))
    r = vp.classer(y, {"parfait": y, "constant": np.zeros(5)}, c).set_index("methode")
    assert r.loc["parfait", ["rang", "rang_a_client_egal", "valeur_top"]].tolist() == pytest.approx([1, 1, 5])
    assert r.loc["constant", ["rang", "rang_a_client_egal", "valeur_top"]].tolist() == pytest.approx([0, 0, 3])
