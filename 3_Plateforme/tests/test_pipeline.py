import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clean import joindre, promos_manquantes, typer_promos  # noqa: E402
from panel import calendrier, construire_episodes, construire_panel  # noqa: E402

EVENEMENTS = pd.DataFrame({
    "date": ["2017-03-02", "2017-03-30", "2017-03-31", "2017-06-07"],
    "event": ["Ramadan start", "Ramadan end", "Eid al-Fitr", "Eid al-Adha"]})


def ligne(date, ca=100.0, qte=10, code=None, **extra):
    base = dict(CodeClient="C1", BRAND="SLV", TYPE_CANAL="DIRECT", BRANCH_CODE=2, date=pd.Timestamp(date),
                CA_NET=ca, QTE_PACK=qte, QTE_GRATUIT=0, REMISE=0.0, valeur_gratuit=0.0, promo=code is not None,
                promo_officielle=code is not None, promo_article=code is not None, promo_mix=False,
                code_promo=code, mecanique="DISCOUNT" if code else None)
    return {**base, **extra}


def panel_de(*lignes):
    return construire_panel(pd.DataFrame(lignes), EVENEMENTS)


def test_join_that_duplicates_rows_is_rejected():
    g = pd.DataFrame({"k": [1], "CA_NET": [10.0]})
    with pytest.raises(ValueError):
        joindre(g, pd.DataFrame({"k": [1, 1], "x": [1, 2]}), [], "test", on="k")


def test_panel_fills_weeks_without_purchase_with_zero_and_keeps_returns_negative():
    p = panel_de(ligne("2017-01-02"), ligne("2017-01-16", ca=-30.0, qte=-3))
    assert p.ca_net.tolist() == [100.0, 0.0, -30.0]
    assert p.flag_achat.tolist() == [True, False, True]


def test_missing_promo_code_prefers_same_product_then_closest_rate():
    ventes = pd.DataFrame({"id_ligne": [0, 1], "NUMERO_FACTURE": ["F", "F"], "CODE_PRODUIT": ["A", "B"],
                           "REMISE": [9.0, 13.0], "CA_NET": [91.0, 87.0], "QTE_GRATUIT": [0, 0],
                           "code_officiel": [None, None]})
    promos = pd.DataFrame({"SINVOICE_CODE": ["F"] * 3, "PROMO_CODE": ["PA", "M9", "M13"],
                           "PAIEDPRODUCT_CODE": ["A", None, None], "PAIEDPROMOPRODUCTFAMILY_CODE": [None, "X", "Y"],
                           "AMOUNT": [-9.0, -9.0, -13.0], "DISCOUNT": [9.0, 9.0, 13.0]})
    r = promos_manquantes(ventes, promos).set_index("id_ligne")
    assert r.code_retrouve.to_dict() == {0: "PA", 1: "M13"}
    assert r.type_retrouve.to_dict() == {0: "ARTICLE", 1: "MIX"}


def test_return_line_never_opens_a_promo():
    v = pd.DataFrame({"QTE_PACK": [-1], "QTE_GRATUIT": [0], "REMISE": [0.0], "code_officiel": ["P"],
                      "code_retrouve": [None], "type_retrouve": [None], "PROMO_CODE_ARTICLE": ["P"],
                      "PROMO_CODE_MIX_ARTICLE": [None], "b_PROMOTYPE": ["FREEGOODS"], "c_PROMOTYPE": [None],
                      "valeur_gratuit": [None]})
    r = typer_promos(v).iloc[0]
    assert not r.promo and r.origine_promo == "aucune"


def test_calendar_flags_ramadan_aid_and_incomplete_month():
    c = calendrier(EVENEMENTS, pd.Series(pd.to_datetime(["2017-02-20", "2018-03-05"]))).set_index("semaine")
    assert not c.flag_ramadan["2017-02-20"] and c.jours_ramadan["2017-02-27"] == 4
    assert c.flag_aid["2017-03-27"] and c.flag_aid["2017-06-05"]
    assert not c.flag_mois_incomplet["2018-02-19"] and c.flag_mois_incomplet["2018-02-26"]


def test_episode_splits_on_gap_and_code_change_and_sums_windows():
    p = panel_de(ligne("2017-01-02", ca=50.0), ligne("2017-01-09", code="A"), ligne("2017-01-16", code="A"),
                 ligne("2017-01-23", code="B"), ligne("2017-02-13", ca=20.0), ligne("2017-04-03", ca=70.0))
    ep = construire_episodes(p)
    assert ep.code_promo.tolist() == ["A", "B"] and ep.nb_semaines.tolist() == [2, 1]
    assert ep.ca_avant.tolist() == [50.0, 250.0] and ep.ca_apres_4.tolist() == [120.0, 20.0]
    assert ep.apres_8_complete.tolist() == [True, True]
    assert ep.apres_4_propre.tolist() == [False, True]


def test_post_window_reaching_march_2018_is_not_complete():
    p = panel_de(ligne("2018-01-15", code="A"), ligne("2018-03-08"))
    ep = construire_episodes(p)
    assert ep.apres_4_complete[0] and not ep.apres_8_complete[0]
