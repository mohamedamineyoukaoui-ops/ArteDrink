"""Tests du calcul d'impact sur un petit panel dont on connaît la réponse."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from impact import CONTROLE, calculer, rattacher  # noqa: E402

SEMAINES = pd.date_range("2016-01-04", periods=60, freq="7D")


def panel(ventes, promos, client="C1", marque="M1"):
    """`ventes` et `promos` : {numéro de semaine: valeur}. Toutes les autres semaines valent 0, sans promo."""
    ca = np.array([float(ventes.get(i, 0)) for i in range(len(SEMAINES))])
    iso = SEMAINES.isocalendar()
    return pd.DataFrame({"CodeClient": client, "BRAND": marque, "semaine": SEMAINES, "ca_net": ca,
                         "flag_promo": [i in promos for i in range(len(SEMAINES))], "semaine_iso": iso.week.to_numpy(dtype=int),
                         "flag_ramadan": False, "flag_mois_incomplet": False})


def episodes(*lignes):
    """Chaque ligne : (début, fin, ca, valeur gratuite, client, marque)."""
    return pd.DataFrame([{"id_episode": i, "CodeClient": c, "BRAND": m, "semaine_debut": SEMAINES[d], "semaine_fin": SEMAINES[f],
                          "ca_pendant": float(ca), "valeur_gratuit": float(g), "flag_mois_incomplet": False}
                         for i, (d, f, ca, g, c, m) in enumerate(lignes, 1)])


def ligne(d, reference="semaine_moyenne", fenetre=4, ep=1):
    return d[(d.reference == reference) & (d.fenetre_apres == fenetre) & (d.id_episode == ep)].iloc[0]


def test_impact_is_surplus_minus_dip_minus_free_goods():
    # 10 MAD par semaine, 100 en promo, puis 4 semaines à 0 : surplus 90, creux 40, gratuits 5.
    ventes = {i: 10 for i in range(60)} | {30: 100} | {i: 0 for i in range(31, 35)}
    r = ligne(calculer(panel(ventes, {30}), episodes((30, 30, 100, 5, "C1", "M1"))))
    assert (r.ca_reference, r.surplus, r.creux) == pytest.approx((10, 90, 40))
    assert np.isnan(r.cannibalisation)  # une seule marque : inconnue, pas nulle
    assert r.impact_mad == pytest.approx(90 - 40 - 5)


def test_dip_window_stops_at_next_promo_and_counts_each_week_once():
    ventes = {i: 10 for i in range(60)} | {30: 100, 31: 0, 32: 100, 33: 0}
    d = calculer(panel(ventes, {30, 32}), episodes((30, 30, 100, 0, "C1", "M1"), (32, 32, 100, 0, "C1", "M1")))
    assert ligne(d, ep=1).creux == pytest.approx(10) and ligne(d, ep=2).creux == pytest.approx(10)


def test_cannibalisation_is_split_between_promos_of_the_same_week():
    plat = {i: 10 for i in range(60)}
    p = pd.concat([panel(plat | {30: 50}, {30}, marque="M1"), panel(plat | {30: 50}, {30}, marque="M2"),
                   panel(plat | {30: 0}, set(), marque="M3")], ignore_index=True)
    d = calculer(p, episodes((30, 30, 50, 0, "C1", "M1"), (30, 30, 50, 0, "C1", "M2")))
    # M3 vend 10 MAD toutes les autres semaines, 0 celle-ci. La semaine étudiée n'entre pas dans sa référence : perte de 10, partagée.
    assert ligne(d, ep=1).cannibalisation == pytest.approx(5) and ligne(d, ep=2).cannibalisation == pytest.approx(5)


def test_gross_losses_and_gains_on_other_brands_do_not_cancel_out():
    plat = {i: 10 for i in range(60)}
    p = pd.concat([panel(plat | {30: 50}, {30}, marque="M1"), panel(plat | {30: 0}, set(), marque="M2"),
                   panel(plat | {30: 19}, set(), marque="M3")], ignore_index=True)
    r = ligne(calculer(p, episodes((30, 30, 50, 0, "C1", "M1"))))
    assert (r.pertes_autres, r.gains_autres, r.cannibalisation) == pytest.approx((10, 9, 1))


def test_unknown_components_are_flagged_instead_of_zero():
    # Nouvelle promo dès la semaine suivante : aucun creux observable. Une seule marque : aucune cannibalisation observable.
    ventes = {i: 10 for i in range(60)} | {30: 100, 31: 100}
    d = calculer(panel(ventes, {30, 31}), episodes((30, 30, 100, 0, "C1", "M1"), (31, 31, 100, 0, "C1", "M1")))
    r = ligne(d)
    assert np.isnan(r.creux) and r.creux_statut == "aucune semaine observée"
    assert np.isnan(r.cannibalisation) and r.cannibalisation_statut == "aucune semaine observée"
    assert r.impact_mad == pytest.approx(90) and ligne(d, ep=2).creux_statut == "complet"


COMMANDES = list(range(0, 60, 6))  # une commande toutes les 6 semaines
PROMOS = [12, 30, 48]


def effets(ventes):
    d = calculer(panel(ventes, set(PROMOS)), episodes(*[(i, i, ventes[i], 0, "C1", "M1") for i in PROMOS]))
    return {r: d[(d.reference == r) & (d.fenetre_apres == 4)].impact_mad.sum() for r in (CONTROLE, "semaine_moyenne")}


def test_order_reference_finds_no_gain_when_promo_changes_nothing():
    e = effets({i: 100 for i in COMMANDES})
    assert e[CONTROLE] == pytest.approx(0)
    assert e["semaine_moyenne"] > 50  # la semaine moyenne sans promo invente un gain


def test_order_reference_follows_a_declining_client():
    e = effets({i: 200 - 2 * i for i in COMMANDES})
    assert abs(e[CONTROLE]) < 30  # sur environ 450 MAD de ventes promo


def test_impact_is_nan_without_enough_reference_weeks():
    d = calculer(panel({i: 100 for i in range(60)}, set(range(1, 60))), episodes((1, 59, 5900, 0, "C1", "M1")))
    assert d.impact_mad.isna().all() and d.ca_reference.isna().all()


def test_each_panel_week_belongs_to_at_most_one_episode():
    p = panel({i: 10 for i in range(60)}, {10, 12})
    r = rattacher(p, episodes((10, 10, 10, 0, "C1", "M1"), (12, 12, 10, 0, "C1", "M1")))
    assert len(r) == len(p) and r.id_episode[11] == 1 and r.id_episode[13] == 2
    assert not r.normale[10:17].any() and r.normale[17]


def test_real_results_add_up():
    dossier = Path(__file__).resolve().parents[1] / "results"
    if not (dossier / "impact_episodes.parquet").exists():
        pytest.skip("results/ absent")
    d = pd.read_parquet(dossier / "impact_episodes.parquet")
    ep = pd.read_parquet(dossier / "episodes.parquet")
    assert len(d) == 4 * len(ep) and not d.duplicated(["id_episode", "reference", "fenetre_apres"]).any()
    x = d.dropna(subset=["impact_mad"])
    assert np.allclose(x.impact_mad, x.surplus - x.creux.fillna(0) - x.cannibalisation.fillna(0) - x.valeur_gratuit)
    assert np.allclose(x.surplus + x.ca_reference, x.id_episode.map(ep.set_index("id_episode").ca_pendant))
