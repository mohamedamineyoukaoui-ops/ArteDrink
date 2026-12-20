"""Décision et plateforme. Les pages sont testées sur results/ ; ignorées si le panel n'existe pas."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

RACINE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RACINE / "src"), str(RACINE / "app")]
import donnees as dn  # noqa: E402
import graphiques as gr  # noqa: E402
from decision import INSUFFISANT, comparer_references, decider, resumer  # noqa: E402

PAGES = ["page_filtrer", "page_comparer", "page_decider", "page_lancer", "page_groupes", "page_modele"]


def test_decision_rule_uses_threshold_and_interval_sign():
    assert decider(10, 50) == "PROLONGER"
    assert decider(10, 50, seuil=20) == "MODIFIER"
    assert decider(-10, 50) == "MODIFIER"
    assert decider(-50, -10) == "ARRÊTER"
    assert decider(np.nan, np.nan) == INSUFFISANT


def test_changing_reference_verdicts():
    assert comparer_references(["MODIFIER", "MODIFIER"]) == "tient"
    assert comparer_references(["PROLONGER", "ARRÊTER"]) == "s'inverse"
    assert comparer_references(["PROLONGER", "MODIFIER"]) == "reste incertaine"
    assert comparer_references(["PROLONGER", INSUFFISANT]) == "non concluant"


def test_summary_matches_hand_calculation_and_ignores_missing_reference():
    d = pd.DataFrame({"CodeClient": list("AABCDEF"), "impact_mad": [10, 20, 30, 40, 50, 60, np.nan]})
    r = resumer(d)
    assert (r["episodes"], r["clients"], r["moyenne"], r["total"]) == (6, 5, 35, 210)
    assert r["bas"] < 35 < r["haut"]
    assert np.isnan(resumer(d[d.CodeClient.isin(list("AB"))])["bas"])


def test_profile_aligns_weeks_around_episode():
    s = pd.date_range("2017-01-02", periods=8, freq="7D")
    p = pd.DataFrame({"CodeClient": "C", "BRAND": "SLV", "semaine": s, "ca_net": np.arange(8.0)})
    ep = pd.DataFrame({"id_episode": [7], "CodeClient": ["C"], "BRAND": ["SLV"], "semaine_debut": [s[4]],
                       "semaine_fin": [s[5]], "nb_semaines": [2], "ca_pendant": [9.0]})
    r = dn.profil(p, ep).loc[7]
    assert r[-1] == 3 and r[0] == 4.5 and r[1] == 6 and np.isnan(r[8])


def lire_carte(at):
    """HTML de la carte de décision."""
    return next(m.value for m in at.markdown if m.value.startswith('<div class="carte"'))


def lancer(page, dossier):
    """Ouvre l'app directement sur une page."""
    code = (RACINE / "app" / "app.py").read_text(encoding="utf-8")
    code = code.replace("page.run()", f"{page}()").replace("__file__", repr(str(RACINE / "app" / "app.py")))
    copie = dossier / "app_test.py"
    copie.write_text(code, encoding="utf-8")
    return AppTest.from_file(copie, default_timeout=60)


@pytest.mark.skipif(not (dn.RESULTS / "panel.parquet").exists(), reason="lancer run_all.py d'abord")
@pytest.mark.parametrize("page", PAGES)
def test_pages_run_and_react_to_selection(page, tmp_path):
    at = lancer(page, tmp_path).run()
    assert not at.exception
    avant = [m.value for m in at.metric]
    at.button_group(key="Canal").set_value(["DIRECT"]).run()
    assert not at.exception
    if page not in ("page_groupes", "page_modele"):  # ces deux pages ne suivent pas la sélection
        assert [m.value for m in at.metric] != avant


@pytest.mark.skipif(not (dn.RESULTS / "impact.parquet").exists(), reason="lancer run_all.py d'abord")
def test_live_selection_matches_business_table(tmp_path):
    """L'app et impact.parquet donnent le même total pour les remises SLV chez les grossistes, sans le plus gros client."""
    t = pd.read_parquet(dn.RESULTS / "impact.parquet")
    attendu = t[(t.niveau == "canal_marque_mecanique") & (t.TYPE_CANAL == "INDIRECT") & (t.BRAND == "SLV")
                & (t.mecanique == "DISCOUNT") & (t.reference == "commande") & (t.fenetre_apres == 4)
                & (t.perimetre == f"sans_{dn.GRAND_CLIENT}")].iloc[0]
    at = lancer("page_decider", tmp_path).run()
    at.checkbox(key="sans_grand_client").check()
    at.button_group(key="Canal").set_value(["INDIRECT"])
    at.button_group(key="Marque").set_value(["SLV"])
    at.button_group(key="Type de promo").set_value(["DISCOUNT"]).run()
    assert not at.exception
    carte = lire_carte(at)
    assert f">{gr.fr(attendu.total, signe=True)} MAD<" in carte
    assert f"entre {gr.fr(attendu.total_bas, signe=True)} et {gr.fr(attendu.total_haut, signe=True)}" in carte
    assert f">{attendu.decision.capitalize()}." in carte


@pytest.mark.skipif(not (dn.RESULTS / "recommandation.parquet").exists(), reason="lancer run_all.py d'abord")
def test_card_always_shows_final_recommendation_in_official_scope(tmp_path):
    """La carte ne doit jamais contredire la recommandation finale de l'équipe (ex. : SLV, unités gratuites)."""
    t = pd.read_parquet(dn.RESULTS / "recommandation.parquet")
    at = lancer("page_decider", tmp_path).run()
    for r in t.itertuples():
        at.button_group(key="Canal").set_value([r.TYPE_CANAL])
        at.button_group(key="Marque").set_value([r.BRAND])
        at.button_group(key="Type de promo").set_value([r.mecanique]).run()
        assert not at.exception
        carte = lire_carte(at)
        assert f">{r.decision.capitalize()}." in carte and f">{r.statut.capitalize()}<" in carte
        if pd.notna(r.officiel_mad):
            assert f">{gr.fr(r.officiel_mad, signe=True)} MAD<" in carte


@pytest.mark.skipif(not (dn.RESULTS / "stabilite.parquet").exists(), reason="lancer run_all.py d'abord")
def test_stability_counts_follow_the_selected_channel(tmp_path):
    t = pd.read_parquet(dn.RESULTS / "stabilite.parquet")
    t = t[t.version.str.startswith("avec_") & (t.TYPE_CANAL == "DIRECT")].drop_duplicates(["BRAND", "mecanique"])
    at = lancer("page_decider", tmp_path).run()
    at.checkbox(key="sans_grand_client").uncheck()
    at.button_group(key="Marque").set_value([])
    at.button_group(key="Type de promo").set_value([])
    at.button_group(key="Canal").set_value(["DIRECT"]).run()
    assert not at.exception
    attendu = f"Robustes : **{(t.stabilite == 'Robuste').sum()}** · Fragiles : **{(t.stabilite == 'Fragile').sum()}**"
    assert any(attendu in m.value for m in at.markdown)


def test_matrix_gives_no_decision_with_too_few_clients():
    base = dict(n_calculables=30, n_episodes=30, impact_mad=1.0, ic95_bas=0.5, ic95_haut=2.0, stabilite="Fragile", fenetre_apres=4)
    t = pd.DataFrame([{**base, "reference": "commande", "n_clients": 2, "decision": "ARRÊTER"},
                      {**base, "reference": "saison", "n_clients": 9, "decision": "PROLONGER"}])
    textes = gr.matrice_stabilite(t, pd.Series(["S", "S"]), 5).data[0].text
    assert list(textes[0]) == ["Insuffisant", "Prolonger", "Fragile"]


def test_group_matrix_hides_decision_under_minimum_and_leaves_missing_blank():
    base = dict(n_calculables=9, n_episodes=9, impact_mad=90.0, ic95_bas=1.0, ic95_haut=200.0, mad_par_episode=10.0)
    t = pd.DataFrame([{**base, "groupe": "dépendants", "n_clients": 9, "decision": "PROLONGER"},
                      {**base, "groupe": "occasionnels", "n_clients": 2, "decision": INSUFFISANT},
                      {**base, "groupe": "dépendants", "n_clients": 9, "decision": "MODIFIER"}])
    carte = gr.matrice_groupes(t, pd.Series(["A", "A", "B"])).data[0]
    assert [list(x) for x in carte.text] == [["Prolonger<br>+10", "Insuffisant"], ["Modifier<br>+10", ""]]
    assert carte.z[1][1] is None


@pytest.mark.skipif(not (dn.RESULTS / "test2_placebo.parquet").exists(), reason="lancer run_all.py d'abord")
def test_model_page_judges_on_purchases_and_credits_tabpfn(tmp_path):
    at = lancer("page_modele", tmp_path).run()
    assert not at.exception
    assert at.subheader[0].value.startswith("Sur les achats")
    assert "toujours zéro" in at.warning[0].value
    if pd.read_parquet(dn.RESULTS / "test2.parquet").methode.str.contains("TabPFN").any():
        assert any(c.value == "Built with PriorLabs-TabPFN" for c in at.caption)


@pytest.mark.skipif(not (dn.RESULTS / "recommandation.parquet").exists(), reason="lancer run_all.py d'abord")
def test_mixed_selection_gives_no_single_decision(tmp_path):
    at = lancer("page_decider", tmp_path).run()
    at.button_group(key="Marque").set_value([]).run()
    carte = lire_carte(at)
    assert "ensemble" in carte and "Prolonger" not in carte


@pytest.mark.skipif(not (dn.RESULTS / "recommandation.parquet").exists(), reason="lancer run_all.py d'abord")
def test_one_click_example_sets_the_selection(tmp_path):
    at = lancer("page_decider", tmp_path).run()
    next(b for b in at.button if b.label.startswith("BRZ")).click().run()
    assert not at.exception
    assert "BRZ" in lire_carte(at) and "Modifier" in lire_carte(at)


@pytest.mark.skipif(not (dn.RESULTS / "impact.parquet").exists(), reason="lancer run_all.py d'abord")
def test_after_promo_tab_shows_its_numbers(tmp_path):
    noms = {m.label for m in lancer("page_decider", tmp_path).run().metric}
    assert {"Baisse après (MAD)", "Baisse inconnue", "Pertes ailleurs (MAD)", "Gains ailleurs (MAD)"} <= noms


def test_all_filters_apply_before_ranking():
    e = pd.DataFrame({"id_episode": range(9), "CodeClient": ["A"]*8+[dn.GRAND_CLIENT],
                      "BRAND": ["SLV"]*6+["MNT","SLV","SLV"], "TYPE_CANAL": ["INDIRECT"]*5+["DIRECT"]+["INDIRECT"]*3,
                      "BRANCH_CODE": ["X","Y"]+["X"]*7, "mecanique": ["DISCOUNT"]*7+["FREEGOODS","DISCOUNT"],
                      "portee": ["article"]*2+["panier"]+["article"]*6,
                      "semaine_debut": pd.to_datetime(["2017-02-06"]*3+["2016-02-01"]+["2017-02-06"]*5)})
    f = dict(sans_grand_client=True, debut=pd.Timestamp("2017-02-01"), fin=pd.Timestamp("2017-02-01"),
             agences=["X"], marques=["SLV"], canaux=["INDIRECT"], portees=["article"], mecaniques=["DISCOUNT"])
    pred = e.assign(y=10, **{"LightGBM (moyenne)": range(9)})
    assert dn.classer_selection(pred, dn.filtrer_episodes(e, f), "LightGBM", 20).id_episode.tolist() == [4, 0]
    assert dn.classer_selection(pred, e.iloc[:0], "LightGBM", 20).empty


def test_top_fraction_shares_ties():
    pred = pd.DataFrame({"id_episode": range(6), "y": range(6), "M (moyenne)": [3,2,2,2,1,0]})
    t = dn.classer_selection(pred, pred, "M", 25)
    np.testing.assert_allclose(t.poids, [1,1/6,1/6,1/6,0,0])


@pytest.mark.skipif(not (dn.RESULTS / "valeur_promo_pred.parquet").exists(), reason="Calculer le classement")
def test_global_top_matches_saved_model_score():
    p = pd.read_parquet(dn.RESULTS / "valeur_promo_pred.parquet")
    v = pd.read_parquet(dn.RESULTS / "valeur_promo.parquet")
    for m in ["LightGBM", "Règle segment"]:
        t = dn.classer_selection(p, p, m, 20)
        ref = v[(v.famille == "moyenne") & (v.perimetre == "tous") & (v.methode == m)].iloc[0]
        assert np.average(t.y, weights=t.poids) == pytest.approx(ref.valeur_top)


@pytest.mark.skipif(not (dn.RESULTS / "recommandation.parquet").exists(), reason="Calculer les recommandations")
def test_example_resets_advanced_settings(tmp_path):
    at = lancer("page_decider", tmp_path).run()
    at.radio(key="suivi_demo").set_value(8)
    at.slider(key="seuil_demo").set_value(500).run()
    next(b for b in at.button if b.label.startswith("SLV")).click().run()
    assert not at.exception
    assert at.radio(key="ref_demo").value == "commande"
    assert at.radio(key="suivi_demo").value == 4 and at.slider(key="seuil_demo").value == 0
    assert "Prolonger" in lire_carte(at)


@pytest.mark.skipif(not (dn.RESULTS / "recommandation.parquet").exists(), reason="Calculer les recommandations")
def test_experiment_is_not_a_promised_number(tmp_path):
    at = lancer("page_decider", tmp_path).run()
    assert not any("Piste à tester" in i.value for i in at.info)
    for marque, promo in [("BRZ","FREEGOODS"), ("SLV","FREEGOODS"), ("PRL","DISCOUNT")]:
        at.button_group(key="Marque").set_value([marque])
        at.button_group(key="Type de promo").set_value([promo]).run()
        assert not at.exception and "Modifier" in lire_carte(at)
        assert any("reste à mesurer" in i.value for i in at.info)

