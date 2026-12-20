"""Lecture de results/*.parquet (jamais data/) et filtres."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parents[1] / "results"
AVANT, APRES = 4, 8
REFERENCES = {"commande": "Commandes sans promo (officielle)",  # la première est affichée par défaut
              "modele_achat": "Modèle ML, si le client achète", "semaine_moyenne": "Semaine moyenne sans promo",
              "saison": "Mêmes semaines de saison sans promo"}
GRAND_CLIENT = "CUST000059"  # même périmètre que « sans_CUST000059 » dans impact.parquet
TESTS_1 = [("semaine_moyenne", "commande"), ("modele_achat", "commande"), ("semaine_moyenne", "saison")]  # ordre de priorité à l'affichage
COLONNES_IMPACT = ["id_episode", "reference", "fenetre_apres", "ca_reference", "surplus", "creux",
                   "cannibalisation", "valeur_gratuit", "impact_mad"]
COLONNES_TEST2 = ["methode", "type", "mae", "mae_bas", "mae_haut", "ecart", "ecart_bas", "ecart_haut",
                  "n_obs", "periode_test"]


def version(nom):
    """Date du fichier : change la clé de cache quand run_all.py le réécrit. None si absent."""
    f = RESULTS / f"{nom}.parquet"
    return f.stat().st_mtime if f.exists() else None


def lire(nom, colonnes=()):
    d = pd.read_parquet(RESULTS / f"{nom}.parquet")
    manquantes = set(colonnes) - set(d.columns)
    if manquantes:
        raise ValueError(f"results/{nom}.parquet : colonnes manquantes {sorted(manquantes)}")
    return d


@st.cache_data(show_spinner="Chargement du panel…")
def charger_base(v_panel, v_episodes):
    """Panel et épisodes hors semaines qui touchent mars 2018, plus le profil hebdomadaire de chaque épisode."""
    panel, ep = lire("panel"), lire("episodes")
    panel = panel[~panel.flag_mois_incomplet]
    ep = ep[~ep.flag_mois_incomplet].reset_index(drop=True)
    portee = np.select([ep.flag_promo_article & ep.flag_promo_mix, ep.flag_promo_mix], ["Article et mix", "Mix"], "Article")
    ep = ep.assign(portee=portee)
    jeudi = panel.semaine + pd.Timedelta(days=3)  # une semaine ISO appartient au mois de son jeudi
    return panel.assign(mois=jeudi.dt.to_period("M").dt.to_timestamp()), ep, profil(panel, ep)


def profil(panel, ep):
    """CA net par semaine autour de chaque épisode (0 = moyenne hebdo pendant). NaN = semaine hors période."""
    cles = ["CodeClient", "BRAND", "semaine"]
    ca = panel.set_index(cles).ca_net
    sortie = {0: (ep.ca_pendant / ep.nb_semaines).to_numpy()}
    for k in [*range(-AVANT, 0), *range(1, APRES + 1)]:
        semaine = (ep.semaine_debut if k < 0 else ep.semaine_fin) + pd.Timedelta(days=7 * k)
        sortie[k] = ca.reindex(pd.MultiIndex.from_arrays([ep.CodeClient, ep.BRAND, semaine])).to_numpy()
    return pd.DataFrame(sortie, index=ep.id_episode).sort_index(axis=1)


@st.cache_data
def charger_impact(v_impact, v_controle, v_episodes):
    """Références du test 1, plus « commande » et « modele_achat » du fichier de contrôle quand il existe."""
    tables = [lire("impact_episodes", COLONNES_IMPACT)]
    if v_controle is not None:
        tables.append(lire("impact_controle", COLONNES_IMPACT))
    tout = pd.concat(tables, ignore_index=True)
    return tout[tout.reference.isin(REFERENCES)]


@st.cache_data
def charger_test2(v_test2):
    return lire("test2", COLONNES_TEST2)


@st.cache_data
def charger_table(nom, v):
    """Table de synthèse déjà calculée, ou None si run_all.py ne l'a pas encore écrite."""
    return None if v is None else lire(nom)


def filtrer(d, f, date):
    """Canal, agence, marque et période. `date` = colonne qui situe la ligne dans le temps."""
    d = d[d.CodeClient != GRAND_CLIENT] if f["sans_grand_client"] else d
    fin = f["fin"] + pd.offsets.MonthEnd(0)
    jeudi = d[date] + pd.Timedelta(days=3)
    return d[d.TYPE_CANAL.isin(f["canaux"]) & d.BRANCH_CODE.isin(f["agences"]) & d.BRAND.isin(f["marques"])
             & (jeudi >= f["debut"]) & (jeudi <= fin)]


def filtrer_episodes(ep, f):
    d = filtrer(ep, f, "semaine_debut")
    return d[d.mecanique.isin(f["mecaniques"]) & d.portee.isin(f["portees"])]

def classer_selection(pred, sel, modele, part):
    """Reprend le périmètre déjà filtré et la convention de valeur_promo.poids_top."""
    score = f"{modele} (moyenne)"
    t = pred.loc[pred.id_episode.isin(sel.id_episode)].dropna(subset=[score, "y"])
    t = t.sort_values([score, "id_episode"], ascending=[False, True], ignore_index=True)
    t["rang"] = t[score].rank(method="min", ascending=False).astype(int)
    egaux = t.groupby(score)[score].transform("size")
    t["poids"] = ((len(t) * part / 100 - (t.rang - 1)) / egaux).clip(0, 1)
    return t
