"""Intervalle par bootstrap, règle de décision et test 1. Utilisé par l'app (et réutilisable par impact.py)."""
import numpy as np
import pandas as pd

TIRAGES = 2000
CLIENTS_MIN = 5  # en dessous, rééchantillonner les clients ne donne plus un intervalle crédible
INSUFFISANT = "DONNÉES INSUFFISANTES"


def resumer(d, tirages=TIRAGES, graine=0):
    """Impact moyen par épisode et total en MAD, IC 95 %. On tire des clients : leurs épisodes se ressemblent."""
    d = d.dropna(subset=["impact_mad"])
    par_client = d.groupby("CodeClient").impact_mad.agg(["sum", "size"]).to_numpy(dtype=float)
    n_clients, n = len(par_client), len(d)
    vide = {"episodes": n, "clients": n_clients, "moyenne": np.nan, "bas": np.nan, "haut": np.nan}
    if n_clients >= 1:
        vide["moyenne"] = d.impact_mad.mean()
    if n_clients >= CLIENTS_MIN:
        poids = np.random.default_rng(graine).multinomial(n_clients, np.full(n_clients, 1 / n_clients), size=tirages)
        somme, nombre = (poids @ par_client).T
        vide["bas"], vide["haut"] = np.percentile(somme / nombre, [2.5, 97.5])
    return {**vide, **{f"total{s}": vide[c] * n for s, c in [("", "moyenne"), ("_bas", "bas"), ("_haut", "haut")]}}


def decider(bas, haut, seuil=0.0):
    """PROLONGER si tout l'intervalle dépasse le seuil, ARRÊTER s'il est tout entier négatif, sinon MODIFIER."""
    if pd.isna(bas) or pd.isna(haut):
        return INSUFFISANT
    if bas > seuil:
        return "PROLONGER"
    return "ARRÊTER" if haut < 0 else "MODIFIER"


def comparer_references(decisions):
    """Compare les décisions obtenues sous chaque référence."""
    uniques = set(decisions)
    if INSUFFISANT in uniques or len(decisions) < 2:
        return "non concluant"
    if len(uniques) == 1:
        return "tient"
    return "s'inverse" if {"PROLONGER", "ARRÊTER"} <= uniques else "reste incertaine"
