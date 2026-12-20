"""Décision par groupe de clients × canal × marque × mécanique, sous chaque référence. Sortie : results/groupes_promo.parquet."""
from pathlib import Path

import pandas as pd

from decision import decider, resumer
from segments_clients import profiler

CLE = ["TYPE_CANAL", "BRAND", "mecanique"]
EXCLU = "CUST000059"
FENETRE = 4


def episodes_groupes(sortie):
    """Un impact par épisode et par référence, hors mars 2018, avec le groupe du client."""
    d = pd.concat([pd.read_parquet(sortie / f"{n}.parquet") for n in ("impact_episodes", "impact_controle")])
    e = pd.read_parquet(sortie / "episodes.parquet")[["id_episode", "CodeClient", "flag_mois_incomplet", *CLE]]
    d = d[d.fenetre_apres == FENETRE].merge(e[~e.flag_mois_incomplet], on="id_episode", validate="m:1")
    groupe = profiler(pd.read_parquet(sortie / "panel.parquet")).groupe
    return d.assign(groupe=d.CodeClient.map(groupe).astype(str))


def croiser(d):
    """Une ligne par version (avec ou sans le gros client), segment, groupe et référence."""
    lignes = []
    for version, base in (("tous", d), (f"sans_{EXCLU}", d[d.CodeClient != EXCLU])):
        for cle, g in base.groupby([*CLE, "groupe", "reference"], observed=True):
            mesures = g.dropna(subset="impact_mad")
            ligne = {"version": version, **dict(zip([*CLE, "groupe", "reference"], cle)), "n_episodes": len(g), "n_calculables": len(mesures), "n_clients": mesures.CodeClient.nunique()}
            # Sous 5 clients, resumer ne donne pas d'intervalle et decider répond DONNÉES INSUFFISANTES.
            r = resumer(mesures)
            lignes.append({**ligne, "impact_mad": r["total"], "ic95_bas": r["total_bas"], "ic95_haut": r["total_haut"],
                           "mad_par_episode": r["moyenne"], "decision": decider(r["total_bas"], r["total_haut"])})
    return pd.DataFrame(lignes)


def executer(sortie):
    t = croiser(episodes_groupes(sortie))
    t.to_parquet(sortie / "groupes_promo.parquet", index=False)
    return t


if __name__ == "__main__":
    print(executer(Path(__file__).resolve().parents[1] / "results").groupby(["version", "decision"]).size())
