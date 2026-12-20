"""Recommandation finale par segment : canal × marque × type de promo. Sortie : results/recommandation.parquet.

PROLONGER demande quatre contrôles réussis. Un seul échec donne MODIFIER, avec la raison.
Statut « à surveiller » : le gain n'est plus démontré si on ajoute à la référence prudente un creux complété.
Règle fixée après l'audit de la méthode et appliquée à tous les segments.
"""
import argparse
from pathlib import Path

import pandas as pd

from decision import INSUFFISANT

CLE = ["TYPE_CANAL", "BRAND", "mecanique"]
VERSION = "sans_CUST000059"
CREUX_COMPLETE = "Creux : complété par la moyenne du segment"
RISQUE_MAX = 0.05       # après correction pour le nombre de segments testés
PART_PRUDENTE_MIN = 0.5  # part des épisodes officiels aussi mesurés avec la référence prudente


def trancher(r) -> tuple[str, str, str]:
    """(décision, statut, raison) d'un segment."""
    if r.officiel_decision == INSUFFISANT or r.stabilite == "Non concluant":
        return INSUFFISANT, "non concluant", "moins de 5 clients mesurés"
    if r.officiel_decision == "ARRÊTER":
        return "ARRÊTER", "perte mesurée", "l'intervalle officiel est entièrement négatif"
    if r.officiel_decision == "MODIFIER":
        return "MODIFIER", "gain non démontré", "l'intervalle officiel contient zéro"
    echecs = []
    if not r.seuil_episodes >= PART_PRUDENTE_MIN * r.officiel_episodes:
        echecs.append("référence prudente mesurée sur moins de la moitié des épisodes")
    elif r.seuil_decision != "PROLONGER":
        echecs.append("gain non démontré face à des commandes de taille comparable")
    if not r.p_corrigee <= RISQUE_MAX:
        echecs.append("ne passe pas la correction pour tests multiples")
    if r.stabilite != "Robuste":
        echecs.append("la décision change selon la référence")
    if echecs:
        return "MODIFIER", "à confirmer", " ; ".join(echecs)
    if r.creux_complete_decision != "PROLONGER":
        return "PROLONGER", "à surveiller", "les quatre contrôles passent, mais le gain n'est plus démontré avec la référence prudente et un creux complété"
    return "PROLONGER", "confirmé", "les quatre contrôles passent, même avec un creux complété"


def recommander(segments: pd.DataFrame, stabilite: pd.DataFrame, postes: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par segment d'au moins 30 épisodes (ceux de la matrice de stabilité)."""
    s = stabilite[stabilite.version == VERSION].drop_duplicates(CLE)[[*CLE, "stabilite"]]
    creux = postes[(postes.reference == "prudente") & (postes.version == CREUX_COMPLETE)]
    creux = creux[[*CLE, "impact_mad", "bas", "haut", "decision"]].rename(columns=lambda c: c if c in CLE else f"creux_complete_{c}")
    t = s.merge(segments, on=CLE, how="left", validate="1:1").merge(creux, on=CLE, how="left", validate="1:1")
    t[["decision", "statut", "raison"]] = [trancher(r) for r in t.itertuples()]
    return t.sort_values("officiel_mad", ascending=False, ignore_index=True)


def executer(sortie: Path) -> pd.DataFrame:
    sortie = Path(sortie)
    t = recommander(*(pd.read_parquet(sortie / f"{n}.parquet") for n in ("audit_segments", "stabilite", "postes_fragiles")))
    t.to_parquet(sortie / "recommandation.parquet", index=False)
    return t


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    print(executer(args.parse_args().results)[[*CLE, "officiel_mad", "seuil_mad", "decision", "statut", "raison"]].round(0).to_string())
