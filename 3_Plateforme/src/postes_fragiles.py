"""Creux d'après-promo et autres marques : que devient l'impact si on comble ce qui manque, ou si on prend le pire cas ?

python src/postes_fragiles.py [--results results]
Écrit postes_fragiles (une ligne par référence × segment × version) et postes_couverture (ce qui est observé, retrouvé ou estimé).
Les chiffres officiels ne changent pas. La plupart des semaines manquantes sont prises par la promo suivante : un stock constitué
avant devrait déjà y faire baisser la hausse de cette promo. Estimer ce creux en plus est donc un choix prudent.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from audit_methode import Audit
from decision import CLIENTS_MIN, TIRAGES, decider
from impact import EXCLUSION, GRAND_CLIENT, MIN_COMMANDES, moyenne_hors_soi

CLE = ["TYPE_CANAL", "BRAND", "mecanique"]
SEMAINES = range(1, EXCLUSION + 1)
DONNEURS_CLIENT = 3  # semaines observées d'un client, à un rang donné, pour utiliser sa propre moyenne
EPISODES_MIN = 30


def creux_par_rang(a):
    """Creux de chaque épisode, 1re à 4e semaine après la promo. Rend aussi les semaines retrouvées par une référence plus large."""
    p = a.p
    apres = ~p.flag_promo & p.ecoule.between(1, EXCLUSION) & ~p.flag_mois_incomplet
    officiel = pd.Series(a.officiel[1])
    toute_periode = pd.Series(moyenne_hors_soi(p, a.suite, MIN_COMMANDES))
    ordinaire = pd.Series(moyenne_hors_soi(p, p.normale, MIN_COMMANDES))
    reference = officiel.fillna(toute_periode).fillna(ordinaire)
    table = p[apres].assign(creux=(reference - p.ca_net)[apres], retrouve=(officiel.isna() & reference.notna())[apres], rang=p.ecoule[apres].astype(int))
    large = lambda c: table.pivot(index="id_episode", columns="rang", values=c).reindex(index=a.ep.id_episode, columns=SEMAINES)  # noqa: E731
    return large("creux"), large("retrouve").fillna(False).astype(bool)


def charge_entiere(a):
    """Pertes nettes des autres marques comptées en entier à chaque promo de la semaine, sans partage (compte plusieurs fois)."""
    p = a.p
    perte = (a.officiel[2] - p.ca_net).where(p.normale).groupby([p.CodeClient, p.semaine]).transform("sum").where(p.flag_promo)
    return perte.groupby(p.id_episode).sum()


def moyennes(valeurs, presents, poids):
    """Moyenne par rang pour chaque tirage de clients ; zéro si aucun donneur."""
    n = poids @ presents
    return np.where(n > 0, poids @ valeurs / np.maximum(n, 1), 0.0)


def tirer(x, fixe, estimer=None, taux=None):
    """Total et IC 95 % d'un segment. `estimer` : semaines manquantes, comblées par la moyenne du segment recalculée à chaque tirage."""
    clients = x.CodeClient.astype("category").cat.codes.to_numpy()
    n = clients.max() + 1
    somme = lambda v: np.array([np.bincount(clients, c, n) for c in np.atleast_2d(v.T)]).T  # noqa: E731
    poids = np.vstack([np.ones(n), np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=TIRAGES)])
    total = poids @ somme(fixe)[:, 0]
    if estimer is not None:
        c = x[[f"creux_{k}" for k in SEMAINES]].to_numpy()
        m = moyennes(somme(np.nan_to_num(c)), somme((~np.isnan(c)).astype(float)), poids) if taux is None else taux
        total = total - ((poids @ somme(estimer.astype(float))) * m).sum(axis=1)
    tirages = (total / (poids @ np.bincount(clients, minlength=n)))[1:] * len(x)
    bas, haut = np.percentile(tirages, [2.5, 97.5]) if n >= CLIENTS_MIN else (np.nan, np.nan)
    return total[0], bas, haut


def par_client(x, manque):
    """Creux estimé avec la moyenne du client s'il a assez de semaines observées à ce rang, sinon celle du segment."""
    total = np.zeros(len(x))
    for k, vide in zip(SEMAINES, manque.T):
        c = x[f"creux_{k}"]
        g = c.groupby(x.CodeClient)
        propre = g.transform("mean").where(g.transform("count") >= DONNEURS_CLIENT).fillna(c.mean()).fillna(0)
        total += propre.to_numpy() * vide
    return total


def creux_fort(x, c):
    """Borne haute à 95 % du creux d'une semaine observée, jamais sous zéro. Zéro si trop peu de clients."""
    vu = ~np.isnan(c)
    y = x[vu.any(axis=1)]
    if y.CodeClient.nunique() < CLIENTS_MIN:
        return 0.0
    _, _, haut = tirer(y, (np.nansum(c, axis=1) / np.maximum(vu.sum(axis=1), 1))[vu.any(axis=1)])
    return max(0.0, haut / len(y))


def versions(x):
    """Toutes les versions pour un segment : (nom, total, bas, haut)."""
    c = x[[f"creux_{k}" for k in SEMAINES]].to_numpy()
    manque, connu = np.isnan(c), np.nansum(c, axis=1)
    hors_creux = (x.surplus - x.valeur_gratuit - x.cannibalisation.fillna(0)).to_numpy()
    sans_autres = (x.surplus - x.valeur_gratuit).to_numpy()
    pire = np.full(len(SEMAINES), creux_fort(x, c))
    return [("Sans correction", *tirer(x, x.impact_mad.to_numpy())),
            ("Creux : référence retrouvée", *tirer(x, hors_creux - connu)),
            ("Creux : complété par la moyenne du segment", *tirer(x, hors_creux - connu, manque)),
            ("Creux : complété par la moyenne du client", *tirer(x, hors_creux - connu - par_client(x, manque))),
            ("Creux : complété au plus fort plausible", *tirer(x, hors_creux - connu, manque, pire)),
            ("Autres marques : partage selon le CA", *tirer(x, (x.impact_mad + x.cannibalisation.fillna(0) - x.partage_ca.fillna(0)).to_numpy())),
            ("Autres marques : partage selon la hausse", *tirer(x, (x.impact_mad + x.cannibalisation.fillna(0) - x.partage_hausse.fillna(0)).to_numpy())),
            ("Autres marques : tout compté à chaque promo", *tirer(x, (x.impact_mad + x.cannibalisation.fillna(0) - x.charge_entiere.fillna(0)).to_numpy())),
            ("Autres marques : pertes seules, gains ignorés", *tirer(x, (x.impact_mad + x.cannibalisation.fillna(0) - x.pertes_autres.fillna(0)).to_numpy())),
            ("Pire cas : creux le plus fort et pertes seules", *tirer(x, sans_autres - x.pertes_autres.fillna(0).to_numpy() - connu, manque, pire))]


def segments(d):
    yield ("Tous", "Tous", "Tous"), d
    for cle, g in d.groupby(CLE):
        yield cle, g


def analyser(panel, episodes):
    a = Audit(panel, episodes)
    creux, retrouve = creux_par_rang(a)
    p = a.p
    hausse = (p.ca_net - a.officiel[0]).clip(lower=0).fillna(0)
    ajouts = creux.add_prefix("creux_").assign(semaines_retrouvees=retrouve.sum(axis=1), charge_entiere=charge_entiere(a))
    lignes, couverture = [], []
    for reference, pendant in (("officielle", None), ("prudente", a.commandes_au_seuil())):
        d = a.mesurer(pendant)
        for nom, poids in (("partage_ca", p.ca_net.clip(lower=0)), ("partage_hausse", hausse)):
            d[nom] = a.repartir(d, poids).cannibalisation
        d = d.merge(ajouts, left_on="id_episode", right_index=True).merge(
            episodes[["id_episode", "CodeClient", "flag_mois_incomplet", *CLE]], on="id_episode")
        taille = d[(d.CodeClient != GRAND_CLIENT) & ~d.flag_mois_incomplet].groupby(CLE).size()
        d = d[(d.CodeClient != GRAND_CLIENT) & ~d.flag_mois_incomplet].dropna(subset=["impact_mad"])
        for cle, x in segments(d):
            if cle[0] != "Tous" and taille[cle] < EPISODES_MIN:
                continue
            ident = {"reference": reference, **dict(zip(CLE, cle))}
            lignes += [{**ident, "version": n, "episodes": len(x), "clients": x.CodeClient.nunique(), "impact_mad": t, "bas": b, "haut": h,
                        "decision": decider(b, h)} for n, t, b, h in versions(x)]
            vu = x[[f"creux_{k}" for k in SEMAINES]].notna().sum(axis=1)
            couverture.append({**ident, "episodes": len(x), "semaines": len(SEMAINES) * len(x), "semaines_officielles": int((vu - x.semaines_retrouvees).sum()),
                               "semaines_retrouvees": int(x.semaines_retrouvees.sum()), "episodes_sans_creux_officiel": int(x.creux.isna().sum()),
                               "episodes_sans_creux_apres": int((vu == 0).sum()), "creux_officiel": x.creux.sum(), "pertes_autres": x.pertes_autres.sum(),
                               "gains_autres": x.gains_autres.sum(), "autres_net": x.cannibalisation.sum()})
    return {"postes_fragiles": pd.DataFrame(lignes), "postes_couverture": pd.DataFrame(couverture)}


def executer(sortie):
    sortie = Path(sortie)
    tables = analyser(*(pd.read_parquet(sortie / f"{n}.parquet") for n in ("panel", "episodes")))
    for nom, t in tables.items():
        t.to_parquet(sortie / f"{nom}.parquet", index=False)
    return tables


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = argparse.ArgumentParser()
    args.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    for t in executer(args.parse_args().results).values():
        print(t.round(0).to_string())
