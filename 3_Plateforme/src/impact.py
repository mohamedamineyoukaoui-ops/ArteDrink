"""Revenu net incrémental par épisode (MAD), sous plusieurs références « sans promo ».

impact = surplus - creux - cannibalisation - valeur_gratuit. Ce n'est jamais un profit, et c'est une association.
Chaque semaine client × marque compte une seule fois : « pendant » un épisode, « après » le dernier épisode
(la fenêtre s'arrête si une nouvelle promo commence), ou « normale ». Les écarts sont signés :
un creux ou une cannibalisation négatifs sont des ventes en plus, pas en moins.
REMISE n'est pas soustraite : CA_NET est déjà net de remise.
Un poste qu'on ne peut pas estimer reste vide (NaN) avec son statut, et l'impact est alors calculé sans lui : il n'est pas « nul ».
"""
from pathlib import Path

import numpy as np
import pandas as pd

from decision import comparer_references, decider, resumer

CLE = ["CodeClient", "BRAND"]
FENETRES = (4, 8)
EXCLUSION = 4            # semaines d'après-promo exclues des semaines normales (la référence « commande » pendant la promo les garde, voir references)
MIN_SEMAINES = 8         # semaines normales nécessaires pour la semaine moyenne
MIN_SAISON = 4           # idem pour les semaines de même saison
MIN_COMMANDES = 3        # commandes sans promo nécessaires pour la référence « commande »
DEMI_PERIODE = 26        # même période = plus ou moins 26 semaines autour
DEMI_SAISON = 3          # même saison = plus ou moins 3 semaines ISO, toutes années
REFERENCES = ("semaine_moyenne", "saison")
CONTROLE = "commande"    # contrôle du biais : promo comparée aux commandes sans promo du même client, à la même période
COLONNES = ["id_episode", "reference", "fenetre_apres", "ca_reference", "surplus", "creux",
            "cannibalisation", "valeur_gratuit", "impact_mad", "pertes_autres", "gains_autres",
            "creux_statut", "cannibalisation_statut"]
ABSENT, INESTIMABLE, PARTIEL = "aucune semaine observée", "non estimable", "partiel"
TRONQUE, COMPLET, REMPLACE = "suivi tronqué", "complet", "autre référence"


def rattacher(panel, episodes):
    """Ajoute à chaque semaine le dernier épisode commencé, les semaines écoulées depuis sa fin et le statut."""
    debut = episodes[CLE + ["id_episode", "semaine_debut", "semaine_fin"]].rename(columns={"semaine_debut": "semaine"})
    p = panel.merge(debut, on=CLE + ["semaine"], how="left", validate="1:1").sort_values(CLE + ["semaine"], ignore_index=True)
    p = p.assign(**{c: p.groupby(CLE)[c].ffill() for c in ["id_episode", "semaine_fin"]})
    ecoule = (p.semaine - p.semaine_fin).dt.days / 7
    normale = ~p.flag_promo & ~ecoule.between(1, EXCLUSION) & ~p.flag_mois_incomplet
    visite = (p.ca_net > 0).groupby([p.CodeClient, p.semaine]).transform("max")
    return p.assign(ecoule=ecoule, normale=normale, visite=visite)


def moyenne_hors_soi(p, utiles, minimum):
    """CA moyen des semaines `utiles` du couple, sans la semaine étudiée. NaN sous le nombre minimal de semaines."""
    couple = [p.CodeClient, p.BRAND]
    ca = p.ca_net.where(utiles, 0.0)
    n = utiles.groupby(couple).transform("sum") - utiles
    return ((ca.groupby(couple).transform("sum") - ca) / n.where(n >= minimum)).to_numpy()


def moyenne_choisie(p, utiles, voisines, minimum):
    """Pour chaque semaine : CA moyen des semaines `utiles` du même client × marque que `voisines(g)` rapproche d'elle, sans elle-même."""
    sortie, utiles = np.full(len(p), np.nan), utiles.to_numpy()
    for lignes in p.groupby(CLE).indices.values():
        g = p.iloc[lignes]
        choix = voisines(g) & utiles[lignes][None, :] & ~np.eye(len(g), dtype=bool)
        n = choix.sum(axis=1)
        sortie[lignes] = np.where(n >= minimum, choix @ g.ca_net.to_numpy() / np.maximum(n, 1), np.nan)
    return sortie


def meme_saison(g):
    """Plus ou moins 3 semaines ISO, toutes années, et même statut Ramadan."""
    iso, ram = g.semaine_iso.to_numpy(), g.flag_ramadan.to_numpy()
    ecart = np.abs(iso[:, None] - iso[None, :])
    return (np.minimum(ecart, 52 - ecart) <= DEMI_SAISON) & (ram[:, None] == ram[None, :])


def meme_periode(g):
    """Plus ou moins 26 semaines : un client qui grossit ou décline est comparé à lui-même au même moment."""
    rang = np.arange(len(g))  # le panel a toutes les semaines de chaque couple
    return np.abs(rang[:, None] - rang[None, :]) <= DEMI_PERIODE


def references(p):
    """Pour chaque référence : ventes attendues pendant, après, et sur les autres marques."""
    moy = moyenne_hors_soi(p, p.normale, MIN_SEMAINES)
    saison = moyenne_choisie(p, p.normale, meme_saison, MIN_SAISON)
    # Contrôle : on part des commandes sans promo de la même période, et de ce qui les suit d'habitude.
    # Les commandes passées juste après une promo restent admises : les exclure retire la moitié des épisodes
    # et change peu le résultat sur les épisodes communs (src/audit_methode.py).
    sans, couple = ~p.flag_promo & ~p.flag_mois_incomplet, [p.CodeClient, p.BRAND]
    derniere = p.semaine.where(p.ca_net > 0).groupby(couple).ffill().groupby(couple).shift()
    suite = p.normale & ((p.semaine - derniere).dt.days / 7).between(1, EXCLUSION)
    controle = tuple(moyenne_choisie(p, utiles, meme_periode, MIN_COMMANDES)
                     for utiles in (sans & (p.ca_net > 0), suite, p.normale & p.visite))
    return {"semaine_moyenne": (moy, moy, moy), "saison": (saison, saison, saison), CONTROLE: controle}


def pertes_autres_marques(p, attendu):
    """Pertes et gains bruts sur les marques du client hors promo et hors après-promo, partagés entre ses promos de la semaine.

    Rend aussi le nombre de marques observables et le nombre de marques qui ont une référence.
    """
    ecart, semaine = (attendu - p.ca_net).where(p.normale), [p.CodeClient, p.semaine]
    nb_promos = p.flag_promo.groupby(semaine).transform("sum")
    d = pd.DataFrame({"pertes_autres": ecart.clip(lower=0) / nb_promos.where(nb_promos > 0),
                      "gains_autres": (-ecart).clip(lower=0) / nb_promos.where(nb_promos > 0),
                      "autres": p.normale.astype(int), "autres_ref": ecart.notna().astype(int)})
    return d.groupby(semaine).transform("sum").where(p.flag_promo)


def statut(observes, estimes, attendus=0):
    """Dit si un poste est vraiment estimé, au lieu de laisser une absence de référence passer pour un zéro."""
    return np.select([observes == 0, estimes == 0, estimes < observes, observes < attendus],
                     [ABSENT, INESTIMABLE, PARTIEL, TRONQUE], COMPLET)


def mesurer(p, episodes, nom, attendus, fenetre):
    pendant, apres, autres = attendus
    en_apres = ~p.flag_promo & p.ecoule.between(1, fenetre) & ~p.flag_mois_incomplet
    creux = (apres - p.ca_net).where(en_apres)
    s = pertes_autres_marques(p, autres).assign(id_episode=p.id_episode, ca_reference=pd.Series(pendant).where(p.flag_promo),
                                                creux=creux, apres=en_apres.astype(int), apres_ref=creux.notna().astype(int))
    s = s[p.flag_promo | en_apres]
    somme = s.groupby("id_episode").sum().reindex(episodes.id_episode)
    inconnu = s.ca_reference.isna() & p.flag_promo[s.index]
    calculable = (~inconnu.groupby(s.id_episode).any()).reindex(episodes.id_episode) & ~episodes.set_index("id_episode").flag_mois_incomplet
    somme = somme.where(calculable).reset_index()
    somme = somme.assign(creux_statut=statut(somme.apres, somme.apres_ref, fenetre),
                         cannibalisation_statut=statut(somme.autres, somme.autres_ref),
                         cannibalisation=(somme.pertes_autres - somme.gains_autres).where(somme.autres_ref > 0),
                         creux=somme.creux.where(somme.apres_ref > 0))
    d = somme.assign(reference=nom, fenetre_apres=fenetre, surplus=episodes.ca_pendant.to_numpy() - somme.ca_reference,
                     valeur_gratuit=episodes.valeur_gratuit.to_numpy())
    return additionner(d)


def additionner(d):
    """Un creux ou une cannibalisation non estimés restent NaN dans leur colonne ; l'impact est alors celui des postes connus."""
    return d.assign(impact_mad=d.surplus - d.creux.fillna(0) - d.cannibalisation.fillna(0) - d.valeur_gratuit)[COLONNES]


def calculer(panel, episodes):
    """Une ligne par épisode × référence × fenêtre (les deux références du test 1, plus le contrôle)."""
    p = rattacher(panel, episodes)
    return pd.concat([mesurer(p, episodes, nom, att, f) for nom, att in references(p).items() for f in FENETRES],
                     ignore_index=True)


MONTANTS = ["ca_pendant", "ca_reference", "surplus", "creux", "cannibalisation", "pertes_autres", "gains_autres", "valeur_gratuit", "remise"]
NIVEAUX = {"total": [], "canal": ["TYPE_CANAL"], "marque": ["BRAND"], "mecanique": ["mecanique"],
           "canal_marque": ["TYPE_CANAL", "BRAND"], "canal_mecanique": ["TYPE_CANAL", "mecanique"],
           "canal_marque_mecanique": ["TYPE_CANAL", "BRAND", "mecanique"]}
GRAND_CLIENT = "CUST000059"
PERIMETRES = {"tous": None, f"sans_{GRAND_CLIENT}": GRAND_CLIENT}
ATTRIBUTS = ["id_episode", "CodeClient", "TYPE_CANAL", "BRAND", "mecanique", "nb_semaines", "ca_pendant", "remise"]
COMPARAISONS = {"saison": ("semaine_moyenne", "saison"), "commande": ("semaine_moyenne", CONTROLE),
                "modele_achat": ("semaine_moyenne", "modele_achat")}
ANNEES = (2015, 2017)    # deux années civiles complètes, avant et après la généralisation des promos
TIRAGES = 2000


def depuis_modele(pred, episodes, tout):
    """Même formule avec la référence du modèle ML (fenêtre 4) : `modele` (basse) et `modele_achat` (si le client achète).

    Le modèle ne prédit pas les autres marques : leur cannibalisation vient de la référence sans ML correspondante,
    sinon de la semaine moyenne (statut « autre référence »), sinon elle reste vide.
    """
    s = pred[pred.compter]
    postes = ["cannibalisation", "pertes_autres", "gains_autres", "cannibalisation_statut"]
    f4 = tout[tout.fenetre_apres == 4].set_index("id_episode")
    blocs = []
    for nom, colonne, voisine in [("modele", "pred_sans_promo", "semaine_moyenne"), ("modele_achat", "pred_si_achat", CONTROLE)]:
        pendant = s[s.phase == "pendant"].groupby("id_episode")[colonne].sum()
        apres = s[s.phase == "apres"].assign(creux=lambda d: d[colonne] - d.ca_net).groupby("id_episode").creux.sum()
        v, secours = (f4.loc[f4.reference == r, postes] for r in (voisine, "semaine_moyenne"))
        vide = v.cannibalisation.isna() & secours.cannibalisation.notna()
        v = v.where(~vide, secours.assign(cannibalisation_statut=REMPLACE))
        sem = s[s.phase == "apres"].groupby("id_episode").size()
        d = episodes[["id_episode", "ca_pendant", "valeur_gratuit", "flag_mois_incomplet"]].set_index("id_episode")
        d = d.assign(ca_reference=pendant.where(~d.flag_mois_incomplet), creux=apres.reindex(d.index)).join(v)
        nb = sem.reindex(d.index).fillna(0)
        d = d.assign(creux_statut=statut(nb, nb, 4))
        d = d.assign(reference=nom, fenetre_apres=4, surplus=d.ca_pendant - d.ca_reference).reset_index()
        blocs.append(additionner(d))
    return pd.concat(blocs, ignore_index=True)


def par_segment(d):
    """Parcourt tous les segments de tous les niveaux : (description, lignes)."""
    for niveau, cles in NIVEAUX.items():
        for valeurs, g in (d.groupby(cles) if cles else [((), d)]):
            yield {"niveau": niveau, **{c: "Tous" for c in NIVEAUX["canal_marque_mecanique"]}, **dict(zip(cles, valeurs))}, g


def memoire():
    """`resumer` de decision.py, sans refaire deux fois le même tirage (un segment DIRECT ne change pas sans CUST000059)."""
    deja = {}

    def resume(g):
        cle = (g.impact_mad.to_numpy().tobytes(), tuple(g.CodeClient))
        if cle not in deja:
            deja[cle] = resumer(g)
        return deja[cle]
    return resume


def agreger(d, resume):
    """Impact par segment, référence, fenêtre et périmètre, avec IC 95 % (tirage de clients) et décision."""
    lignes = []
    for nom, exclu in PERIMETRES.items():
        for (ref, fen), x in d[d.CodeClient != exclu].groupby(["reference", "fenetre_apres"]):
            for segment, g in par_segment(x):
                ok = g.dropna(subset=["impact_mad"])
                r = resume(ok)
                lignes.append({**segment, "reference": ref, "fenetre_apres": fen, "perimetre": nom, **r,
                               **ok[MONTANTS].sum().to_dict(), "decision": decider(r["bas"], r["haut"]),
                               "part_ca_couverte": ok.ca_pendant.sum() / g.ca_pendant.sum(),
                               "part_ep_couverte": len(ok) / len(g),
                               "part_creux_complet": ok.creux_statut.eq(COMPLET).mean(),
                               "part_creux_inconnu": ok.creux_statut.isin([ABSENT, INESTIMABLE]).mean(),
                               "part_cannibalisation_inconnue": ok.cannibalisation_statut.isin([ABSENT, INESTIMABLE]).mean()})
    return pd.DataFrame(lignes)


def tester(d, resume):
    """Test 1 : même KPI, mêmes épisodes, deux références. La décision tient, s'inverse ou reste incertaine."""
    lignes = []
    for nom, exclu in PERIMETRES.items():
        for fen, x in d[d.CodeClient != exclu].groupby("fenetre_apres"):
            for test, (a, b) in COMPARAISONS.items():
                if not x.reference.eq(b).any():
                    continue  # le modèle n'existe qu'à 4 semaines
                y = x[x.reference.isin([a, b])].dropna(subset=["impact_mad"])
                y = y[y.groupby("id_episode").reference.transform("size") == 2]
                for segment, g in par_segment(y):
                    ra, rb = (resume(g[g.reference == r]) for r in (a, b))
                    da, db = (decider(r["bas"], r["haut"]) for r in (ra, rb))
                    lignes.append({**segment, "test": test, "fenetre_apres": fen, "perimetre": nom,
                                   "episodes": ra["episodes"], "clients": ra["clients"],
                                   "ca_pendant": g.loc[g.reference == a, "ca_pendant"].sum(),
                                   **{f"{c}_{k}": r[c] for k, r in (("a", ra), ("b", rb)) for c in ("total", "total_bas", "total_haut")},
                                   "decision_a": da, "decision_b": db, "verdict": comparer_references([da, db])})
    return pd.DataFrame(lignes)


def substitution(panel):
    """Les ventes ont-elles suivi la part des promos ? Indirect (promo en hausse) contre direct (promo stable), par marque."""
    p = panel[panel.semaine.dt.year.isin(ANNEES)].assign(annee=panel.semaine.dt.year)
    lignes = []
    for nom, exclu in PERIMETRES.items():
        for marque in [*sorted(p.BRAND.unique()), "Tous"]:
            x = p[(p.CodeClient != exclu) & ((p.BRAND == marque) | (marque == "Tous"))]
            ligne, tirages = {"BRAND": marque, "perimetre": nom}, {}
            for canal, g in x.groupby("TYPE_CANAL"):
                t = g.pivot_table(index="CodeClient", columns="annee", values=["ca_net", "ca_promo"], aggfunc="sum", fill_value=0)
                t = t.reindex(columns=pd.MultiIndex.from_product([["ca_net", "ca_promo"], ANNEES]), fill_value=0)
                m = np.random.default_rng(0).multinomial(len(t), np.full(len(t), 1 / len(t)), size=TIRAGES)
                with np.errstate(divide="ignore", invalid="ignore"):
                    tirages[canal] = (m @ t["ca_net"][ANNEES[1]]) / (m @ t["ca_net"][ANNEES[0]]) - 1
                s = t.sum()
                for an in ANNEES:
                    ligne |= {f"ca_{canal}_{an}": s["ca_net", an], f"part_promo_{canal}_{an}": s["ca_promo", an] / s["ca_net", an]}
                ligne |= {f"hausse_{canal}": s["ca_net", ANNEES[1]] / s["ca_net", ANNEES[0]] - 1}
            ecart = np.nan_to_num(tirages["INDIRECT"] - tirages["DIRECT"], posinf=np.nan, neginf=np.nan)
            bas, haut = np.nanpercentile(ecart, [2.5, 97.5])
            lignes.append({**ligne, "ecart": ligne["hausse_INDIRECT"] - ligne["hausse_DIRECT"], "ecart_bas": bas, "ecart_haut": haut})
    return pd.DataFrame(lignes)


def executer(sortie: Path):
    """Lit le panel et les épisodes, écrit les tables d'impact dans `sortie`."""
    sortie = Path(sortie)
    panel, episodes = (pd.read_parquet(sortie / f"{n}.parquet") for n in ("panel", "episodes"))
    tout = calculer(panel, episodes)
    modele = sortie / "baseline_pred.parquet"
    if modele.exists():
        tout = pd.concat([tout, depuis_modele(pd.read_parquet(modele), episodes, tout)], ignore_index=True)
    else:
        print("Référence ML absente : lancer src/baseline.py avant src/impact.py")
    tout[tout.reference.isin(REFERENCES)].to_parquet(sortie / "impact_episodes.parquet", index=False)
    tout[~tout.reference.isin(REFERENCES)].to_parquet(sortie / "impact_controle.parquet", index=False)
    d = tout.merge(episodes[ATTRIBUTS], on="id_episode", validate="m:1")
    resume = memoire()
    agreger(d, resume).to_parquet(sortie / "impact.parquet", index=False)
    tester(d, resume).to_parquet(sortie / "test1.parquet", index=False)
    substitution(panel).to_parquet(sortie / "substitution.parquet", index=False)


if __name__ == "__main__":
    executer(Path(__file__).resolve().parents[1] / "results")
