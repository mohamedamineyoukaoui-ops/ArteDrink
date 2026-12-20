"""Audit de la méthode : rejoue le calcul d'impact sous d'autres hypothèses, sans rien changer aux résultats officiels.

python src/audit_methode.py [--results results]
Écrit audit_methode (une ligne par hypothèse × périmètre), audit_segments, audit_groupes, audit_creux et audit_exposition.
« commun » compare deux méthodes sur les mêmes épisodes : c'est le seul écart qui vient de la méthode seule.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

from decision import CLIENTS_MIN, decider, resumer
from impact import (DEMI_PERIODE, EXCLUSION, GRAND_CLIENT, MIN_COMMANDES, additionner, meme_periode, mesurer,
                    moyenne_choisie, rattacher)
from segments_clients import GROUPES, profiler

SLV = {"TYPE_CANAL": "INDIRECT", "BRAND": "SLV", "mecanique": "DISCOUNT"}
COUPLE = ["CodeClient", "BRAND"]
QUANTILE_SEUIL = 0.05  # plus petite quantité vue pour un code, sans les valeurs extrêmes
BLOC = 13              # semaines par trimestre


def passe(g):
    """Seulement les 26 semaines précédentes."""
    r = np.arange(len(g))
    d = r[:, None] - r[None, :]
    return (d > 0) & (d <= DEMI_PERIODE)


class Audit:
    def __init__(self, panel, episodes):
        self.ep = episodes
        self.p = p = rattacher(panel, episodes)
        self.sans = ~p.flag_promo & ~p.flag_mois_incomplet
        cle = [p.CodeClient, p.BRAND]
        derniere = p.semaine.where(p.ca_net > 0).groupby(cle).ffill().groupby(cle).shift()
        self.delai = (p.semaine - derniere).dt.days / 7
        self.commande = self.sans & (p.ca_net > 0)
        self.suite = p.normale & self.delai.between(1, EXCLUSION)
        self.autres = p.normale & p.visite
        self.officiel = tuple(self.moy(u) for u in (self.commande, self.suite, self.autres))

    def moy(self, utiles, voisines=meme_periode, minimum=MIN_COMMANDES):
        return moyenne_choisie(self.p, utiles, voisines, minimum)

    def mesurer(self, pendant=None, apres=None, autres=None):
        refs = tuple(o if x is None else x for x, o in zip((pendant, apres, autres), self.officiel))
        return mesurer(self.p, self.ep, "audit", refs, EXCLUSION)

    def commandes_au_seuil(self):
        """Référence = commandes sans promo assez grosses pour obtenir la promo. Teste le biais « grosse commande donc promo »."""
        p, cles = self.p, ["code_promo", "BRAND", "TYPE_CANAL"]
        mini = p[p.flag_promo & (p.qte_pack > 0)].groupby(cles).qte_pack.quantile(QUANTILE_SEUIL)
        seuil = mini.reindex(pd.MultiIndex.from_frame(p[cles])).to_numpy()
        qte, ca, ok, promo = p.qte_pack.to_numpy(), p.ca_net.to_numpy(), self.commande.to_numpy(), p.flag_promo.to_numpy()
        sortie = np.full(len(p), np.nan)
        for lignes in p.groupby(COUPLE).indices.values():
            base = np.flatnonzero(ok[lignes])
            for i in np.flatnonzero(promo[lignes]):
                j = base[(np.abs(base - i) <= DEMI_PERIODE) & (qte[lignes[base]] >= seuil[lignes[i]])]
                if len(j) >= MIN_COMMANDES:
                    sortie[lignes[i]] = ca[lignes[j]].mean()
        return sortie

    def dernieres_commandes(self, n=4):
        p = self.p
        ca = p.ca_net.where(p.normale & (p.ca_net > 0))
        def roule(s):
            return s.dropna().rolling(n, min_periods=MIN_COMMANDES).mean().reindex(s.index).ffill().shift()
        return ca.groupby([p.CodeClient, p.BRAND], group_keys=False).apply(roule).reindex(p.index).to_numpy()

    def repartir(self, base, poids):
        """Pertes des autres marques réparties entre les promos de la semaine selon `poids`."""
        p = self.p
        semaine = [p.CodeClient, p.semaine]
        perte = (self.officiel[2] - p.ca_net).where(p.normale).groupby(semaine).transform("sum")
        poids = poids.where(p.flag_promo, 0.0)
        part = (perte * poids / poids.groupby(semaine).transform("sum")).where(p.flag_promo)
        return additionner(base.assign(cannibalisation=base.id_episode.map(part.groupby(p.id_episode).sum())))


def resumer_tout(ep, d, hypothese, theme, ids=None):
    """Deux périmètres, sans le plus gros client : toutes les promos, et les remises SLV des grossistes."""
    x = d.merge(ep[["id_episode", "CodeClient", "ca_pendant", "flag_mois_incomplet", *SLV]], on="id_episode")
    x = x[(x.CodeClient != GRAND_CLIENT) & ~x.flag_mois_incomplet]
    if ids is not None:
        x = x[x.id_episode.isin(ids)]
    lignes = []
    for nom, m in (("total", np.ones(len(x), bool)), ("slv", (x[list(SLV)] == pd.Series(SLV)).all(axis=1))):
        ok = x[m].dropna(subset=["impact_mad"])
        r = resumer(ok)
        lignes.append({"theme": theme, "hypothese": hypothese, "perimetre": nom, "episodes": r["episodes"], "clients": r["clients"],
                       "impact_mad": r["total"], "bas": r["total_bas"], "haut": r["total_haut"], "decision": decider(r["bas"], r["haut"]),
                       **ok[["ca_reference", "creux", "cannibalisation", "valeur_gratuit"]].sum().to_dict(),
                       "couverture_ca": ok.ca_pendant.sum() / x[m].ca_pendant.sum()})
    return lignes


def scenarios(a, avant, controle, pred):
    p, off = a.p, a.mesurer()
    mesurable = lambda d: set(d.id_episode[d.impact_mad.notna()])  # noqa: E731
    ml = controle[(controle.reference == "modele_achat") & (controle.fenetre_apres == 4)]
    modeles = [("modèle", "LightGBM si achat", ml)]
    if "pred_si_achat_tabpfn" in pred:  # facultatif
        ref_tab = ml.id_episode.map(pred[pred.compter & (pred.phase == "pendant")].groupby("id_episode").pred_si_achat_tabpfn.sum())
        modeles.append(("modèle", "TabPFN si achat", additionner(ml.assign(surplus=ml.surplus + ml.ca_reference - ref_tab, ca_reference=ref_tab))))
    propre = p.normale & (p.ca_net > 0)
    nb_promos = p.flag_promo.groupby([p.CodeClient, p.semaine]).transform("sum").where(p.flag_promo).groupby(p.id_episode).max()
    pur = p[p.flag_promo].assign(pur=lambda d: (d.nb_mecaniques == 1) & ((d.ca_net - d.ca_promo).abs() <= 1)).groupby("id_episode").pur.all()
    cas = [("officiel", "Après audit (semaine étudiée exclue)", off),
           ("référence", "26 semaines passées seulement", a.mesurer(a.moy(a.commande, passe))),
           ("référence", "Sans les commandes des 4 semaines d'après-promo", a.mesurer(a.moy(propre))),
           ("référence", "4 dernières commandes", a.mesurer(a.dernieres_commandes())),
           ("sélection", "Commandes sans promo au-dessus du seuil", a.mesurer(a.commandes_au_seuil())),
           *[("minimum", f"Au moins {n} commandes", a.mesurer(a.moy(a.commande, minimum=n))) for n in (1, 2, 5, 8)],
           *modeles]
    lignes = resumer_tout(a.ep, avant, "Avant audit", "officiel")
    for theme, nom, d in cas:
        lignes += resumer_tout(a.ep, d, nom, theme)
        if theme != "officiel":
            ids = mesurable(d) & mesurable(off)
            lignes += resumer_tout(a.ep, off, f"{nom} (commun : officiel)", theme, ids) + resumer_tout(a.ep, d, f"{nom} (commun : variante)", theme, ids)
    surplus = (p.ca_net - a.officiel[0]).clip(lower=0).fillna(0)
    for nom, poids in (("selon le CA", p.ca_net.clip(lower=0)), ("selon le surplus", surplus)):
        lignes += resumer_tout(a.ep, a.repartir(off, poids), f"Partage {nom}", "autres marques")
    lignes += resumer_tout(a.ep, a.mesurer(autres=a.moy(p.normale)), "Toutes les semaines, pas seulement les visites", "autres marques")
    lignes += resumer_tout(a.ep, off, "Promos isolées seulement", "autres marques", nb_promos.index[nb_promos == 1])
    lignes += resumer_tout(a.ep, off, "Épisodes purs seulement", "promos mixtes", pur.index[pur])
    lignes += resumer_tout(a.ep, off[off.creux_statut == "complet"], "Creux suivi sur 4 semaines complètes", "creux")
    for part in (0, 0.5):
        d = off.assign(impact_mad=off.impact_mad + (1 - part) * off.valeur_gratuit, valeur_gratuit=part * off.valeur_gratuit)
        lignes += resumer_tout(a.ep, d, f"Simulation : gratuits comptés à {100 * part:.0f} % du catalogue", "gratuits")
    return pd.DataFrame(lignes), off


def segments(a, off):
    """Chaque segment sous trois références, avec les tests de fragilité : un client retiré, et 22 tests faits en même temps."""
    essais = {"officiel": off, "seuil": a.mesurer(a.commandes_au_seuil()),
              "stricte": a.mesurer(a.moy(a.p.normale & (a.p.ca_net > 0)))}
    cles, lignes = list(SLV), {}
    for nom, d in essais.items():
        x = d.merge(a.ep[["id_episode", "CodeClient", "flag_mois_incomplet", *cles]], on="id_episode").dropna(subset=["impact_mad"])
        for seg, g in x[(x.CodeClient != GRAND_CLIENT) & ~x.flag_mois_incomplet].groupby(cles):
            r, v = resumer(g), g.groupby("CodeClient").impact_mad.sum()
            ligne = lignes.setdefault(seg, dict(zip(cles, seg)))
            ligne |= {f"{nom}_{k}": r[c] for k, c in (("episodes", "episodes"), ("clients", "clients"), ("mad", "total"), ("bas", "total_bas"), ("haut", "total_haut"))}
            ligne[f"{nom}_decision"] = decider(r["bas"], r["haut"])
            if nom == "officiel" and len(v) >= CLIENTS_MIN:
                ligne |= {"part_premier_client": v.max() / v.sum(), "mad_sans_premier_client": v.sum() - v.max(), "p": ttest_1samp(v, 0).pvalue}
    t = pd.DataFrame(lignes.values()).sort_values("p", ignore_index=True)
    n = t.p.notna().sum()
    return t.assign(p_corrigee=(t.p * n / (t.index + 1))[::-1].cummin()[::-1].clip(upper=1))  # Benjamini-Hochberg


def double_tirage(a, off, tirages=2000):
    """IC du segment SLV quand on retire aussi au hasard les commandes de référence de chaque client.

    Borne haute de l'incertitude : le bruit de la référence est déjà en partie dans l'écart entre clients.
    """
    p, rng = a.p, np.random.default_rng(0)
    ep = a.ep.set_index("id_episode")
    cas = (ep[list(SLV)] == pd.Series(SLV)).all(axis=1) & (ep.CodeClient != GRAND_CLIENT) & ~ep.flag_mois_incomplet
    ok = off.set_index("id_episode").dropna(subset=["impact_mad"])
    fixe = (ok.impact_mad + ok.ca_reference)[ok.index.isin(cas.index[cas])]
    semaine = (p.flag_promo & p.id_episode.isin(fixe.index)).to_numpy()
    ca, commande, clients = p.ca_net.to_numpy(), a.commande.to_numpy(), []
    for lignes in p.groupby(COUPLE).indices.values():
        i, j = np.flatnonzero(semaine[lignes]), np.flatnonzero(commande[lignes])
        if not len(i):
            continue
        proche = (np.abs(i[:, None] - j[None, :]) <= DEMI_PERIODE).astype(float)
        poids = rng.multinomial(len(j), np.full(len(j), 1 / len(j)), size=tirages).astype(float)
        n, v = poids @ proche.T, ca[lignes[j]]
        ref = np.where(n > 0, (poids * v) @ proche.T / np.maximum(n, 1), proche @ v / proche.sum(axis=1))
        clients.append(fixe[p.id_episode.to_numpy()[lignes[i]]].groupby(level=0).first().sum() - ref.sum(axis=1))
    t = np.array(clients)
    total = t[rng.integers(0, len(t), (tirages, len(t))), np.arange(tirages)[:, None]].sum(axis=1)
    bas, haut = np.percentile(total, [2.5, 97.5])
    return pd.DataFrame([{"perimetre": "slv", "clients": len(t), "impact_mad": fixe.sum() - ok.ca_reference[fixe.index].sum(), "bas": bas, "haut": haut}])


def creux_par_fenetre(a):
    """Creux moyen par épisode pour 2, 4 et 8 semaines, sur les mêmes épisodes : suivis 8 semaines, référence connue partout."""
    p, suivis = a.p, []
    for f in (2, 4, 8):
        normales = a.sans & ~p.ecoule.between(1, EXCLUSION) & a.delai.between(1, f)
        fenetre = ~p.flag_promo & p.ecoule.between(1, f) & ~p.flag_mois_incomplet
        ecart = (a.moy(normales) - p.ca_net).where(fenetre)
        suivis.append(ecart.groupby(p.id_episode).sum(min_count=f).rename(f))
    t = pd.concat(suivis, axis=1).dropna().reset_index().merge(a.ep[["id_episode", "CodeClient", *SLV]], on="id_episode")
    t = t[t.CodeClient != GRAND_CLIENT]
    lignes = []
    for nom, x in (("total", t), ("slv", t[(t[list(SLV)] == pd.Series(SLV)).all(axis=1)])):
        for f in (2, 4, 8):
            r = resumer(x.assign(impact_mad=x[f]))
            lignes.append({"perimetre": nom, "fenetre": f, **{k: r[k] for k in ("episodes", "clients", "moyenne", "bas", "haut")}})
    return pd.DataFrame(lignes)


def exposition(a):
    """Vue d'ensemble : le CA trimestriel d'un client monte-t-il quand les AUTRES clients du canal sont plus en promo ?

    MAD par trimestre pour une exposition qui passe de 0 à 100 %, écarts au client × marque et à la saison. Grossistes.
    """
    p = a.p[~a.p.flag_mois_incomplet & (a.p.CodeClient != GRAND_CLIENT) & (a.p.TYPE_CANAL == "INDIRECT")]
    p = p.assign(bloc=((p.semaine - p.semaine.min()).dt.days // 7) // BLOC)
    t = p.groupby([*COUPLE, "bloc"], as_index=False).agg(ca=("ca_net", "sum"), n=("semaine", "size"), achats=("flag_achat", "sum"), promos=("flag_promo", "sum"))
    t = t[t.n == BLOC]
    s = t.groupby(["BRAND", "bloc"])[["achats", "promos"]].transform("sum")
    t = t.assign(exposition=(s.promos - t.promos) / (s.achats - t.achats), saison=t.bloc % 4).dropna()
    lignes = []
    for nom, d in (("slv", t[t.BRAND == "SLV"]), ("total", t)):
        x, y = d.exposition.astype(float), d.ca.astype(float)
        for _ in range(50):  # centrage alterné : client × marque, puis marque × saison
            for cles in (COUPLE, ["BRAND", "saison"]):
                g = [d[c] for c in cles]
                x, y = x - x.groupby(g).transform("mean"), y - y.groupby(g).transform("mean")
        num, den = (v.groupby(d.CodeClient).sum().to_numpy() for v in (x * y, x * x))
        m = np.random.default_rng(0).multinomial(len(num), np.full(len(num), 1 / len(num)), size=2000)
        bas, haut = np.percentile((m @ num) / (m @ den), [2.5, 97.5])
        lignes.append({"perimetre": nom, "mad_par_trimestre": num.sum() / den.sum(), "bas": bas, "haut": haut, "observations": len(d)})
    return pd.DataFrame(lignes)


def groupes(a, off, panel):
    """Clients qui changent de groupe quand un seuil change, et décisions obtenues."""
    t = profiler(panel)
    impact = off.merge(a.ep[["id_episode", "CodeClient"]], on="id_episode").groupby("CodeClient").impact_mad.sum(min_count=1)
    def classer(dependance=0.8, frequence=0.5, regulier=0.5, cv=1.0):
        return pd.Series(np.select([t.part_ca_promo >= dependance, t.frequence_achat < frequence, (t.part_ca_promo < regulier) & (t.cv_achat <= cv)],
                                   [GROUPES[0], GROUPES[3], GROUPES[2]], GROUPES[1]), index=t.index)
    essais = [{}, *[{"dependance": v} for v in (0.7, 0.9)], *[{"frequence": v} for v in (0.3, 0.7)], *[{"cv": v} for v in (0.3, 0.5, 0.75)]]
    lignes = []
    for e in essais:
        g = classer(**e)
        for nom in GROUPES:
            v = impact.reindex(g.index[g == nom]).dropna()
            r = resumer(pd.DataFrame({"CodeClient": v.index, "impact_mad": v.to_numpy()}))
            lignes.append({"seuil": " ".join(f"{k} {x}" for k, x in e.items()) or "officiel", "clients_deplaces": int((g != classer()).sum()),
                           "groupe": nom, "clients": len(v), "impact_mad": v.sum(), "decision": decider(r["total_bas"], r["total_haut"])})
    return pd.DataFrame(lignes)


def executer(sortie, avant=None):
    sortie = Path(sortie)
    avant = Path(avant or sortie.parent / "results_avant_audit")
    lire = lambda n, d=sortie: pd.read_parquet(d / f"{n}.parquet")  # noqa: E731
    panel = lire("panel")
    a = Audit(panel, lire("episodes"))
    source = avant if (avant / "impact_controle.parquet").exists() else sortie
    ancien = lire("impact_controle", source)
    t, off = scenarios(a, ancien[(ancien.reference == "commande") & (ancien.fenetre_apres == 4)], lire("impact_controle"), lire("baseline_pred"))
    tables = {"audit_methode": t, "audit_creux": creux_par_fenetre(a), "audit_exposition": exposition(a), "audit_groupes": groupes(a, off, panel),
              "audit_segments": segments(a, off), "audit_double_tirage": double_tirage(a, off)}
    for nom, x in tables.items():
        x.to_parquet(sortie / f"{nom}.parquet", index=False)
    return tables


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = argparse.ArgumentParser()
    args.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    for x in executer(args.parse_args().results).values():
        print(x.round(2).to_string())
