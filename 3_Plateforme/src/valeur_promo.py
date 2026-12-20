"""Prédiction du revenu net incrémental d'une promo avant son lancement, comparée à des règles simples.

Cible : impact_mad de src/impact.py (référence REFERENCE, fenêtre FENETRE). C'est une estimation, pas une vérité observée.
Pour l'apprentissage, elle est recalculée sur un panel coupé à fin 2016 : aucune vente de 2017 n'y entre.
Variables : uniquement ce qui est connu la semaine avant le début de la promo.
TabPFN (facultatif, dans son environnement) : python src/valeur_promo.py --tabpfn, puis relancer sans option.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata

import impact
from baseline import CLE, COMMUN, GRAND_CLIENT, comparer, preparer, variables
from panel import construire_episodes

REFERENCE, FENETRE = "commande", 4
DEBUT_TEST, FIN_TEST = pd.Timestamp("2017-01-02"), pd.Timestamp("2018-01-01")
DEBUT_VALIDATION = pd.Timestamp("2016-07-04")
ARBRES = (25, 50, 100, 200, 400)
REGLAGE = {**COMMUN, "num_leaves": 7, "min_child_samples": 30}
TAUX_MAX = 0.35          # au-delà, le nombre devant « % » est un format de bouteille (MNT50%), pas une remise
PART_TOP = 0.2
TIRAGES = 1000
PART_PLACEBO = 0.1
REGLES = {"Règle type": ["mecanique"], "Règle segment": ["TYPE_CANAL", "BRAND", "mecanique"], "Règle client": ["CodeClient"]}
LGB, TAB = "LightGBM", "TabPFN v2"


def cible(panel, episodes, fin=None):
    """Impact par épisode. Avec `fin`, seules les ventes d'avant `fin` servent, et le suivi doit être terminé."""
    if fin is not None:
        # Toutes les promos commencées restent dans le calcul : sinon leurs semaines seraient rattachées à la précédente.
        panel, episodes = panel[panel.semaine < fin], episodes[episodes.semaine_debut < fin].reset_index(drop=True)
    r = impact.calculer(panel, episodes)
    r = r[(r.reference == REFERENCE) & (r.fenetre_apres == FENETRE)]
    if fin is not None:
        finis = episodes.id_episode[episodes.semaine_fin + pd.Timedelta(weeks=FENETRE) < fin]
        r = r[r.id_episode.isin(finis)]
    return r.set_index("id_episode").impact_mad.dropna()


def lire_code(code):
    """Remise prévue et seuil de quantité lus dans le nom du code : 'X>6_9%' → 9 % dès 6, 'X_10+1' → 1/11."""
    taux = code.str.extract(r"(?:^|[_=>\s])(\d+(?:\.\d+)?)%")[0].astype(float) / 100
    offre = code.str.extract(r"(?<![\d.])(\d+)\+(\d+)").astype(float)
    return pd.DataFrame({"taux_prevu": taux.where(taux <= TAUX_MAX).fillna(offre[1] / (offre[0] + offre[1])),
                         "seuil_prevu": code.str.extract(r">(\d+)")[0].astype(float).fillna(offre[0])})


def explicatives(panel, episodes):
    """Une ligne par épisode : paramètres prévus, calendrier, et historique arrêté la semaine avant le début."""
    p = preparer(panel)
    promo = p[p.flag_promo]
    passe = pd.DataFrame({"e_promo_moy4": promo.groupby("couple").ca_net.rolling(4, min_periods=1).mean().droplevel(0),
                          "e_promo_nb": promo.groupby("couple").cumcount() + 1.0})
    p = p.join(passe)
    p = p.assign(**p.groupby("couple")[["e_promo_moy4", "e_promo_nb"]].ffill())
    pos = episodes[CLE + ["semaine_debut"]].merge(
        p[CLE + ["semaine"]].assign(pos=np.arange(len(p))), left_on=CLE + ["semaine_debut"],
        right_on=CLE + ["semaine"], validate="1:1").pos
    if len(pos) != len(episodes):
        raise ValueError("Des épisodes ne sont pas dans le panel")
    x = variables(p, pos, 1).drop(columns="h").set_index(episodes.id_episode.to_numpy())
    return x.assign(gratuit=episodes.mecanique.eq("FREEGOODS").to_numpy(int), agence=episodes.BRANCH_CODE.to_numpy(),
                    article=episodes.flag_promo_article.to_numpy(int), mix=episodes.flag_promo_mix.to_numpy(int),
                    **{c: v.to_numpy() for c, v in lire_code(episodes.code_promo).items()})


def entrainer(x, y, objectif, arbres):
    return lgb.LGBMRegressor(**REGLAGE, objective=objectif, n_estimators=arbres).fit(x, y)


def choisir_arbres(panel, episodes, x, objectif):
    """Nombre d'arbres choisi sur les promos du second semestre 2016, avec une cible d'apprentissage coupée avant."""
    y = cible(panel, episodes, DEBUT_VALIDATION)
    z = cible(panel, episodes, DEBUT_TEST)
    debut = episodes.set_index("id_episode").semaine_debut
    z = z[debut[z.index] >= DEBUT_VALIDATION]
    m = entrainer(x.loc[y.index], y, objectif, max(ARBRES))
    maes = {n: np.abs(m.predict(x.loc[z.index], num_iteration=n) - z).mean() for n in ARBRES}
    return min(maes, key=maes.get), maes


def predire_regle(train, test, cles, stat):
    """Valeur passée du groupe ; si le groupe est inconnu : celle du segment, puis du type."""
    sortie = pd.Series(np.nan, index=test.index)
    for c in (cles, REGLES["Règle segment"], REGLES["Règle type"]):
        valeurs = train.groupby(c).y.agg(stat).rename("v").reset_index()
        sortie = sortie.fillna(pd.Series(test[c].merge(valeurs, on=c, how="left").v.to_numpy(), index=test.index))
    return sortie


def signature(y):
    """Empreinte de la cible d'apprentissage : des prédictions faites sur une ancienne cible sont refusées."""
    return hashlib.sha256(y.round(2).to_csv().encode()).hexdigest()[:16]


def poids_top(pred):
    """Poids 1 pour les PART_TOP meilleures prédictions ; les ex æquo à la limite se partagent les places."""
    tri = np.sort(pred)
    devant = len(pred) - np.searchsorted(tri, pred, side="right")
    egaux = len(pred) - devant - np.searchsorted(tri, pred, side="left")
    return np.clip((PART_TOP * len(pred) - devant) / egaux, 0, 1)


def rang_interne(valeurs, client):
    """Rang parmi les promos du même client, centré."""
    r = pd.Series(valeurs).groupby(client).rank()
    return (r - r.groupby(client).transform("mean")).to_numpy()


def correlation(a, b):
    return np.corrcoef(a, b)[0, 1] if np.ptp(a) > 0 and np.ptp(b) > 0 else 0.0


def scores_classement(y, pred, y_interne, pred_interne):
    """Corrélation de rang (tous, puis à client égal) et valeur moyenne des promos que la méthode met en tête."""
    return correlation(rankdata(y), rankdata(pred)), correlation(y_interne, pred_interne), np.average(y, weights=poids_top(pred))


def classer(y, predictions, client):
    """Scores de classement avec IC 95 % : mêmes tirages de clients entiers pour toutes les méthodes."""
    noms, client = ["rang", "rang_a_client_egal", "valeur_top"], np.asarray(client)
    groupes = list(pd.Series(client).groupby(client).indices.values())
    rng = np.random.default_rng(0)
    tirages = [np.concatenate([groupes[g] for g in rng.integers(len(groupes), size=len(groupes))]) for _ in range(TIRAGES)]
    yi, lignes = rang_interne(y, client), []
    for nom, pred in predictions.items():
        pi = rang_interne(pred, client)
        valeurs = scores_classement(y, pred, yi, pi)
        bas, haut = np.percentile([scores_classement(y[i], pred[i], yi[i], pi[i]) for i in tirages], [2.5, 97.5], axis=0)
        lignes.append({"methode": nom, **{f"{n}{s}": v[k] for k, n in enumerate(noms)
                                          for s, v in (("", valeurs), ("_bas", bas), ("_haut", haut))}})
    return pd.DataFrame(lignes).assign(valeur_moyenne=y.mean())


def evaluer(test, predictions, famille):
    """Erreur et classement, avec et sans le plus gros client. Écart = méthode − meilleure règle."""
    sorties = []
    for nom, m in {"tous": test.index == test.index, f"sans {GRAND_CLIENT}": test.CodeClient != GRAND_CLIENT}.items():
        t = test[m]
        y = t.y.to_numpy()
        pred = {k: v[m].to_numpy() for k, v in predictions.items()}
        erreurs = {k: v - y for k, v in pred.items()}
        base = min(REGLES, key=lambda r: np.abs(erreurs[r]).mean())
        r = comparer(erreurs, t.CodeClient, base=base).merge(classer(y, pred, t.CodeClient), on="methode", validate="1:1")
        sorties.append(r.assign(perimetre=nom, famille=famille))
    return pd.concat(sorties, ignore_index=True)


def placebo(panel, episodes):
    """Bruit de la cible : des achats sans promo sont déclarés en promo. Leur valeur devrait être nulle en moyenne."""
    achats = panel.index[~panel.flag_promo & (panel.ca_net > 0) & ~panel.flag_mois_incomplet]
    tires = np.random.default_rng(0).choice(achats, int(PART_PLACEBO * len(achats)), replace=False)
    faux = panel.index.isin(tires)
    q = panel.assign(flag_promo=panel.flag_promo | faux, flag_promo_article=panel.flag_promo_article | faux,
                     code_promo=panel.code_promo.mask(faux, "PLACEBO"), mecanique=panel.mecanique.mask(faux, "DISCOUNT"))
    ep = construire_episodes(q)
    y = cible(q, ep)
    return ep.set_index("id_episode").loc[y.index].assign(y=y).query("code_promo == 'PLACEBO'")


def valider_cible(panel, episodes, y):
    """Couverture, concentration et bruit de la cible, par période."""
    ep = episodes.set_index("id_episode")
    lots = {"Promos 2015-2016": ep[ep.semaine_debut < DEBUT_TEST],
            "Promos 2017": ep[ep.semaine_debut.between(DEBUT_TEST, FIN_TEST, inclusive="left")]}
    lignes = []
    for nom, e in [*lots.items(), ("Placebo (achats sans promo)", placebo(panel, episodes))]:
        v = e.y if "y" in e else y.reindex(e.index)
        d = e.assign(y=v).dropna(subset=["y"])
        parts = d.groupby("CodeClient").y.sum().abs().sort_values(ascending=False)
        ic = comparer({"y": d.y.to_numpy()}, d.CodeClient, base="y").iloc[0]
        lignes.append({"lot": nom, "episodes": len(e), "mesurables": len(d), "part_ca_mesuree": d.ca_pendant.sum() / e.ca_pendant.sum(),
                       "moyenne": d.y.mean(), "moyenne_bas": ic.biais_bas, "moyenne_haut": ic.biais_haut, "mediane": d.y.median(),
                       "ecart_type": d.y.std(), "ecart_absolu_median": (d.y - d.y.median()).abs().median(),
                       "part_positifs": (d.y > 0).mean(), "poids_premier_client": parts.iloc[0] / parts.sum()})
    return pd.DataFrame(lignes)


def jeux(panel, episodes):
    """Rend variables, apprentissage (cible coupée à fin 2016) et test (promos commencées en 2017)."""
    x = explicatives(panel, episodes)
    ep = episodes.set_index("id_episode")
    y_train, y = cible(panel, episodes, DEBUT_TEST), cible(panel, episodes)
    debut = ep.semaine_debut[y.index]
    y_test = y[(debut >= DEBUT_TEST) & (debut < FIN_TEST)]
    train, test = ep.loc[y_train.index].assign(y=y_train), ep.loc[y_test.index].assign(y=y_test)
    if train.semaine_fin.max() + pd.Timedelta(weeks=FENETRE) >= test.semaine_debut.min():
        raise ValueError("Le suivi d'une promo d'apprentissage empiète sur le test")
    return x, train, test, y


def analyser(panel, episodes, tabpfn=None):
    x, train, test, y = jeux(panel, episodes)
    if tabpfn is not None and (tabpfn.signature.iloc[0] != signature(train.y) or not test.index.isin(tabpfn.id_episode).all()):
        print("TabPFN ignoré : il a appris sur une ancienne cible, relancer src/valeur_promo.py --tabpfn")
        tabpfn = None
    resultats, reglages, sortie = [], [], test[CLE + ["TYPE_CANAL", "mecanique", "code_promo", "semaine_debut", "y"]]
    # Famille « moyenne » : celle des totaux en MAD, résultat principal. Famille « médiane » : moins sensible aux extrêmes.
    for famille, stat, objectif in (("moyenne", "mean", "l2"), ("médiane", "median", "l1")):
        arbres, maes = choisir_arbres(panel, episodes, x, objectif)
        reglages += [{"famille": famille, "arbres": n, "mae_validation": v, "retenu": n == arbres} for n, v in maes.items()]
        pred = {nom: predire_regle(train, test, cles, stat) for nom, cles in REGLES.items()}
        modele = entrainer(x.loc[train.index], train.y, objectif, arbres)
        pred[LGB] = pd.Series(modele.predict(x.loc[test.index]), index=test.index)
        if tabpfn is not None:
            pred[TAB] = tabpfn.set_index("id_episode")[f"pred_{stat}"].reindex(test.index)
        pred["Toujours zéro"] = pd.Series(0.0, index=test.index)
        resultats.append(evaluer(test, pred, famille))
        sortie = sortie.assign(**{f"{n} ({famille})": v for n, v in pred.items()})
    return {"valeur_promo": pd.concat(resultats, ignore_index=True).assign(n_train=len(train)),
            "valeur_promo_cible": valider_cible(panel, episodes, y), "valeur_promo_reglages": pd.DataFrame(reglages),
            "valeur_promo_pred": sortie.reset_index()}


def predire_tabpfn(panel, episodes, modele, appareil):
    """À lancer dans l'environnement TabPFN. Réseau coupé."""
    from tabpfn_reference import couper_reseau, numerique
    couper_reseau()
    from tabpfn import TabPFNRegressor
    x, train, test, _ = jeux(panel, episodes)
    m = TabPFNRegressor(model_path=str(modele), device=appareil, random_state=0,
                        categorical_features_indices=[x.columns.get_loc("marque")])
    r = m.fit(numerique(x.loc[train.index]), train.y.to_numpy()).predict(numerique(x.loc[test.index]), output_type="main")
    return pd.DataFrame({"id_episode": test.index, "pred_mean": r["mean"], "pred_median": r["median"], "signature": signature(train.y)})


def lire(sortie, nom):
    chemin = Path(sortie) / f"{nom}.parquet"
    return pd.read_parquet(chemin) if chemin.exists() else None


def executer(sortie: Path):
    """Lit panel et episodes dans `sortie`, y écrit valeur_promo.parquet et ses détails."""
    sortie = Path(sortie)
    tables = analyser(lire(sortie, "panel"), lire(sortie, "episodes"), lire(sortie, "valeur_promo_tabpfn"))
    for nom, t in tables.items():
        t.to_parquet(sortie / f"{nom}.parquet", index=False)
    return tables


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    racine = Path(__file__).resolve().parents[1]
    args = argparse.ArgumentParser()
    args.add_argument("--results", type=Path, default=racine / "results")
    args.add_argument("--tabpfn", action="store_true")
    args.add_argument("--modele", type=Path, default=racine / "modeles" / "tabpfn-v2-regressor.ckpt")
    args.add_argument("--appareil", default="cuda")
    opts = args.parse_args()
    if opts.tabpfn:
        predire_tabpfn(lire(opts.results, "panel"), lire(opts.results, "episodes"), opts.modele, opts.appareil).to_parquet(
            opts.results / "valeur_promo_tabpfn.parquet", index=False)
    else:
        t = executer(opts.results)["valeur_promo"]
        print(t[["famille", "perimetre", "methode", "mae", "ecart", "ecart_bas", "ecart_haut", "biais", "rang", "valeur_top"]].round(2).to_string())
