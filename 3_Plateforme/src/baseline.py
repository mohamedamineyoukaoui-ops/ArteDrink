"""Test 2 (modèle contre règles simples) et référence « sans promo » pour chaque épisode.

Origine = dernière semaine connue. Toute variable d'historique s'arrête à l'origine, h semaines avant la cible.
Pour un épisode, l'origine est la semaine qui précède son début : ni la promo ni son creux n'entrent dans la référence.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

CLE = ["CodeClient", "BRAND"]
FIN_TRAIN = 2016
ANNEE_TEST = 2017
DEBUT_VALIDATION = pd.Timestamp("2016-07-04")
HORIZONS = range(1, 9)  # horizons vus à l'entraînement ; au-delà, h est plafonné
APRES = 4
TIRAGES = 2000
GRAND_CLIENT = "CUST000059"
COMMUN = dict(learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, random_state=0, verbose=-1, deterministic=True, force_row_wise=True, n_jobs=4)
EN_PARALLELE = 3  # entraînements simultanés, 4 cœurs chacun
MOYENNES = {"l2": dict(objective="l2"), "tweedie": dict(objective="tweedie", tweedie_variance_power=1.3)}
ARBRES = (100, 200, 400)
REGLE_1, REGLE_2, MODELE = "Semaine précédente", "Moyenne 4 sem. sans promo", "LightGBM"
REGLE_ACHAT = "Moyenne 4 achats sans promo"
MEDIANE, ZERO = "LightGBM médiane", "Toujours zéro"
TABPFN = "TabPFN v2"  # facultatif : prédictions faites par src/tabpfn_reference.py
TYPES = {REGLE_1: "regle", REGLE_2: "regle", MODELE: "modele", TABPFN: "modele"}


def preparer(panel):
    """Trie, numérote les couples et ajoute l'état connu à la fin de chaque semaine (colonnes e_*)."""
    p = panel.sort_values(CLE + ["semaine"], ignore_index=True)
    p = p.assign(couple=p.groupby(CLE, sort=False).ngroup())
    if not (p.groupby("couple").semaine.diff().dropna() == pd.Timedelta(days=7)).all():
        raise ValueError("Le panel doit avoir toutes les semaines de chaque couple client × marque")
    sans = p[~p.flag_promo]

    def roule(serie, n, cles, mini=1):
        return serie.groupby(cles).rolling(n, min_periods=mini).mean().reset_index(level=0, drop=True)

    achat = sans[sans.flag_achat & (sans.ca_net > 0)]
    etat = pd.DataFrame({
        "e_np_1": sans.ca_net, "e_np_2": sans.groupby("couple").ca_net.shift(1),
        "e_np_moy4": roule(sans.ca_net, 4, sans.couple, 4), "e_np_moy12": roule(sans.ca_net, 12, sans.couple),
        "e_np_moy52": roule(sans.ca_net, 52, sans.couple),
        "e_np_part_achat": roule(sans.flag_achat.astype(float), 26, sans.couple),
        "e_np_nb": sans.groupby("couple").cumcount() + 1.0,
        "e_achat_moy4": roule(achat.ca_net, 4, achat.couple), "e_achat_moy12": roule(achat.ca_net, 12, achat.couple)},
        index=sans.index)
    p = p.join(etat)
    p = p.assign(**p.groupby("couple")[list(etat)].ffill())  # valeur la plus récente, jamais une valeur future
    sem_client = p.groupby(["CodeClient", "semaine"]).ca_net.sum().groupby("CodeClient").rolling(4, min_periods=1).mean()
    sem_marque = sans.groupby(["BRAND", "semaine"]).ca_net.mean().groupby("BRAND").rolling(4, min_periods=1).mean()
    rang = p.groupby("couple").cumcount()
    dernier_achat = rang.where(p.flag_achat).groupby(p.couple).ffill()
    return p.assign(
        e_ca_1=p.ca_net, e_ca_moy4=roule(p.ca_net, 4, p.couple), e_ca_moy26=roule(p.ca_net, 26, p.couple),
        e_part_promo=roule(p.flag_promo.astype(float), 26, p.couple), e_sem_depuis_achat=rang - dernier_achat,
        e_client=p[["CodeClient", "semaine"]].merge(sem_client.droplevel(0).rename("v").reset_index(),
                                                    how="left", validate="m:1").v.to_numpy(),
        e_marque=p[["BRAND", "semaine"]].merge(sem_marque.droplevel(0).rename("v").reset_index(),
                                               how="left", validate="m:1").v.to_numpy())


def variables(p, cible, h):
    """Variables pour les lignes `cible` (positions), avec un historique arrêté h semaines plus tôt."""
    cible = np.asarray(cible)
    h = np.broadcast_to(h, cible.shape)
    couple, nb = p.couple.to_numpy(), len(p)

    def lire(colonne, recul):
        source = cible - recul
        borne = np.clip(source, 0, nb - 1)
        return np.where((source >= 0) & (couple[borne] == couple[cible]), colonne[borne], np.nan)

    x = {c: lire(p[c].to_numpy(dtype=float), h) for c in p if c.startswith("e_")}
    sans_promo = p.ca_net.where(~p.flag_promo).to_numpy()
    an_passe = pd.DataFrame({k: np.where(h <= k, lire(sans_promo, k), np.nan) for k in (51, 52, 53)}).mean(axis=1)
    t = p.iloc[cible]
    return pd.DataFrame({
        **x, "an_passe": an_passe.to_numpy(), "h": np.minimum(h, max(HORIZONS)),
        "semaine_iso": t.semaine_iso.to_numpy(), "jours_ramadan": t.jours_ramadan.to_numpy(),
        "flag_aid": t.flag_aid.to_numpy(int), "flag_ete": t.flag_ete.to_numpy(int),
        "direct": (t.TYPE_CANAL == "DIRECT").to_numpy(int),
        "marque": pd.Categorical(t.BRAND, categories=sorted(p.BRAND.unique()))}, index=cible)


def entrainer(p, lignes, reglage):
    """Un exemple par (semaine cible, horizon). Les cibles sont toujours des semaines sans promo."""
    if p.flag_promo.to_numpy()[lignes].any():
        raise ValueError("Une semaine en promo est dans l'entraînement")
    x = pd.concat([variables(p, lignes, h).dropna(subset=["e_np_nb"]) for h in HORIZONS])
    y = p.ca_net.to_numpy()[x.index]
    y = np.maximum(y, 0) if reglage["objective"] == "tweedie" else y
    return lgb.LGBMRegressor(**COMMUN, **reglage).fit(x, y)


def entrainer_tous(p, taches):
    """Entraîne plusieurs modèles (lignes, réglage) en même temps, dans l'ordre donné."""
    with ThreadPoolExecutor(EN_PARALLELE) as pool:
        return list(pool.map(lambda t: entrainer(p, *t), taches))


def choisir_reglage(p, lignes):
    """Choix sur le second semestre 2016 (MAE à 1 semaine), avant de regarder 2017."""
    semaine = p.semaine.to_numpy()[lignes]
    avant, apres = lignes[semaine < DEBUT_VALIDATION], lignes[semaine >= DEBUT_VALIDATION]
    x, y = variables(p, apres, 1), p.ca_net.to_numpy()[apres]
    essais = []
    modeles = entrainer_tous(p, [(avant, {**o, "n_estimators": max(ARBRES)}) for o in MOYENNES.values()])
    for nom, m in zip(MOYENNES, modeles):
        for n in ARBRES:
            e = m.predict(x, num_iteration=n) - y
            essais.append({"objectif": nom, "n_estimators": n, "mae": np.abs(e).mean(), "biais": e.mean()})
    essais = pd.DataFrame(essais).sort_values("mae", ignore_index=True)
    m = essais.iloc[0]
    return {**MOYENNES[m.objectif], "n_estimators": int(m.n_estimators)}, essais


def comparer(erreurs, client, base=None, graine=0):
    """MAE, biais et écart de MAE avec la méthode `base` (défaut : la meilleure des deux règles).

    IC 95 % par tirage de clients entiers, car les semaines d'un même client sont liées.
    """
    base = base or min((REGLE_1, REGLE_2), key=lambda r: np.abs(erreurs[r]).mean())
    code, noms = pd.factorize(np.asarray(client))
    poids = np.random.default_rng(graine).multinomial(len(noms), np.full(len(noms), 1 / len(noms)), size=TIRAGES)
    n = np.bincount(code)

    def moyenne(v):
        s = np.bincount(code, weights=v)
        return v.mean(), *np.percentile(poids @ s / (poids @ n), [2.5, 97.5])

    lignes = []
    for nom, e in erreurs.items():
        valeurs = {"mae": np.abs(e), "ecart": np.abs(e) - np.abs(erreurs[base]), "biais": e}
        ligne = {"methode": nom}
        for k, v in valeurs.items():
            ligne.update(zip([k, f"{k}_bas", f"{k}_haut"], moyenne(v)))
        lignes.append({**ligne, "rmse": np.sqrt((e ** 2).mean()), "n_obs": len(e), "nb_clients": len(noms)})
    return pd.DataFrame(lignes).assign(reference_ecart=base)


def perimetres(t):
    return {"tous": np.ones(len(t), bool), f"sans {GRAND_CLIENT}": (t.CodeClient != GRAND_CLIENT).to_numpy()}


def lire_tabpfn(tabpfn, usage, lignes):
    """Prédictions TabPFN alignées sur `lignes`, ou None si elles manquent ou ne correspondent plus au panel."""
    if tabpfn is None:
        return None
    cles = CLE + ["semaine"] + (["id_episode"] if usage == "episode" else [])
    t = tabpfn.loc[tabpfn.usage == usage, cles + ["pred", "pred_mediane"]]
    r = lignes[cles].merge(t, on=cles, how="left", validate="1:1")
    if r.pred.isna().any():
        print(f"TabPFN ignoré ({usage}) : tabpfn_pred.parquet ne couvre pas le panel actuel, relancer src/tabpfn_reference.py")
        return None
    return r


def tester(p, modele, mediane, lignes_test, tabpfn=None):
    """Erreur = prédiction − réel, en MAD par client × marque × semaine, sur les mêmes lignes pour tous."""
    sorties = []
    for h in (1, 1 + APRES):
        x = variables(p, lignes_test, h).dropna(subset=["e_ca_1", "e_np_moy4"])
        t = p.iloc[x.index]
        y = t.ca_net.to_numpy()
        erreurs = {REGLE_1: x.e_ca_1.to_numpy() - y, REGLE_2: x.e_np_moy4.to_numpy() - y, MODELE: modele.predict(x) - y,
                   MEDIANE: mediane.predict(x) - y, ZERO: -y}
        tab = lire_tabpfn(tabpfn, "test", t) if h == 1 else None
        if tab is not None:
            erreurs = {**erreurs, TABPFN: tab.pred.to_numpy() - y, f"{TABPFN} médiane": tab.pred_mediane.to_numpy() - y}
        masques = {**perimetres(t), "DIRECT": (t.TYPE_CANAL == "DIRECT").to_numpy(),
                   "INDIRECT": (t.TYPE_CANAL == "INDIRECT").to_numpy(), "semaines avec achat": t.flag_achat.to_numpy()}
        for nom, m in masques.items():
            sorties.append(comparer({k: e[m] for k, e in erreurs.items()}, t.CodeClient[m])
                           .assign(perimetre=nom, horizon=h))
    return pd.concat(sorties, ignore_index=True)


def est_achat(p, lignes):
    return (p.flag_achat & (p.ca_net > 0)).to_numpy()[lignes]


def tester_placebo(p, modele, modele_achat, lignes_test, tabpfn=None):
    """Sur des achats SANS promo de 2017, une bonne référence doit trouver un gain nul. Écart de MAE : face à la moyenne des 4 derniers achats."""
    x = variables(p, lignes_test[est_achat(p, lignes_test)], 1).dropna(subset=["e_np_moy4", "e_achat_moy4"])
    t = p.iloc[x.index]
    y, sorties = t.ca_net.to_numpy(), []
    predictions = {MODELE: np.maximum(modele.predict(x), 0), REGLE_2: x.e_np_moy4.to_numpy(),
                   "LightGBM si achat": modele_achat.predict(x), REGLE_ACHAT: x.e_achat_moy4.to_numpy()}
    tab = lire_tabpfn(tabpfn, "placebo", t)
    if tab is not None:
        predictions = {**predictions, f"{TABPFN} si achat": tab.pred.to_numpy()}
    for nom, m in perimetres(t).items():
        r = comparer({k: (v - y)[m] for k, v in predictions.items()}, t.CodeClient[m], base=REGLE_ACHAT)
        sorties.append(r.assign(perimetre=nom, ca_moyen=y[m].mean(), faux_gain=-r.biais, faux_gain_bas=-r.biais_haut,
                                faux_gain_haut=-r.biais_bas))
    return pd.concat(sorties, ignore_index=True)


def semaines_episodes(p, episodes):
    """Une ligne par épisode × semaine, pendant et jusqu'à APRES semaines après. h part de la semaine avant l'épisode."""
    cles = CLE + ["semaine"]
    ep = episodes[["id_episode"] + CLE + ["semaine_debut", "semaine_fin", "nb_semaines"]]
    s = ep.loc[ep.index.repeat(ep.nb_semaines + APRES)]
    s = s.assign(h=s.groupby("id_episode").cumcount() + 1)
    s = s.assign(semaine=s.semaine_debut + pd.to_timedelta(7 * (s.h - 1), unit="D"),
                 phase=np.where(s.h <= s.nb_semaines, "pendant", "apres"))
    reel = p[cles + ["ca_net", "flag_promo", "flag_mois_incomplet"]].assign(pos=np.arange(len(p)))
    s = s.merge(reel, on=cles, how="inner", validate="m:1")  # rien après le dernier achat du client
    # Une semaine d'après peut suivre plusieurs épisodes : elle est comptée une fois, pour le plus récent.
    recent = s.semaine_fin.eq(s.groupby(cles).semaine_fin.transform("max"))
    compte = ~s.flag_mois_incomplet & ((s.phase == "pendant") | (~s.flag_promo & recent))
    return s.assign(compter=compte).sort_values(["id_episode", "semaine"], ignore_index=True)


def predire_episodes(p, episodes, lignes_train, reglage, modele, modele_achat):
    """2017 et après : modèle ≤ 2016. Avant : modèle entraîné sur d'autres clients, sinon il aurait déjà vu ces semaines."""
    s = semaines_episodes(p, episodes)
    x = variables(p, s.pos, s.h.to_numpy()).reset_index(drop=True)
    futur = p.annee_iso.to_numpy()[s.pos] > FIN_TRAIN
    achats = est_achat(p, lignes_train)
    bas = np.where(futur, modele.predict(x), np.nan)
    haut = np.where(futur, modele_achat.predict(x), np.nan)
    client_train, client_s = p.CodeClient.to_numpy()[lignes_train], s.CodeClient.to_numpy()
    plis = list(GroupKFold(5).split(lignes_train, groups=client_train))
    modeles = entrainer_tous(p, [(lignes_train[g][m], reglage) for g, _ in plis for m in (slice(None), achats[g])])
    for (_, sortie), m_bas, m_haut in zip(plis, modeles[::2], modeles[1::2]):
        vise = ~futur & np.isin(client_s, client_train[sortie])
        if vise.any():
            bas[vise], haut[vise] = m_bas.predict(x[vise]), m_haut.predict(x[vise])
    if np.isnan(bas).any() or np.isnan(haut).any():
        raise ValueError("Des semaines d'épisode n'ont pas de référence")
    bas = np.maximum(bas, 0)
    pendant = (s.phase == "pendant").to_numpy()
    return s.drop(columns=["pos", "nb_semaines"]).assign(
        pred_sans_promo=bas, pred_si_achat=np.where(pendant, np.maximum(haut, bas), bas),
        ref_moy4=x.e_np_moy4.to_numpy(), ref_sem_prec=x.e_ca_1.to_numpy(),
        nb_sem_historique=x.e_np_nb.fillna(0).astype(int),
        origine_pred=np.where(futur, "modele_2015_2016", "autres_clients"))


def decouper(p):
    """Positions des semaines sans promo : entraînement jusqu'à FIN_TRAIN, test sur ANNEE_TEST, mars 2018 exclu."""
    propre = ~p.flag_promo & ~p.flag_mois_incomplet
    train = np.flatnonzero(propre & (p.annee_iso <= FIN_TRAIN))
    test = np.flatnonzero(propre & (p.annee_iso == ANNEE_TEST))
    if p.semaine.to_numpy()[train].max() >= p.semaine.to_numpy()[test].min():
        raise ValueError("Des semaines d'entraînement chevauchent le test")
    return train, test


def ajouter_tabpfn(pred, tabpfn):
    """Colonne pred_si_achat_tabpfn : même construction que pred_si_achat. Rien ne change sans TabPFN."""
    pendant = pred.phase == "pendant"
    tab = lire_tabpfn(tabpfn, "episode", pred[pendant])
    if tab is None:
        return pred
    haut = pd.Series(tab.pred.to_numpy(), index=pred.index[pendant]).reindex(pred.index)
    return pred.assign(pred_si_achat_tabpfn=np.fmax(haut, pred.pred_sans_promo))


def analyser_baseline(panel, episodes, tabpfn=None):
    """Rend les tables test2, test2_detail, test2_placebo, test2_reglages et baseline_pred."""
    p = preparer(panel)
    train, test = decouper(p)
    reglage, essais = choisir_reglage(p, train)
    modele, modele_achat, mediane = entrainer_tous(p, [
        (train, reglage), (train[est_achat(p, train)], reglage),
        (train, {"objective": "l1", "n_estimators": reglage["n_estimators"]})])
    detail = tester(p, modele, mediane, test, tabpfn)
    principal = detail[(detail.perimetre == "tous") & (detail.horizon == 1) & detail.methode.isin(TYPES)]
    semaines = p.semaine.iloc[test]
    test2 = principal.assign(
        type=principal.methode.map(TYPES),
        periode_test=f"Semaines sans promo du {semaines.min():%d/%m/%Y} au {semaines.max() + pd.Timedelta(days=6):%d/%m/%Y}")
    colonnes = ["methode", "type", "mae", "mae_bas", "mae_haut", "ecart", "ecart_bas", "ecart_haut", "n_obs", "periode_test"]
    return {"test2": test2[colonnes].reset_index(drop=True), "test2_detail": detail,
            "test2_placebo": tester_placebo(p, modele, modele_achat, test, tabpfn), "test2_reglages": essais,
            "baseline_pred": ajouter_tabpfn(predire_episodes(p, episodes, train, reglage, modele, modele_achat), tabpfn)}


def executer(sortie: Path):
    """Lit panel et episodes dans `sortie`, y écrit toutes les tables du test 2 et la référence des épisodes."""
    sortie = Path(sortie)
    tabpfn = sortie / "tabpfn_pred.parquet"
    tables = analyser_baseline(pd.read_parquet(sortie / "panel.parquet"), pd.read_parquet(sortie / "episodes.parquet"),
                               pd.read_parquet(tabpfn) if tabpfn.exists() else None)
    for nom, table in tables.items():
        table.to_parquet(sortie / f"{nom}.parquet", index=False)
    print(tables["test2"].round(1).to_string(index=False))
    return tables


if __name__ == "__main__":
    executer(Path(__file__).resolve().parents[1] / "results")
