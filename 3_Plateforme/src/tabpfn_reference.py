"""Prédictions TabPFN v2 pour le test 2 et pour la référence « si achat ». Facultatif, à lancer dans son propre environnement.

Usage : python src/tabpfn_reference.py --modele modeles/tabpfn-v2-regressor.ckpt
Écrit results/tabpfn_pred.parquet, que src/baseline.py ajoute au test 2 s'il existe.
Tout est local : télémétrie coupée, et toute connexion réseau est refusée pendant le calcul.
Modèle : TabPFN v2, Prior Labs (Prior Labs License : Apache 2.0 avec obligation d'attribution).
"""
import argparse
import os
import socket
import sys
import time
from pathlib import Path

os.environ.update(TABPFN_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from baseline import CLE, FIN_TRAIN, HORIZONS, decouper, est_achat, preparer, semaines_episodes, variables  # noqa: E402

TAILLE_MAX = 10_000  # limite conseillée pour TabPFN v2
LOT = 20_000  # tout en une fois : chaque lot relit tout l'entraînement
PASSES = 4  # 8 par défaut dans TabPFN ; réduit pour tenir sur une GTX 1660 Ti
GRAINE = 0


def couper_reseau():
    """Les données ne doivent pas sortir du PC : toute connexion lève une erreur."""
    def refuser(*_, **__):
        raise ConnectionError("Réseau coupé pendant le calcul TabPFN")
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = refuser


def numerique(x):
    return x.assign(marque=x.marque.cat.codes).to_numpy(dtype=float)


def ajuster(p, lignes, h, modele, appareil):
    """Entraîne sur au plus TAILLE_MAX lignes tirées au hasard, toutes sans promo."""
    from tabpfn import TabPFNRegressor
    if p.flag_promo.to_numpy()[lignes].any():
        raise ValueError("Une semaine en promo est dans l'entraînement")
    x = variables(p, lignes, h).dropna(subset=["e_np_nb"])
    disponibles = len(x)
    if disponibles > TAILLE_MAX:
        x = x.sample(TAILLE_MAX, random_state=GRAINE)
    m = TabPFNRegressor(model_path=str(modele), device=appareil, n_estimators=PASSES, random_state=GRAINE,
                        categorical_features_indices=[x.columns.get_loc("marque")])
    print(f"Entraînement : {len(x)} lignes sur {disponibles} disponibles", flush=True)
    return m.fit(numerique(x), p.ca_net.to_numpy()[x.index])


def predire(m, x):
    """Moyenne et médiane de la distribution prédite."""
    debut, sorties = time.time(), []
    for i in range(0, len(x), LOT):
        r = m.predict(numerique(x.iloc[i:i + LOT]), output_type="main")
        sorties.append(np.c_[r["mean"], r["median"]])
        print(f"  {min(i + LOT, len(x))}/{len(x)} en {time.time() - debut:.0f} s", flush=True)
    return np.concatenate(sorties)


def table(p, pos, pred, usage, id_episode=-1):
    return p.iloc[pos][CLE + ["semaine"]].reset_index(drop=True).assign(
        usage=usage, id_episode=id_episode, pred=pred[:, 0], pred_mediane=pred[:, 1])


def calculer(panel, episodes, modele, appareil):
    p = preparer(panel)
    train, test = decouper(p)
    x = variables(p, test, 1).dropna(subset=["e_ca_1", "e_np_moy4"])
    sorties = [table(p, x.index, predire(ajuster(p, train, 1, modele, appareil), x), "test")]

    # Référence « si achat » : mêmes cibles que LightGBM, un horizon tiré au hasard par ligne pour rester sous la limite.
    achats = train[est_achat(p, train)]
    h = np.random.default_rng(GRAINE).integers(min(HORIZONS), max(HORIZONS) + 1, size=len(achats))
    futur = ajuster(p, achats, h, modele, appareil)
    x = variables(p, test[est_achat(p, test)], 1).dropna(subset=["e_np_moy4", "e_achat_moy4"])
    sorties.append(table(p, x.index, predire(futur, x), "placebo"))

    s = semaines_episodes(p, episodes)
    s = s[s.phase == "pendant"].reset_index(drop=True)
    x = variables(p, s.pos, s.h.to_numpy()).reset_index(drop=True)
    apres_train = p.annee_iso.to_numpy()[s.pos] > FIN_TRAIN
    pred = np.full((len(s), 2), np.nan)
    pred[apres_train] = predire(futur, x[apres_train])
    clients, client_s = p.CodeClient.to_numpy()[train], s.CodeClient.to_numpy()
    for _, sortie in GroupKFold(5).split(train, groups=clients):  # mêmes plis que src/baseline.py
        exclus = np.unique(clients[sortie])
        garde = ~np.isin(p.CodeClient.to_numpy()[achats], exclus)
        vise = ~apres_train & np.isin(client_s, exclus)
        if vise.any():
            pred[vise] = predire(ajuster(p, achats[garde], h[garde], modele, appareil), x[vise])
    sorties.append(table(p, s.pos, pred, "episode", s.id_episode.to_numpy()))
    return pd.concat(sorties, ignore_index=True)


def main():
    racine = Path(__file__).resolve().parents[1]
    args = argparse.ArgumentParser()
    args.add_argument("--modele", type=Path, default=racine / "modeles" / "tabpfn-v2-regressor.ckpt")
    args.add_argument("--results", type=Path, default=racine / "results")
    args.add_argument("--appareil", default="cuda")
    opts = args.parse_args()
    if not opts.modele.exists():
        raise FileNotFoundError(f"Poids absents : {opts.modele}")
    couper_reseau()
    r = calculer(pd.read_parquet(opts.results / "panel.parquet"), pd.read_parquet(opts.results / "episodes.parquet"),
                 opts.modele.resolve(), opts.appareil)
    if r[["pred", "pred_mediane"]].isna().any(axis=None):
        raise ValueError("Des prédictions TabPFN manquent")
    r.to_parquet(opts.results / "tabpfn_pred.parquet", index=False)
    print(r.groupby("usage").pred.agg(["size", "mean"]).round(1).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
