"""Enregistre les modèles LightGBM de la plateforme dans modeles/, au format texte de LightGBM.

Usage : python src/exporter_modeles.py, après run_all.py. Mêmes données et mêmes réglages que baseline.py et valeur_promo.py.
Relecture : lightgbm.Booster(model_file="modeles/lightgbm_reference.txt")
"""
import argparse
from pathlib import Path

import pandas as pd

import baseline
import valeur_promo


def modeles_reference(panel):
    """Ventes attendues sans promo : moyenne, moyenne si achat, médiane."""
    p = baseline.preparer(panel)
    train, _ = baseline.decouper(p)
    reglage, _ = baseline.choisir_reglage(p, train)
    noms = ["lightgbm_reference", "lightgbm_reference_si_achat", "lightgbm_reference_mediane"]
    return dict(zip(noms, baseline.entrainer_tous(p, [
        (train, reglage), (train[baseline.est_achat(p, train)], reglage),
        (train, {"objective": "l1", "n_estimators": reglage["n_estimators"]})])))


def modeles_classement(panel, episodes):
    """Valeur attendue d'une promo avant son lancement : moyenne et médiane."""
    x, train, _, _ = valeur_promo.jeux(panel, episodes)
    modeles = {}
    for nom, objectif in (("lightgbm_valeur_promo_moyenne", "l2"), ("lightgbm_valeur_promo_mediane", "l1")):
        arbres, _ = valeur_promo.choisir_arbres(panel, episodes, x, objectif)
        modeles[nom] = valeur_promo.entrainer(x.loc[train.index], train.y, objectif, arbres)
    return modeles


def main():
    racine = Path(__file__).resolve().parents[1]
    args = argparse.ArgumentParser()
    args.add_argument("--results", type=Path, default=racine / "results")
    args.add_argument("--sortie", type=Path, default=racine / "modeles")
    opts = args.parse_args()
    panel, episodes = (pd.read_parquet(opts.results / f"{n}.parquet") for n in ("panel", "episodes"))
    opts.sortie.mkdir(parents=True, exist_ok=True)
    for nom, modele in {**modeles_reference(panel), **modeles_classement(panel, episodes)}.items():
        (opts.sortie / f"{nom}.txt").write_bytes(modele.booster_.model_to_string().encode("utf-8"))
        print(f"{nom}.txt : {modele.booster_.num_trees()} arbres")


if __name__ == "__main__":
    main()
