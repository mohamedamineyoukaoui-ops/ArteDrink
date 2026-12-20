"""Audit des données et du modèle : semaines mixtes, codes retrouvés, factures atypiques, mesures d'erreur du test 2.

python src/audit_donnees.py [--data data] [--results results]
Écrit audit_mixtes, audit_perimetre et audit_ml (Parquet). Ne change aucun résultat officiel.
"""
import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import baseline as bl
from audit_methode import Audit, resumer_tout
from clean import charger, nettoyer
from panel import construire_episodes, construire_panel

TOLERANCE_MAD = 1


def mixtes(panel):
    """Semaines en promo (hors mars 2018) qui mélangent plusieurs mécaniques, plusieurs codes ou des lignes sans promo."""
    p = panel[panel.flag_promo & ~panel.flag_mois_incomplet]
    cas = {"plusieurs mécaniques": p.nb_mecaniques > 1, "plusieurs codes": p.nb_codes > 1,
           "lignes avec et sans promo": (p.ca_net - p.ca_promo).abs() > TOLERANCE_MAD}
    t = [{"cas": n, "part_semaines": m.mean(), "part_ca": p.ca_net[m].sum() / p.ca_net.sum()} for n, m in cas.items()]
    return pd.DataFrame([*t, {"cas": "CA des lignes vraiment en promo", "part_semaines": np.nan, "part_ca": p.ca_promo.sum() / p.ca_net.sum()}])


def perimetres(lignes, tables):
    """Impact recalculé de bout en bout en changeant le traitement des factures atypiques et des codes retrouvés."""
    types = tables["invoice_head"].drop_duplicates("SINVOICE_CODE").set_index("SINVOICE_CODE").SINVOICETYPE_CODE.astype(str)
    t = lignes.NUMERO_FACTURE.map(types)
    avoir, inconnu, retrouve = t.str.startswith("40"), ~t.str.match("10|40"), lignes.origine_promo == "promo_details"
    inverse = lignes.assign(**{c: lignes[c].where(~avoir, -lignes[c]) for c in ("CA_NET", "QTE_PACK")})
    cas = {"Données officielles": lignes, "Sans les factures de type 40": lignes[~avoir], "Type 40 comptés en négatif": inverse,
           "Sans les factures sans type": lignes[~inconnu], "Sans les lignes au code retrouvé": lignes[~retrouve]}
    sortie = []
    for nom, v in cas.items():
        panel = construire_panel(v, tables["calendar_events"])
        episodes = construire_episodes(panel)
        sortie += [{**r, "ca_net": v.CA_NET.sum()} for r in resumer_tout(episodes, Audit(panel, episodes).mesurer(), nom, "données")]
    return pd.DataFrame(sortie)


def erreurs(panel, tabpfn):
    """Test 2 détaillé, mêmes 16 812 semaines pour tous : semaines avec et sans achat, biais, RMSE, WAPE, erreur sur le CA total."""
    p = bl.preparer(panel)
    train, test = bl.decouper(p)
    reglage, _ = bl.choisir_reglage(p, train)
    modele, achat = bl.entrainer_tous(p, [(train, reglage), (train[bl.est_achat(p, train)], reglage)])
    x = pd.concat([bl.variables(p, train, h).dropna(subset=["e_np_nb"]) for h in bl.HORIZONS])
    proba = lgb.LGBMClassifier(**bl.COMMUN, n_estimators=reglage["n_estimators"]).fit(x, (p.ca_net > 0).to_numpy()[x.index])
    x = bl.variables(p, test, 1).dropna(subset=["e_ca_1", "e_np_moy4"])
    t = p.iloc[x.index]
    y = t.ca_net.to_numpy()
    pred = {bl.ZERO: np.zeros(len(y)), bl.REGLE_2: x.e_np_moy4.to_numpy(), bl.REGLE_1: x.e_ca_1.to_numpy(), bl.MODELE: modele.predict(x),
            "Deux étapes (achat × montant)": proba.predict_proba(x)[:, 1] * achat.predict(x)}
    tab = bl.lire_tabpfn(tabpfn, "test", t)
    if tab is not None:
        pred[bl.TABPFN] = tab.pred.to_numpy()
    sans = (t.CodeClient != bl.GRAND_CLIENT).to_numpy()
    masques = {"tous": sans | True, f"sans {bl.GRAND_CLIENT}": sans, **{c: (t.TYPE_CANAL == c).to_numpy() for c in ("DIRECT", "INDIRECT")},
               **{m: (t.BRAND == m).to_numpy() for m in sorted(t.BRAND.unique())}}
    lignes = []
    for nom, m in masques.items():
        for methode, v in pred.items():
            e, a = (v - y)[m], (y > 0)[m]
            lignes.append({"perimetre": nom, "methode": methode, "mae": np.abs(e).mean(), "mae_avec_achat": np.abs(e[a]).mean(),
                           "mae_sans_achat": np.abs(e[~a]).mean(), "biais": e.mean(), "rmse": np.sqrt((e ** 2).mean()),
                           "wape": np.abs(e).sum() / y[m].sum(), "erreur_ca_total": v[m].sum() / y[m].sum() - 1,
                           "faux_gain_sur_achats": -e[a].mean(), "n": int(m.sum())})
    return pd.DataFrame(lignes)


def executer(sortie, data):
    sortie = Path(sortie)
    tables = charger(data)
    panel, tabpfn = pd.read_parquet(sortie / "panel.parquet"), sortie / "tabpfn_pred.parquet"
    r = {"audit_mixtes": mixtes(panel), "audit_perimetre": perimetres(nettoyer(tables)[0], tables),
         "audit_ml": erreurs(panel, pd.read_parquet(tabpfn) if tabpfn.exists() else None)}
    for nom, t in r.items():
        t.to_parquet(sortie / f"{nom}.parquet", index=False)
    return r


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    racine = Path(__file__).resolve().parents[1]
    args = argparse.ArgumentParser()
    args.add_argument("--data", type=Path, default=racine / "data")
    args.add_argument("--results", type=Path, default=racine / "results")
    o = args.parse_args()
    for t in executer(o.results, o.data).values():
        print(t.round(3).to_string())
