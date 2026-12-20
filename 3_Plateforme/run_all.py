"""Chaîne de calcul complète : python run_all.py --data data/"""
import argparse
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "src"))

from clean import ECART_MAX_MAD, charger, nettoyer  # noqa: E402
from panel import construire_episodes, construire_panel  # noqa: E402


def tableau_controle(lignes, panel, ep):
    achats = panel[panel.flag_achat]
    valeurs = {
        "Lignes de ventes": len(lignes), "Lignes du panel (semaines sans achat incluses)": len(panel),
        "Semaines-client-marque avec achat": len(achats), "Clients": panel.CodeClient.nunique(),
        "Marques": panel.BRAND.nunique(), "Couples client × marque": panel.groupby(["CodeClient", "BRAND"]).ngroups,
        "Semaines ISO": panel.semaine.nunique(), "CA_NET lignes (MAD)": round(lignes.CA_NET.sum(), 2),
        "CA_NET panel (MAD)": round(panel.ca_net.sum(), 2),
        "Lignes de retour": int((lignes.QTE_PACK < 0).sum()),
        "CA_NET des retours (MAD)": round(lignes.loc[lignes.QTE_PACK < 0, "CA_NET"].sum(), 2),
        "Lignes promo avec code dans sales_rows": int((lignes.origine_promo == "sales_rows").sum()),
        "Lignes promo retrouvées via promo_details": int((lignes.origine_promo == "promo_details").sum()),
        "Lignes avec remise ou gratuit, code introuvable": int((lignes.origine_promo == "sans_code").sum()),
        "% semaines en promo (sur semaines avec achat)": round(100 * achats.flag_promo.mean(), 1),
        "% semaines en promo (codes sales_rows seuls)": round(100 * achats.flag_promo_officielle.mean(), 1),
        "% semaines en promo (sur tout le panel)": round(100 * panel.flag_promo.mean(), 1),
        "Lignes du panel touchant mars 2018": int(panel.flag_mois_incomplet.sum()),
        "Épisodes": len(ep), "Épisodes d'une seule semaine": int((ep.nb_semaines == 1).sum()),
        "Épisodes FREEGOODS": int((ep.mecanique == "FREEGOODS").sum()),
        "Épisodes DISCOUNT": int((ep.mecanique == "DISCOUNT").sum()),
    }
    for n in (4, 8):
        valeurs[f"Épisodes, après {n} sem. complet"] = int(ep[f"apres_{n}_complete"].sum())
        valeurs[f"Épisodes, après {n} sem. complet et sans autre promo"] = int(ep[f"apres_{n}_propre"].sum())
    return pd.DataFrame({"controle": valeurs.keys(), "valeur": [f"{x:.2f}" if isinstance(x, float) else str(x) for x in valeurs.values()]})


SCRIPTS = [["segments_clients.py"], ["stabilite.py", "--complement"],  # entrée : impacts ; sortie lue par kpi
           ["audit_methode.py"], ["audit_donnees.py", "--data", "{data}"],  # sensibilité aux hypothèses
           ["postes_fragiles.py"],  # creux et autres marques : versions complétées et pire cas
           ["recommandation.py"]]  # entrées : stabilite et audit_segments ; sortie lue par kpi
ETAPES = ["baseline", "impact", "valeur_promo", "groupes_promo"]  # chaque module expose executer(sortie), qui lit et écrit dans results/


def enchainer(sortie, etapes):
    """Exécute les étapes dans l'ordre et signale celles qui manquent."""
    for nom in etapes:
        if not (RACINE / "src" / f"{nom}.py").exists():
            print(f"ÉTAPE ABSENTE : src/{nom}.py")
            continue
        module = importlib.import_module(nom)
        if not hasattr(module, "executer"):
            print(f"ÉTAPE SAUTÉE : src/{nom}.py n'a pas de fonction executer(sortie)")
            continue
        module.executer(sortie)
        print(f"Étape terminée : {nom}")


def lancer_scripts(sortie, data):
    """Exécute les analyses complémentaires. Une erreur arrête la chaîne."""
    for script, *options in SCRIPTS:
        subprocess.run([sys.executable, str(RACINE / "src" / script), "--results", str(sortie), *(o.format(data=data) for o in options)],
                       check=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        print(f"Étape terminée : {script}")


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--data", default="data/")
    args.add_argument("--results", default=str(RACINE / "results"))
    opts = args.parse_args()
    sortie = Path(opts.results)
    sortie.mkdir(parents=True, exist_ok=True)

    tables = charger(opts.data)
    lignes, jointures = nettoyer(tables)
    panel = construire_panel(lignes, tables["calendar_events"])
    if abs(panel.ca_net.sum() - lignes.CA_NET.sum()) > ECART_MAX_MAD:
        raise ValueError("Le panel ne retrouve pas le CA_NET des lignes")
    episodes = construire_episodes(panel)
    controle = tableau_controle(lignes, panel, episodes)

    panel.to_parquet(sortie / "panel.parquet", index=False)
    episodes.to_parquet(sortie / "episodes.parquet", index=False)
    jointures.to_parquet(sortie / "controle_jointures.parquet", index=False)
    controle.to_parquet(sortie / "controle.parquet", index=False)
    print(controle.to_string(index=False))
    enchainer(sortie, ETAPES)
    lancer_scripts(sortie, opts.data.rstrip("/"))
    enchainer(sortie, ["kpi"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
