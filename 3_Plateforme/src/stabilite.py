"""Stabilité des décisions selon la référence : python src/stabilite.py

Les chemins sont relatifs à la racine du projet, sauf option --results.
Par défaut, les impacts viennent de la table impact_controle. L'option
--complement ajoute les références de la table impact_episodes.
Les couples absents ou sans impact calculable sont signalés par des valeurs
manquantes et sont exclus de la comparaison des décisions.
"""
from __future__ import annotations

import argparse
from html import escape
from itertools import product
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd

from decision import CLIENTS_MIN


REFERENCES = {
    "semaine_moyenne": "Sem. moy.",
    "saison": "Saison",
    "commande": "Commande",
    "modele": "Modèle",
    "modele_achat": "Mod. achat",
}
COUPLES = list(product(REFERENCES, (4, 8)))
CLIENT = "CUST000059"
VERSIONS = (f"avec_{CLIENT}", f"sans_{CLIENT}")
SEGMENT = ["TYPE_CANAL", "BRAND", "mecanique"]
CLE = ["id_episode", "reference", "fenetre_apres"]
SEUIL = 30
TIRAGES = 2_000
GRAINE = 42
COLONNES = [
    "version", *SEGMENT, "reference", "fenetre_apres", "n_episodes",
    "n_calculables", "n_clients", "impact_mad", "ic95_bas", "ic95_haut",
    "decision", "stabilite",
]


def normaliser(nom: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", nom.lower()) if c.isalnum())


def dimensions(episodes: pd.DataFrame, client=None, mecanique=None) -> pd.DataFrame:
    """Résout les noms sans sélectionner arbitrairement deux colonnes concurrentes."""
    alias = {
        "id_episode": (),
        "TYPE_CANAL": ("canal", "channel", "channel_type"),
        "BRAND": ("marque", "brand_name"),
        "mecanique": ("mechanic", "mechanism", "promo_type", "type_promo",
                      "mecanique_promo", "promo_mechanic", "meca", "promotion_type"),
        "id_client": ("client", "customer", "customer_id", "id_customer", "cust_id",
                      "code_client", "client_id", "customer_code", "cust_code", "cust"),
    }
    options = {"id_client": client, "mecanique": mecanique}
    noms = {}
    print("Colonnes episodes.parquet :", list(episodes.columns))
    for cible, autres in alias.items():
        choix = options.get(cible)
        if choix is not None or cible in episodes:
            candidats = [choix or cible] if (choix or cible) in episodes else []
        else:
            acceptes = {normaliser(c) for c in (cible, *autres)}
            candidats = [c for c in episodes if normaliser(c) in acceptes]
        if len(candidats) != 1:
            raise ValueError(f"Colonne {cible} absente ou ambiguë ({candidats}). "
                             "Vérifier les colonnes ou préciser --client et --mecanique.")
        noms[candidats[0]] = cible
    print("Correspondance :", noms)
    dim = episodes[list(noms)].rename(columns=noms).copy()
    if dim.id_episode.isna().any() or dim.id_episode.duplicated().any():
        raise ValueError("episodes.parquet doit contenir un seul enregistrement par id_episode non nul.")
    for col in [*SEGMENT, "id_client"]:
        dim[col] = dim[col].astype("string").str.strip()
    dim["id_client"] = dim.id_client.str.upper()
    dim["mecanique"] = (dim.mecanique.str.upper()
                        .str.replace(r"[%\s_-]+", "", regex=True))
    return dim


def joindre(impacts: pd.DataFrame, dim: pd.DataFrame) -> pd.DataFrame:
    champs = [*CLE, "impact_mad"]
    if not set(champs).issubset(impacts.columns):
        raise ValueError(f"Colonnes impact_controle.parquet : {list(impacts.columns)}. "
                         f"Champs attendus : {champs}")
    df = impacts[champs].copy()
    df["fenetre_apres"] = pd.to_numeric(df.fenetre_apres, errors="raise")
    df["impact_mad"] = pd.to_numeric(df.impact_mad, errors="raise").astype(float)
    if df[CLE].isna().any().any() or df.duplicated(CLE).any():
        raise ValueError(f"Clé incomplète ou doublon dans impact_controle.parquet : {CLE}")
    if not df.reference.isin(REFERENCES).all() or not df.fenetre_apres.isin([4, 8]).all():
        raise ValueError("Référence ou fenêtre hors des dix combinaisons attendues.")
    if np.isinf(df.impact_mad).any():
        raise ValueError("Impact infini. Utiliser NaN pour les impacts non calculables.")
    df = df.merge(dim, on="id_episode", how="left", validate="many_to_one", indicator=True)
    orphelins = df.loc[df["_merge"] != "both", "id_episode"].unique()
    if len(orphelins):
        raise ValueError(f"{len(orphelins)} épisodes sans correspondance, dont {orphelins[:5]}.")
    for col in [*SEGMENT, "id_client"]:
        if df[col].fillna("").eq("").any():
            raise ValueError(f"{col} manquant sur au moins un épisode analysé.")
    autres = ~df.mecanique.isin(["DISCOUNT", "FREEGOODS"])
    if autres.any():
        raise ValueError(f"Mécaniques inattendues : {df.loc[autres, 'mecanique'].unique()}. "
                         "Vérifier --mecanique.")
    if not df.id_client.eq(CLIENT).any():
        print(f"Attention, {CLIENT} absent des impacts. Les deux versions seront identiques.")
    return df.drop(columns="_merge")


def bootstrap(totaux: np.ndarray) -> tuple[float, float]:
    """Chaque tirage rééchantillonne autant de clients que de clients observés."""
    # Même suite d'indices pour les cellules de même taille, clients triés par ID.
    rng = np.random.default_rng(GRAINE)
    simulations = rng.choice(totaux, size=(TIRAGES, len(totaux)), replace=True).sum(axis=1)
    bas, haut = np.quantile(simulations, [0.025, 0.975])
    return float(bas), float(haut)


def calculer(df: pd.DataFrame) -> pd.DataFrame:
    lignes = []
    for version in VERSIONS:
        base = df if version == VERSIONS[0] else df.loc[df.id_client != CLIENT]
        for segment, bloc in base.groupby(SEGMENT, sort=True, observed=True):
            # Le seuil porte sur les épisodes distincts, pas les 10 lignes par épisode.
            n = bloc.id_episode.nunique()
            if n < SEUIL:
                continue
            cellules = []
            groupes = bloc.dropna(subset=["impact_mad"]).groupby(
                ["reference", "fenetre_apres"], observed=True
            )
            for ref, fenetre in COUPLES:
                total = bas = haut = np.nan
                n_obs = n_clients = 0
                if (ref, fenetre) in groupes.indices:
                    g = groupes.get_group((ref, fenetre))
                    n_obs = len(g)
                    # Le tirage d'un client emporte tous ses épisodes calculables.
                    clients = g.groupby("id_client", sort=True, observed=True).impact_mad.sum()
                    n_clients = len(clients)
                    total = clients.sum()
                    bas, haut = bootstrap(clients.to_numpy(dtype=float))
                decision = None
                if n_clients >= CLIENTS_MIN:  # même règle que decision.py : sous 5 clients, pas de décision
                    decision = "PROLONGER" if bas > 0 else "ARRÊTER" if haut < 0 else "MODIFIER"
                cellules.append([version, *segment, ref, fenetre, n, n_obs, n_clients,
                                 total, bas, haut, decision])
            decisions = {c[-1] for c in cellules if c[-1] is not None}
            # Sans décision sous la référence la plus stricte, l'accord des autres ne prouve rien.
            stricte = any(c[4:6] == ["commande", 4] and c[-1] is not None for c in cellules)
            statut = "Non concluant" if not stricte else "Robuste" if len(decisions) == 1 else "Fragile"
            lignes.extend([*c, statut] for c in cellules)
    return pd.DataFrame(lignes, columns=COLONNES)


def figure(tableau: pd.DataFrame, version: str):
    import plotly.graph_objects as go

    couleurs = ["#ffada8", "#ffd190", "#84dfb5", "#e8edf2", "#bbd5ee", "#e1cef1", "#e8e8e8"]
    codes = {"ARRÊTER": 0, "MODIFIER": 1, "PROLONGER": 2, "Robuste": 4, "Fragile": 5, "Non concluant": 6}
    echelle = [[(i + bord) / len(couleurs), couleur]
               for i, couleur in enumerate(couleurs) for bord in (0, 1)]
    x = [f"{REFERENCES[r]}<br>{f} sem." for r, f in COUPLES] + ["<b>Stabilité</b>"]
    y, z, textes, infos = [], [], [], []
    sous_table = tableau[tableau.version == version]
    for segment, bloc in sous_table.groupby(SEGMENT, sort=True, observed=True):
        nom = " · ".join(escape(str(v)) for v in segment)
        y.append(nom)
        valeurs, labels, survol = [], [], []
        statut = bloc.stabilite.iloc[0]
        for c in bloc.itertuples(index=False):
            entete = f"<b>{nom}</b><br>{c.reference} · {c.fenetre_apres} semaines"
            if not c.n_calculables:
                valeurs.append(3)
                labels.append("—")
                survol.append(entete + "<br>Aucun impact calculable")
                continue
            valeurs.append(codes.get(c.decision, 3))
            labels.append(c.decision or "Insuffisant")
            survol.append(
                f"{entete}<br><b>{c.decision or 'Moins de 5 clients'}</b><br>Impact net {c.impact_mad:,.0f} MAD"
                f"<br>IC 95 % [{c.ic95_bas:,.0f} / {c.ic95_haut:,.0f}] MAD"
                f"<br>{c.n_calculables} sur {c.n_episodes} épisodes · {c.n_clients} client(s)"
                + ("<br>Un seul client, intervalle dégénéré" if c.n_clients == 1 else "")
            )
        z.append(valeurs + [codes[statut]])
        textes.append(labels + [statut])
        infos.append(survol + [f"<b>{nom}</b><br>{statut} · {bloc.decision.count()} décisions sur 10"])

    fig = go.Figure()
    if y:
        fig.add_trace(go.Heatmap(
            x=x, y=y, z=z, zmin=-0.5, zmax=6.5, colorscale=echelle, showscale=False,
            text=textes, texttemplate="%{text}", textfont=dict(size=11, color="#13283c"),
            customdata=infos, hovertemplate="%{customdata}<extra></extra>", xgap=3, ygap=3,
        ))
    else:
        fig.add_annotation(text="Aucun segment de 30 épisodes ou plus.", showarrow=False)
    fig.update_layout(
        template="plotly_white", font=dict(family="Arial", size=12, color="#19364a"),
        height=max(180, 90 + 34 * len(y)), margin=dict(l=10, r=10, t=55, b=15),
        xaxis=dict(side="top", fixedrange=True, tickangle=0, visible=bool(y)),
        yaxis=dict(autorange="reversed", automargin=True, fixedrange=True, visible=bool(y)),
        hoverlabel=dict(bgcolor="white", align="left"),
    )
    return fig


def ecrire_html(tableau: pd.DataFrame, chemin: Path) -> None:
    parties = ["""<!doctype html><html lang="fr"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>ArteDrink | Stabilité des décisions</title>
    <style>
    body{font:15px/1.5 Arial,sans-serif;color:#163348;margin:32px auto;padding:0 3%;max-width:1680px}
    h1,h2{line-height:1.2;margin-bottom:8px}h2{font-size:21px;margin-top:32px}
    p{margin:6px 0;color:#475e70}section{overflow:auto}article{min-width:1390px}
    header{border-bottom:2px solid #d0e2ec;padding-bottom:18px}
    </style><body><header><h1>ArteDrink · Stabilité des décisions</h1>
    <p>Chaque ligne regroupe au moins 30 épisodes distincts par canal, marque et mécanique.
    Survolez une case pour voir l’impact en MAD et son IC à 95 % (2 000 tirages de clients).</p>
    <p><b>Robuste</b> indique que toutes les décisions disponibles concordent.
    <b>Non concluant</b> : moins de 5 clients mesurés avec la référence commande.
    Les cases grises sont absentes, non calculables ou sous 5 clients et ne participent pas au verdict.</p></header>"""]
    for i, version in enumerate(VERSIONS):
        titre = "Tous les clients" if i == 0 else f"Sans {CLIENT}"
        blocs = tableau.loc[tableau.version == version].drop_duplicates(SEGMENT)
        nb = int(blocs.stabilite.eq("Robuste").sum())
        disponibles = tableau.loc[(tableau.version == version) & tableau.decision.notna()]
        couples = disponibles.drop_duplicates(["reference", "fenetre_apres"])
        parties.append(f"<h2>{titre}</h2><p>{nb} segments robustes sur {len(blocs)}"
                       f" · {len(couples)} couples disponibles sur {len(COUPLES)}</p><section><article>")
        parties.append(figure(tableau, version).to_html(
            full_html=False, include_plotlyjs=(i == 0), config={"displayModeBar": False},
        ))
        parties.append("</article></section>")
    chemin.write_text("\n".join(parties) + "</body></html>", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--client", help="Colonne client dans episodes.parquet")
    parser.add_argument("--mecanique", help="Colonne de mécanique dans episodes.parquet")
    parser.add_argument("--complement", action="store_true",
                        help="Ajouter les références saison et semaine_moyenne depuis impact_episodes.parquet")
    args = parser.parse_args()
    dossier = args.results
    dim = dimensions(pd.read_parquet(dossier / "episodes.parquet"), args.client, args.mecanique)
    impacts = pd.read_parquet(dossier / "impact_controle.parquet")
    if args.complement:
        autres = pd.read_parquet(dossier / "impact_episodes.parquet")
        manquantes = {"saison", "semaine_moyenne"} - set(impacts.reference)
        impacts = pd.concat([impacts, autres[autres.reference.isin(manquantes)]], ignore_index=True)
    df = joindre(impacts, dim)
    absents = set(COUPLES) - set(zip(df.reference, df.fenetre_apres))
    if absents:
        print("Couples absents, exclus du verdict :", sorted(absents))
    tableau = calculer(df)
    ecrire_html(tableau, dossier / "stabilite.html")
    tableau.to_parquet(dossier / "stabilite.parquet", index=False)
    print(tableau.drop_duplicates(["version", *SEGMENT]).groupby(["version", "stabilite"]).size())


if __name__ == "__main__":
    main()
