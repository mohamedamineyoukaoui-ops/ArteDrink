"""Segmentation descriptive des clients. Les écarts mesurés sont des associations.

Depuis la racine du projet : python src/segments_clients.py
Les parts sont des ratios [0, 1].
Le Parquet contient la synthèse par groupe, le HTML aussi le détail client.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from decision import CLIENTS_MIN, INSUFFISANT


LIMITE = pd.Timestamp("2018-03-01")
EXCLU = "CUST000059"
VERSIONS = ("tous", f"sans_{EXCLU}")
GROUPES = ("dépendants", "opportunistes", "réguliers sans promo", "occasionnels")
TIRAGES = 2_000
GRAINE = 42
NOTE = "association, pas cause"


def hors_mars(semaines: pd.Series) -> pd.Series:
    """Le lundi 26 février ouvre une semaine qui contient quatre jours de mars."""
    dates = pd.to_datetime(semaines, errors="raise")
    if dates.isna().any():
        raise ValueError("Date de semaine manquante.")
    return dates.dt.to_period("W-SUN").dt.end_time < LIMITE


def classer(t: pd.DataFrame) -> np.ndarray:
    # Seuils de segmentation (sensibilité étudiée dans audit_methode.py).
    # Priorité à la part en promo, puis à la cadence. Un achat une semaine sur
    # deux marque le passage aux achats fréquents. CV <= 1 signifie que
    # l'écart type ne dépasse pas le panier hebdomadaire moyen.
    return np.select(
        [t.part_ca_promo >= 0.80,
         t.frequence_achat < 0.50,
         (t.part_ca_promo < 0.50) & (t.cv_achat <= 1)],
        [GROUPES[0], GROUPES[3], GROUPES[2]],
        default=GROUPES[1],
    )


def profiler(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.loc[hors_mars(panel.semaine)].copy()
    cle = ["CodeClient", "BRAND", "semaine"]
    if p.empty or p[cle].isna().any().any() or p.duplicated(cle).any():
        raise ValueError("Panel vide, clé client-marque-semaine manquante ou dupliquée.")
    if p.groupby("CodeClient").TYPE_CANAL.nunique().ne(1).any():
        raise ValueError("Canal absent ou multiple pour un même client.")
    if not p.flag_promo.isin([0, 1]).all():
        raise ValueError("flag_promo doit être booléen ou codé 0/1.")
    # Une marque-semaine peut mélanger des lignes remisées et à plein tarif.
    if "ca_promo" not in p:
        p["ca_promo"] = p.ca_net.where(p.flag_promo.eq(1), 0.0)
    montants = ["ca_net", "ca_promo"]
    if not np.isfinite(p[montants].to_numpy(dtype=float)).all():
        raise ValueError("Montant de vente non renseigné ou infini.")
    # Une seule observation par semaine et par client, toutes marques réunies.
    s = p.groupby(["CodeClient", "semaine"], observed=True)[montants].sum().reset_index()
    s["achat"] = s.ca_net.where(s.ca_net > 0)
    t = s.groupby("CodeClient", observed=True).agg(
        ca_net=("ca_net", "sum"), ca_promo=("ca_promo", "sum"),
        nb_semaines=("semaine", "size"), nb_achats=("achat", "count"),
        moyenne=("achat", "mean"), ecart_type=("achat", "std"),
    )
    t["TYPE_CANAL"] = p.groupby("CodeClient", observed=True).TYPE_CANAL.first()
    t["part_ca_promo"] = t.ca_promo / t.ca_net.where(t.ca_net > 0)
    t["frequence_achat"] = t.nb_achats / t.nb_semaines
    t["cv_achat"] = t.ecart_type / t.moyenne
    if t.part_ca_promo.isna().any():
        raise ValueError(f"Part indéfinie, CA net non positif : {list(t.index[t.ca_net <= 0])}")
    t["groupe"] = classer(t)
    return t.drop(columns=["moyenne", "ecart_type"])


def impacts_clients(impacts: pd.DataFrame, episodes: pd.DataFrame) -> pd.DataFrame:
    selection = impacts.reference.eq("commande") & impacts.fenetre_apres.eq(4)
    x = impacts.loc[selection, ["id_episode", "impact_mad"]].copy()
    if x.empty or x.id_episode.isna().any() or episodes.id_episode.isna().any():
        raise ValueError("Référence commande à 4 semaines absente ou identifiant d'épisode nul.")
    e = episodes.copy()
    if "semaine_fin" in e:
        e["eligible"] = hors_mars(e.semaine_fin)
    elif "flag_mois_incomplet" in e:
        e["eligible"] = e.flag_mois_incomplet.eq(False)
    else:
        raise ValueError("Pour exclure mars, episodes doit fournir semaine_fin ou flag_mois_incomplet.")
    champs = ["id_episode", "CodeClient", "BRAND", "mecanique", "eligible", "ca_pendant", "remise"]
    x = x.merge(e[champs], on="id_episode", how="left", validate="one_to_one")
    if x.CodeClient.isna().any():
        raise ValueError("Épisode sans client ou sans correspondance dans episodes.parquet.")
    # Le calcul amont exclut déjà les semaines de mars du creux. Conserver les
    # impacts disponibles de février, signaler les suivis tronqués dans la sortie.
    x = x.loc[x.eligible].copy()
    x["impact_mad"] = pd.to_numeric(x.impact_mad, errors="raise").astype(float)
    if np.isinf(x.impact_mad).any():
        raise ValueError("Impact infini.")
    if "apres_4_complete" in e:
        complet = e.set_index("id_episode").apres_4_complete
        x["tronque"] = x.impact_mad.notna() & x.id_episode.map(complet).eq(False)
    else:
        x["tronque"] = False
    mesure = x.impact_mad.notna()
    x = x.assign(positif=x.impact_mad > 0, ca_mesure=x.ca_pendant.where(mesure, 0.0), remise_mesuree=x.remise.where(mesure, 0.0))
    g = x.groupby("CodeClient", observed=True)
    resultat = g.agg(nb_positifs=("positif", "sum"), ca_episodes=("ca_pendant", "sum"), ca_mesure=("ca_mesure", "sum"),
                     remise_mesuree=("remise_mesuree", "sum"), nb_episodes=("id_episode", "size"), nb_calculables=("impact_mad", "count"),
                     nb_suivis_tronques=("tronque", "sum"))
    resultat["impact_mad"] = g.impact_mad.sum(min_count=1)
    return resultat


def bootstrap(montants: pd.Series) -> tuple[float, float, float, str | None]:
    """IC percentile sur la somme. Chaque client emporte tous ses épisodes."""
    valeurs = montants.dropna().sort_index().to_numpy(dtype=float)
    if not len(valeurs):
        return np.nan, np.nan, np.nan, None
    if len(valeurs) < CLIENTS_MIN:
        return valeurs.sum(), np.nan, np.nan, INSUFFISANT
    # Reprendre les mêmes indices pour les groupes inchangés entre périmètres.
    rng = np.random.default_rng(GRAINE)
    simulations = rng.choice(valeurs, size=(TIRAGES, len(valeurs)), replace=True).sum(axis=1)
    bas, haut = np.quantile(simulations, [0.025, 0.975])
    decision = "PROLONGER" if bas > 0 else "ARRÊTER" if haut < 0 else "MODIFIER"
    return valeurs.sum(), bas, haut, decision


def analyser(panel: pd.DataFrame, impacts: pd.DataFrame, episodes: pd.DataFrame):
    profils = profiler(panel)
    valeurs = impacts_clients(impacts, episodes)
    inconnus = valeurs.index.difference(profils.index)
    if len(inconnus):
        raise ValueError(f"Clients des épisodes absents du panel hors mars : {list(inconnus)}")
    clients = profils.join(valeurs, how="left", validate="one_to_one")
    for col in ["nb_episodes", "nb_calculables", "nb_suivis_tronques"]:
        clients[col] = clients[col].fillna(0).astype(int)
    lignes = []
    for version in VERSIONS:
        base = clients if version == "tous" else clients.loc[clients.index != EXCLU]
        ca_total = base.ca_net.sum()
        for groupe in GROUPES:
            g = base.loc[base.groupe == groupe]
            total, bas, haut, decision = bootstrap(g.impact_mad)
            lignes.append(dict(
                version=version, groupe=groupe, nb_clients=len(g),
                ca_net_mad=g.ca_net.sum(), part_ca=g.ca_net.sum() / ca_total if ca_total else np.nan,
                nb_clients_calculables=g.impact_mad.count(), nb_episodes=g.nb_episodes.sum(),
                nb_calculables=g.nb_calculables.sum(), nb_suivis_tronques=g.nb_suivis_tronques.sum(),
                impact_mad=total, ic95_bas=bas, ic95_haut=haut, decision=decision,
                impact_par_episode=total / g.nb_calculables.sum(), impact_par_client=total / g.impact_mad.count(),
                impact_par_mad_de_ca=total / g.ca_mesure.sum(), impact_par_mad_de_remise=total / g.remise_mesuree.sum(),
                part_episodes_positifs=g.nb_positifs.sum() / g.nb_calculables.sum(),
                couverture_episodes=g.nb_calculables.sum() / g.nb_episodes.sum(),
                couverture_ca_promo=g.ca_mesure.sum() / g.ca_episodes.sum(),
                reference="commande", fenetre_apres=4, note=NOTE,
            ))
    return pd.DataFrame(lignes), clients


def nombre(v: float, decimals=0) -> str:
    if pd.isna(v):
        return "—"
    return f"{v:,.{decimals}f}".replace(",", " ").replace(".", ",")


def pct(v: float) -> str:
    return nombre(100 * v, 1) + " %"


def graphique(synthese: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    couleurs = ("#126359", "#5b78b9")
    for k, version in enumerate(VERSIONS):
        g = synthese[synthese.version == version].set_index("groupe").loc[list(GROUPES)]
        pos = np.arange(len(GROUPES)) + (-0.18 if k == 0 else 0.18)
        nom = "Tous les clients" if k == 0 else f"Sans {EXCLU}"
        textes = []
        for y, (groupe, r) in zip(pos, g.iterrows()):
            info = (f"{nombre(r.impact_mad)} MAD<br>IC 95 % [{nombre(r.ic95_bas)} / "
                    f"{nombre(r.ic95_haut)}] MAD<br>{r.nb_calculables} épisodes calculables"
                    f" sur {r.nb_episodes}<br>{r.nb_clients_calculables} clients avec impact")
            textes.append(f"<b>{groupe.capitalize()}</b> · {nom}<br>{info}")
            for x, texte in ((0.61, f"{r.nb_clients}"), (0.70, pct(r.part_ca)),
                             (0.81, nombre(r.impact_mad)), (0.94, r.decision if pd.notna(r.decision) else "—")):
                fig.add_annotation(x=x, xref="paper", y=y, text=texte, showarrow=False,
                                   xanchor="center", font=dict(size=12, color=couleurs[k]))
        fig.add_trace(go.Bar(
            y=pos, x=g.impact_mad, orientation="h", name=nom, width=0.28,
            marker_color=couleurs[k], hovertext=textes, hovertemplate="%{hovertext}<extra></extra>",
            error_x=dict(type="data", symmetric=False, array=g.ic95_haut - g.impact_mad,
                         arrayminus=g.impact_mad - g.ic95_bas, width=4, thickness=1.6, color="#182d42"),
        ))
    for x, titre in [(0.61, "Clients"), (0.70, "Part du CA"), (0.81, "Impact (MAD)"), (0.94, "Décision")]:
        fig.add_annotation(x=x, xref="paper", y=1.03, yref="paper", text=f"<b>{titre}</b>",
                           showarrow=False, xanchor="center", yanchor="bottom")
    fig.update_layout(
        template="plotly_white", barmode="overlay", height=480, width=1180,
        margin=dict(l=164, r=12, t=74, b=60), font=dict(family="Arial", color="#193047", size=13),
        legend=dict(orientation="h", x=0, y=1.05, yanchor="bottom", itemclick=False, itemdoubleclick=False),
        xaxis=dict(domain=[0, 0.565], title="Impact total en MAD et IC à 95 %", rangemode="tozero",
                   zeroline=True, zerolinecolor="#456575", fixedrange=True, gridcolor="#e2eaf0"),
        yaxis=dict(range=[3.46, -0.46], tickvals=list(range(4)), fixedrange=True,
                   ticktext=[g.capitalize() + "  " for g in GROUPES]),
        hoverlabel=dict(bgcolor="white", align="left"),
    )
    return fig


def exporter_html(s: pd.DataFrame, clients: pd.DataFrame, chemin: Path, exact: bool) -> None:
    figure = graphique(s).to_html(full_html=False, include_plotlyjs=True,
                                  config={"displayModeBar": False, "responsive": False})
    detail = clients.reset_index().sort_values(["groupe", "CodeClient"])
    detail = detail[["CodeClient", "TYPE_CANAL", "groupe", "ca_net", "part_ca_promo",
                     "nb_semaines", "nb_achats", "frequence_achat", "cv_achat", "impact_mad"]]
    detail.columns = ["Client", "Canal", "Groupe", "CA (MAD)", "CA en promo", "Semaines",
                      "Achats¹", "Fréquence", "CV", "Impact (MAD)"]
    tableau = detail.to_html(index=False, border=0, na_rep="—", formatters={
        "CA (MAD)": nombre, "CA en promo": pct, "Fréquence": pct,
        "CV": lambda v: nombre(v, 2), "Impact (MAD)": nombre,
    })
    source = ("Le CA en promo correspond aux lignes effectivement en promotion (ca_promo)."
              if exact else "Estimation par flag_promo. Une ligne marque-semaine signalée compte en totalité.")
    base = s[s.version == "tous"]
    lecture = []
    for g in GROUPES:
        a, b = s.loc[s.groupe == g].itertuples(index=False)
        if pd.notna(a.decision) and pd.notna(b.decision) and a.decision != b.decision:
            lecture.append(
                f"<b>{g.capitalize()}</b> · {a.decision} avec {EXCLU} "
                f"(IC de {nombre(a.ic95_bas)} à {nombre(a.ic95_haut)} MAD), "
                f"puis {b.decision} sans ce client "
                f"(IC de {nombre(b.ic95_bas)} à {nombre(b.ic95_haut)} MAD)."
            )
    conclusion = "<br>".join(lecture) or "Aucun changement parmi les décisions comparables."
    page = f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ArteDrink | Promotions par groupe de clients</title>
<style>
body{{font:15px/1.5 Arial,sans-serif;color:#193047;background:#f4f7f8;margin:0}}
main{{max-width:1190px;margin:auto;padding:30px 24px 52px}}
h1,h2{{line-height:1.15;margin:10px 0}}h1{{font-size:32px}}h2{{font-size:20px}}
header{{color:#126359;font-size:13px;font-weight:bold;letter-spacing:.09em}}
p{{margin:8px 0}}.scroll{{overflow-x:auto;background:white;margin:16px 0}}
aside{{border-left:4px solid #126359;background:#e1f0ec;padding:14px 18px;margin:16px 0}}
section{{background:white;padding:20px 24px;margin:20px 0}}
li{{margin:5px 0}}small{{font-size:13px;color:#425867}}
table{{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap;font-variant-numeric:tabular-nums}}
td,th{{padding:9px;text-align:right;border-bottom:1px solid #e3eaef}}
th{{color:white;background:#193047;position:sticky;top:0}}
td:nth-child(-n+3),th:nth-child(-n+3){{text-align:left}}tr:hover{{background:#e1f0ec}}
details .scroll{{max-height:550px}}summary{{cursor:pointer;font-weight:bold;font-size:17px}}
</style></head><body><main>
<header>ARTEDRINK &nbsp; / &nbsp; PROMOTIONS &nbsp; / &nbsp; MAROC</header>
<h1>Impact des promotions par groupe de clients</h1>
<p>Référence « commande » · Suivi de 4 semaines · Hors mars 2018 · <b>{NOTE}</b></p>
<aside>{conclusion}</aside>
<div class="scroll">{figure}</div>
<small>Les traits indiquent les IC à 95 %. Survolez les barres pour lire les bornes et la couverture.
Chaque part de CA utilise le total de son périmètre.</small>
<section><h2>Comment lire le résultat</h2>
<p>Sur {nombre(base.nb_episodes.sum())} épisodes hors mars, {nombre(base.nb_calculables.sum())}
ont un impact calculable, dont {nombre(base.nb_suivis_tronques.sum())} avec un suivi signalé incomplet.
Les sommes excluent les impacts manquants. Les effectifs et le CA incluent tous les clients du groupe.</p>
<p>Le bootstrap tire les clients avec remise 2 000 fois, avec tous leurs épisodes calculables.
Un IC entièrement positif donne PROLONGER, un IC entièrement négatif ARRÊTER.
Si zéro est inclus, la décision est MODIFIER. Les petits groupes restent sensibles à un seul compte.</p>
<p>Les ventes et les impacts couvrent la même période. Ces groupes décrivent les comportements observés
et ne prouvent pas que la promotion les a provoqués.</p></section>
<section><h2>Règles de classement dans l’ordre d’application</h2>
<ol><li><b>Dépendants</b> · Au moins 80 % du CA en promotion.</li>
<li><b>Occasionnels</b> · Achat moins d’une semaine sur deux parmi les clients restants.</li>
<li><b>Réguliers sans promo</b> · Achat au moins une semaine sur deux, majorité du CA hors promotion
et écart type des achats hebdomadaires inférieur ou égal à leur moyenne (CV ≤ 1).</li>
<li><b>Opportunistes</b> · Autres clients fréquents, avec au moins 50 % du CA en promo
ou des montants très variables. Cette étiquette ne préjuge pas de leur motivation.</li></ol>
<p>{source} Les semaines allant jusqu’au dimanche 25 février 2018 inclus sont retenues.
Le CV divise l’écart type d’échantillon par la moyenne des semaines d’achat.</p></section>
<details open><summary>Détail des {len(detail)} clients avant exclusion</summary>
<p>¹ Semaines où le CA net cumulé de toutes les marques est positif.
La fréquence les rapporte aux semaines observées du client, semaines à zéro incluses.</p>
<div class="scroll">{tableau}</div></details>
</main></body></html>"""
    chemin.write_text(page, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    dossier = parser.parse_args().results
    panel = pd.read_parquet(dossier / "panel.parquet")
    impacts = pd.read_parquet(dossier / "impact_controle.parquet")
    episodes = pd.read_parquet(dossier / "episodes.parquet")
    synthese, clients = analyser(panel, impacts, episodes)
    synthese.to_parquet(dossier / "segments_clients.parquet", index=False)
    exporter_html(synthese, clients, dossier / "segments_clients.html", "ca_promo" in panel)
    print(synthese.to_string(index=False))


if __name__ == "__main__":
    main()
