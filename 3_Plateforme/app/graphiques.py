"""Figures Plotly et formats français."""
import pandas as pd
import plotly.graph_objects as go

BLEU, ORANGE, GRIS, ENCRE, ENCRE_2 = "#0071e3", "#f56300", "#c7c7cc", "#1d1d1f", "#6e6e73"
POLICE = "Inter, Segoe UI, Arial, sans-serif"  # Inter est fournie dans app/static
GRIS_CLAIR, GRILLE, AXE = "#d9d9de", "#f0f0f2", "#424245"
# Couleurs : vert, orange et rouge = décision ; bleu = mesure ; gris = contexte.
DECISION = {"PROLONGER": "#0b7a53", "MODIFIER": "#b4530a", "ARRÊTER": "#c9251c"}
CONFIG = {"displaylogo": False, "displayModeBar": False}


def fr(x, d=0, signe=False):
    if pd.isna(x):
        return "n. d."
    s = f"{x:{'+' if signe else ''},.{d}f}"
    return s.replace(",", "\u202f").replace(".", ",").replace("-", "−")


def style(fig, hauteur=330, haut=24):
    """Habillage commun des figures. Le titre et la légende sont gérés par app.tracer."""
    fig.update_layout(
        height=hauteur, bargap=0.32, barcornerradius=7, showlegend=False, font=dict(family=POLICE, size=14, color=ENCRE), separators=", ",
        paper_bgcolor="white", plot_bgcolor="white", margin=dict(l=4, r=12, t=haut, b=8),
        hoverlabel=dict(bgcolor="white", bordercolor=GRIS_CLAIR, font=dict(family=POLICE, size=14, color=ENCRE)))
    axe = dict(automargin=True, showline=False, ticks="", tickfont=dict(size=13, color=AXE), title="")
    fig.update_xaxes(**axe, showgrid=False, zeroline=False)
    fig.update_yaxes(**axe, gridcolor=GRILLE, zeroline=False, ticklabelstandoff=10)
    return fig


def etat(bas, haut, seuil=0):
    """Même règle que la carte de décision, pour colorer un intervalle."""
    if pd.isna(bas) or pd.isna(haut):
        return GRIS
    return DECISION["PROLONGER" if bas > seuil else "ARRÊTER" if haut < 0 else "MODIFIER"]


def intervalles(fig, x, bas, haut, y, couleurs, textes=None, pleins=True, nom="", **infos):
    """Trace les intervalles et leurs estimations centrales."""
    for b, h, v, c in zip(bas, haut, y, couleurs):
        if pd.notna(b) and pd.notna(h):
            fig.add_scatter(x=[b, h], y=[v, v], mode="lines", line=dict(color=c, width=7), opacity=0.25, hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=list(x), y=list(y), name=nom, mode="markers+text" if textes else "markers", text=textes, textposition="top center", cliponaxis=False,
                    marker=dict(size=13, color=couleurs if pleins else "white", line=dict(color="white" if pleins else couleurs, width=2)), showlegend=False, **infos)
    return fig


def lignes_nommees(fig, noms, marge=0.6):
    fig.update_yaxes(tickvals=list(range(len(noms))), ticktext=noms, range=[len(noms) - 1 + marge, -marge], showgrid=False)


def zero(fig, x=0, texte=None):
    fig.add_vline(x=x, line=dict(color=GRIS, width=1.5, dash=None if texte is None else "dot"), layer="below",
                  annotation=None if texte is None else dict(text=texte, yref="paper", y=1.0, yanchor="bottom", font=dict(size=13, color=AXE), showarrow=False))


def ca_mensuel(panel):
    m = panel.groupby("mois")[["ca_net", "ca_promo"]].sum()
    fig = go.Figure()
    for nom, y, c in [("En promo", m.ca_promo, BLEU), ("Sans promo", m.ca_net - m.ca_promo, GRIS_CLAIR)]:
        fig.add_bar(x=m.index, y=y, name=nom, marker=dict(color=c, line=dict(color="white", width=1)),
                    hovertemplate="%{x|%m/%Y} : %{y:,.0f} MAD<extra>" + nom + "</extra>")
    style(fig, 360)
    fig.update_layout(barmode="relative", barcornerradius=4, bargap=0.25)
    fig.update_xaxes(tickformat="%m/%Y")
    return fig


def profil_moyen(moyenne, reference=None):
    fig = go.Figure(go.Scatter(
        x=moyenne.index, y=moyenne, name="Ventes réelles", mode="lines+markers", line=dict(color=BLEU, width=3), showlegend=False,
        marker=dict(size=[15 if k == 0 else 7 for k in moyenne.index], color=BLEU, opacity=1, line=dict(color="white", width=2)),
        hovertemplate="%{y:,.0f} MAD<extra>Ventes réelles</extra>"))
    if moyenne.notna().any():
        fig.add_annotation(x=0, y=moyenne[0], text=f"<b>{fr(moyenne[0])}</b>", showarrow=False, yshift=20, font_color=BLEU)
    if reference is not None and pd.notna(reference):
        fig.add_scatter(x=[moyenne.index.min(), moyenne.index.max()], y=[reference] * 2, name="Sans promo", mode="lines", showlegend=False,
                        line=dict(color=ENCRE_2, width=2, dash="dot"), hovertemplate="%{y:,.0f} MAD<extra>Commande sans promo</extra>")
        fig.add_annotation(x=moyenne.index.max(), xanchor="right", y=reference, yshift=-13, showarrow=False, font=dict(color=ENCRE_2, size=13),
                           text=f"Commande sans promo : {fr(reference)}")
    style(fig)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(tickvals=list(moyenne.index), tickangle=0, ticktext=["<b>Promo</b>" if k == 0 else f"{k:+d}" if k % 2 == 0 else "" for k in moyenne.index])
    haut = max([v for v in [moyenne.max(), reference] if v is not None and pd.notna(v)], default=1)
    fig.update_yaxes(range=[min(0, moyenne.min()), haut * 1.15])
    return fig


def cascade(s):
    """Du gain brut au gain net. Bleu : ce qui s'ajoute. Gris : ce qu'on retire. Dernière barre : la couleur du résultat."""
    noms = ["Ventes<br>en plus", "Baisse<br>après", "Autres<br>marques", "Unités<br>gratuites", "<b>Gain<br>net</b>"]
    v = [s.surplus, -s.creux, -s.cannibalisation, -s.valeur_gratuit]
    bases, cumul = [], 0
    for x in v:
        bases.append(cumul)
        cumul += 0 if pd.isna(x) else x
    v, bases = [*v, s.impact_mad], [*bases, 0]
    couleurs = [BLEU if x >= 0 else "#a1a1a8" for x in v[:-1]] + [ENCRE]
    sommets = [max(b, b + x) for b, x in zip(bases, v)]
    fig = go.Figure(go.Bar(x=noms, y=v, base=bases, marker=dict(color=couleurs), customdata=[fr(x, signe=True) for x in v],
                           hovertemplate="%{x} : %{customdata} MAD<extra></extra>"))
    for nom, haut, x in zip(noms, sommets, v):
        fig.add_annotation(x=nom, y=haut, text=f"<b>{fr(x, signe=True)}</b>" if nom == noms[-1] else fr(x, signe=True), showarrow=False, yshift=13)
    style(fig)
    bas = min(0, *bases, *(b + x for b, x in zip(bases, v)))
    fig.update_xaxes(tickangle=0)
    fig.update_yaxes(showticklabels=False, showgrid=False, range=[bas * 1.08, max(*sommets, 1) * 1.12])
    fig.add_hline(y=0, line=dict(color=GRIS, width=1.5), layer="below")
    return fig


def foret(t):
    """Un point et sa fourchette par groupe, de la couleur de sa décision. Deuxième référence : point creux."""
    fig, groupes = go.Figure(), list(t.groupe.unique())
    refs = list(dict.fromkeys(t.cle_reference))
    for i, (ref, d) in enumerate(t.groupby("cle_reference", sort=False)):
        decale = 0 if len(refs) == 1 else 0.36 * i - 0.18
        intervalles(fig, d.moyenne, d.bas, d.haut, [groupes.index(x) + decale for x in d.groupe], [DECISION.get(x, GRIS) for x in d.decision], pleins=i == 0,
                    customdata=[[g, r, fr(b), fr(h), e, c, k.capitalize()] for g, r, b, h, e, c, k in
                                zip(d.groupe, d.reference, d.bas, d.haut, d.episodes, d.clients, d.decision)],
                    hovertemplate="<b>%{customdata[0]} : %{customdata[6]}</b><br>%{x:,.0f} MAD par épisode, de %{customdata[2]} à %{customdata[3]}"
                                  "<br>%{customdata[4]} épisodes, %{customdata[5]} clients<br>%{customdata[1]}<extra></extra>")
    zero(fig)
    style(fig, 60 + (58 if len(refs) > 1 else 44) * len(groupes), 10)
    lignes_nommees(fig, groupes)
    return fig


def erreurs(t):
    """Erreur de chaque méthode et sa fourchette. Bleu : modèles. Gris : règles simples."""
    d = t.sort_values("mae")
    fig = intervalles(go.Figure(), d.mae, d.mae_bas, d.mae_haut, range(len(d)), [BLEU if k == "modele" else ENCRE_2 for k in d.type],
                      [f"<b>{fr(x, 1)}</b>" for x in d.mae], hovertemplate="%{x:,.1f} MAD<extra></extra>")
    style(fig, 60 + 62 * len(d))
    lignes_nommees(fig, [m.replace(" si achat", "") for m in d.methode])
    return fig


# Teintes claires des couleurs de décision, pour les fonds de cellules.
ETATS = {"ARRÊTER": (0, "#f9d5d2"), "MODIFIER": (1, "#fbe0c6"), "PROLONGER": (2, "#c9e8da"), "Insuffisant": (3, "#f5f5f7"),
         "Fragile": (4, "#fbe0c6"), "Robuste": (5, "#c9e8da"), "Non concluant": (6, "#f5f5f7")}
COURT_REF = {"modele_achat": "Modèle,<br>si achat", "commande": "Commande", "semaine_moyenne": "Semaine<br>moyenne",
             "saison": "Saison", "modele": "Modèle"}


def matrice_stabilite(t, noms, clients_min):
    """Décision par segment (lignes) et par référence × fenêtre (colonnes). Sous `clients_min` clients : insuffisant."""
    t = t[t.groupby(["reference", "fenetre_apres"]).n_calculables.transform("sum") > 0]  # combinaisons non calculées
    couples = [(r, w) for r in COURT_REF for w in (4, 8) if ((t.reference == r) & (t.fenetre_apres == w)).any()]
    codes, textes, bulles = [], [], []
    for nom, bloc in t.assign(nom=noms).groupby("nom", sort=False):
        cases = bloc.set_index(["reference", "fenetre_apres"])
        ligne = [cases.loc[c] for c in couples]
        etats = [c.decision if c.n_clients >= clients_min else "Insuffisant" for c in ligne] + [bloc.stabilite.iloc[0]]
        codes.append([ETATS[e][0] for e in etats])
        textes.append([e.capitalize().replace("Non concluant", "Incertain") for e in etats])
        bulles.append([f"{nom}<br>{fr(c.impact_mad)} MAD, de {fr(c.ic95_bas)} à {fr(c.ic95_haut)}"
                       f"<br>{c.n_calculables} épisodes sur {c.n_episodes}, {c.n_clients} clients" for c in ligne] + [nom])
    colonnes = [f"{COURT_REF[r]}<br>{w} sem." for r, w in couples] + ["<b>Verdict</b>"]
    return carte(codes, colonnes, list(dict.fromkeys(noms)), textes, bulles, 30)


def matrice_groupes(t, noms):
    """Décision et MAD par épisode, par segment (lignes) et par groupe de clients (colonnes). Vide = aucun épisode."""
    groupes, codes, textes, bulles = sorted(t.groupe.unique()), [], [], []
    for nom, bloc in t.assign(nom=noms).groupby("nom", sort=False):
        cases = bloc.set_index("groupe").to_dict("index")
        ligne = [cases.get(x) for x in groupes]
        etats = [c and (c["decision"] if c["decision"] in ETATS else "Insuffisant") for c in ligne]
        codes.append([e and ETATS[e][0] for e in etats])
        textes.append([f"{e.capitalize()}<br>{fr(c['mad_par_episode'], signe=True)}" if c and e != "Insuffisant" else e or "" for e, c in zip(etats, ligne)])
        bulles.append([c and (f"{nom}<br>{x.capitalize()} : {fr(c['impact_mad'])} MAD, IC 95 % : {fr(c['ic95_bas'])} à {fr(c['ic95_haut'])}"
                              f"<br>{c['n_calculables']} épisodes mesurés sur {c['n_episodes']}, {c['n_clients']} clients") or "" for x, c in zip(groupes, ligne)])
    return carte(codes, [x.capitalize() for x in groupes], list(dict.fromkeys(noms)), textes, bulles, 42)


def carte(codes, colonnes, lignes, textes, bulles, pas):
    """Tableau coloré : une couleur par état, toujours avec son nom écrit dans la case."""
    n = len(ETATS)
    echelle = [[(k + bord) / n, couleur] for k, couleur in ETATS.values() for bord in (0, 1)]
    fig = go.Figure(go.Heatmap(
        z=codes, x=colonnes, y=lignes, zmin=-0.5, zmax=n - 0.5, colorscale=echelle, showscale=False, text=textes, texttemplate="%{text}",
        textfont=dict(family=POLICE, size=13, color=ENCRE), customdata=bulles, hovertemplate="%{customdata}<extra></extra>", xgap=5, ygap=5))
    style(fig, 70 + (pas + 6) * len(codes))
    fig.update_layout(margin=dict(l=4, r=4, t=44, b=4))
    fig.update_xaxes(side="top", tickangle=0)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def impact_groupes(t):
    """Impact total et fourchette par groupe de clients, avec et sans le plus gros client."""
    fig, groupes = go.Figure(), list(t.groupe.unique())
    for i, (version, d) in enumerate(t.groupby("version", sort=False)):
        intervalles(fig, d.impact_mad, d.ic95_bas, d.ic95_haut, [groupes.index(x) + 0.36 * i - 0.18 for x in d.groupe],
                    [DECISION.get(x, GRIS) for x in d.decision], pleins=i == 0,
                    customdata=[f"<b>{g.capitalize()} : {e.capitalize()}</b><br>{fr(x)} MAD, de {fr(b)} à {fr(h)}" for g, x, b, h, e in
                                zip(d.groupe, d.impact_mad, d.ic95_bas, d.ic95_haut, d.decision)], hovertemplate="%{customdata}<extra></extra>")
    zero(fig)
    style(fig, 290, 10)
    lignes_nommees(fig, [x.capitalize() for x in groupes])
    return fig


def epreuves(lignes):
    """Montant et fourchette à 95 % sous des comparaisons de plus en plus sévères, colorés selon la règle de décision."""
    _, v, bas, haut, nb = zip(*lignes)
    fig = intervalles(go.Figure(), v, bas, haut, range(len(v)), [etat(b, h) for b, h in zip(bas, haut)], [f"<b>{fr(x, signe=True)}</b>" for x in v],
                      customdata=[[fr(b), fr(h), fr(n)] for b, h, n in zip(bas, haut, nb)],
                      hovertemplate="%{x:,.0f} MAD, de %{customdata[0]} à %{customdata[1]}<br>%{customdata[2]} épisodes<extra></extra>")
    zero(fig)
    style(fig)
    lignes_nommees(fig, [n for n, *_ in lignes])
    return fig


def classement(score, hasard):
    """Valeur mesurée du top 20 % choisi par chaque méthode, face au hasard."""
    fig = intervalles(go.Figure(), score.valeur_top, score.valeur_top_bas, score.valeur_top_haut, [0, 1], [BLEU, ENCRE_2],
                      [f"<b>{fr(x)}</b>" for x in score.valeur_top], hovertemplate="%{x:,.0f} MAD<extra></extra>")
    zero(fig, hasard, f"Au hasard : {fr(hasard)}")
    style(fig, 190, 40)
    fig.update_xaxes(rangemode="tozero")
    lignes_nommees(fig, ["Modèle", "Règle simple"])
    return fig
