"""Styles CSS et composants d'affichage."""
from html import escape

import streamlit as st

COULEURS = {"PROLONGER": "#0b7a53", "MODIFIER": "#b4530a", "ARRÊTER": "#c9251c"}
ENCRE, ENCRE_2 = "#1d1d1f", "#6e6e73"

CSS = """<style>
.stApp {background:#f5f5f7; -webkit-font-smoothing:antialiased;}
[data-testid=stHeader] {background:rgba(255,255,255,.78); backdrop-filter:saturate(180%) blur(20px); border-bottom:1px solid rgba(0,0,0,.08);}
.block-container {padding-top:5.2rem; padding-bottom:4rem; max-width:1240px;}
[data-testid=stSidebar] {background:#fff; border-right:1px solid rgba(0,0,0,.08);}
[data-testid=stSidebarHeader] {height:1.4rem; padding:0; margin:0;}
h1 {font-size:2.3rem !important; font-weight:700 !important; letter-spacing:-.025em !important; padding:0 0 .5rem !important;}
h2, h3 {font-size:1.2rem !important; font-weight:600 !important; letter-spacing:-.015em !important;}
[data-testid=stMetric], [class*=st-key-carte-], [data-testid=stExpander] details {background:#fff; border:0; border-radius:20px; box-shadow:0 1px 2px rgba(0,0,0,.04), 0 6px 20px rgba(0,0,0,.04);}
[data-testid=stMetric] {padding:18px 22px;}
[class*=st-key-carte-] {padding:20px 24px 16px; gap:.6rem;}
[class*=st-key-carte-] [data-testid=stMarkdownContainer] strong {font-size:1.1rem; font-weight:600; letter-spacing:-.015em;}
.puces {position:relative; top:-8px; display:flex; gap:14px; flex-wrap:wrap; font-size:.86rem; color:#424245;} .puces span {display:inline-flex; align-items:center; gap:6px; white-space:nowrap;}
.puces i {width:10px; height:10px; border-radius:50%; border:2px solid; box-sizing:border-box;}
[class*=st-key-carte-] [data-testid=stMarkdownContainer] {margin-bottom:0;}
[data-testid=stTooltipContent] {max-width:340px !important; background:#fff !important; border-radius:14px !important; box-shadow:0 8px 30px rgba(0,0,0,.14) !important; padding:14px 16px !important;}
/* Partout, l'aide est un petit « i » dans un cercle : le texte apparaît au survol. */
[data-testid=stTooltipIcon] svg {display:none !important;}
[data-testid=stTooltipHoverTarget]:has(svg)::before {content:"i"; display:inline-flex; align-items:center; justify-content:center; width:17px; height:17px; border-radius:50%; border:1.4px solid #a1a1a8; color:#6e6e73; font:600 11px/1 Inter, 'Segoe UI', sans-serif; cursor:help;}
[data-testid=stTooltipHoverTarget]:has(svg):hover::before {background:#0071e3; border-color:#0071e3; color:#fff;}
.duel {background:#fff; border-radius:20px; box-shadow:0 1px 2px rgba(0,0,0,.04), 0 6px 20px rgba(0,0,0,.04); padding:18px 24px; margin-bottom:14px; display:grid; grid-template-columns:1fr 1fr 170px; gap:18px; align-items:center;}
.duel small {display:block; color:#6e6e73; font-size:.9rem;} .duel b {font-size:1.15rem; letter-spacing:-.015em;} .duel .verdict {text-align:right; font-weight:600;}
[data-testid=stDataFrame] {background:#fff; border-radius:16px; overflow:hidden; box-shadow:0 1px 2px rgba(0,0,0,.04), 0 6px 20px rgba(0,0,0,.04);}
[data-testid=stAlertContainer] {border-radius:16px;}
[data-testid=stPlotlyChart] svg text {font-variant-numeric:tabular-nums; letter-spacing:-.005em;}
[data-testid=stMetricValue], [data-testid=stMetricValue] *, [data-testid=stMetricLabel] * {white-space:normal; overflow:visible;}
[data-testid=stMetricValue] {font-size:1.7rem; font-weight:650; letter-spacing:-.02em;}
[data-testid=stMetricLabel] {color:#6e6e73;}
.stButton button {border-radius:99px; font-weight:500;}
.marque {font-size:1.5rem; font-weight:700; letter-spacing:-.025em; line-height:1.15;}
.marque-sous {color:#6e6e73; margin-bottom:.4rem;}
.carte {background:#fff; border-radius:26px; box-shadow:0 1px 2px rgba(0,0,0,.04), 0 10px 34px rgba(0,0,0,.06); display:flex; flex-wrap:wrap; gap:22px 48px; padding:34px 40px; align-items:center; margin:4px 0 12px; color:#1d1d1f;}
.carte .gauche {flex:1 1 440px;} .carte .droite {flex:0 1 auto;}
.carte .quoi {font-size:1.1rem; font-weight:600; color:#6e6e73;}
.carte .decision {font-size:4rem; font-weight:700; line-height:1.1; letter-spacing:-.04em;}
.carte .statut {display:inline-block; background:#f5f5f7; border-radius:99px; padding:5px 15px; font-size:.95rem; margin-left:16px; vertical-align:middle; letter-spacing:0; font-weight:600;}
.carte .raison {font-size:1.15rem; line-height:1.45; margin-top:8px; max-width:600px;}
.carte .montant {font-size:2.7rem; font-weight:700; line-height:1.2; letter-spacing:-.035em; white-space:nowrap;}
.carte .detail {font-size:1rem; color:#6e6e73;}
</style>"""


def marque():
    st.sidebar.markdown('<div class="marque">ArteDrink</div><div class="marque-sous">Décider d’une promo</div>', unsafe_allow_html=True)


def carte_decision(decision, quoi, raison, montant, fourchette, statut=""):
    badge = f'<span class="statut">{escape(statut.capitalize())}</span>' if statut else ""
    st.markdown(f'<div class="carte"><div class="gauche"><div class="quoi">{escape(quoi)}</div>'
                f'<div class="decision" style="color:{COULEURS.get(decision, ENCRE)}">{escape(decision.capitalize())}.{badge}</div>'
                f'<div class="raison">{escape(raison)}</div></div>'
                f'<div class="droite"><div class="detail">Revenu net associé à la promo</div><div class="montant">{escape(montant)} MAD</div>'
                f'<div class="detail">{escape(fourchette)}</div></div></div>', unsafe_allow_html=True)


def puces(legende):
    """Légende d'un graphique : (nom, couleur, plein)."""
    return '<div class="puces">' + "".join(
        f'<span><i style="border-color:{c};background:{c if plein else "#fff"}"></i>{escape(nom)}</span>' for nom, c, plein in legende) + "</div>"


def duel(cotes, verdict):
    """Deux comparaisons face à face : (nom, décision, montant) de chaque côté, puis le verdict."""
    blocs = "".join(f'<div><small>{escape(nom)}</small><b style="color:{COULEURS.get(d, ENCRE)}">{escape(d.capitalize())}</b> &nbsp;{escape(m)} MAD</div>'
                    for nom, d, m in cotes)
    st.markdown(f'<div class="duel">{blocs}<div class="verdict"><small>La décision</small>{escape(verdict)}</div></div>', unsafe_allow_html=True)
