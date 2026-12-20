"""Plateforme ArteDrink. Lancer depuis la racine : streamlit run app/app.py"""
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
import donnees as dn  # noqa: E402
import graphiques as g  # noqa: E402
import theme  # noqa: E402
from decision import CLIENTS_MIN, INSUFFISANT, comparer_references, decider, resumer  # noqa: E402

NOM_CANAL = {"DIRECT": "Direct", "INDIRECT": "Grossistes"}
NOM_MECA = {"DISCOUNT": "Remise", "FREEGOODS": "Unités gratuites"}
AXES = {"Canal": "TYPE_CANAL", "Marque": "BRAND", "Type de promo": "mecanique", "Agence": "BRANCH_CODE"}
COUVERTURE_MIN = 0.5  # part des ventes en promo comparable à de vraies commandes sans promo
# Sélections prédéfinies. La première est affichée à l'ouverture.
EXEMPLES = {"SLV · Remise": ("INDIRECT", "SLV", "DISCOUNT"), "BRZ · Gratuits": ("INDIRECT", "BRZ", "FREEGOODS")}
FILTRES = ["Canal", "Marque", "Type de promo", "Agence", "Portée de la promo"]


def choisir(exemple=None):
    """Remet tous les filtres à zéro, puis applique un exemple s'il est donné."""
    for c in FILTRES:
        st.session_state[c] = []
    for key in ("Période", "ref_demo", "suivi_demo", "seuil_demo"):
        st.session_state.pop(key, None)
    st.session_state["sans_grand_client"] = True
    if exemple:
        for c, v in zip(FILTRES, EXEMPLES[exemple]):
            st.session_state[c] = [v]


def filtres(ep, panel):
    """Barre latérale commune : la sélection suit l'utilisateur de page en page."""
    if "sans_grand_client" not in st.session_state:
        choisir(next(iter(EXEMPLES)))
    b = st.sidebar
    theme.marque()
    b.subheader("Exemples en un clic")
    for nom in EXEMPLES:
        b.button(nom, on_click=choisir, args=(nom,), width="stretch")
    b.button("Tout afficher", on_click=choisir, width="stretch", type="tertiary")
    b.subheader("Choisir une promo", help="Rien de choisi = tout est compté. Mars 2018, incomplet, est toujours exclu.")

    def choix(ou, titre, valeurs, noms=str):
        pris = ou.multiselect(titre, valeurs, format_func=noms, placeholder="Tous", key=titre)
        return pris or valeurs  # rien de coché = tout

    def pastilles(titre, valeurs, noms=str):
        return b.pills(titre, valeurs, selection_mode="multi", format_func=noms, key=titre) or valeurs  # un clic choisit, un clic retire

    f = {"canaux": pastilles("Canal", sorted(ep.TYPE_CANAL.unique()), NOM_CANAL.get),
         "marques": pastilles("Marque", sorted(ep.BRAND.unique())),
         "mecaniques": pastilles("Type de promo", sorted(ep.mecanique.unique()), NOM_MECA.get)}
    plus = b.expander("Plus de filtres")
    f["agences"] = choix(plus, "Agence", sorted(panel.BRANCH_CODE.unique()))
    f["portees"] = choix(plus, "Portée de la promo", sorted(ep.portee.unique()))
    mois = list(pd.date_range(panel.mois.min(), panel.mois.max(), freq="MS"))
    f["debut"], f["fin"] = plus.select_slider("Période", mois, (mois[0], mois[-1]), format_func=lambda m: f"{m:%m/%Y}", key="Période")
    f["sans_grand_client"] = b.checkbox("Sans le plus gros client", key="sans_grand_client",
                                        help=f"Coché : le montant officiel. Les très grosses factures de {dn.GRAND_CLIENT} restent inexpliquées.")
    f["standard"] = (f["debut"], f["fin"]) == (mois[0], mois[-1]) and not st.session_state["Agence"] and not st.session_state["Portée de la promo"]
    return f


def segment_unique():
    """(canal, marque, type) si la sélection désigne une seule promo, sinon None."""
    cles = [f[c] for c in ("canaux", "marques", "mecaniques")]
    return tuple(c[0] for c in cles) if all(len(c) == 1 for c in cles) else None


def nommer(canal, marque, mecanique):
    return f"{NOM_CANAL[canal]} · {marque} · {NOM_MECA[mecanique]}"


def ligne_segment(nom):
    """Ligne(s) d'une table de synthèse pour la promo choisie, ou None."""
    t, cle = dn.charger_table(nom, dn.version(nom)), segment_unique()
    if t is None or cle is None:
        return None
    t = t[(t.TYPE_CANAL == cle[0]) & (t.BRAND == cle[1]) & (t.mecanique == cle[2])]
    return None if t.empty else t


def tuiles(valeurs, aides=None):
    """Une case par chiffre. `aides` : explication au survol du « i », seulement quand le nom ne suffit pas."""
    for col, (nom, v) in zip(st.columns(len(valeurs)), valeurs.items()):
        col.metric(nom, v, help=(aides or {}).get(nom))


def montrer_table(d, **options):
    """Tableau avec les nombres séparés par milliers, comme dans les cartes."""
    nombres = {c: st.column_config.NumberColumn(format="localized") for c in d.select_dtypes("number")}
    st.dataframe(d, column_config=nombres, **options)


def tracer(fig, titre="", info=None, unite="", legende=()):
    """Une carte : titre, « i » pour les détails, légende, puis le graphique."""
    cle = "carte-" + re.sub(r"\W+", "-", titre.lower() or "tableau")
    with st.container(key=cle):
        if titre:
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                st.markdown(f"**{titre}**" + (f" :gray[{unite}]" if unite else ""), help=info, width="content")
                if legende:
                    st.markdown(theme.puces(legende), unsafe_allow_html=True, width="content")
        st.plotly_chart(fig, width="stretch", config=g.CONFIG, theme=None)  # le style vient de graphiques.style


def puces_decision(decisions):
    return [(x.capitalize(), c, True) for x, c in g.DECISION.items() if x in set(decisions)]


PUCES_MODELE = [("Modèle", g.BLEU, True), ("Règle simple", g.ENCRE_2, True)]
INFO_EPISODE = "Un épisode = des semaines de suite où un client achète une marque sous la même promo."
INFO_FOURCHETTE = "La barre claire est la fourchette à 95 % : la vraie valeur s'y trouve probablement."
INFO_REFERENCES = ("**Commandes sans promo** : les vraies commandes du même client, à la même période. La plus juste.\n\n"
                   "**Modèle ML** : la prévision du modèle quand le client achète. Couvre plus d'épisodes.\n\n"
                   "**Semaine moyenne** et **saison** : comptent les semaines sans achat, donc gonflent le gain.")
INFO_MONTANT = ("On part des ventes en plus pendant la promo. On retire la baisse des semaines d'après, les ventes perdues sur les autres marques "
                "et la valeur des unités gratuites. Un montant positif à ces étapes est un gain.")


def page_filtrer():
    st.title("De quoi parle-t-on ?")
    p = dn.filtrer(panel, f, "semaine")
    achats = p[p.flag_achat]
    tuiles({"CA net (MAD)": g.fr(p.ca_net.sum()), "Clients": g.fr(achats.CodeClient.nunique()),
            "Semaines d'achat en promo": g.fr(100 * achats.flag_promo.mean(), 1) + " %", "Épisodes de promo": g.fr(len(sel))},
           {"Épisodes de promo": INFO_EPISODE})
    tracer(g.ca_mensuel(p), "Ventes par mois", "CA net après remise. Les retours sont déduits. Le type de promo ne filtre pas ce graphique.", "MAD",
           [("En promo", g.BLEU, True), ("Sans promo", g.GRIS_CLAIR, True)])
    t = sel.groupby(["TYPE_CANAL", "BRAND", "mecanique"]).agg(
        episodes=("id_episode", "size"), clients=("CodeClient", "nunique"), ca=("ca_pendant", "sum")).reset_index()
    montrer_table(t.assign(TYPE_CANAL=t.TYPE_CANAL.map(NOM_CANAL), mecanique=t.mecanique.map(NOM_MECA), ca=t.ca.round()).rename(columns={
        "TYPE_CANAL": "Canal", "BRAND": "Marque", "mecanique": "Type de promo", "episodes": "Épisodes",
        "clients": "Clients", "ca": "CA net pendant (MAD)"}), hide_index=True, width="stretch")


def page_comparer():
    st.title("Combien a-t-on vendu, et combien sans la promo ?")
    with st.expander("Changer la comparaison"):
        ref, w = reglages()
    d = imp[(imp.reference == ref) & (imp.fenetre_apres == w)].dropna(subset=["impact_mad"])
    if d.empty:
        st.warning("Aucun épisode avec une référence calculable dans cette sélection.")
        return
    tuiles({"Vendu pendant (MAD)": g.fr(d.ca_pendant.sum()), "Sans promo (MAD)": g.fr(d.ca_reference.sum()),
            "Baisse après (MAD)": g.fr(d.creux.sum()), "Autres marques (MAD)": g.fr(d.cannibalisation.sum())},
           {"Vendu pendant (MAD)": f"{g.fr(len(d))} épisodes mesurés sur {g.fr(len(sel))}.",
            "Sans promo (MAD)": "Estimation : ce que les mêmes clients auraient acheté sans la promo, selon la comparaison choisie.",
            "Baisse après (MAD)": "Ventes en moins dans les semaines qui suivent. Négatif = ventes en plus.",
            "Autres marques (MAD)": "Ventes perdues sur les autres marques du client. Négatif = ventes gagnées."})
    gauche, droite = st.columns(2)
    with gauche:
        # Même base d'épisodes pour le réel et la référence.
        reference = None if v_impact is None else (d.ca_reference / d.nb_semaines).mean()
        tracer(g.profil_moyen(profils.loc[d.id_episode].mean(), reference), "Les ventes autour de la promo",
               "Moyenne par épisode, de 4 semaines avant à 8 après. Une semaine sans achat compte pour 0. D'autres promos peuvent tomber autour.", "MAD par semaine")
    with droite:
        tracer(g.cascade(d[["surplus", "creux", "cannibalisation", "valeur_gratuit", "impact_mad"]].sum()), "D'où vient ce montant ?", INFO_MONTANT, "MAD")


def reglages():
    c1, c2 = st.columns(2)
    presentes = [r for r in dn.REFERENCES if r in set(imp.reference)]
    ref = c1.radio("Comparer la promo à", presentes, key="ref_demo", format_func=dn.REFERENCES.get, help=INFO_REFERENCES)
    w = c2.radio("Suivre les ventes après la promo pendant", sorted(imp[imp.reference == ref].fenetre_apres.unique()), key="suivi_demo", format_func=lambda n: f"{n} semaines", horizontal=True)
    return ref, w


def page_decider():
    st.title("Faut-il prolonger, modifier ou arrêter cette promo ?", help=(
        "**Prolonger** : toute la fourchette est au-dessus du seuil. **Arrêter** : toute la fourchette est négative. **Modifier** : entre les deux.\n\n"
        "Pour une promo précise, la recommandation finale demande aussi de passer des contrôles plus sévères.\n\n"
        "C'est un revenu, pas un profit, et un lien, pas une preuve de cause."))
    haut = st.container()  # affiché avant les réglages
    with st.expander("Changer la comparaison ou le seuil"):
        ref, w = reglages()
        seuil = st.slider("Seuil : gain minimum par épisode pour prolonger (MAD)", 0, 1000, 0, 25, key="seuil_demo")
    d = imp[imp.fenetre_apres == w]
    mesures = d[(d.reference == ref) & d.impact_mad.notna()]
    s = resumer(mesures)
    officiel = ref == "commande" and w == 4 and seuil == 0 and f["standard"] and f["sans_grand_client"]
    with haut:
        afficher_decision(d, mesures, s, decider(s["bas"], s["haut"], seuil), officiel, seuil)
        if not mesures.empty:
            epreuves = lignes_epreuves(s) if officiel else None
            par = "BRAND" if len(f["marques"]) > 1 else "mecanique" if len(f["mecaniques"]) > 1 else "TYPE_CANAL"
            gauche, droite = st.columns(2)
            with gauche:
                tracer(g.cascade(mesures[["surplus", "creux", "cannibalisation", "valeur_gratuit", "impact_mad"]].sum()).update_layout(height=330),
                       "D'où vient ce montant ?", INFO_MONTANT, "MAD")
            with droite:
                if epreuves:
                    tracer(g.epreuves(epreuves), "Le gain est-il solide ?", "Oui, si toute la barre reste à droite de zéro, même dans les calculs sévères.\n\n"
                           "**Pire cas** : la plus forte baisse plausible après la promo, et seulement les pertes des autres marques.\n\n"
                           "**Prudente** : on compare seulement à des commandes de même taille, donc sur moins d'épisodes.", "MAD",
                           puces_decision(decider(b, h) for _, _, b, h, _ in epreuves))
                else:
                    t = tableau_decisions(mesures, par, seuil)
                    tracer(g.foret(t).update_layout(height=330), "Où ça rapporte ?", "Gain par épisode. " + INFO_FOURCHETTE + f" Gris : moins de {CLIENTS_MIN} clients, pas de décision.",
                           "MAD", puces_decision(t.decision))
    onglets = st.tabs(["Et si on compare autrement ?", "Par groupe", "Toutes les promos", "Après la promo", "Stabilité"])
    with onglets[0]:
        afficher_test_1(d, seuil)
    with onglets[1]:
        axe = st.radio("Détail par", list(AXES), index=1, horizontal=True)
        montrees = {ref, "commande" if ref != "commande" else "modele_achat"}  # deux au plus, pour rester lisible
        t = tableau_decisions(d[d.reference.isin(montrees)], AXES[axe], seuil)
        if not t.empty:
            noms = list(dict.fromkeys(t.reference))
            tracer(g.foret(t), "Le gain par " + axe.lower(), INFO_FOURCHETTE, "MAD par épisode", puces_decision(t.decision)
                   + [(nom, g.ENCRE, i == 0) for i, nom in enumerate(noms)])
            montrer_table(pd.DataFrame({
                axe: t.groupe, "Comparaison": t.reference, "Décision": t.decision.str.capitalize(), "Total (MAD)": t.total.round(),
                "De": t.total_bas.round(), "À": t.total_haut.round(), "Épisodes": t.episodes, "Clients": t.clients}), hide_index=True, width="stretch")
    with onglets[2]:
        afficher_recommandation()
    with onglets[3]:
        afficher_postes(mesures)
    with onglets[4]:
        afficher_stabilite()


# Libellés des raisons de src/recommandation.py. Une raison inconnue est affichée telle quelle.
RAISONS = {
    "les quatre contrôles passent, même avec un creux complété": "le gain passe nos quatre contrôles, même en ajoutant les baisses d'après-promo qu'on ne voit pas",
    "les quatre contrôles passent, mais le gain n'est plus démontré avec la référence prudente et un creux complété":
        "le gain passe nos quatre contrôles, mais de justesse : il n'est plus sûr dans le calcul le plus sévère",
    "l'intervalle officiel contient zéro": "la fourchette contient zéro : le gain n'est pas démontré",
    "l'intervalle officiel est entièrement négatif": "toute la fourchette est négative : la promo est associée à une perte",
    "référence prudente mesurée sur moins de la moitié des épisodes": "trop peu de promos ont pu être vérifiées avec le calcul prudent",
    "gain non démontré face à des commandes de taille comparable": "le gain n'est plus sûr face à des commandes de même taille",
    "ne passe pas la correction pour tests multiples": "le résultat peut être dû au hasard, vu le nombre de promos testées",
    "la décision change selon la référence": "la décision change quand on change la comparaison"}


def raison_simple(raison):
    x = ", et ".join(RAISONS.get(m, m) for m in raison.split(" ; "))
    return x[0].upper() + x[1:] + "."


def afficher_decision(d, mesures, s, calcul, officiel, seuil):
    """Carte du haut. Au périmètre officiel, la recommandation finale de l'équipe prime sur le calcul direct."""
    cle, final = segment_unique(), ligne_segment("recommandation")
    r = final.iloc[0] if final is not None else None
    if cle is None:
        nb = len(sel.drop_duplicates(["TYPE_CANAL", "BRAND", "mecanique"]))
        quoi, statut = f"{nb} types de promo réunis", ""
        raison = "Ce résultat mélange plusieurs promos. Choisir un canal, une marque et un type pour obtenir une recommandation."
    else:
        quoi, statut = nommer(*cle), "calcul direct"
        raison = {"PROLONGER": "Toute la fourchette est au-dessus du seuil.", "ARRÊTER": "Toute la fourchette est négative.",
                  "MODIFIER": "La fourchette ne dépasse pas entièrement le seuil : le gain n'est pas démontré."}.get(calcul, f"Moins de {CLIENTS_MIN} clients mesurés : pas de décision.")
    decision = "VUE D'ENSEMBLE" if cle is None else calcul  # pas de décision unique pour des promos différentes
    if officiel and r is not None:
        decision, statut = r.decision, r.statut
        raison = raison_simple(r.raison)
        if calcul == "PROLONGER" and decision == "MODIFIER":
            raison = "Montant positif, mais pas assez sûr. " + raison
    elif r is not None:
        raison += f" Recommandation finale de l'équipe : {r.decision.lower()} ({r.statut})."
    fourchette = "Fourchette non calculée" if pd.isna(s["bas"]) else f"entre {g.fr(s['total_bas'], signe=True)} et {g.fr(s['total_haut'], signe=True)}"
    theme.carte_decision(decision, quoi, raison, g.fr(s["total"], signe=True), fourchette, statut)
    if officiel and r is not None and decision == "MODIFIER":
        essai = {
            ("INDIRECT", "BRZ", "FREEGOODS"): "Tester une remise à la place des unités gratuites, chez une partie des grossistes.",
            ("INDIRECT", "SLV", "FREEGOODS"): "Tester la même offre auprès d’autres grossistes, en suivant séparément le premier contributeur.",
            ("INDIRECT", "PRL", "DISCOUNT"): "Tester la même remise sur d’autres comptes comparables avant de l’étendre.",
        }.get(cle)
        if essai:
            st.info("Piste à tester · " + essai + " Le revenu de cette variante reste à mesurer.")
    ventes = sel.ca_pendant.sum()
    couvert = mesures.ca_pendant.sum() / ventes if ventes > 0 else 0.0
    tuiles({"Gain par épisode (MAD)": g.fr(s["moyenne"], signe=True), "Épisodes mesurés": f"{g.fr(s['episodes'])} sur {g.fr(len(sel))}",
            "Clients mesurés": g.fr(s["clients"]), "Ventes en promo mesurées": f"{g.fr(100 * couvert)} %"},
           {"Épisodes mesurés": INFO_EPISODE + " Un épisode est mesuré s'il existe assez de commandes sans promo pour comparer."})
    verifiable = d[(d.reference == "commande") & d.impact_mad.notna()].ca_pendant.sum() / ventes if ventes > 0 else 0.0
    if verifiable < COUVERTURE_MIN:
        st.warning(f"La référence par commande ne couvre que {g.fr(100 * verifiable)} % des ventes en promotion. Limiter la lecture aux épisodes mesurés.")


def lignes_epreuves(s):
    """Le montant officiel, puis les versions de plus en plus sévères déjà calculées par l'audit."""
    r, p = ligne_segment("recommandation"), ligne_segment("postes_fragiles")
    if r is None or pd.isna(s["bas"]):
        return None
    r = r.iloc[0]
    sortie = [("Montant officiel", s["total"], s["total_bas"], s["total_haut"], s["episodes"])]
    pire = p[p.version.str.startswith("Pire cas")].set_index("reference") if p is not None else pd.DataFrame()
    if "officielle" in pire.index:
        x = pire.loc["officielle"]
        sortie.append(("Pire cas", x.impact_mad, x.bas, x.haut, x.episodes))
    if pd.notna(r.seuil_bas):
        sortie.append(("Comparaison prudente", r.seuil_mad, r.seuil_bas, r.seuil_haut, r.seuil_episodes))
    if "prudente" in pire.index and pd.notna(pire.loc["prudente"].bas):
        x = pire.loc["prudente"]
        sortie.append(("Prudente + pire cas", x.impact_mad, x.bas, x.haut, x.episodes))
    return sortie if len(sortie) > 1 else None


def page_lancer():
    st.title("Quelle promo lancer en premier ?")
    score, pred = (dn.charger_table(n, dn.version(n)) for n in ("valeur_promo", "valeur_promo_pred"))
    if score is None or pred is None:
        st.info("results/valeur_promo.parquet n'existe pas encore : lancer run_all.py.")
        return
    score = score[(score.famille == "moyenne") & (score.perimetre == "tous")].set_index("methode")
    modeles = [m for m in ("LightGBM", "TabPFN v2") if m in score.index and f"{m} (moyenne)" in pred]
    if not modeles or "Règle segment" not in score.index:
        st.warning("Comparaison indisponible. Recalculer les résultats du classement.")
        return
    st.caption("Test historique de 2017 · Deux canaux, tous clients, y compris CUST000059. "
               "Le graphique global reste fixe. Les filtres s’appliquent à la liste en dessous.")
    if "TabPFN v2" in modeles:
        st.caption("Built with PriorLabs-TabPFN")
    m = st.radio("Modèle", modeles, horizontal=True, label_visibility="collapsed")
    x = score.loc[m]
    st.markdown(f"Les 20 % de promos que le modèle met en tête ont valu **{g.fr(x.valeur_top)} MAD** en moyenne, contre **{g.fr(x.valeur_moyenne)} MAD** pour l’ensemble.",
                help=f"Le modèle classe les promos avant leur lancement. Testé sur {g.fr(x.n_obs)} promos de 2017 qu'il n'avait jamais vues.\n\n"
                     f"Il sert à classer, pas à promettre un montant : il se trompe de {g.fr(x.mae)} MAD par promo en moyenne.")
    tracer(g.classement(score.loc[[m, "Règle segment"]], x.valeur_moyenne), "Que valent les promos mises en tête ?",
           INFO_FOURCHETTE + " Règle simple : la valeur moyenne passée du même type de promo.", "MAD par promo")
    st.subheader("Les promos de 2017, classées par le modèle", help="La liste suit votre sélection. La valeur mesurée est notre estimation.")
    part = st.slider("Part des promos que je peux lancer (%)", 5, 100, 20, 5)
    t = dn.classer_selection(pred, sel, m, part)
    if t.empty:
        st.info("Aucune promo mesurable de 2017 dans cette sélection.")
        return
    u = t[t.poids > 0]
    n = u.poids.sum()
    tuiles({"Promos retenues (équivalent)": f"{n:.2f} sur {len(t)}".replace(".", ","),
            "Moyenne des choisies (MAD)": g.fr((u.y * u.poids).sum() / n, signe=True),
            "Moyenne de toutes (MAD)": g.fr(t.y.mean(), signe=True)})
    st.caption("Les places à la limite sont partagées entre ex æquo. Le poids indique la fraction retenue pour la moyenne.")
    if n < 30:
        st.caption("Moins de 30 promos retenues en équivalent. Moyenne peu fiable.")
    montrer_table(pd.DataFrame({"Rang": u.rang, "Poids (%)": (100 * u.poids).round(2),
                               "Client": u.CodeClient, "Promo": [nommer(*k) for k in zip(u.TYPE_CANAL, u.BRAND, u.mecanique)],
                               "Semaine": u.semaine_debut.dt.strftime("%d/%m/%Y"), "Score du modèle (MAD)": u[f"{m} (moyenne)"].round(),
                               "Revenu estimé ensuite (MAD)": u.y.round()}), hide_index=True, width="stretch", height=360)


def afficher_test_1(d, seuil):
    """Même KPI, mêmes épisodes, deux références."""
    st.subheader("La décision tient-elle si on change la comparaison ?", help="Test 1 : même calcul, mêmes épisodes. Seule la comparaison change.\n\n" + INFO_REFERENCES)
    for paire in dn.TESTS_1:
        if not set(paire) <= set(d.reference):
            continue
        y = d[d.reference.isin(paire)].dropna(subset=["impact_mad"])
        y = y[y.groupby("id_episode").reference.transform("size") == 2]
        r = [resumer(y[y.reference == nom]) for nom in paire]
        decisions = [decider(x["bas"], x["haut"], seuil) for x in r]
        theme.duel([(dn.REFERENCES[nom], x, g.fr(v["total"], signe=True)) for nom, x, v in zip(paire, decisions, r)], comparer_references(decisions))


def tableau_decisions(d, colonne, seuil):
    lignes = []
    for (groupe, ref), x in d.groupby([colonne, "reference"]):
        r = resumer(x)
        nom = NOM_CANAL.get(groupe) or NOM_MECA.get(groupe) or str(groupe)
        lignes.append({"groupe": nom, "reference": dn.REFERENCES.get(ref, ref), "cle_reference": ref,
                       "decision": decider(r["bas"], r["haut"], seuil), **r})
    return pd.DataFrame(lignes)


def afficher_postes(d):
    """Pertes et gains bruts des autres marques, creux et part des épisodes où il est inconnu."""
    if d.empty or "pertes_autres" not in d:
        return
    tuiles({"Baisse après (MAD)": g.fr(d.creux.sum()), "Baisse inconnue": f"{g.fr(100 * d.creux.isna().mean())} %",
            "Pertes ailleurs (MAD)": g.fr(d.pertes_autres.sum()), "Gains ailleurs (MAD)": g.fr(d.gains_autres.sum())},
           {"Baisse après (MAD)": "Ventes en moins dans les semaines qui suivent, retirées du gain. Négatif = ventes en plus.",
            "Baisse inconnue": "Part des épisodes où une autre promo commence aussitôt : la baisse ne se voit pas, donc elle n'est pas retirée.",
            "Pertes ailleurs (MAD)": "Sur les marques sans promo du même client, les mêmes semaines. On retire pertes moins gains, "
                                             f"soit {g.fr(d.cannibalisation.sum(), signe=True)} MAD."})
    t = dn.charger_table("postes_fragiles", dn.version("postes_fragiles"))
    if t is None or not all(len(f[c]) == 1 for c in ("canaux", "marques", "mecaniques")):
        return
    t = t[(t.TYPE_CANAL == f["canaux"][0]) & (t.BRAND == f["marques"][0]) & (t.mecanique == f["mecaniques"][0])]
    if t.empty:
        return
    with st.expander("Et si on prend le pire cas ?"):
        st.markdown("**Le total selon l'hypothèse**", help=f"Sans {dn.GRAND_CLIENT}, 4 semaines après, toute la période. Officielle : toutes les commandes sans promo. "
                    "Prudente : seulement celles de même taille, donc moins d'épisodes.")
        montrer_table(pd.DataFrame({"Référence": t.reference, "Version": t.version, "Total (MAD)": t.impact_mad.round(), "IC bas": t.bas.round(),
                                   "IC haut": t.haut.round(), "Décision": t.decision}), hide_index=True, width="stretch")


def afficher_recommandation():
    """Décision finale de l'équipe par segment, après les contrôles de l'audit. Suit canal, marque et type de promo."""
    t = dn.charger_table("recommandation", dn.version("recommandation"))
    if t is None:
        st.info("results/recommandation.parquet n'existe pas encore : lancer run_all.py.")
        return
    t = t[t.TYPE_CANAL.isin(f["canaux"]) & t.BRAND.isin(f["marques"]) & t.mecanique.isin(f["mecaniques"])]
    if t.empty:
        st.info("Aucun segment de 30 épisodes ou plus dans cette sélection.")
        return
    st.subheader("La recommandation finale de l'équipe", help="Il faut un gain face aux commandes sans promo, un gain face à des commandes de même taille (calcul prudent), "
                 "un résultat qui n'est pas dû au hasard, et la même décision avec toutes les comparaisons.\n\n"
                 f"Toujours sans {dn.GRAND_CLIENT}, sur toute la période. Les deux montants ne portent pas sur les mêmes épisodes.")
    montrer_table(pd.DataFrame({
        "Promo": t.TYPE_CANAL.map(NOM_CANAL) + " · " + t.BRAND + " · " + t.mecanique.map(NOM_MECA), "Décision": t.decision.str.capitalize(),
        "Statut": t.statut.str.capitalize(), "Officiel (MAD)": t.officiel_mad.round(), "Prudent (MAD)": t.seuil_mad.round(),
        "Pourquoi": t.raison.map(raison_simple)}), hide_index=True, width="stretch")


def afficher_stabilite():
    """Toutes les références d'un coup, par canal × marque × type de promo. Suit les filtres qui existent dans la table."""
    t = dn.charger_table("stabilite", dn.version("stabilite"))
    if t is None:
        st.info("results/stabilite.parquet n'existe pas encore : lancer run_all.py.")
        return
    version = "sans_" if f["sans_grand_client"] else "avec_"
    t = t[t.version.str.startswith(version) & t.TYPE_CANAL.isin(f["canaux"]) & t.BRAND.isin(f["marques"])
          & t.mecanique.isin(f["mecaniques"])]
    if t.empty:
        st.info("Aucun segment de 30 épisodes ou plus dans cette sélection.")
        return
    segments = t.drop_duplicates(["TYPE_CANAL", "BRAND", "mecanique"])
    compte = segments.stabilite.value_counts()
    noms = t.TYPE_CANAL.map(NOM_CANAL) + " · " + t.BRAND + " · " + t.mecanique.map(NOM_MECA)
    st.subheader("La même décision avec toutes les comparaisons ?", help="**Robuste** : toutes les comparaisons donnent la même décision. **Fragile** : elle change.\n\n"
                 f"**Insuffisant** ou **incertain** : moins de {CLIENTS_MIN} clients. Promos de 30 épisodes ou plus, toute la période.")
    st.markdown(" · ".join(f"{n} : **{compte.get(x, 0)}**" for x, n in (("Robuste", "Robustes"), ("Fragile", "Fragiles"), ("Non concluant", "Incertains"))))
    tracer(g.matrice_stabilite(t, noms, CLIENTS_MIN))


def page_groupes():
    st.title("Quels clients répondent aux promos ?")
    t = dn.charger_table("segments_clients", dn.version("segments_clients"))
    if t is None:
        st.info("results/segments_clients.parquet n'existe pas encore : lancer run_all.py.")
        return
    tous, sans = (t[t.version == v].set_index("groupe") for v in ("tous", f"sans_{dn.GRAND_CLIENT}"))
    bascules = [x for x in tous.index if tous.decision[x] != sans.decision[x]]
    for x in bascules:
        st.warning(f"**{x.capitalize()}** : la décision dépend d'un seul client ({dn.GRAND_CLIENT}).")
    tracer(g.impact_groupes(t), "Revenu net par groupe de clients", "**Dépendants** : au moins 80 % de leur chiffre d’affaires en promotion.\n\n"
           "**Occasionnels** : achètent moins d'une semaine sur deux.\n\n**Réguliers sans promo** : fréquents, moins de 50 % du chiffre d’affaires en promotion, coefficient de variation au plus égal à 1.\n\n"
           f"**Opportunistes** : les autres clients fréquents.\n\n{g.fr(tous.nb_calculables.sum())} épisodes mesurés sur {g.fr(tous.nb_episodes.sum())}. Ne suit pas la sélection, "
           "et ne s'additionne pas avec la page Décider.", "MAD",
           puces_decision(t.decision) + [("Tous les clients", g.ENCRE, True), ("Sans le plus gros", g.ENCRE, False)])
    montrer_table(pd.DataFrame({
        "Groupe": [x.capitalize() for x in tous.index], "Clients": tous.nb_clients.to_numpy(),
        "Part du CA": [g.fr(100 * x, 1) + " %" for x in tous.part_ca],
        "Épisodes mesurés": [f"{g.fr(a)} sur {g.fr(b)}" for a, b in zip(tous.nb_calculables, tous.nb_episodes)],
        "Impact (MAD)": [g.fr(x, signe=True) for x in tous.impact_mad],
        "Fourchette (MAD)": [f"{g.fr(a, signe=True)} à {g.fr(b, signe=True)}" for a, b in zip(tous.ic95_bas, tous.ic95_haut)],
        "Décision": tous.decision.str.capitalize().to_numpy(), "Sans le plus gros client": sans.decision.str.capitalize().to_numpy()}), hide_index=True, width="stretch")
    afficher_groupes_promo()


def afficher_groupes_promo():
    """Quelle promo pour quel groupe ? Suit canal, marque, type de promo et la case du plus gros client."""
    st.subheader("Quelle promo pour quel groupe ?", help=f"Le nombre est le gain en MAD par épisode. Insuffisant : moins de {CLIENTS_MIN} clients. Case vide : aucun épisode.")
    t = dn.charger_table("groupes_promo", dn.version("groupes_promo"))
    if t is None:
        st.info("results/groupes_promo.parquet n'existe pas encore : lancer run_all.py.")
        return
    ref = st.selectbox("Comparer la promo à", list(dn.REFERENCES), format_func=dn.REFERENCES.get, help=INFO_REFERENCES)
    version = f"sans_{dn.GRAND_CLIENT}" if f["sans_grand_client"] else "tous"
    t = t[(t.version == version) & (t.reference == ref) & t.TYPE_CANAL.isin(f["canaux"]) & t.BRAND.isin(f["marques"])
          & t.mecanique.isin(f["mecaniques"])]
    if t.empty:
        st.info("Aucun épisode dans cette sélection.")
        return
    tracer(g.matrice_groupes(t, t.TYPE_CANAL.map(NOM_CANAL) + " · " + t.BRAND + " · " + t.mecanique.map(NOM_MECA)))


TOUTES, ZERO, REGLE_ACHAT = "tous", "Toujours zéro", "Moyenne 4 achats sans promo"


def page_modele():
    st.title("Le modèle fait-il mieux qu'une règle simple ?")
    achats = dn.charger_table("test2_placebo", dn.version("test2_placebo"))
    if achats is not None:
        afficher_test_achats(achats[achats.perimetre == TOUTES])
    st.subheader("Sur toutes les semaines : à lire avec prudence")
    detail = dn.charger_table("test2_detail", dn.version("test2_detail"))
    if detail is not None:
        zero = detail[(detail.methode == ZERO) & (detail.perimetre == TOUTES) & (detail.horizon == 1)].iloc[0]
        st.warning(f"Répondre toujours zéro donne {g.fr(zero.mae, 1)} MAD d'erreur : ici, une petite erreur ne prouve rien.")
    tracer(g.erreurs(test2), "Erreur sur toutes les semaines", "La plupart des semaines sont vides, donc prévoir trop bas réduit l'erreur sans être utile.\n\n"
           f"{test2.periode_test.iloc[0]}. {g.fr(test2.n_obs.iloc[0])} semaines, les mêmes pour toutes les méthodes. Ne suit pas la sélection.", "MAD", PUCES_MODELE)
    if test2.methode.str.contains("TabPFN").any() or (achats is not None and achats.methode.str.contains("TabPFN").any()):
        st.caption("Built with PriorLabs-TabPFN")


def afficher_test_achats(t):
    """Le test utile : prédire le montant quand le client achète sans promo."""
    t = t[t.methode.str.contains("si achat") | (t.methode == REGLE_ACHAT)].assign(
        type=lambda d: d.methode.eq(REGLE_ACHAT).map({True: "regle", False: "modele"}))
    modele, regle = t[t.type == "modele"].sort_values("mae").iloc[0], t[t.type == "regle"].iloc[0]
    if modele.ecart_haut < 0:
        verdict = f"Sur les achats, {modele.methode.replace(' si achat', '')} fait mieux que la règle simple."
    elif modele.ecart_bas > 0:
        verdict = "Sur les achats, la règle simple fait mieux que les modèles."
    else:
        verdict = "Sur les achats, la règle simple fait aussi bien que les modèles."
    st.subheader(verdict)
    tracer(g.erreurs(t), "Erreur quand le client achète", f"Plus à gauche = meilleur. {INFO_FOURCHETTE}\n\nÉcart avec la règle simple : {g.fr(modele.ecart, 1, True)} MAD, "
           f"de {g.fr(modele.ecart_bas, 1, True)} à {g.fr(modele.ecart_haut, 1, True)}.\n\n{g.fr(modele.n_obs)} achats sans promo de 2017, {modele.nb_clients} clients.", "MAD", PUCES_MODELE)


st.set_page_config("ArteDrink : décider d'une promo", "🥤", layout="wide")
st.markdown(theme.CSS, unsafe_allow_html=True)
requis = ("panel", "episodes", "impact_episodes", "impact_controle", "recommandation", "test2")
manque = [n + ".parquet" for n in requis if dn.version(n) is None]
if manque:
    st.error("Calcul incomplet. Fichiers manquants dans results/ — " + ", ".join(manque) +
             ". Relancer python run_all.py --data data/ et attendre la fin du calcul.")
    st.stop()
v_impact, v_controle, v_test2 = dn.version("impact_episodes"), dn.version("impact_controle"), dn.version("test2")
panel, episodes, profils = dn.charger_base(dn.version("panel"), dn.version("episodes"))
impact, test2 = dn.charger_impact(v_impact, v_controle, dn.version("episodes")), dn.charger_test2(v_test2)

page = st.navigation([
    st.Page(page_decider, title="Décider", icon=":material/task_alt:", default=True), st.Page(page_comparer, title="Comparer", icon=":material/bar_chart:"),
    st.Page(page_filtrer, title="Filtrer", icon=":material/filter_alt:"), st.Page(page_lancer, title="Prochaine promo", icon=":material/rocket_launch:"),
    st.Page(page_groupes, title="Groupes de clients", icon=":material/group:"), st.Page(page_modele, title="Modèle", icon=":material/model_training:")],
    position="top")
f = filtres(episodes, panel)
sel = dn.filtrer_episodes(episodes, f)
if sel.empty and page.title not in ("Modèle", "Groupes de clients", "Prochaine promo"):
    st.warning("Aucun épisode de promo dans cette sélection. Élargir les filtres.")
    st.stop()
# valeur_gratuit existe dans les deux tables : celle d'impact_episodes fait foi.
imp = impact.merge(sel.drop(columns="valeur_gratuit"), on="id_episode", validate="m:1")
page.run()
