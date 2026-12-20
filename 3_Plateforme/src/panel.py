"""Panel client × marque × semaine ISO et épisodes de promo."""
import numpy as np
import pandas as pd

CLE = ["CodeClient", "BRAND"]
CLE_SEM = CLE + ["semaine"]
FENETRE_AVANT = 4
FENETRES_APRES = (4, 8)  # 4 semaines en principal, 8 en sensibilité
DEBUT_INCOMPLET = pd.Timestamp("2018-03-01")
MOIS_ETE = (6, 7, 8)
SEMAINE = pd.Timedelta(days=7)


def lundi(dates):
    return dates - pd.to_timedelta(dates.dt.weekday, unit="D")


def calendrier(evenements, semaines):
    """Drapeaux par semaine ; Ramadan et Aïd viennent uniquement de calendar_events.csv."""
    ev = evenements.assign(date=pd.to_datetime(evenements.date))
    debuts = ev.loc[ev.event == "Ramadan start", "date"].sort_values()
    fins = ev.loc[ev.event == "Ramadan end", "date"].sort_values()
    jours = pd.DataFrame({"date": pd.date_range(semaines.min(), semaines.max() + pd.Timedelta(days=6))})
    ramadan = np.zeros(len(jours), dtype=bool)
    for debut, fin in zip(debuts, fins):
        ramadan = ramadan | jours.date.between(debut, fin).to_numpy()
    aid = jours.date.isin(ev.loc[ev.event.isin(["Eid al-Fitr", "Eid al-Adha"]), "date"])
    cal = (jours.assign(semaine=lundi(jours.date), r=ramadan, a=aid)
           .groupby("semaine", as_index=False).agg(jours_ramadan=("r", "sum"), flag_aid=("a", "max")))
    iso = cal.semaine.dt.isocalendar()
    jeudi = cal.semaine + pd.Timedelta(days=3)  # une semaine ISO appartient au mois de son jeudi
    return cal.assign(annee_iso=iso.year.astype(int), semaine_iso=iso.week.astype(int),
                      flag_ramadan=cal.jours_ramadan > 0, flag_ete=jeudi.dt.month.isin(MOIS_ETE),
                      flag_mois_incomplet=cal.semaine + pd.Timedelta(days=6) >= DEBUT_INCOMPLET)


def dominante(lignes, cles, colonne, poids):
    """Valeur de `colonne` qui pèse le plus pour chaque clé (égalité : ordre alphabétique)."""
    somme = lignes.dropna(subset=[colonne]).groupby(cles + [colonne], as_index=False)[poids].sum()
    tri = somme.sort_values(cles + [poids, colonne], ascending=[True] * len(cles) + [False, True])
    return tri.drop_duplicates(cles)[cles + [colonne]]


def grille(v):
    """Toutes les semaines, du 1er achat client × marque au dernier achat du client (zéros inclus)."""
    fin = v.groupby("CodeClient").semaine.max()
    debut = v.groupby(CLE).semaine.min().reset_index()
    debut = debut.assign(semaine=[pd.date_range(d, fin[c], freq="7D")
                                  for c, d in zip(debut.CodeClient, debut.semaine)])
    return debut.explode("semaine", ignore_index=True).astype({"semaine": "datetime64[ns]"})


def construire_panel(lignes, evenements):
    v = lignes.assign(semaine=lundi(lignes.date), brut=lignes.CA_NET + lignes.REMISE,
                      ca_promo=lignes.CA_NET.where(lignes.promo, 0.0),
                      ca_retours=lignes.CA_NET.where(lignes.QTE_PACK < 0, 0.0))
    agg = v.groupby(CLE_SEM, as_index=False).agg(
        ca_net=("CA_NET", "sum"), qte_pack=("QTE_PACK", "sum"), qte_gratuit=("QTE_GRATUIT", "sum"),
        valeur_gratuit=("valeur_gratuit", "sum"), remise=("REMISE", "sum"), ca_promo=("ca_promo", "sum"),
        ca_retours=("ca_retours", "sum"), nb_lignes=("CA_NET", "size"),
        flag_promo=("promo", "max"), flag_promo_officielle=("promo_officielle", "max"),
        flag_promo_article=("promo_article", "max"), flag_promo_mix=("promo_mix", "max"),
        nb_codes=("code_promo", "nunique"), nb_mecaniques=("mecanique", "nunique"))
    # Code dominant d'abord, puis la mécanique dominante de CE code : les deux restent cohérents.
    code = dominante(v, CLE_SEM, "code_promo", "brut")
    meca = dominante(v.merge(code, on=CLE_SEM + ["code_promo"]), CLE_SEM, "mecanique", "brut")
    agence = dominante(v.assign(poids=1), ["CodeClient", "semaine"], "BRANCH_CODE", "poids")
    p = (grille(v).merge(agg, on=CLE_SEM, how="left", validate="1:1")
         .merge(code, on=CLE_SEM, how="left", validate="1:1")
         .merge(meca, on=CLE_SEM, how="left", validate="1:1")
         .merge(agence, on=["CodeClient", "semaine"], how="left", validate="m:1")
         .merge(v[["CodeClient", "TYPE_CANAL"]].drop_duplicates(), on="CodeClient", how="left", validate="m:1")
         .merge(calendrier(evenements, v.semaine), on="semaine", how="left", validate="m:1")
         .sort_values(CLE_SEM, ignore_index=True))
    drapeaux = [c for c in agg if c.startswith("flag_")]
    nombres = [c for c in agg if c not in CLE_SEM + drapeaux]
    p = p.assign(flag_achat=p.nb_lignes.notna(), **{c: p[c].fillna(0) for c in nombres},
                 **{c: p[c].eq(True) for c in drapeaux})
    # Semaine sans achat : on garde la dernière agence connue du client.
    agence_client = (p.drop_duplicates(["CodeClient", "semaine"]).sort_values(["CodeClient", "semaine"])
                     .set_index(["CodeClient", "semaine"]).BRANCH_CODE
                     .groupby("CodeClient").transform(lambda s: s.ffill().bfill()).astype(int).reset_index())
    p = p.drop(columns="BRANCH_CODE").merge(agence_client, on=["CodeClient", "semaine"], validate="m:1")
    return p.astype({"nb_lignes": int, "nb_codes": int, "nb_mecaniques": int})


def fenetre(panel, bornes, nom, debut, fin):
    """Somme le CA de chaque épisode entre deux décalages de semaines (bornes incluses)."""
    x = bornes.merge(panel[CLE_SEM + ["ca_net", "flag_promo", "flag_mois_incomplet"]], on=CLE)
    x = x[(x.semaine >= x[debut]) & (x.semaine <= x[fin])]
    return x.groupby("id_episode").agg(**{
        f"ca_{nom}": ("ca_net", "sum"), f"nb_sem_{nom}": ("semaine", "size"),
        f"nb_sem_promo_{nom}": ("flag_promo", "sum"), f"nb_sem_incompletes_{nom}": ("flag_mois_incomplet", "sum")})


def construire_episodes(panel):
    """Épisode = semaines ISO consécutives avec le même code promo dominant, pour un client × marque."""
    pr = panel[panel.flag_promo].sort_values(CLE_SEM)
    prec = pr.groupby(CLE)[["semaine", "code_promo"]].shift()
    nouveau = (pr.semaine - prec.semaine != SEMAINE) | (pr.code_promo != prec.code_promo)
    ep = pr.assign(id_episode=nouveau.cumsum()).groupby("id_episode").agg(
        CodeClient=("CodeClient", "first"), BRAND=("BRAND", "first"), TYPE_CANAL=("TYPE_CANAL", "first"),
        BRANCH_CODE=("BRANCH_CODE", "first"), code_promo=("code_promo", "first"),
        mecanique=("mecanique", "first"), semaine_debut=("semaine", "min"), semaine_fin=("semaine", "max"),
        nb_semaines=("semaine", "size"), ca_pendant=("ca_net", "sum"), qte_pack=("qte_pack", "sum"),
        qte_gratuit=("qte_gratuit", "sum"), valeur_gratuit=("valeur_gratuit", "sum"), remise=("remise", "sum"),
        flag_promo_article=("flag_promo_article", "max"), flag_promo_mix=("flag_promo_mix", "max"),
        flag_promo_officielle=("flag_promo_officielle", "max"), flag_ramadan=("flag_ramadan", "max"),
        flag_aid=("flag_aid", "max"), flag_ete=("flag_ete", "max"),
        flag_mois_incomplet=("flag_mois_incomplet", "max")).reset_index()
    ep = ep.assign(avant_debut=ep.semaine_debut - FENETRE_AVANT * SEMAINE, avant_fin=ep.semaine_debut - SEMAINE,
                   apres_debut=ep.semaine_fin + SEMAINE,
                   **{f"apres_fin_{n}": ep.semaine_fin + n * SEMAINE for n in FENETRES_APRES})
    fenetres = [("avant", "avant_debut", "avant_fin")] + [
        (f"apres_{n}", "apres_debut", f"apres_fin_{n}") for n in FENETRES_APRES]
    for nom, debut, fin in fenetres:
        ep = ep.merge(fenetre(panel, ep[["id_episode", debut, fin] + CLE], nom, debut, fin),
                      on="id_episode", how="left", validate="1:1")
    ep = ep.assign(**{c: ep[c].fillna(0) for c in ep if c.startswith(("ca_a", "nb_sem_"))})
    tailles = [("avant", FENETRE_AVANT)] + [(f"apres_{n}", n) for n in FENETRES_APRES]
    # complete = toutes les semaines existent hors mars 2018 ; propre = en plus, aucune autre promo dedans
    complet = {f"{nom}_complete": (ep[f"nb_sem_{nom}"] == n) & (ep[f"nb_sem_incompletes_{nom}"] == 0)
               for nom, n in tailles}
    propre = {f"{nom}_propre": complet[f"{nom}_complete"] & (ep[f"nb_sem_promo_{nom}"] == 0) for nom, _ in tailles}
    return ep.assign(**complet, **propre).drop(columns=[f"nb_sem_incompletes_{nom}" for nom, _ in tailles])
