"""KPI dictionary (XLSX) : définition, formule, sources, hypothèses, limites, action, et valeur calculée sur results/."""
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from clean import charger

RACINE = Path(__file__).resolve().parents[1]
REFERENCE, VERSION_HAUTE, FENETRE, EXCLU = "commande", "modele_achat", 4, "CUST000059"
CAS = {"TYPE_CANAL": "INDIRECT", "BRAND": "SLV", "mecanique": "DISCOUNT"}
NOM_CAS = "Remises SLV, grossistes"
LIGNES_MIN = 20       # lignes par code promo pour connaître son palier minimum
SEUIL_DEPENDANCE = 0.9
COLONNES = ["KPI", "Définition", "Formule", "Sources", "Hypothèses", "Limites", "Action déclenchée",
            "Valeur : toutes promos", f"Valeur : {NOM_CAS}"]
LARGEURS = [24, 42, 46, 40, 42, 46, 46, 30, 30]
A_CALCULER = "à calculer"
NOMS_REF = {"semaine_moyenne": "semaine moyenne", "saison": "saison", "commande": "commandes sans promo",
            "modele": "modèle ML", "modele_achat": "modèle ML si achat"}


def fr(x, d=0):
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",").replace("-", "−")


def mad(r, c="total"):
    return f"{fr(r[c])} MAD [{fr(r[c + '_bas'])} ; {fr(r[c + '_haut'])}]"


def effet_seuil(dossier):
    """Part des lignes « unités gratuites » (promo article) commandées exactement au plus petit palier vu pour le code."""
    v = charger(dossier)["sales_rows"]
    v = v[(v.QTE_PACK > 0) & v.PROMO_CODE_ARTICLE.notna() & (v.b_PROMOTYPE == "FREEGOODS")]
    code = v.groupby("PROMO_CODE_ARTICLE").QTE_PACK
    v = v.assign(au_palier=v.QTE_PACK == code.transform("min"))[code.transform("size") >= LIGNES_MIN]
    cas = v[(v.TYPE_CANAL == CAS["TYPE_CANAL"]) & (v.BRAND == CAS["BRAND"])]
    return pd.DataFrame({"perimetre": ["tous", "cas"], "part_au_palier": [v.au_palier.mean(), cas.au_palier.mean()],
                         "lignes": [len(v), len(cas)]})


def choisir(table, perimetre, **segment):
    """La ligne unique d'un segment ; « Tous » pour chaque dimension non précisée."""
    filtre = {"TYPE_CANAL": "Tous", "BRAND": "Tous", "mecanique": "Tous", **segment}
    t = table[(table.fenetre_apres == FENETRE) & (table.perimetre == perimetre)]
    for c, v in filtre.items():
        t = t[t[c] == v]
    return t


def groupes_clients(sortie):
    """Part du CA net faite en promo, par client et par groupe (seuils de groupe dans segments_clients.py)."""
    from segments_clients import GROUPES, profiler  # import tardif : seul ce KPI a besoin de plotly

    t = profiler(pd.read_parquet(sortie / "panel.parquet")).drop(index=EXCLU, errors="ignore")
    g = t.groupby("groupe")[["ca_promo", "ca_net"]].sum()
    tous = " ; ".join(f"{n} ({(t.groupe == n).sum()} clients) : {fr(100 * g.ca_promo[n] / g.ca_net[n])} %" for n in GROUPES if n in g.index)
    cas = t[t.TYPE_CANAL == CAS["TYPE_CANAL"]].part_ca_promo
    return [tous, f"Grossistes, toutes marques : client médian à {fr(100 * cas.median())} % (de {fr(100 * cas.min())} % à {fr(100 * cas.max())} %)"]


def stabilite(sortie):
    """Part des décisions disponibles (référence × fenêtre) égales à la décision la plus fréquente du segment."""
    t = pd.read_parquet(sortie / "stabilite.parquet")
    t = t[(t.version == f"sans_{EXCLU}") & t.decision.notna()]
    s = t[t.stabilite != "Non concluant"].groupby(list(CAS)).decision.agg(lambda d: d.value_counts().max() / len(d))
    flous = t[t.stabilite == "Non concluant"].groupby(list(CAS)).ngroups
    n = t.groupby(list(CAS)).size()
    cas = tuple(CAS.values())
    return [f"{(s == 1).sum()} segments sur {len(s)} à 100 % ; le plus bas à {fr(100 * s.min())} % ; {flous} autres non concluants (moins de 5 clients mesurés)",
            f"{fr(100 * s[cas])} % ({n[cas]} combinaisons)"]


def mesurables(sortie):
    """Part des épisodes (hors mars 2018) dont l'impact est calculable, par référence, à 4 semaines."""
    d = pd.concat([pd.read_parquet(sortie / f"{n}.parquet") for n in ("impact_episodes", "impact_controle")])
    e = pd.read_parquet(sortie / "episodes.parquet")[["id_episode", "CodeClient", "flag_mois_incomplet", *CAS]]
    e = e[~e.flag_mois_incomplet & (e.CodeClient != EXCLU)]
    d = d[d.fenetre_apres == FENETRE].merge(e, on="id_episode", validate="m:1")
    cas = d[(d[list(CAS)] == pd.Series(CAS)).all(axis=1)]
    return [" ; ".join(f"{NOMS_REF[r]} : {fr(100 * v)} %" for r, v in x.groupby("reference").impact_mad.apply(lambda i: i.notna().mean()).items())
            for x in (d, cas)]


def si_present(sortie, fichier, calcul):
    return calcul(sortie) if (sortie / f"{fichier}.parquet").exists() else [A_CALCULER] * 2


def valeurs(sortie):
    """Pour chaque KPI : (valeur toutes promos, valeur du cas). Référence officielle : commandes sans promo, sinon semaine moyenne."""
    impact, panel = (pd.read_parquet(sortie / f"{n}.parquet") for n in ("impact", "panel"))
    reference = REFERENCE if impact.reference.eq(REFERENCE).any() else "semaine_moyenne"
    t = impact[impact.reference == reference]
    lignes = [choisir(t, f"sans_{EXCLU}", **s).iloc[0] for s in ({}, CAS)]
    p = panel[~panel.flag_mois_incomplet & (panel.CodeClient != EXCLU)]
    dep = []
    for x in (p, p[(p.TYPE_CANAL == CAS["TYPE_CANAL"]) & (p.BRAND == CAS["BRAND"])]):
        c = x.groupby("CodeClient")[["ca_promo", "ca_net"]].sum()
        n = (c.ca_promo / c.ca_net >= SEUIL_DEPENDANCE).sum()
        dep.append(f"{fr(100 * c.ca_promo.sum() / c.ca_net.sum(), 1)} % du CA en promo ; {n} client{'s' if n > 1 else ''} sur {len(c)} à 90 % ou plus")
    seuil = sortie / "effet_seuil.parquet"
    s = pd.read_parquet(seuil).part_au_palier.tolist() if seuil.exists() else None
    test2 = sortie / "test2.parquet"
    mae = A_CALCULER
    if test2.exists():
        m = pd.read_parquet(test2).set_index("methode")
        mae = " ; ".join(f"{n} : {fr(r.mae, 1)} MAD [{fr(r.mae_bas, 1)} ; {fr(r.mae_haut, 1)}]" for n, r in m.iterrows())
        if any("TabPFN" in str(n) for n in m.index):
            mae += "\nBuilt with PriorLabs-TabPFN"
    ratio = lambda f, d=1, u=" %", k=100: [fr(k * f(r), d) + u for r in lignes]  # noqa: E731
    return reference, {
        "impact": [mad(r) for r in lignes],
        "hausse": ratio(lambda r: r.surplus / r.ca_reference, 0),
        "creux": [f"{fr(r.creux)} MAD ; inconnu pour {fr(100 * r.part_creux_inconnu)} % des épisodes mesurés" for r in lignes],
        "anticipation": ratio(lambda r: r.creux / r.surplus),
        "cannibalisation": [f"{x} : pertes {fr(r.pertes_autres)} MAD, gains {fr(r.gains_autres)} MAD, solde {fr(r.cannibalisation)} MAD"
                            for x, r in zip(ratio(lambda r: r.cannibalisation / r.surplus), lignes)],
        "gratuits": [f"{fr(r.valeur_gratuit)} MAD" for r in lignes],
        "par_dirham": ratio(lambda r: r.total / r.remise, 2, " MAD", 1),
        "dependance": dep,
        "seuil": [f"{fr(100 * x, 1)} % des lignes" for x in s] if s else [A_CALCULER] * 2,
        "mae": [mae, "Mêmes méthodes"],
        "groupes": si_present(sortie, "segments_clients", groupes_clients),
        "stabilite": si_present(sortie, "stabilite", stabilite),
        "mesurables": mesurables(sortie),
    }


PANEL, EPIS, IMPACT = "results/panel.parquet", "results/episodes.parquet", "results/impact_episodes.parquet et impact_controle.parquet"
KPIS = [
    ("impact", "Revenu net incrémental (MAD)",
     "Ventes en plus associées à une promo, une fois retirés le creux d'après, les ventes perdues ailleurs et les unités gratuites. Ce n'est pas un profit.",
     "Σ épisodes (CA net pendant − référence) − creux − cannibalisation − valeur des unités gratuites",
     f"sales_rows (CA_NET), invoice_lines (gratuits), {IMPACT}",
     "La référence dit ce que le client aurait acheté sans promo. Fenêtre d'après de 4 semaines. Chaque semaine compte une seule fois.",
     "Association, pas cause. Dépend de la référence (test 1). Une grosse commande déclenche la promo par son seuil : une partie du gain peut venir de là.",
     "Fourchette au-dessus de 0 : PROLONGER, sous réserve des coûts et des marges. Fourchette qui contient 0 : MODIFIER. Fourchette sous 0 : ARRÊTER. La décision finale ajoute trois contrôles : onglet Recommandations."),
    ("hausse", "Hausse pendant la promo (%)", "Ventes pendant la promo comparées à la référence, avant toute déduction.",
     "(CA net pendant − référence) ÷ référence", IMPACT, "Mêmes hypothèses que le revenu net incrémental.",
     "Surestime la valeur : ignore le creux, les autres marques et les gratuits. Explose quand la référence est proche de 0.",
     "Forte hausse mais faible revenu net : chercher où la valeur se perd avant de renouveler."),
    ("creux", "Creux d'après-promo (MAD)", "Ventes en moins dans les semaines qui suivent la promo. Négatif = ventes en plus.",
     "Σ (référence − CA net) sur 4 semaines après, arrêt si une nouvelle promo commence", f"{EPIS}, {IMPACT}",
     "4 semaines en principal, 8 en vérification.", "Creux non démontré sur l'ensemble des promos : l'intervalle du test de fenêtre contient 0. Inconnu pour une partie des promos, quand la suivante commence aussitôt : il n'est alors pas retiré.",
     "Creux net et répété : espacer les promos ou plafonner les quantités."),
    ("anticipation", "Taux d'achat anticipé (%)", "Part du gain pendant la promo reprise par le creux qui suit.",
     "Creux ÷ (CA net pendant − référence)", IMPACT, "Le creux vient d'un stock constitué pendant la promo.",
     "On ne voit pas les stocks des clients. Un taux négatif veut dire qu'aucune reprise n'apparaît.",
     "Au-dessus de 30 % (seuil proposé, à valider) : réduire la durée ou la quantité maximale."),
    ("cannibalisation", "Taux de cannibalisation (%)", "Part du gain perdue sur les autres marques ArteDrink du même client, les mêmes semaines.",
     "Σ (référence − CA net) des autres marques hors promo ÷ (CA net pendant − référence)", f"{PANEL}, {IMPACT}",
     "Partagé à parts égales entre les promos du client la même semaine. La référence des autres marques est leur moyenne sans promo, semaine étudiée exclue.",
     "Solde net : des pertes et des gains bruts de même taille se compensent. Ne voit que les marques ArteDrink, pas la concurrence. Négatif = les autres marques montent aussi.",
     "Au-dessus de 20 % (seuil proposé, à valider) : passer à une promo panier qui inclut les marques touchées."),
    ("gratuits", "Valeur des unités gratuites (MAD)", "Valeur au prix catalogue des unités données.",
     "Σ quantité gratuite × prix unitaire catalogue", "invoice_lines (FREEGOODLINE = 1, QUANTITY, UNITPRICE)",
     "Prix catalogue avant remise.", "Ce n'est pas un coût de production. REMISE contient déjà ce montant : ne jamais soustraire les deux.",
     "Si elle monte sans hausse du revenu net : relever le palier (par exemple 20+1) ou passer en remise."),
    ("par_dirham", "Revenu net par dirham donné (MAD)", "Revenu net incrémental obtenu pour 1 MAD de remise ou de gratuit.",
     "Revenu net incrémental ÷ REMISE (gratuits inclus)", f"sales_rows (REMISE), {IMPACT}",
     "REMISE mesure tout l'avantage accordé.", "Ce n'est ni un ROI ni un profit : aucune donnée de coût. Sert seulement à classer les promos entre elles.",
     "Déplacer le budget des promos du bas du classement vers celles du haut."),
    ("dependance", "Dépendance aux promos", "Part du CA net faite sous promo, et nombre de clients à 90 % ou plus.",
     "CA net des lignes en promo ÷ CA net total, par client", PANEL, "Une ligne est en promo si un code ou une remise y figure, même sans code dans sales_rows.",
     "Seules les promos appliquées sont enregistrées. Pour un client toujours en promo, aucune référence fiable n'existe.",
     "Client à 90 % ou plus : tester une remise réduite sur quelques comptes avant toute décision générale."),
    ("seuil", "Effet de seuil (%)", "Part des commandes « unités gratuites » placées exactement au plus petit palier.",
     "Lignes dont QTE_PACK = plus petite quantité vue pour ce code ÷ toutes les lignes FREEGOODS article", "sales_rows (QTE_PACK, PROMO_CODE_ARTICLE, b_PROMOTYPE)",
     f"Codes d'au moins {LIGNES_MIN} lignes, palier lu dans les données.", "Ne dit pas si le client a augmenté ou réduit sa commande pour atteindre le palier. Aucun ajustement des commandes au palier n'est démontré.",
     "Forte concentration au palier : tester un palier un peu plus haut."),
    ("mae", "Erreur de la référence (MAE, MAD)", "Écart moyen entre ventes prévues et ventes réelles, semaines sans promo.",
     "Moyenne de |prévu − réel| par client × marque × semaine", "results/test2.parquet",
     "Entraînement jusqu'à fin 2016, test sur 2017.", "Mesurée sur des semaines sans promo, souvent à 0. Elle ne valide pas directement la référence pendant une promo.",
     "Si le modèle ne bat pas la règle simple : le dire et garder la règle pour la prévision."),
    ("groupes", "Part du CA en promo par client et groupe de clients (%)",
     "Part des ventes faites sous promo, par client, puis par groupe : dépendants, opportunistes, réguliers sans promo, occasionnels.",
     "CA net en promo ÷ CA net total, par client, puis somme du groupe ÷ somme du groupe", f"{PANEL}, results/segments_clients.parquet",
     "Dépendant : 80 % du CA ou plus en promo. Occasionnel : moins d'une semaine d'achat sur deux. Régulier sans promo : moins de 50 % en promo et achats réguliers.",
     "Groupes fixés par des seuils choisis, pas par un algorithme. Seuil de 80 % ici, contre 90 % dans le KPI « Dépendance aux promos ». Décrit, n'explique pas.",
     "Un client passe chez les dépendants : tester une remise réduite sur quelques comptes de ce groupe."),
    ("stabilite", "Stabilité de la décision (%)", "Part des comparaisons qui donnent la même décision pour un segment.",
     "Nombre de décisions égales à la plus fréquente ÷ nombre de décisions disponibles (référence × fenêtre de 4 ou 8 semaines)",
     "results/stabilite.parquet", "Segment canal × marque × mécanique d'au moins 30 épisodes. Cinq références, huit combinaisons au plus.",
     "Les références se ressemblent en partie : 100 % ne prouve pas que la promo crée la valeur. Chaque référence couvre des épisodes différents.",
     "À 100 % : la décision peut être présentée comme stable. En dessous : MODIFIER et tester avant de généraliser."),
    ("mesurables", "Taux d'épisodes mesurables (%)", "Part des épisodes de promo dont l'impact peut être calculé, pour chaque référence.",
     "Épisodes avec un impact calculable ÷ tous les épisodes hors mars 2018", f"{EPIS}, {IMPACT}",
     "Il faut assez de semaines ou de commandes sans promo du même client. Fenêtre de 4 semaines.",
     "Les épisodes non mesurés viennent surtout de clients toujours en promo : le résultat ne les représente pas.",
     "Sous 50 % (seuil proposé, à valider) : ne pas généraliser le montant, créer des semaines sans promo pour mesurer."),
]


def ecrire_feuille(f, entetes, lignes, largeurs):
    trait = Border(bottom=Side(style="thin", color="D9D9D9"))
    for ligne in [entetes, *lignes]:
        f.append(ligne)
    for rangee in f.iter_rows():
        for c in rangee:
            tete = c.row == 1
            c.alignment, c.border = Alignment(wrap_text=True, vertical="center" if tete else "top"), trait
            c.font = Font(name="Calibri", size=11, bold=tete or c.column == 1, color="FFFFFF" if tete else "191919")
            if tete:
                c.fill = PatternFill("solid", fgColor="1F4E79")
    for i, l in enumerate(largeurs, 1):
        f.column_dimensions[get_column_letter(i)].width = l
    for n, ligne in enumerate([entetes, *lignes], 1):  # hauteur explicite : tous les lecteurs ne l'ajustent pas seuls
        f.row_dimensions[n].height = 16 * max(-(-len(str(x)) * 1.2 // l) for x, l in zip(ligne, largeurs)) + 4
    f.freeze_panes, f.auto_filter.ref = "B2", f.dimensions
    f.page_setup.orientation, f.page_setup.fitToWidth, f.page_setup.fitToHeight = "landscape", 1, 0
    f.sheet_properties.pageSetUpPr.fitToPage = True


def version_haute(sortie):
    """Phrase qui cite le montant du modèle, plus élevé car il mesure aussi les promos sans commande comparable."""
    impact = pd.read_parquet(sortie / "impact.parquet")
    haute, officiel = (choisir(impact[impact.reference == r], f"sans_{EXCLU}", **CAS) for r in (VERSION_HAUTE, REFERENCE))
    if haute.empty or officiel.empty:
        return ""
    h, o = haute.iloc[0], officiel.iloc[0]
    return (f" Version haute pour {NOM_CAS}, avec le modèle ML si achat : {mad(h)} sur {h.episodes} épisodes, contre {o.episodes} pour le chiffre officiel.")


def lignes_test1(sortie):
    t = pd.read_parquet(sortie / "test1.parquet")
    noms = {"saison": "Mêmes semaines de saison", "commande": "Commandes sans promo, même période", "modele_achat": "Modèle ML, si achat"}
    cas = [(NOM_CAS, CAS), ("Unités gratuites BRZ, grossistes", {"TYPE_CANAL": "INDIRECT", "BRAND": "BRZ", "mecanique": "FREEGOODS"})]
    for nom, segment in cas:
        for r in choisir(t, f"sans_{EXCLU}", **segment).itertuples():
            yield [nom, r.episodes, r.clients, "Semaine moyenne sans promo",
                   mad({"total": r.total_a, "total_bas": r.total_bas_a, "total_haut": r.total_haut_a}), r.decision_a, noms[r.test],
                   mad({"total": r.total_b, "total_bas": r.total_bas_b, "total_haut": r.total_haut_b}), r.decision_b, r.verdict]


def lignes_recommandation(sortie):
    """Une ligne par segment : décision finale, montant officiel, montant prudent et raison."""
    canal, meca = {"DIRECT": "Direct", "INDIRECT": "Grossistes"}, {"DISCOUNT": "Remises", "FREEGOODS": "Unités gratuites"}

    def montant(r, p):
        v = [getattr(r, f"{p}_{c}") for c in ("mad", "bas", "haut")]
        return "non calculable" if pd.isna(v).any() else mad(dict(zip(("total", "total_bas", "total_haut"), v)))

    for r in pd.read_parquet(sortie / "recommandation.parquet").itertuples():
        n = 0 if pd.isna(r.seuil_episodes) else int(r.seuil_episodes)
        yield [f"{meca[r.mecanique]} {r.BRAND}, {canal[r.TYPE_CANAL].lower()}", r.decision, r.statut, montant(r, "officiel"), montant(r, "seuil"),
               f"{n} sur {int(r.officiel_episodes)}", r.raison]


def lignes_postes(sortie):
    """Versions complétées et pire cas, pour toutes les promos et les deux segments à prolonger."""
    t = pd.read_parquet(sortie / "postes_fragiles.parquet")
    for nom, cle in (("Toutes les promos", ("Tous",) * 3), (NOM_CAS, tuple(CAS.values())), ("Remises MNT, grossistes", ("INDIRECT", "MNT", "DISCOUNT"))):
        x = t[(t[list(CAS)] == pd.Series(cle, index=list(CAS))).all(axis=1)]
        for r in x.itertuples():
            yield [nom, r.reference, r.version, r.episodes, mad({"total": r.impact_mad, "total_bas": r.bas, "total_haut": r.haut}), r.decision]


def executer(sortie: Path):
    """Écrit kpi_dictionary.xlsx dans `sortie`."""
    sortie = Path(sortie)
    if (RACINE / "data" / "sales_rows.csv").exists():
        effet_seuil(RACINE / "data").to_parquet(sortie / "effet_seuil.parquet", index=False)
    reference, v = valeurs(sortie)
    classeur = Workbook()
    f = classeur.active
    f.title = "KPI dictionary"
    ajout = {"impact": version_haute(sortie)}
    ecrire_feuille(f, COLONNES, [[*k[1:6], k[6] + ajout.get(k[0], ""), k[7], *v[k[0]]] for k in KPIS], LARGEURS)
    ecrire_feuille(classeur.create_sheet("Test 1"),
                   ["Promo", "Épisodes", "Clients", "Comparaison A", "Revenu net A [IC 95 %]", "Décision A", "Comparaison B",
                    "Revenu net B [IC 95 %]", "Décision B", "Verdict"], list(lignes_test1(sortie)), [32, 10, 10, 28, 36, 14, 34, 36, 14, 18])
    if (sortie / "postes_fragiles.parquet").exists():
        ecrire_feuille(classeur.create_sheet("Creux et autres marques"),
                       ["Promo", "Référence", "Version", "Épisodes", "Revenu net [IC 95 %]", "Décision"], list(lignes_postes(sortie)), [30, 14, 50, 12, 42, 16])
    if (sortie / "recommandation.parquet").exists():
        ecrire_feuille(classeur.create_sheet("Recommandations"),
                       ["Promo", "Décision finale", "Statut", "Revenu net, commandes sans promo [IC 95 %]", "Revenu net, référence prudente [IC 95 %]",
                        "Épisodes mesurés en prudent", "Raison"], list(lignes_recommandation(sortie)), [32, 18, 20, 38, 38, 18, 60])
    nom_ref = "commandes sans promo du même client, à ±26 semaines, au moins 3" if reference == REFERENCE else "semaine moyenne sans promo"
    ecrire_feuille(classeur.create_sheet("Lire les valeurs"), ["Sujet", "Précision"], [
        ["Période", "Janvier 2015 à février 2018. Toute semaine qui touche mars 2018 est exclue."],
        ["Filtre", f"60 comptes clés moins {EXCLU} : ses 611 230 MAD de factures sans type restent à expliquer."],
        ["Référence", f"{nom_ref}. Fenêtre d'après-promo de {FENETRE} semaines."],
        ["Fourchette", "Intervalle à 95 %, 2 000 tirages de clients. Il ne couvre pas le choix de la référence : voir l'onglet Test 1."],
        ["Test 1", "Chaque comparaison utilise exactement les mêmes épisodes des deux côtés, donc les montants changent d'une ligne à l'autre."],
        ["Recommandations", "PROLONGER demande quatre contrôles : gain positif avec les commandes sans promo, gain positif face à des commandes de taille comparable "
                            "(sur au moins la moitié des épisodes), correction pour tests multiples, même décision avec toutes les références. Sinon MODIFIER. "
                            "À surveiller : le gain n'est plus démontré avec la référence prudente et un creux complété. "
                            "Le montant officiel est le même que dans l'onglet KPI dictionary."],
        ["Creux et autres marques", "Officiel : un creux inconnu n'est pas retiré. L'onglet montre le total si on le complète, et dans le pire cas. "
                                    "La plupart des semaines manquantes sont prises par la promo suivante. Prudente : commandes sans promo de taille comparable."],
        ["Ce que ce n'est pas", "Ni un profit, ni un ROI, ni une preuve de cause. Les données n'ont ni coût, ni marge, ni groupe témoin."]], [24, 110])
    classeur.save(sortie / "kpi_dictionary.xlsx")


if __name__ == "__main__":
    executer(RACINE / "results")
