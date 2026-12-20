"""Chargement et nettoyage : une ligne propre = une ligne de sales_rows."""
from pathlib import Path

import numpy as np
import pandas as pd

FICHIERS = ["sales_rows", "invoice_head", "invoice_lines", "promo_details", "calendar_events"]
ECART_MAX_MAD = 0.01


def charger(dossier) -> dict:
    """Lit les 5 CSV : 'NULL' = manquant, espaces supprimés dans tous les textes et noms de colonnes."""
    tables = {}
    for nom in FICHIERS:
        chemin = Path(dossier) / f"{nom}.csv"
        if not chemin.exists():
            raise FileNotFoundError(f"Fichier manquant : {chemin}")
        df = pd.read_csv(chemin, na_values=["NULL"], low_memory=False).rename(columns=str.strip)
        textes = df.select_dtypes("object").columns
        tables[nom] = df.assign(**{c: df[c].str.strip() for c in textes})
    return tables


def joindre(gauche, droite, controles, nom, **kw):
    """Jointure à gauche qui doit garder le nombre de lignes et la somme de CA_NET."""
    sortie = gauche.merge(droite, how="left", **kw)
    ligne = {"jointure": nom, "lignes_avant": len(gauche), "lignes_apres": len(sortie),
             "ca_avant": gauche.CA_NET.sum(), "ca_apres": sortie.CA_NET.sum()}
    print(f"[{nom}] lignes {len(gauche)} -> {len(sortie)} | CA_NET {ligne['ca_avant']:.2f} -> {ligne['ca_apres']:.2f}")
    if len(sortie) != len(gauche) or abs(ligne["ca_avant"] - ligne["ca_apres"]) > ECART_MAX_MAD:
        raise ValueError(f"La jointure '{nom}' change les lignes ou le CA")
    controles.append(ligne)
    return sortie


def promos_manquantes(ventes, promos):
    """Retrouve dans promo_details le code des lignes remisées sans code dans sales_rows.

    Candidats : même facture et même produit, sinon promo de famille de la même facture.
    S'il y en a plusieurs, on garde le taux le plus proche de celui de la ligne.
    """
    aide = (ventes.REMISE > 0) | (ventes.QTE_GRATUIT > 0)
    lignes = ventes.loc[ventes.code_officiel.isna() & aide,
                        ["id_ligne", "NUMERO_FACTURE", "CODE_PRODUIT", "REMISE", "CA_NET"]]
    cand = lignes.merge(promos, left_on="NUMERO_FACTURE", right_on="SINVOICE_CODE")
    produit = cand.PAIEDPRODUCT_CODE == cand.CODE_PRODUIT
    cand = cand.assign(type_retrouve=np.where(produit, "ARTICLE", "MIX"),
                       ecart=(cand.REMISE / (cand.REMISE + cand.CA_NET) - cand.AMOUNT.abs() / 100).abs())
    cand = cand[produit | cand.PAIEDPROMOPRODUCTFAMILY_CODE.notna()]
    cand = cand.sort_values(["id_ligne", "type_retrouve", "ecart", "DISCOUNT", "PROMO_CODE"],
                            ascending=[True, True, True, False, True])
    return (cand.drop_duplicates("id_ligne")[["id_ligne", "PROMO_CODE", "type_retrouve"]]
            .rename(columns={"PROMO_CODE": "code_retrouve"}))


def nettoyer(tables):
    """Renvoie (lignes propres, contrôles). Les retours restent négatifs, sans correction."""
    controles = []
    v = tables["sales_rows"]
    v = v.assign(id_ligne=np.arange(len(v)),
                 date=pd.to_datetime(dict(year=v.ANNEE, month=v.MOIS, day=v.JOUR)),
                 code_officiel=v.PROMO_CODE_ARTICLE.fillna(v.PROMO_CODE_MIX_ARTICLE))

    agences = tables["invoice_head"][["SINVOICE_CODE", "BRANCH_CODE"]].rename(
        columns={"SINVOICE_CODE": "NUMERO_FACTURE"})
    v = joindre(v, agences, controles, "ventes + invoice_head (agence)", on="NUMERO_FACTURE", validate="m:1")

    # Unités gratuites : lignes à part dans invoice_lines, donc agrégées AVANT de joindre.
    il = tables["invoice_lines"]
    gratuits = (il[il.FREEGOODLINE == 1].assign(valeur_gratuit=lambda d: d.QUANTITY * d.UNITPRICE)
                .groupby(["SINVOICE_CODE", "PRODUCT_CODE"], as_index=False)
                .agg(valeur_gratuit=("valeur_gratuit", "sum"), qte_gratuit_il=("QUANTITY", "sum"))
                .rename(columns={"SINVOICE_CODE": "NUMERO_FACTURE", "PRODUCT_CODE": "CODE_PRODUIT"}))
    v = joindre(v, gratuits, controles, "ventes + invoice_lines (gratuits)",
                on=["NUMERO_FACTURE", "CODE_PRODUIT"], validate="m:1")

    v = joindre(v, promos_manquantes(v, tables["promo_details"]), controles,
                "ventes + promo_details (codes manquants)", on="id_ligne", validate="1:1")
    return typer_promos(v), pd.DataFrame(controles)


def typer_promos(v):
    """Ajoute promo, type, mécanique et origine du code. Un retour n'ouvre jamais une promo."""
    vente = v.QTE_PACK >= 0
    aide = (v.REMISE > 0) | (v.QTE_GRATUIT > 0)
    officiel = v.code_officiel.notna() & vente
    retrouve = v.code_retrouve.notna() & vente
    sans_code = aide & vente & ~officiel & ~retrouve
    origine = np.select([officiel, retrouve, sans_code], ["sales_rows", "promo_details", "sans_code"], "aucune")
    article = (v.PROMO_CODE_ARTICLE.notna() & officiel) | (retrouve & (v.type_retrouve == "ARTICLE"))
    mix = (v.PROMO_CODE_MIX_ARTICLE.notna() & officiel) | (retrouve & (v.type_retrouve == "MIX"))
    promo = officiel | retrouve | sans_code
    type_officiel = v.b_PROMOTYPE.fillna(v.c_PROMOTYPE)
    gratuit = np.where(type_officiel.notna(), type_officiel == "FREEGOODS", v.QTE_GRATUIT > 0)
    mecanique = pd.Series(np.where(gratuit, "FREEGOODS", "DISCOUNT"), index=v.index).where(promo)
    code = v.code_officiel.fillna(v.code_retrouve).where(promo)
    return v.assign(valeur_gratuit=v.valeur_gratuit.fillna(0.0), origine_promo=origine, promo=promo,
                    promo_officielle=officiel, promo_article=article, promo_mix=mix,
                    code_promo=code.mask(sans_code, "REMISE_SANS_CODE"), mecanique=mecanique)
