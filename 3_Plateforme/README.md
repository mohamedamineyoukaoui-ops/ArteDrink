# Plateforme ArteDrink

Application locale et chaîne de calcul pour évaluer les promotions et décider de les prolonger, de les modifier ou de les arrêter.

## Installation et lancement

Prérequis : Python 3.11, 3.12 ou 3.13.

1. Installer les dépendances :

   ```
   pip install -r requirements.txt
   ```

2. Créer un dossier `data/` et y placer les cinq fichiers fournis : `sales_rows.csv`, `invoice_head.csv`, `invoice_lines.csv`, `promo_details.csv` et `calendar_events.csv`.

3. Calculer les résultats (2 à 3 minutes) :

   ```
   python run_all.py --data data/
   ```

4. Ouvrir l'application sur http://localhost:8501 :

   ```
   streamlit run app/app.py
   ```

Tests : `python -m pytest`

`run_all.py` régénère tous les résultats précalculés, y compris l'entraînement du modèle LightGBM et l'évaluation des règles simples. Pour relancer uniquement la seconde partie de cette évaluation : `python src/valeur_promo.py`.

## Utilisation

| Page | Rôle |
|---|---|
| Décider | Décision, montant, intervalle et solidité du résultat |
| Comparer | Ventes pendant et après la promotion, face à plusieurs références |
| Filtrer | Exploration des ventes et des promotions |
| Prochaine promo | Classement des promotions par le modèle |
| Groupes de clients | Résultats par profil de client |
| Modèle | Comparaison du modèle et des règles simples |

Exemple : sur la page **Décider**, « SLV · Remise » donne *Prolonger* (+396 249 MAD) et « BRZ · Gratuits » donne *Modifier* (−1 071 MAD). Ces boutons rétablissent les réglages officiels.

L'application fonctionne sur le poste local, sans envoi de statistiques d'usage. Elle lit `results/`, jamais `data/`.

## Structure

| Élément | Contenu |
|---|---|
| `run_all.py` | Enchaînement complet des calculs |
| `app/` | Interface Streamlit et graphiques |
| `src/clean.py`, `src/panel.py` | Nettoyage, panel client × marque × semaine, épisodes de promotion |
| `src/impact.py`, `src/decision.py` | Revenu net incrémental, intervalles, **test 1** (changement de référence) |
| `src/baseline.py`, `src/valeur_promo.py` | **Test 2** (modèles face aux règles simples), classement des promotions |
| `src/exporter_modeles.py` | Enregistrement des modèles LightGBM |
| `src/recommandation.py` | Décision finale par segment |
| `src/stabilite.py`, `src/audit_*.py`, `src/postes_fragiles.py` | Analyses de sensibilité |
| `src/kpi.py` | Dictionnaire des KPI |
| `tests/` | Tests automatiques |

## Méthode

**Revenu net incrémental** = ventes pendant la promotion − ventes attendues sans promotion − baisse des quatre semaines suivantes − ventes perdues sur les autres marques − valeur des unités gratuites.

- **Référence officielle** : au moins trois commandes sans promotion du même client et de la même marque, à ±26 semaines.
- **Incertitude** : bootstrap par client, 2 000 tirages, intervalle à 95 %. Aucun intervalle sous cinq clients.
- **Prolonger** exige quatre conditions : intervalle officiel positif, résultat confirmé face à des commandes de taille comparable, correction pour tests multiples et décision stable selon la référence.
- **Arrêter** : intervalle entièrement négatif. Dans les autres cas : **modifier**, ou **données insuffisantes**.

## Traitement des données

- **Codes promo manquants** : retrouvés dans `promo_details` par facture et par produit.
- **Unités gratuites** : `REMISE` contient déjà leur valeur, qui n'est déduite qu'une fois.
- **Retours** : conservés en négatif, sans double soustraction.
- **Mars 2018** : mois incomplet, exclu des mesures d'impact.
- **Ramadan et Aïd** : dates issues de `calendar_events.csv`.

## Modèles

Tous les modèles utilisés sont dans `modeles/`.

| Fichier | Rôle | Code |
|---|---|---|
| `lightgbm_reference.txt` | Ventes attendues sans promotion | `src/baseline.py` |
| `lightgbm_reference_si_achat.txt` | Ventes attendues sans promotion, si le client achète | `src/baseline.py` |
| `lightgbm_reference_mediane.txt` | Même prévision, en médiane | `src/baseline.py` |
| `lightgbm_valeur_promo_moyenne.txt`, `lightgbm_valeur_promo_mediane.txt` | Classement des prochaines promotions | `src/valeur_promo.py` |
| `tabpfn-v2-regressor.ckpt` | TabPFN v2 préentraîné par Prior Labs | `src/tabpfn_reference.py`, `src/valeur_promo.py` |

Les modèles LightGBM sont entraînés sur 2015-2016 et testés sur 2017. `run_all.py` les réentraîne à chaque exécution ; `python src/exporter_modeles.py` met à jour les fichiers. TabPFN n'est pas réentraîné : il lit les exemples de 2015-2016 au moment de prédire.

## TabPFN (facultatif)

Les résultats TabPFN de la slide 10 demandent un environnement séparé (`tabpfn==2.2.1`, GPU compatible). Le fichier de poids, publié par [Prior Labs](https://huggingface.co/Prior-Labs/TabPFN-v2-reg), est fourni dans `modeles/`. Après une première exécution de `run_all.py` :

```
python src/tabpfn_reference.py
python src/valeur_promo.py --tabpfn
```

Relancer ensuite `run_all.py` dans l'environnement principal. Sans TabPFN, la chaîne fonctionne normalement et le montant officiel est inchangé.

Built with PriorLabs-TabPFN. Licence dans `modeles/`.
