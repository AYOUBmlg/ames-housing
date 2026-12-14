# Atelier Ames — Estimation du prix des logements

Projet de machine learning en binôme sur les ventes résidentielles d’Ames, dans l’Iowa. **Peut-on estimer le prix de vente d’un logement à partir des caractéristiques connues avant sa vente ?** Le Gradient Boosting obtient la plus faible erreur absolue moyenne sur les **341 ventes de test de 2010**, avec une MAE de **14 308,93 USD**.

[Notebook Jupyter](01_exploration_ames.ipynb) · [Rapport en darija](output/pdf/Ames_Housing_Rapport_Darija.pdf) · [Lancer la démonstration](#lancer-la-démo-web) · [Résultats](#résultats-sur-le-test-final)

## Démonstration web

La démo permet de parcourir les ventes de 2010 et de comparer, pour chaque logement, le **prix prédit par Gradient Boosting** et le **prix de vente réel**. Le profil indique le quartier, la surface habitable, l’année de construction, la qualité générale et le nombre de places de garage.

![Atelier Ames avec le filtre de surface de 1 200 à 1 800 pi² et 154 ventes correspondantes](docs/captures/app-filtre-surface.png)

- **Test de 2010** affiche le prix prévu, le prix réel et l’écart signé en dollars. Le bouton **Plus grand écart** permet d’observer un cas où le modèle fait une erreur importante.
- **Filtre « Surface habitable »** accepte un minimum, un maximum ou les deux, en pieds carrés. De **1 200 à 1 800 pi²**, la liste compte **154 ventes**. **Effacer** réaffiche toutes les ventes.
- **Simuler la surface** fait varier la surface habitable du profil choisi de −25 % à +25 %, par pas de 5 points. Les autres caractéristiques servent de base au calcul.
- **Résultats des modèles** affiche la MAE globale du test final pour les trois approches comparées dans le notebook.

![Mode simulation avec une augmentation de 15 % de la surface du logement](docs/captures/app-simulation-surface.png)

Le script Python calcule les prédictions et les scénarios à l’avance. Le navigateur les lit dans `data.js`, ce qui permet d’utiliser la démo avec un simple serveur HTTP statique. Une variation simulée indique la réaction du modèle pour le profil choisi. Cette relation statistique donne une estimation à partir des ventes historiques.

## Données et cible

[Le fichier `ames_housing.csv`](ames_housing.csv) contient **2 930 ventes** réalisées de **2006 à 2010** et **82 colonnes** au total. Une ligne représente une vente. La cible `SalePrice`, notée **y**, est le prix de vente en dollars américains. Comme le modèle doit produire un montant, il s’agit d’une **régression supervisée**. [Archive du Journal of Statistics Education](https://jse.amstat.org/jse_data_archive.htm)

| Exemple de variable | Rôle dans le projet |
| --- | --- |
| `Gr Liv Area` | Surface habitable hors sous-sol, en pieds carrés |
| `Neighborhood` | Quartier, traité comme une catégorie |
| `Overall Qual` | Note générale des matériaux et des finitions, sur 10 |
| `Year Built` | Année de construction, connue avant la transaction |
| `Garage Cars` | Capacité du garage en nombre de voitures |
| `SalePrice` | Prix réel utilisé comme cible |

Les variables explicatives **X** excluent la cible, les identifiants `Order` et `PID`, le mois et l’année de vente ainsi que `Sale Type` et `Sale Condition`. L’année de vente sert à organiser le découpage chronologique. On part ainsi de **75 variables explicatives** avant le prétraitement. [Dictionnaire des variables Ames](https://github.com/odsti/datasets/blob/main/ames_houses/DataDocumentation.txt)

![Histogramme des prix de vente et nuage de points surface habitable et prix sur les données d’entraînement](docs/captures/exploration-prix-surface.png)

L’histogramme montre une concentration des ventes dans les tranches de prix intermédiaires et une queue vers les prix élevés. Le nuage de points montre que les logements plus grands tendent à se vendre plus cher, avec une dispersion importante à surface comparable.

## Prétraitement

Le diagnostic et les décisions de préparation s’appuient sur l’entraînement. Le pipeline applique ensuite les transformations apprises aux ventes à évaluer.

1. **Distinguer une information manquante d’une absence documentée.** Une case vide dans `Lot Frontage` signifie que la longueur du terrain longeant la rue est inconnue. Le texte `NA` dans `Garage Type` signifie « sans garage ». Le diagnostic repère **134 logements sans garage** dans l’entraînement initial. Les absences documentées deviennent des catégories explicites. Une quantité manquante, par exemple le nombre de places, peut être mise à zéro lorsque l’absence de l’équipement est établie.
2. **Traiter les cases encore vides.** Les variables numériques sont imputées à la médiane de leur colonne d’entraînement. La médiane finale de `Lot Frontage` vaut **68 pieds**. Une case catégorielle vide devient `Inconnu`. La colonne `Garage Yr Blt` est retirée. Le type, la surface et la capacité du garage restent disponibles.
3. **Examiner les valeurs atypiques.** Les bornes basées sur l’écart interquartile (IQR) servent à signaler des valeurs rares. Parmi les cinq grandes surfaces habitables de plus de **4 000 pi²**, trois transactions portent le code `Partial`. Ces trois ventes sont écartées de l’entraînement, car leur prix est difficile à comparer à celui d’un logement achevé. Les deux autres grandes ventes et les autres valeurs signalées par l’IQR sont conservées. [Article de Dean De Cock, page 4](https://jse.amstat.org/v19n3/decock.pdf#page=4)
4. **Standardiser et encoder.** `StandardScaler` soustrait la moyenne et divise par l’écart-type des colonnes numériques après imputation. Cette transformation illustre la mise à l’échelle du cours. Les modèles à base d’arbres en dépendent généralement peu. `OneHotEncoder` représente chaque catégorie par un indicateur `0` ou `1` et gère les catégories inédites. Les prix cibles restent en dollars.

À l’issue de la préparation finale, le tableau d’entrée a **2 586 lignes × 321 colonnes** et aucune valeur manquante. Le notebook vérifie notamment que les trois variables numériques contrôlées ont une moyenne proche de 0 et un écart-type proche de 1 après transformation sur l’entraînement.

## Modèles comparés

Un arbre de régression suit une suite de règles sur les caractéristiques du logement. Il peut par exemple séparer des logements selon un seuil de surface, puis selon leur qualité générale. Le fonctionnement des ensembles dépend de la façon dont les arbres apprennent et dont leurs contributions sont combinées.

| Approche | Principe | Réglage retenu |
| --- | --- | --- |
| **Prix médian** | Calcule la médiane des prix d’entraînement et prédit cette même valeur pour chaque vente. Sert de référence. | `DummyRegressor(strategy="median")` |
| **Random Forest** | Chaque arbre apprend sur un échantillon tiré avec remise. À chaque séparation, l’arbre examine un sous-ensemble de variables. La prédiction est la moyenne des prix estimés par les arbres. | 180 arbres, `max_features=0.4`, `min_samples_leaf=1` |
| **Gradient Boosting** | Part d’une estimation initiale et ajoute les arbres successivement. Chaque nouvel arbre apprend une correction à partir des erreurs restantes. | 200 arbres, `learning_rate=0.08`, `max_depth=3` |

Avec `GridSearchCV`, quatre combinaisons sont testées par modèle d’ensemble. Random Forest fait varier la proportion de variables examinées et le nombre minimal de ventes par feuille. Gradient Boosting fait varier la force de chaque correction et la profondeur maximale des arbres.

## Validation chronologique

La séparation reproduit une situation où des ventes passées servent à évaluer des ventes ultérieures. Les **2 589 ventes de 2006 à 2009** constituent le jeu de développement initial. Les **341 ventes de 2010** sont réservées au test final. Chaque découpage de validation réajuste l’imputation, l’encodage et la standardisation sur les seules années antérieures. Les trois ventes atypiques sont écartées des parties d’entraînement et les années évaluées sont prises en entier.

| Année évaluée | Années utilisées pour apprendre | Ventes d’entraînement | Ventes évaluées |
| --- | --- | ---: | ---: |
| 2007 | 2006 | 625 | 694 |
| 2008 | 2006 à 2007 | 1 317 | 622 |
| 2009 | 2006 à 2008 | 1 938 | 648 |
| 2010, test final | 2006 à 2009 | 2 586 | 341 |

Les réglages sont choisis selon la moyenne des **trois MAE annuelles de validation**, avec le même poids pour chaque année. Gradient Boosting obtient **15 547,29 USD**, Random Forest **16 357,27 USD** et la référence **56 250,45 USD**. Une fois les réglages choisis, les deux ensembles et la référence sont ajustés sur les 2 586 ventes retenues de 2006 à 2009.

![Graphique des MAE par année de validation de 2007 à 2009](docs/captures/validation-chronologique.png)

## Résultats sur le test final

Tous les modèles sont évalués sur les mêmes ventes de 2010. Une **MAE** faible indique un écart absolu moyen plus petit entre le prix prédit et le prix réel. La **RMSE**, également en dollars, donne plus de poids aux grandes erreurs. Le **R²** mesure la performance par rapport à une prédiction constante égale à la moyenne des prix observés sur le jeu évalué. La MAE est le critère principal du projet.

| Modèle | MAE (USD) ↓ | RMSE (USD) ↓ | R² ↑ | Baisse de MAE par rapport au prix médian |
| --- | ---: | ---: | ---: | ---: |
| **Gradient Boosting** | **14 308,93** | **21 157,55** | **0,919** | **72,69 %** |
| Random Forest | 15 588,00 | 23 200,67 | 0,903 | 70,24 % |
| Prix médian | 52 386,28 | 75 343,70 | −0,022 | 0,00 % |

**Gradient Boosting** arrive en tête en validation et au test final. Sur le test, son estimation s’écarte du prix réel d’environ **14 309 USD en moyenne**, en comptant la taille de chaque erreur dans les deux directions.

### Où le modèle se trompe-t-il ?

L’erreur signée vaut `prix prédit − prix réel`. Si elle est négative, le modèle sous-estime le prix. Si elle est positive, il le surestime. Les seuils des trois gammes viennent du premier et du troisième quartile des prix d’entraînement. Les ventes de 2010 sont affectées à une gamme selon leur prix réel après prédiction.

| Gamme en USD | Ventes | MAE (USD) | Erreur signée moyenne (USD) |
| --- | ---: | ---: | ---: |
| Jusqu’à 129 900 | 98 | 13 593,25 | +8 485,84 |
| Plus de 129 900 à 214 375 | 169 | 11 690,21 | −315,01 |
| Plus de 214 375 | 74 | 21 237,33 | −12 104,65 |

![Prix réels et prédits, puis erreurs signées de Gradient Boosting sur les ventes de 2010](docs/captures/evaluation-gradient-boosting.png)

Sur le graphique bleu, la diagonale indique une prédiction parfaite. Sur le graphique orange, la ligne horizontale représente une erreur nulle. Les ventes les plus chères de notre test ont la MAE la plus élevée et leurs prix sont sous-estimés en moyenne. Les performances observées concernent les ventes historiques de cette ville et de cette période. Une utilisation sur une autre ville ou année demanderait une nouvelle évaluation.

## Exécuter le notebook dans VS Code

Avec **Python 3.12** et les extensions **Python** et **Jupyter**, ouvrir le dossier du projet dans VS Code. Depuis le terminal PowerShell à la racine, créer l’environnement puis installer les dépendances.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Ouvrir `01_exploration_ames.ipynb`, choisir le noyau Python de `.venv` puis cliquer sur **Exécuter tout**. La recherche de réglages entraîne plusieurs modèles. Les tableaux et figures enregistrés dans le notebook permettent aussi de lire directement les résultats.

## Lancer la démo web

Depuis le même dossier et le même terminal, lancer le serveur local.

```powershell
.\.venv\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1 --directory "sites\atelier-ames\dist"
```

Ouvrir [Atelier Ames en local](http://127.0.0.1:8765/) en laissant le terminal ouvert. Le raccourci `Ctrl+C` arrête le serveur. La démo utilise le fichier `data.js` déjà inclus. Pour le régénérer après avoir préparé l’environnement Python, exécuter depuis la racine du projet la commande suivante.

```powershell
.\.venv\Scripts\python.exe sites/atelier-ames/export_predictions.py
```

## Fichiers du projet

| Fichier ou dossier | Contenu |
| --- | --- |
| [`01_exploration_ames.ipynb`](01_exploration_ames.ipynb) | Analyse, prétraitement, modèles, validation et test final |
| [`ames_housing.csv`](ames_housing.csv) | Ventes de logements d’Ames de 2006 à 2010 |
| [`requirements.txt`](requirements.txt) | Versions des bibliothèques Python utilisées |
| [`sites/atelier-ames/dist/`](sites/atelier-ames/dist) | Application HTML, CSS et JavaScript et données de la démo |
| [`sites/atelier-ames/export_predictions.py`](sites/atelier-ames/export_predictions.py) | Entraînement avec les réglages retenus et export des prédictions |
| [`docs/captures/`](docs/captures) | Captures de la démo et figures du notebook |
| [`Ames_Housing_Rapport_Darija.pdf`](output/pdf/Ames_Housing_Rapport_Darija.pdf) | Explication détaillée du projet en darija et en français |

## Source des données

Dean De Cock (2011), *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project*, *Journal of Statistics Education*, 19(3). Le fichier CSV reprend le jeu de données « Ames, IA Real Estate Data », publié pour l’enseignement. Archive consultée le 14 décembre 2026. [Article original](https://doi.org/10.1080/10691898.2011.11889627), [archive des données](https://jse.amstat.org/jse_data_archive.htm)
