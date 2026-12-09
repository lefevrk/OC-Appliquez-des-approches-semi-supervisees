# Passage à l’échelle

Le pilote a produit des labels faibles et comparé des CNN sur le jeu réservé. Sur 15 images de test, C détecte 7 cancers sur 8, contre 6 sur 8 pour A. Sur les 14 images de validation, A détecte 7 cancers sur 7, contre 6 sur 7 pour C. Les répétitions utilisent le même découpage. Ce résultat motive un pilote de validation indépendant avant d’engager les **4 millions d’images**. [Comparaison des CNN](semi-supervise.md#resultats)

## Chaîne proposée

1. Inventorier les images par source et examen, puis rechercher les doublons exacts par empreinte. Pour les quasi-doublons, présélectionner des candidats par empreinte perceptuelle ou par similarité avant la vérification des paires.
2. Verrouiller le prétraitement, le modèle, le seuil et la règle d’abstention après validation. Exécuter l’inférence par lots identifiables et réexécutables.
3. Enregistrer pour chaque image l’identifiant, la version du modèle et la prédiction provisoire ou le motif d’abstention. Réserver la revue experte au test indépendant, à l’audit du flux et aux cas incertains pris en charge.

Le **débit mesuré** relève de l’extraction des embeddings sur le GPU Apple. À 165,6 images/s, cette étape seule prendrait environ **6 h 43 min** sur quatre millions d’images au même débit. Quatre millions de vecteurs de 2 048 valeurs en float32 occupent environ **32,8 Go**, hors identifiants et index. La projection de bout en bout sera recalculée après un essai sur 100 000 images. À l’**objectif proposé** de 25 images/s, elle donne **44 h 27 min** après mise à disposition du corpus, export des résultats compris. [Mesure de l’extraction](features.md#cout-de-calcul)

## Budget de 5 000 €

Le plafond représente **1,25 € pour 1 000 images**. Les montants ci-dessous sont des hypothèses à valider sur le prochain lot. Le scénario suppose un accès aux images et aux cas de référence par les partenaires, ainsi que du temps d’ingénierie pris en charge par l’équipe.

| Poste | Enveloppe | Base à vérifier |
|---|---:|---|
| Calcul et essais | 400 € | Essai en conditions réelles. Repère de prix au 9 décembre 2026 pour une instance L4-1-24G, 0,79 €/h avant taxes, soit 79 € HT pour 100 h d’instance. |
| Stockage, transfert et journaux | 400 € | La taille moyenne des JPEG du pilote donne environ 99 Go pour quatre millions d’images de taille comparable. Mesurer aussi les fichiers intermédiaires, les reprises et la durée de conservation. |
| Contrôle expert ciblé | 3 600 € | Hypothèse de 2 min à 90 €/h, soit 3 € par lecture. Jusqu’à 1 200 lectures, dont 600 pour doubler les lectures des 300 cas de test, 300 pour l’audit du flux et jusqu’à 300 pour les arbitrages et les cas incertains. |
| Réserve | 600 € | Écarts de coût, reprises et contrôles supplémentaires. |
| **Total** | **5 000 €** | Valider le coût complet sur la base des ressources et tarifs effectivement mobilisés. |

[Tarifs GPU publics Scaleway](https://www.scaleway.com/fr/tarifs/gpu/?zone=fr-par-2)

À 4 minutes par lecture, l’enveloppe expert finance 600 lectures. Au coût unitaire initial de 3 €, une lecture exhaustive de quatre millions d’images représenterait environ 12 M€. Le scénario à 5 000 € produit des prédictions de recherche, des statuts d’abstention et des contrôles par échantillonnage. Le pilote initial avait un plafond distinct de 300 €. Le temps humain et les dépenses effectivement engagés restent à consolider.

## Definition of done du prochain pilote

| Critère | Condition proposée |
|---|---|
| Test indépendant | Réserver tous les examens des patients du test sur les sources et plans de coupe disponibles. La base de chiffrage comprend 100 coupes `cancer` et 200 coupes `normal` déjà identifiées par les partenaires, à raison d’une coupe par patient. Les sélectionner avant d’exécuter les modèles, les relire en double et arbitrer les désaccords. |
| Qualité | Rappel `cancer` ≥ 90 % et borne basse de Wilson à 95 % ≥ 85 %, soit au moins 92 cancers détectés sur les 100 coupes positives prévues. Taux de faux positifs observé ≤ 10 %, soit au plus 20 sur les 200 coupes normales. Une abstention sur un positif compte parmi les cancers manqués par l’automatisation. |
| Couverture | Auditer aussi un échantillon de la population réelle pour estimer les erreurs, les abstentions et le besoin de revue par source et plan de coupe. Conserver un statut en attente pour les cas au-delà de la capacité de revue. |
| Choix de modèle | Garder A comme référence. Envisager C si l’intervalle de confiance de l’écart de rappel apparié par patient est au-dessus de zéro et si ses faux positifs et ses abstentions restent compatibles avec la capacité de revue. Figer les réglages et seuils avant le test. |
| Exécution | Vérifier sur 100 000 images un débit de bout en bout ≥ 25 images/s, la traçabilité et la reprise de lots. Projeter un coût complet ≤ 5 000 €, contrôle humain compris. |

Ces seuils sont proposés pour une décision R&D à valider avec les partenaires. Passer au lot suivant après examen de la qualité, du coût et de la capacité de revue. Revoir le périmètre et le budget si chaque image doit recevoir un label binaire validé par un expert.
