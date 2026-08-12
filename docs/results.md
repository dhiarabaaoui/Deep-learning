# Résultats de référence

Cette page rassemble les résultats issus des exécutions complètes. Les
notebooks finaux restent exécutables depuis zéro et écrivent leurs sorties
détaillées dans le dossier local `artifacts/`, ignoré par Git.

## 1. Classification Photo / Non-photo

MobileNetV2 est retenu après sélection du seuil sur la validation.

| Accuracy | Balanced accuracy | Macro F1 | Rappel Photo | PR-AUC |
|---:|---:|---:|---:|---:|
| 96,63 % | 95,87 % | 95,48 % | 94,40 % | 97,88 % |

Le CNN entraîné depuis zéro atteint 91,11 % d’accuracy et 87,86 % de macro F1.
Le transfert d’apprentissage apporte donc un gain net tout en conservant le
même split et le même protocole d’évaluation.

## 2. Débruitage gaussien

L’autoencodeur entraîné avec la fonction MAE + SSIM est retenu. Les résultats
ci-dessous portent sur 1 499 photographies de test avec un bruit gaussien
`sigma=0,15`.

| MAE avant | MAE après | PSNR avant | PSNR après | SSIM avant | SSIM après |
|---:|---:|---:|---:|---:|---:|
| 0,1094 | 0,0360 | 17,17 dB | 25,79 dB | 0,3204 | 0,7843 |

![Comparaison des méthodes de débruitage](assets/l2-metric-comparison.png)

Le modèle retire efficacement le bruit étudié mais lisse une partie des détails
fins. Ce résultat ne doit pas être présenté comme une amélioration universelle
de la qualité d’image.

## 3. Génération de légendes

Le ViT–Transformer avec décodage greedy obtient les meilleurs scores du
protocole retenu.

| Modèle | Décodage | BLEU-4 | ROUGE-L | METEOR | CIDEr |
|---|---|---:|---:|---:|---:|
| ResNet-50 + Bahdanau | Beam-3 | 0,2420 | 0,4828 | 0,4985 | 0,8745 |
| ViT + Transformer | Greedy | **0,2744** | **0,5083** | **0,5379** | **1,0594** |

![Comparaison des modèles de génération](assets/l3-model-comparison.png)

![Courbes d’entraînement](assets/l3-training-curves.png)

Ces scores utilisent le backend interne déterministe. Ils ne doivent pas être
présentés comme des scores produits par le serveur COCO officiel. L’évaluation
qualitative montre également que des erreurs sémantiques restent possibles.
