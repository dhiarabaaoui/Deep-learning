# Livrable 1 — classification Photo / Non-photo

Ce livrable entraîne et compare deux classifieurs binaires dans un protocole
commun train/validation/test :

1. un CNN de référence entraîné depuis zéro ;
2. MobileNetV2 avec backbone ImageNet gelé et tête Photo/Non-photo entraînée
   sur le dataset du projet.

Le notebook construit les modèles, réalise les entraînements, sélectionne les
meilleurs checkpoints et choisit le seuil de classification sur la validation.
Aucun checkpoint TouNum déjà entraîné n'est nécessaire ou versionné.

## Environnement

- Windows natif ;
- Python 3.10 ;
- TensorFlow 2.10 ;
- kernel Jupyter `tounum-tf210` ;
- GPU NVIDIA recommandé pour l'expérience complète.

Vérification :

```python
import sys
import tensorflow as tf

print(sys.executable)
print(tf.__version__)
print(tf.config.list_physical_devices("GPU"))
```

Installation éventuelle depuis l'environnement Python cible :

```powershell
python -m pip install -r requirements/deliverable-1.txt
```

## Dataset

Le dataset n'est pas inclus dans Git. Son dossier racine doit contenir :

```text
Painting/
Photo/
Schematics/
Sketch/
Text/
```

Le chemin peut être fourni avant le lancement de Jupyter :

```powershell
$env:TOUNUM_L1_DATA_DIR="D:\chemin\vers\dataset"
```

## Exécution

Ouvrir [`notebooks/01_photo_classification.ipynb`](../notebooks/01_photo_classification.ipynb)
depuis la racine du dépôt.

1. conserver `SMOKE_TEST=True` ;
2. lancer `Restart Kernel and Run All` ;
3. vérifier que les deux modèles terminent ;
4. passer `SMOKE_TEST=False` ;
5. redémarrer le kernel et relancer toutes les cellules.

Les modèles sont réentraînés à chaque exécution. Le seuil n'est pas codé en
dur : il est sélectionné sur validation puis figé avant le test.

## Résultats de référence

| Modèle | Accuracy | Macro F1 | Rappel Photo | PR-AUC |
|---|---:|---:|---:|---:|
| CNN de référence | 91,11 % | 87,86 % | 80,25 % | 88,31 % |
| MobileNetV2 | 96,63 % | 95,48 % | 94,40 % | 97,88 % |

MobileNetV2 est retenu pour son gain net de qualité. Les principales erreurs
restantes concernent la distinction entre certaines peintures et photographies.

## Sorties générées

Le dossier gitignored `artifacts/deliverable1/` reçoit notamment :

- manifests et fichiers invalides ;
- historiques et courbes d'entraînement ;
- meilleurs checkpoints locaux ;
- seuils de validation ;
- métriques et matrices de confusion ;
- prédictions et analyse des erreurs ;
- décision de déploiement.
