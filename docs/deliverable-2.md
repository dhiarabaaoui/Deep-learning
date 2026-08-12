# Livrable 2 — débruitage gaussien d'images

Le notebook [`notebooks/02_image_denoising.ipynb`](../notebooks/02_image_denoising.ipynb)
entraîne, compare et sélectionne une méthode de restauration pour des photos
affectées par un bruit gaussien. Aucun poids TouNum entraîné n'est requis.

## Environnement

- Windows natif ;
- Python 3.10 ;
- TensorFlow 2.10 ;
- kernel Jupyter `tounum-tf210` ;
- GPU recommandé pour le full run.

Installer les dépendances depuis l'environnement TensorFlow 2.10 :

```powershell
python -m pip install -r requirements/deliverable-2.txt
```

Cette commande doit être exécutée depuis le terminal associé au kernel
`tounum-tf210`.

## Dataset

Le notebook cherche automatiquement le dossier `Photo` dans les emplacements
relatifs usuels. Pour un autre emplacement :

```powershell
$env:TOUNUM_L2_PHOTO_DIR = "D:\datasets\TouNum\Photo"
```

Une archive peut également être indiquée :

```powershell
$env:TOUNUM_L2_PHOTO_ZIP = "D:\datasets\Dataset Livrable 1 - Photo.zip"
```

Les manifests communs de `artifacts/deliverable1/full_run/` sont réutilisés
s'ils existent. Sinon, un split Photo autonome et déterministe est créé.

## Exécution

1. Sélectionner le kernel `tounum-tf210`.
2. Garder `SMOKE_TEST=True` et lancer `Run All`.
3. Vérifier que toutes les cellules terminent sans erreur.
4. Mettre `SMOKE_TEST=False`.
5. Redémarrer le kernel et lancer `Run All` pour l'expérience complète.

Le full run entraîne trois autoencodeurs depuis zéro : BCE, MSE et MAE + SSIM.
Les paramètres et modèles sont sélectionnés sur validation ; le test sert
uniquement à l'évaluation finale.

## Résultats attendus

Pour un bruit gaussien `σ=0,15`, le candidat MAE + SSIM doit atteindre environ :

- MAE : `0,036` ;
- PSNR : `25,8 dB` ;
- SSIM : `0,784`.

De petites variations sont normales selon le GPU, CUDA et TensorFlow.

## Artefacts

Les sorties sont écrites dans :

- `artifacts/deliverable2/smoke_test/` ;
- `artifacts/deliverable2/full_run/`.

Elles comprennent les checkpoints, manifests, journaux d'entraînement, métriques,
comparaisons par image, tests de robustesse et le contrat de déploiement.
Le dossier `artifacts/` reste local et n'est pas versionné dans Git.

## Limite d'utilisation

Le modèle est spécialisé dans le bruit gaussien. Il ne doit pas être appliqué
automatiquement au flou, à la compression JPEG, à la luminosité ou au contraste
sans entraînement spécialisé.
