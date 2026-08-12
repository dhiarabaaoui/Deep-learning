# TouNum Vision Lab — démonstrateur

La démo relie les trois livrables sans réentraînement : MobileNetV2 classe
l’entrée, l’autoencodeur restaure uniquement le bruit gaussien, puis
ViT–Transformer génère une légende anglaise. Le front web sur mesure sépare
clairement L1, L2 et L3 ; FastAPI expose le pipeline d’inférence local.

## Modèles de déploiement

Les fichiers sélectionnés sont exportés dans `demo/models/` par :

```powershell
python scripts/export_demo_models.py
```

Le registre `demo/model_registry.json` conserve les seuils, dimensions,
stratégies et empreintes SHA-256. Toute copie corrompue ou remplacée est refusée.

Les binaires `.keras` et `.h5` sont suivis avec Git LFS. Avant le premier commit :

```powershell
git lfs install
git lfs track "demo/models/*.keras" "demo/models/*.h5"
```

## Exécution locale

Utiliser Python 3.10 dans l’environnement `tounum-tf210`. Sur la machine de
développement, le lanceur sélectionne automatiquement cet environnement :

```powershell
.\run_demo.ps1
```

Ne pas utiliser le `python` global en Python 3.12 : TensorFlow 2.10 n’y est pas
disponible. Pour une nouvelle installation, exécuter explicitement `pip` dans
l’environnement Python 3.10 :

```powershell
& "$env:USERPROFILE\anaconda3\Scripts\conda.exe" run -n tounum-tf210 python -m pip install -r requirements/demo.txt
```

Ouvrir ensuite `http://127.0.0.1:7860`.

Le premier chargement peut télécharger le ViT public
`google/vit-base-patch16-224-in21k`. Les ouvertures suivantes utilisent le
cache Hugging Face local.

## Scénarios de démonstration

- **Démonstration contrôlée** : ajoute un bruit gaussien à une image propre,
  restaure l’image puis calcule MAE, PSNR et SSIM par rapport à l’originale.
- **Restaurer l’image envoyée** : applique L2 à une image supposée bruitée ;
  aucune amélioration objective n’est affirmée sans référence propre.
- **Sans débruitage** : classe puis génère directement la légende.

Par défaut, une entrée classée Non-photo arrête L2 et L3. Le forçage explicite
est disponible uniquement pour explorer les limites hors domaine.

## Tests

```powershell
python scripts/test_demo_pipeline.py
python scripts/benchmark_demo.py --device gpu --iterations 2
python scripts/benchmark_demo.py --device cpu --iterations 2
```

Les rapports sont écrits sous `artifacts/` et restent hors Git.

## Docker

Depuis la racine du dépôt :

```powershell
docker build -f demo/Dockerfile -t tounum-vision-lab .
docker run --rm -p 7860:7860 tounum-vision-lab
```

## Hugging Face Spaces

Créer le package autonome :

```powershell
python scripts/prepare_hf_space.py
```

Le dossier `dist/huggingface-space/` contient uniquement l’application, les
modèles, le `Dockerfile`, les dépendances et le README de Space. Son contenu peut
être envoyé dans un Space configuré avec le SDK Docker et le port 7860.

Pour une première publication, le CPU est suffisant : les benchmarks locaux
mesurent environ 1,7 seconde par requête chaude sur CPU et environ 504 Mio de
mémoire supplémentaire. L’API limite la concurrence à une inférence.

## Vercel

La démonstration publique est disponible à l’adresse suivante :

**https://tounum-vision-lab.vercel.app**

Le package Vercel reproductible est généré avec :

```powershell
python scripts/prepare_vercel.py
cd dist/vercel
vercel deploy --prod
```

`demo/Dockerfile.vercel` installe la distribution Linux CPU de TensorFlow,
découpe le checkpoint ViT pour le registre de conteneurs et charge les modèles
à la demande. Le site répond ainsi immédiatement après un démarrage à froid ;
le premier appel à chaque livrable peut prendre quelques secondes de plus.

Si le dépôt se trouve dans un dossier synchronisé et que l’envoi reste bloqué,
copier le contenu de `dist/vercel/` dans un dossier temporaire local avant
d’exécuter la commande Vercel.

## Confidentialité et limites

- aucune base de données ni fichier d’image créé par l’application ;
  l’hébergeur peut néanmoins appliquer sa propre politique de journalisation ;
- limite de 12 Mo par fichier et 25 millions de pixels ;
- L2 validé pour le bruit gaussien, pas pour flou/JPEG/luminosité ;
- légendes L3 en anglais, potentiellement imparfaites ;
- démo de recherche, pas un service de décision critique.
