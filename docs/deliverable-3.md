# Livrable 3 — génération de légendes d’images

Le notebook [`notebooks/03_image_captioning.ipynb`](../notebooks/03_image_captioning.ipynb)
entraîne et compare deux systèmes de *captioning* sur MS COCO 2017 :

- ResNet-50 spatial + LSTM + attention de Bahdanau ;
- ViT préentraîné + Transformer Decoder.

Les décodeurs sont entraînés pendant l’exécution. Aucun checkpoint entraîné par
ce projet n’est nécessaire au démarrage. Les encodeurs gelés utilisent leurs
poids publics ImageNet et Hugging Face.

## Environnement

- Windows natif ;
- Python 3.10 ;
- TensorFlow 2.10 ;
- kernel Jupyter `tounum-tf210` ;
- GPU fortement recommandé pour le benchmark complet.

Depuis le terminal associé à ce kernel :

```powershell
python -m pip install -r requirements/deliverable-3.txt
```

Pour utiliser les scorers COCO officiels BLEU, ROUGE-L et CIDEr :

```powershell
python -m pip install "pycocoevalcap>=1.2"
```

Puis mettre `REQUIRE_OFFICIAL_COCO_METRICS=True` dans la configuration. Sans ce
paquet, le notebook produit des métriques déterministes internes et les étiquette
explicitement `fallback_deterministic`.

## Dataset

Le dossier COCO doit contenir :

```text
COCO 2017/
├── train2017/
├── val2017/
└── annotations/
    ├── captions_train2017.json
    └── captions_val2017.json
```

Le chemin local déjà utilisé par le projet est détecté automatiquement. Pour un
autre emplacement, définir la variable avant de démarrer Jupyter :

```powershell
$env:COCO_ROOT = "D:\datasets\COCO 2017"
```

## Première exécution et Internet

La première construction de chaque encodeur télécharge :

- les poids ImageNet de ResNet-50 ;
- `google/vit-base-patch16-224-in21k` depuis Hugging Face.

Une coupure Internet n’interrompt pas l’entraînement si ces fichiers sont déjà
présents dans les caches locaux. Si elle survient pendant un téléchargement,
relancer la cellule concernée une fois la connexion revenue.

## Exécution

1. Sélectionner le kernel `tounum-tf210`.
2. Conserver `SMOKE_TEST=True` et lancer `Run All`.
3. Vérifier que les deux expériences et l’inférence terminent sans erreur.
4. Mettre `SMOKE_TEST=False`.
5. Redémarrer le kernel et lancer `Run All` pour le benchmark complet.

Le mode complet utilise 20 000 images d’entraînement, 1 000 de validation et
1 000 de test. Le train et la validation proviennent de `train2017`; le test
provient exclusivement de `val2017`.

`RESUME_COMPLETED_EXPERIMENTS=False` est la valeur normale : les deux décodeurs
sont réentraînés. Après une interruption, elle peut être mise à `True` pour
reprendre les résultats partiels produits par le même mode d’exécution.

## Stockage et durée

Le benchmark complet demande approximativement 11 Go de caches de features pour
ResNet-50 et ViT, en plus du dataset, des checkpoints et des sorties. Le notebook
effectue un contrôle de l’espace libre avant l’extraction.

Les caches contiennent uniquement les sorties d’encodeurs publics gelés. Ils
peuvent être réutilisés ; les poids des décodeurs restent issus de l’entraînement
du notebook courant.

## Résultats de référence

Sur le protocole 20k/1k/1k avec le backend interne déterministe, le comportement
attendu est le suivant :

| Modèle | Décodage généralement retenu | BLEU-4 test | CIDEr test |
|---|---|---:|---:|
| ResNet-50 + Bahdanau | Beam-3 | environ 0,242 | environ 0,874 |
| ViT + Transformer | Greedy | environ 0,274 | environ 1,059 |

De petites variations sont normales selon le GPU et les bibliothèques. Les
valeurs obtenues avec `pycocoevalcap` ne doivent pas être comparées directement
aux valeurs du backend interne ; consulter la colonne `metric_backend`.

## Artefacts et inférence

Les sorties sont enregistrées dans :

- `artifacts/deliverable3_final/smoke_test/` ;
- `artifacts/deliverable3_final/full_run/`.

Elles comprennent les manifests, caches signés, tokenizer, checkpoints,
historiques, métriques validation/test, prédictions, décision et contrat de
déploiement. `artifacts/` reste local et n’est pas versionné dans Git.

Après `Run All`, une image peut être traitée avec :

```python
caption_image(r"D:\images\photo.jpg")
```

La sortie contient la légende, la stratégie de décodage, le modèle retenu et les
temps d’extraction et de génération.

## Limites

Le modèle produit des légendes en anglais, comme les annotations COCO. Les
métriques automatiques ne suffisent pas à détecter toutes les hallucinations ou
erreurs de relation ; une évaluation humaine reste nécessaire avant un usage
réel.
