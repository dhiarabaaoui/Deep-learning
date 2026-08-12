---
title: TouNum Vision Lab
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# TouNum Vision Lab

Démonstrateur du pipeline en trois étapes :

1. classification Photo / Non-photo avec MobileNetV2 ;
2. restauration d’un bruit gaussien avec un autoencodeur MAE + SSIM ;
3. génération d’une légende anglaise avec ViT + Transformer.

Les modèles sont chargés à la demande et aucune base de données ni fichier
d’image n’est créé par l’application. L’hébergeur peut appliquer sa propre
politique de journalisation. L2 est spécialisé dans le bruit gaussien et L3
peut produire des erreurs ou des hallucinations.

Le Space est prévu pour un matériel CPU avec une seule inférence à la fois. Une
première analyse après redémarrage peut prendre quelques secondes.
