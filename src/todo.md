# Todo

| #  | Bloc                                          | Pourquoi                                                    | Avancement |
|----|-----------------------------------------------|-------------------------------------------------------------|------------|
| 00 | Tensor + autograd                             | Les briques de calcul et le backward                        | FINI       |
| 01 | Module, Linear, init                          | Des modèles avec des paramètres à entraîner                 | FINI   |
| 02 | SGD -> momentum -> Adam + boucle d'entraînement | Entraîner pour de vrai, premier jalon : XOR qui converge    | FINI       |
| 03 | MLP sur MNIST                                 | NN de base                                                  | FINI       |
| 3.5 | CNN basique                                   | Autre type de NN (branche paralele, pas requis pour le GPT) | FINI  |
| 04 | Embedding + bigramme char-level               | Comprendre du texte                                         | -          |
| 05 | MLP sur fenêtre de N tokens                   | Fenêtre de contexte                                         | -          |
| 07 | Attention 1 tête + masque causal              | Base des Transformers                                       | -          |
| 08 | Bloc complet (multi-head, LN, résiduelles)    | Morceau de transformer                                      | -          |
| 09 | Positions (apprises -> RoPE)                   | Encodage de l'ordre des tokens                              | -          |
| 10 | GPT char-level + génération                   | GPT basique                                                 | -          |
| 11 | BPE, KV cache, top-k/top-p                    | Plus de performances                                        | -          |


## 00 · Tensor + autograd   [OK]

### Fait
- [x] `BasicNDArray` : buffer plat, shape, strides, offset
- [x] Vues sans copie : indexation partielle, `transpose`, `broadcast_to`, `reshape` (si contigu)
- [x] `flat()` en odomètre, `is_contiguous`, `matmul` naïf
- [x] `unbroadcast`, testée vs PyTorch
- [x] `BasicTensor` : graphe, tri topologique post-ordre, accumulation, `_accumulate` avec invariant de shape
- [x] `detach`, `no_grad`
- [x] Ops : `+ - * / ** @`, ops inversées, `neg`, `sum`/`mean` avec axe, `exp`, `log`, `relu`, `maximum`, `max(axis)`
- [x] Ops de forme : `reshape`, `flatten`, `squeeze`, `expand_dims`, `transpose`, `swapaxes`, `__getitem__`
- [x] `lse`, `naive_softmax`, `stable_softmax`, `log_softmax`, `naive_cross_entropy`
- [x] `gradcheck` avec tolérance absolue, relative et message d'erreur
- [x] `cross_entropy(logits, cibles)` construite sur `log_softmax`.
- [x] `stack`, avec un backward qui redistribue le gradient
- [x] `@` avec des vecteurs 1-D (backward corrigé)
- [x] `zero_pad2D`, `max_pool2d`
- [x] `cross_corr2d_fused` : im2col en forward, col2im en backward écrit "à la main", en NumPy (plus rapide)
- [x] `backward()` libère le graphe (cycle `out`, `_backward`), option `retain_graph` -> gain de ram enorme
- [x] Gradient des noeuds intermédiaires remis à zéro avant chaque backward -> un double backward marche
- [x] Pleins de tests

### Optionnel a faire
- [ ] (optionnel) CE fusionnée, backward `(p − y) / N` 
- [ ] (optionnel) BCE

### Limites connues
- `backward()` seulement sur un scalaire
- Le `BasicNDArray` n'a pas d'arithmétique élément par élément : l'autograd tourne sur NumPy (aussi pour des raisons de performances)


## 01 · Module, Linear, init     [OK]

### Fait
- [x] Module basic
- [x] Module `Linear` : `x @ W.T + b`
- [x] Init He / Xavier
- [x] Tester les init

## 02 · Optimiseurs et boucle d'entraînement [0K]

### Fait
- [x] Classe `Optimizer` (ABC) : `step()`, `zero_grad()`
- [x] SGD, momentum, Adam 
- [x] XOR en MSE et en CE et comparaison des optimiseurs
- [x] Verification des neurones cachés pour voir pourquoi ça échoue parfois (On a des ReLU mortes ou toujours actives -> le réseau devient linéaire)
- [x] AdamW vs Adam
- [x] Tests de trajectoire vs PyTorch
- [x] Schedulers de learning rate (`lr_scheduler.py`) : linéaire, cosinus, sequentiel, WSD
- [x] `initial_lr` dans l'optimiseur, pour que plusieurs schedulers enchaînés partagent le même lr de base

## 03 · MLP sur MNIST   [OK]

### Fait
- [x] Chargement de MNIST 
- [x] `split` train / validation, `minibatch`, `BasicDataLoader`
- [x] `Flatten` et `Normalize` dans le modèle 
- [x] `cross_entropy` avec des indices de classe
- [x] Loss initiale vérifiée (~ log(10), LeCun sur la dernière couche)
- [x] Boucles d'entraînement et d'évaluation 
- [x] Comparaison 5 modèles * 4 optimiseurs sur 5 graines
- [x] Évaluation unique sur le test : 97,7 % (MLP 256, AdamW)
- [x] Démo interactive : dessiner un chiffre, prédiction en temps réel
- [x] Tests du chargement et du pipeline vs PyTorch

### Plus tard
- [x] Scheduler du learning rate (cosinus, WSD)
- [x] Garder les poids de la meilleure époque (`restaurer_meilleur` dans `entrainer_modele`)
- [ ] (optionnel) Évaluer sur le test les poids de la meilleure époque
- [ ] K-fold cross validation, ou plusieurs graines de découpage
- [ ] Un lr réglé par optimiseur avant de les comparer
- [ ] (optionnel) Augmentation de données, Dropout
- [ ] (optionnel) Afficher les images mal classées

### Limites connues
- Le MLP plafonne vers 98 % : il perd la structure 2D de l'image (-> CNN, étape 3.5).
- La démo se trompe sur les écritures absentes de MNIST (9 et 1 "européen" vs américain), avec une forte confiance.
- Le test a été fait sur les poids de la dernière époque, pas de la meilleure.

## 3.5 · CNN basique   [OK]

Fait avant les étapes 04 et 05 car c'est la suite des MLP pour MNIST.

### Fait
- [x] `ultra_naive_conv` : patchs découpés pixel par pixel, empilés avec `stack`, puis un `@`, simple mais super lent
- [x] `cross_corr2d` : version "décaler et additionner", plusieurs canaux d'entrée et de sortie, biais, stride, dilatation
- [x] `cross_corr2d_fused` : im2col + col2im écrit à la main avec une seule opération dans le graphe (46 ms -> 14 ms sur une conv du CNN)
- [x] `zero_pad2D` : backward = la tranche centrale du gradient
- [x] Module `Conv2D` : poids `(C_out, C_in, kh, kw)`, biais, He (fan_in = C_in × kh × kw), padding, arguments validés
- [x] `max_pool2d` générique (noyau, stride, dilatation) : les mêmes tranches que la conv, réduites avec `maximum`
- [x] Modules `MaxPool2D` et `Unsqueeze`, `_to_tuple` partagé dans `BasicModule`
- [x] `BatchNorm2D` : layer de normalisation
- [x] Bug mémoire trouvé grâce au CNN : le graphe n'était libéré que par le garbage-collector (8 Go -> 250 Mo une fois corrigé)
- [x] Bug de la BatchNorm : `n / n - 1` au lieu de `n / (n - 1)`, la variance glissante tombait à 0 (loss val à 150 000)
- [x] Runs en parallèle dans `mnist.py` (ex `mlp_mnist.py`) : un processus par seed (`--seeds`, `--epochs`, `--processus`)
- [x] Tests : conv version naive, gradcheck, équivariance, PyTorch, alignement du padding, gradient du pooling pixel par pixel, libération du graphe, BatchNorm (train, eval, stats glissantes)
- [x] CNN sur 5 seeds × 7 configurations (avec et sans scheduler) : 98,38 % (AdamW + WSD)
- [x] CNN avec BatchNorm (16 -> 32 filtres, 1 seed) : 98,70 % (AdamW + WSD), pic à 98,92 % (AdEMAMix + WSD)
- [x] Compte-rendu des deux runs : `resultats_cnn_schedulers.md`
- [x] Renommer `mlp_mnist.py` en `mnist.py`
- [x] Sauvegarde et chargement des poids :
  - `state_dict()` / `load_state_dict(strict=...)` dans `BasicModule` 
  - Buffers : `_buffers` + `add_buffer`
  - `module_saving.py` : `save` / `load` en `.npz`
- [x] `common_modeles.py` : factory des modèles et des schedulers pour mnist
- [x] `mnist.py`
- [x] Démo : choix MLP / CNN et optimiseur (AdamW + WSD / AdEMAMix), entraînement en arrière-plan avec barre de progression si les poids n'existent pas

### Optionnel
- [ ] Architecture en JSON à côté des poids, pour recharger un modèle sans connaître sa factory
- [ ] Démo : une option pour perturber le dessin (décalage, rotation, bruit) et voir le MLP qui marche plus
- [ ] Démo : garder le choix de l'optimiseur d'un lancement à l'autre
- [ ] Augmentation de données (décalages +/- n pixels, petites rotations) 
- [ ] Global average pooling à la place de `Flatten -> Linear` (invariance par translation)
- [ ] Entraîner sur les 60 000 images, évaluer une seule fois sur les 10 000 du test
- [ ] Calibration : confiance affichée vs précision réelle (le MLP peut completement se tromper avec des logits de sortie à 99%)
- [ ] (optionnel) Robustesse au décalage mesurée : précision selon le décalage (0 à 4 pixels), MLP vs CNN, sans réentraîner
- [ ] (optionnel) Weight decay plus fort ou dropout pour voir si ca influs sur le sur-apprentissage
- [ ] (optionnel) AdamW + warmup/cosinus vs WSD, sur 5 seeds
- [ ] (optionnel) Dernière couche initialisée à zéro pour avoir la loss initiale = log(10)
- [ ] (optionnel) Version Toeplitz de la convolution, comme troisième test
- [ ] (optionnel) CuPy pour calculer sur le GPU (un module "backend" qui choisit NumPy ou CuPy)

### Limites connues
- Conv lente sur CPU : ~25 s par epoch pour le petit CNN, ~130 s pour le CNN avec BatchNorm. Le parallélisme aide peu : les processus se partagent la bande passante mémoire.
- Le max-pool gonfle les activations (x2,5 à x3 par pooling) : loss initiale à 4,4 même avec LeCun sur la dernière couche
- Pas de padding dans `MaxPool2D` (il faudrait padder avec −inf, pas avec des zéros)
- Égalité dans une fenêtre de pooling : le gradient va à la dernière case (alors que PyTorch c'est la première)
- `cross_corr2d` attend une entrée à 4 axes `(B, C_in, H, W)` : `Unsqueeze(1)` pour les images MNIST
- `argmax` renvoie les indices en float (à corriger)
- Le `CosineScheduler` reste à `eta_min` après `total_iters` -> faire une version "cyclique" (comme pytorch)
- Les `.npz` ne contiennent que les valeurs : il faut la même factory pour recharger.
- Pas compatible avec un `state_dict` PyTorch (ex: gamma de BatchNorm s'appelle `affine` (PyTorch : `weight`) et on n'a pas `num_batches_tracked`)
- Un module partagé apparaît deux fois dans le `state_dict` (comme PyTorch)


## Ménage :(
- [ ] `utils.py` : supprimer la méthode `batch_size` masquée par l'attribut
- [ ] `autograd_test.py` : trois tests en double (`one_hot`, `div_backward`, softmax grands logits)
- [ ] Docstring de `backward()` : décrire la remise à zéro