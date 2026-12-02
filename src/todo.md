# Todo

| #  | Bloc                                          | Pourquoi                                                    | Avancement |
|----|-----------------------------------------------|-------------------------------------------------------------|------------|
| 00 | Tensor + autograd                             | Les briques de calcul et le backward                        | FINI       |
| 01 | Module, Linear, init                          | Des modèles avec des paramètres à entraîner                 | FINI   |
| 02 | SGD → momentum → Adam + boucle d'entraînement | Entraîner pour de vrai, premier jalon : XOR qui converge    | FINI       |
| 03 | MLP sur MNIST                                 | NN de base                                                  | FINI       |
| 04 | Embedding + bigramme char-level               | Comprendre du texte                                         | -          |
| 05 | MLP sur fenêtre de N tokens                   | Fenêtre de contexte                                         | -          |
| 06 | CNN basique                                   | Autre type de NN (branche latérale, pas requis pour le GPT) | En cours   |
| 07 | Attention 1 tête + masque causal              | Base des Transformers                                       | -          |
| 08 | Bloc complet (multi-head, LN, résiduelles)    | Morceau de transformer                                      | -          |
| 09 | Positions (apprises → RoPE)                   | Encodage de l'ordre des tokens                              | -          |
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
- [x] `backward()` libère le graphe (cycle `out`, `_backward`), option `retain_graph`
- [x] Gradient des noeuds intermédiaires remis à zéro avant chaque backward -> gain de ram enorme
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
- [ ] Scheduler du learning rate (cosinus, WSD) : avant le GPT
- [ ] Sauvegarde et chargement des poids (dans `BasicModule`, avec les buffers)
- [ ] Garder les poids de la meilleure époque, et tester ceux-là
- [ ] K-fold cross validation, ou plusieurs graines de découpage
- [ ] Un lr réglé par optimiseur avant de les comparer
- [ ] (optionnel) Augmentation de données, Dropout
- [ ] (optionnel) Afficher les images mal classées

### Limites connues
- Le MLP plafonne vers 98 % : il perd la structure 2D de l'image (→ CNN, étape 06).
- La démo se trompe sur les écritures absentes de MNIST (9 et 1 "européen" vs ), avec une forte confiance.
- Le test a été fait sur les poids de la dernière époque, pas de la meilleure.

## 06 · CNN basique   [En cours]

Fait avant les étapes 04 et 05 car c'est la suite des MLP pour MNIST.

### Fait
- [x] `ultra_naive_conv` : patchs découpés pixel par pixel, empilés avec `stack`, puis un `@`, simple mais super lent
- [x] `cross_corr2d` : version "décaler et additionner", plusieurs canaux d'entrée et de sortie, biais, stride, dilatation
- [x] `zero_pad2D` : backward = la tranche centrale du gradient
- [x] Module `Conv2D` : poids `(C_out, C_in, kh, kw)`, biais, He (fan_in = C_in × kh × kw), padding, arguments validés
- [x] `max_pool2d` générique (noyau, stride, dilatation) : les mêmes tranches que la conv, réduites avec `maximum`
- [x] Modules `MaxPool2D` et `Unsqueeze`, `_to_tuple` partagé dans `BasicModule`
- [x] Bug mémoire trouvé grâce au CNN : le graphe n'était libéré que par le ramasse-miettes (8 Go → 250 Mo une fois corrigé)
- [x] Tests : version naive, gradcheck, équivariance, PyTorch, alignement du padding, gradient du pooling pixel par pixel, libération du graphe
- [x] Premier CNN sur MNIST (9 098 paramètres, 1 graine) : 98,13 % avec AdamW, 98,25 % avec AdEMAMix

### À tester
- [ ] CNN sur 5 graines, AdamW et AdEMAMix, 9 époques, batch 128 : les mêmes conditions que le tableau du MLP
- [ ] 15 époques, 1 graine, CNN **et** MLP 256 : où chacun plafonne
- [ ] CNN plus large (32 puis 64 filtres) : atteint-il 99 % ?
- [ ] Robustesse au décalage : décaler les images de validation de 0 à 4 pixels, courbe précision / décalage, MLP vs CNN, sans réentraîner
- [ ] AdamW à lr 2e-4, pour séparer l'effet de l'optimiseur de celui du learning rate
- [ ] (optionnel) Dernière couche initialisée à zéro : loss initiale = log(10)
- [ ] Évaluation unique sur le test du meilleur CNN (vérifier que l'entraînement final utilise le CNN et pas `mlp_256` par défaut)

### À faire
- [ ] Compte-rendu des résultats : paramètres (7 850 / 9 098 / 203 530), vitesse, bug mémoire, loss initiale gonflée par le pooling
- [ ] Sauvegarde et chargement des poids (dans `BasicModule`, avec les buffers)
- [ ] Démo : choisir entre le MLP et le CNN, essayer des chiffres décalés
- [ ] Renommer `mlp_mnist.py` en `mnist.py`
- [ ] (optionnel) Conv rapide : im2col en forward, col2im en backward écrit à la main, testée contre `cross_corr2d`
- [ ] (optionnel) Version Toeplitz de la convolution, comme troisième test

### Limites connues
- Conv lente : ~60× plus lente que le MLP par batch (190 ms contre 3 ms) pour ~1,5× plus de calculs. Beaucoup de petites opérations, de grosses activations, et chaque tranche alloue un tableau pleine taille au backward.
- Le max-pool gonfle les activations (×2,5 à ×3 par pooling) : loss initiale à 4,4 même avec LeCun sur la dernière couche
- Pas de padding dans `MaxPool2D` (il faudrait padder avec −∞, pas avec des zéros)
- Égalité dans une fenêtre de pooling : le gradient va à la dernière case (PyTorch : la première)
- `cross_corr2d` attend une entrée à 4 axes `(B, C_in, H, W)` : `Unsqueeze(1)` pour les images MNIST
- `argmax` renvoie les indices en float (à corriger)


## Ménage 
- [ ] `argmax` : enlever le `.astype(...)`
- [ ] `utils.py` : supprimer la méthode `batch_size` masquée par l'attribut
- [ ] `interface.py` : la docstring dit encore `-m src.s03_mnist.dessin`
- [ ] `mlp_mnist.py` : imports inutilisés, "régression linéaire" → "logistique"
- [ ] `autograd_test.py` : trois tests en double (`one_hot`, `div_backward`, softmax grands logits)
- [ ] Docstring de `backward()` : décrire la remise à zéro des intermédiaires