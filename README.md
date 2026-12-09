# DIY-ML

Récréer tout, du tensor au GPT, en construisant chaque brique soi-même.

Ce repo est un projet d'apprentissage : je pars des bases du machine learning (un tableau multidimensionnel, un moteur 
de différentiation automatique) et je monte, étape par étape, jusqu'à un petit modèle de langage génératif, en passant par les MLP et les CNN.


## Demo MLP & CNN
Le projet peut à ce stade entraîner et utiliser des MLP et CNN, avec mon propre autograd, sans jamais utiliser PyTorch pour l'entrainement ou l'inférence. 

La démo permet dessiner un chiffre à la souris pendant que le modèle choisi donne ses probabilités en temps réel.

<p align="center">
  <img src="docs/demo.gif" width="560" alt="Démo : on dessine un chiffre pendant que le MLP ou le CNN le reconnait en temps réel">
</p>

Pour tester la demo vous-même : 
```bash 
uv run python -m src.s03_mnist.interface
```

(Peut prendre quelques minutes à charger mnist et entrainer les modèles la première fois que la démo est lancée)

## Le principe

Chaque étape existe parce que la précédente bloque sur un truc. Un MLP ne prend qu'une entrée de taille fixe, 
alors que le texte est séquentiel : d'où les embeddings. Une fenêtre de contexte fixe est pas top : d'où l'attention. 
Etc jusqu'au GPT.

Les blocs de base sont d'abord écrits à la main pour comprendre ce qu'ils font, puis on s'appuie sur les bibliothèques 
standard quand le but devient d'aller plus loin plutôt que de passer son temps à tout réoptimiser :

- le `BasicNDArray` réimplémente les bases de NumPy (buffer plat, shape, strides, vues) en Python pur ;
- l'autograd (`BasicTensor`) tourne sur NumPy, (pour la vitesse !) ;
- PyTorch sert pour comparer dans les tests.

## Avancement

| #  | Étape                                      | Statut   |
|----|--------------------------------------------|----------|
| 00 | Tensor + autograd                          | Fini     |
| 01 | Module, Linear, initialisation             | Fini |
| 02 | Optimiseurs et boucle d'entraînement       | Fini  |
| 03 | MLP sur MNIST                              | Fini     |
| 3.5 | CNN basique                                | Fini|
| 04 | Embedding                                  | À faire  |
| 05 | MLP sur fenêtre de N tokens                | À faire  |
| 07 | Attention une tête + masque causal         | À faire  |
| 08 | Bloc complet (multi-head, LN, résiduelles) | À faire  |
| 09 | Positions (apprises, puis RoPE)            | À faire  |
| 10 | GPT char-level + génération                | À faire  |
| 11 | BPE, KV cache, top-k / top-p               | À faire  |

Le détail est dans `todo.md`.

## Étape 00 : tensors et autograd

### `BasicNDArray` : un NumPy minimalist

- Un buffer plat qui ne bouge jamais, et des métadonnées (shape, strides, offset) qui permettent de savoir la façon de le lire.
- Des vues sans copie et indexation partielle, `transpose`, `broadcast_to` (avec un stride nul sur l'axe étendu), `reshape` (uniquement sur un tableau contigu).
- Un parcours `flat()` qui suit les strides et pas l'ordre du buffer.
- Un `matmul` basique qui fonctionne sur n'importe quelle vue, transposée ou broadcastée, sans code spécifique avec toute 
la lecture qui passe par un seul endroit.

### `BasicTensor` : autograd

- Un DAG construit pendant le forward : chaque opération crée un noeud et lui attache, la fonction qui propage le gradient.
- Un tri topologique (parcours en profondeur postfix, inversé) pour appeler les backward dans le bon ordre.
- L'accumulation des gradients, qui gère les tensors consommés plusieurs fois (résiduelles, poids partagés).
- `unbroadcast`, qui ramène chaque gradient à la shape de son tensor.
- `detach()` et `no_grad()` pour sortir des valeurs du graphe.


### Les points clés :

- Pourquoi `transpose` ne copie rien + pourquoi `.contiguous()` existe dans PyTorch.
- Pourquoi le broadcasting coûte rien en mémoire.
- Pourquoi un tri topologique, pourquoi il faut ajouter le noeud après ses parents.
- Pourquoi le softmax naïf casse sur des logits à 1000, et comment le log-sum-exp le répare.

A comprendre plus profondément :
- Pourquoi le backward est un produit jacobienne-vecteur qui ne construit jamais la jacobienne.

## Étape 01 : Module, Linear et layers

### `BasicModule` : équivalent à `nn.Module` de PyTorch

- Un arbre de modules : chaque module peut contenir des sous-modules et des paramètres.
- Enregistrement automatique par `__setattr__` : écrire `self.fc1 = Linear(...)` ou `self.W = BasicParameter(...)`. Réaffecter un attribut met à jour l'enregistrement.
- `parameters()` renvoie tous les paramètres du modèle, récursivement. Un poids partagé entre plusieurs modules n'est renvoyé qu'une fois.
- `children()` et `apply()` parcourent l'arbre, avec la même déduplication pour un module enregistré à plusieurs endroits.
- Accès par chemin : `get_submodule("bloc.fc1")`, `get_subparam("bloc.fc1.W")`.
- `train()` / `eval()` propagent le mode à tous les sous-modules (utile pour le Dropout et BatchNorm).
- `zero_grad()` remet à zéro les gradients de tous les paramètres.
- `monModule(x)` permet de faire directement `monModule.forward(x)`.

### `BasicParameter`

Une sous-classe de `BasicTensor`, avec `requires_grad=True` par défaut. Permet au module de distinguer un poids d'une activation.

### `Init` : les initialisations

- Une fonction générique, `variance_scaling_`, qui tire les poids avec une variance `scale / n`, où `n` est le fan_in, le fan_out ou leur moyenne. C'est l'équivalent du `VarianceScaling` de TensorFlow et JAX.
- He (`he_`), Xavier (`xavier_`) et LeCun (`lecun_`) qui sont des réglages prédéfinis du variance_scaling_, avec loi normale, uniforme ou normale tronquée.
- `normal_` avec un écart-type fixe (comme ce qu'utilise GPT-2), et `zeros_` pour les biais.
- Toutes modifient le paramètre sur place et gardent son dtype. Les fans suivent la convention de PyTorch (sortie en premier), et marchent aussi pour les convolutions.

### Layers

- `Linear` : poids rangés en `(out, in)` comme PyTorch, forward `x @ W.T + b`, biais optionnel, et initialisation He par défaut (modifiable à la construction).
- Chaque couche initialise ses propres paramètres dans `reset_parameters()`.
- `ReLU`, et `Sequential` qui enchaîne des modules, avec `len()`, l'indexation et le slicing (`model[0]`, `model[:2]`).

### Les points clés :

- Pourquoi un paramètre n'est pas juste "un tensor qui a besoin d'un gradient" : une activation en a besoin aussi et un poids gelé n'en a pas besoin mais reste un paramètre.
- Pourquoi l'enregistrement automatique : avec un enregistrement manuel, un oubli donne un paramètre qui ne s'entraîne jamais mais sans aucune erreur.
- Pourquoi dédoublonner les paramètres par identité et pas par nom : `fc1.W` et `fc2.W` portent le même nom mais sont deux poids différents, alors qu'un poids partagé ne doit être mis à jour qu'une fois.
- Pourquoi on n'initialise pas les poids à zéro : tous les neurones d'une couche resteraient identiques pour toujours (cf. problème de symétrie).
- Pourquoi c'est la variance qui compte et pas la distribution, et d'où viennent les facteurs : `1/n` pour garder la variance stable d'une couche à l'autre, `2/n` pour compenser ReLU qui en coupe la moitié.
- Pourquoi PyTorch range les poids en `(out, in)` : c'est la convention mathématique `y = Wx`, la transposée ne coûte rien et enfin le partage de poids entre l'embedding et la couche de sortie d'un GPT devient direct.

## Étape 02 : optimiseurs et boucle d'entraînement

### `Optimizer`

- Une classe abstraite qui reçoit `model.parameters()` et un learning rate. `zero_grad()` est commun, `step()` est propre à chaque optimiseur.
- La mise à jour modifie `param.data` directement, en NumPy, hors du graphe. Les paramètres sans gradient sont ignorés.

### Les optimiseurs

- `SGD` : `θ -= lr · g`.
- `MomentumGradient` : une vitesse par paramètre, conservée d'un pas à l'autre. Convention PyTorch : `v = μ · v + (1 − dampening) · g`, avec une copie du gradient au premier pas.
- `Adam` : Moyenne exponentielle des gradients (m, le momentum) et de leurs carrés (v, RMSprop) + une correction de biais pour le démarrage, et un compteur de pas par paramètre. Weight decay en L2.
- `AdamW` : Adam avec le weight decay découplé, appliqué directement aux poids plutôt qu'au gradient.
- `AdEMAMix` : AdamW avec un second momentum, lent (m₂, β₃ = 0.999 ou 0.9999), ajouté à la mise à jour avec un poids α.

### Les schedulers de learning rate

`lr_scheduler.py` : adapte le learning rate comme `torch.optim.lr_scheduler`.

- `LrScheduler` : Classe de base, `step()` met à jour le lr. Chaque scheduler qui en hérite doivent implémenter `get_lr()`.
- `LinearScheduler` : lr qui grandit linéairement de `start_factor * lr` à `end_factor * lr` (warmup ou descente).
- `CosineScheduler` : descente en demi-cosinus jusqu'à `eta_min`.
- `SequentialScheduler` : enchaîne plusieurs schedulers (par exemple un warmup puis un cosinus).
- `WSDScheduler` : warmup, stable, puis descente sur les derniers pas (avec linéaire, cosinus ou `1 − √t` comme option).

### XOR

Le premier réseau entraîné de bout en bout avec le moteur : un MLP `2 -> 8 -> 1` en MSE, ou `2 -> 8 -> 2` en cross-entropy, entraîné jusqu'à ce que les 4 points soient bien classés.

Sur 25 graines (les mêmes initialisations pour tous les optimiseurs), avec max 1000 pas :

| Loss | Optimiseur           | Réussis | Médiane  |
|------|----------------------|---------|----------|
| MSE  | SGD (lr 0.1)         | 25/25   | 16 pas   |
| MSE  | Momentum 0.9         | 19/25   | 13 pas   |
| MSE  | Adam (lr 1e-3)       | 23/25   | 374 pas  |
| MSE  | Adam (lr 1e-2)       | 24/25   | 44 pas   |
| CE   | SGD (lr 0.1)         | 23/25   | 32 pas   |
| CE   | Momentum 0.9         | 22/25   | 10 pas   |
| CE   | Adam (lr 1e-3)       | 23/25   | 251 pas  |
| CE   | Adam (lr 1e-2)       | 23/25   | 30 pas   |

Aucun optimiseur ne gagne vraiment : le problème est trop petit. En inspectant les neurones cachés, on voit que les échecs viennent de ReLU qui restent toutes actives (ou toutes mortes) sur les 4 points, le réseau devient linéaire, et un modèle linéaire ne peut pas représenter un XOR. Sur une seed qui réussit, on retrouve au contraire des neurones qui font un AND, des OR, ou ne s'activent que sur un seul point.

### Les points clés :

- Pourquoi l'optimiseur met à jour `.data` hors du graphe : la mise à jour ne doit pas être dérivée.
- Pourquoi SGD et la descente de gradient sont le même code : la seule différence est dans les données (un minibatch ou tout le dataset).
- Pourquoi le momentum à lr égal fait des pas environ 10 fois plus grands : avec `μ = 0.9`, la vitesse est une somme de gradients dont les poids totalisent `1 / (1 − μ) = 10`.
- Pourquoi Adam a besoin d'une correction de biais : m et v démarrent à zéro, et v (avec `β₂ = 0.999`) est bien plus sous-estimé que m. Sans correction, le premier pas serait environ 3 fois trop grand.
- Pourquoi Adam marche avec `lr = 1e-3` presque partout : le pas vaut environ `lr · m / √v`, de l'ordre de `lr` quelle que soit l'échelle des gradients.
- Pourquoi AdamW : avec SGD, ajouter `wd · θ` au gradient revient exactement à rétrécir les poids. Avec Adam, ce terme est divisé par `√v`, et chaque paramètre est régularisé différemment selon l'historique de ses gradients.
- Pourquoi un scheduler : un lr constant fait peut faire osciller le modèle autour du minimum en fin d'entraînement, un lr qui baisse lui permet de faire de petits ajustements. Le warmup évite d'avoir de trop grand grands pas au début.
- Pourquoi AdEMAMix a deux moments : une seule moyenne exponentielle ne peut pas à la fois suivre les gradients récents et garder du poids sur des gradients vieux de milliers de pas. On a ducoup m_1 pour les gradients récents et m_2 pour les gradients plus ancients.

## Étape 03 : MLP sur MNIST

### Les données

- `charger_mnist()` télécharge une seule fois le `.npz` de MNIST puis le relit depuis `data/`.
- `split()` met de côté une validation (10 % par défaut) : les **indices** sont mélangés mais pas les données, pour que chaque image garde son étiquette.
- `BasicDataLoader` : l'équivalent minimal du `DataLoader` de PyTorch. `for x, y in loader:` parcourt les batchs, dans un nouvel ordre à chaque epoch, et `len(loader)` donne le nombre de batchs. Sans mélange pour la validation.
- `cross_entropy` accepte maintenant directement des indices de classe (comme `F.cross_entropy`) : elle va chercher la log-probabilité de la bonne classe avec `log_probas[arange(N), y]`, sans construire de one-hot.

### Le prétraitement est dans le modèle

- `Flatten` : `(B, 28, 28) -> (B, 784)`, en gardant l'axe du batch.
- `Normalize(moyenne, ecart_type)` : centre et réduit les pixels, avec des statistiques calculées sur la partie entraînement uniquement.

Le modèle reçoit donc des pixels bruts, et quelqu'un qui l'utilise n'a pas besoin de connaître la normalisation :

```python
Sequential(Flatten(), Normalize(moyenne, ecart_type),
           Linear(784, 256, rng=rng), ReLU(), Linear(256, 10, rng=rng, init=Init.lecun_))
```

### Entraînement et comparaison

`mnist.py` entraîne chaque combinaison modèle * optimiseur sur 5 seed (même découpage pour toutes), garde pour chaque graine la meilleure epoch en validation, et affiche la moyenne et l'écart-type.

Exactitude de validation à la meilleure epoch, 5 graines, 9 epochs, batch 128 :

| Modèle (paramètres)                  | SGD lr 0.1     | Momentum 0.9 lr 0.01 | AdamW lr 1e-3  | AdEMAMix lr 2e-4   |
|--------------------------------------|----------------|----------------------|----------------|--------------------|
| linéaire 784 -> 10 (7 850)            | 91.52 ± 0.18 % | 91.55 ± 0.07 %       | 91.69 ± 0.12 % | **91.92 ± 0.06 %** |
| bottleneck 784 -> 8 -> 256 -> 10 (11 000) | 83.30 ± 7.89 % | 92.06 ± 0.75 %     | 93.73 ± 0.56 % | **94.09 ± 0.24 %** |
| mlp 784 -> 256 -> 10 (204 000)         | 97.50 ± 0.11 % | 97.51 ± 0.08 %       | 97.67 ± 0.04 % | **97.68 ± 0.09 %** |
| mlp 784 -> 512 -> 256 -> 10 (536 000)   | 97.65 ± 0.09 % | 97.59 ± 0.08 %       | 97.55 ± 0.23 % | **97.66 ± 0.17 %** |
| mlp 784 -> 1024 -> 10 (814 000)        | 97.67 ± 0.10 % | 97.60 ± 0.11 %       | 97.62 ± 0.09 % | **97.86 ± 0.11 %** |

Le MLP 256 avec AdamW, évalué une seule fois sur le jeu de test : **97,7 %**.

Ce que j'en retiens :

- L'architecture compte bien plus que l'optimiseur : plus de 5 points entre le modèle linéaire et un MLP, quelques dixièmes au plus entre les optimiseurs.
- Les optimiseurs se valent à peu près avec mes hyperparamètres (un seul lr chacun). AdEMAMix est légèrement devant sur le linéaire et le plus gros MLP. La vraie différence est la vitesse : AdamW et AdEMAMix atteignent leur meilleure epoch vers 4-6 puis surapprennent, SGD et le momentum n'ont souvent pas fini à 9 epochs.
- Le MLP 256 est le meilleur compromis : 4 fois plus de paramètres ne rapportent que ~0,2 point.
- Le bottleneck fait 2 points de mieux que le linéaire avec un nombre de paramètres comparable, mais il est instable avec SGD à lr 0.1.
- Le découpage de la validation pèse autant que ces écarts : le même modèle passe de 97,4 % à 98,1 % selon les 6 000 images mises de côté.

### La démo

**DISCLAIMER** : Ne connaissant pas Tkinter, j'ai fait l'interface a l'aide de l'IA générative. De plus, j'ai utilisé l'IA pour la 
fonction de téléchargement du dataset de MNIST sans avoir a importer TensorFlow, qui est lourd.

`interface.py` affiche une fenêtre tkinter où l'on dessine un chiffre à la souris, avec les 10 probabilités du modèle en temps réel. Le dessin est pré-process comme les MNIST (recadré dans une fenetre de 20 * 20, puis centré sur son "centre de masse" dans une image 28 * 28) 

Choix du modèle (MLP ou CNN) et de l'optimiseur avec lequel il a été entraîné (AdamW + WSD ou AdEMAMix). 
Poids chargés depuis `weights/` s'ils existent, sinon le modèle est entraîné en arrière-plan (avec une barre de progression) puis sauvegardé.

### Les points clés :

- Pourquoi la normalisation fait partie du modèle -> un utilisateur doit pouvoir lui donner une image brute sans connaitre les paramètres choisi à l'entrainement
- La loss initiale vaut environ Log(nb classe) car le modèle non entrainé est censé prédire chaque classe de manière uniforme. Cependant, le choix d'init fait un peu varier cette valeur
- Sur de petit batch, la loss d'entrainement peut beaucoup varier (par exemple passer 0.004 à 0.1 entre deux batch). Le problème est qu'une seule image ratée sur 32 suffit a fortement impacter la loss.
- Différence entre learning rate entre SGD et Adam : le pas de SGD vaut environ `lr * grad` alors que celui d'Adam environ `lr`
- Le early stopping : la loss de validation remonte dès que le modèle commence à mémoriser les exemples plutôt que la règle sous-jacente alors que celle d'entraînement continue de baisser. Le modèle fait de l'overfiting et généralise moins bien : il vaut mieux l'arrêter avant.
- MLP qui se trompe avec 87 % de confiance -> la softmax répartit toujours 100 % entre les 10 classes, meme si l'entrée ressemble à rien de connue. Il faudrait
  ajouter une classe "unknown" par exemple, mais l'entrainement est plus compliqué


## Étape 3.5 : CNN 
Note : J'ai avancé l'étape 6 en tant qu'étape 3.5 vu que c'est la suite logique du MLP et qu'on peut tester sur MNIST

### La convolution dans l'autograd
 
Pour calculer les conv j'ai trois méthodes qui font la meme chose :

- `ultra_naive_conv` : Version très simple mais particulièrement lente de la convolution. Pour chaque position de sortie
, on découpe le patch pixel par pixel, on empile tous les patchs avec `stack`, puis un seul matmul avec le kernel flatten. Ca construit des milliers de nœuds dans le graphe donc c'est surtout pour tester
- `cross_corr2d` : Version optimisée. Au lieu de loop sur les positions de sortie, on boucle sur les cases du kernel: pour chaque case `(u, v)`, toute l'image décalée de `(u, v)` est une slice qu'on multiplie par le poids de la case du kernel. Avec un kernel 3x3 ca fait 9 tranches, au lieu d'une boucle sur toutes les positions de l'image. Cette version gère plusieurs canaux d'entrée et de sortie (noyau `(C_out, C_in, kh, kw)`, avec un `@` sur l'axe des canaux), le biais, le stride et la dilatation. Genere par contre beaucoup d'op dans le graphe.
- `cross_corr2d_fused` : Version utilisée par mon `Conv2D`. Une seule opération dans le graphe, avec le forward et le backward écrits "à la main" en NumPy. Le forward range tous les patchs dans une grande matrice (im2col) et fait un seul produit matriciel. Le backward fait le contraire (col2im).
  

Autres ajouts :

- `stack` : empile des BasicTensor sur un nouvel axe avec le backward qui fait l'inverse, redécoupe le grad et rend à chaque BasicTensor d'origine.
- `@` avec des vecteurs 1-D. Marchait pas avant, maintenant ca transforme les vecteurs en une matrice 1D `(1, k)` ou `(k, 1)`, applique les formules habituelles, puis revient à la shape d'origine.
- `zero_pad2D` : ajoute des zéros autour des deux derniers axes. Le backward garde juste la partie centrale du gradient.
- `max_pool2d` : les mêmes tranches que la convolution, mais réduites avec un `maximum` au lieu d'une somme. Gère le noyau, le stride et la dilatation.
- `backward()` Vide le graphe au fur et à mesure (comme PyTorch), avec une option `retain_graph`.

### Les modules

- `Conv2D` : poids `(C_out, C_in, kh, kw)` initialisés avec He (fan_in = `C_in * kh * kw`), biais optionnel, stride, dilatation et padding.
- `MaxPool2D` : par défaut 2 * 2, qui divise chaque côté par deux. La stride vaut le noyau si on ne le donne pas.
- `BatchNorm2D` : normalise chaque channel avec la moyenne et la variance du batch pendant le train et avec des estimateur pendant le test.
- `Unsqueeze` : ajoute l'axe des canaux, `(B, 28, 28) -> (B, 1, 28, 28)`.

### Sauvegarde et chargement des poids

Le CNN avec BatchNorm met près de 30 min à s'entraîner (12 epochs) : on ne peut plus réentraîner à chaque lancement de la démo.

- `state_dict()` : dict plat `chemin -> np.ndarray`, avec les memes chemins que `get_subparam` (`"2.weight"`, `"3.running_mean"`...). C'est une copie qui n'est pas modifiée par la suite
- `load_state_dict(state_dict, strict=True)` : vérifie toutes les clés et toutes les shapes avant de faire les modifes, garde le dtype du modèle et écrit dans les paramètres et buffers existants. En mode strict=False, charge que les clés en commun et renvoie les clés qui sont manquantes ou en trop.
- Les buffers : des ndarray qui font partie de l'état du modèle mais qui ne sont pas entraînés (exemple : `running_mean` et `running_var` de BatchNorm, `moyenne` et `ecart_type` de `Normalize`). Ils sont déclarés avec `add_buffer`, vont dans le `state_dict` mais pas dans `parameters()`.
- `module_saving.py` : `save` / `load` en `.npz` un tableau par key. L'écriture se fait dans un fichier temporaire renommé à la fin ce qui evite un fichier pas fini si ca crash
- Dans `mnist.py`, tous les poids sont rangés au même endroit (`weights/mnist/<modele>/<optimiseur>/<epochs>ep_seed<n>.npz`) : chaque run de comparaison est sauvegardé, et `charger()` recharge un modèle s'il existe. Sinon l'entraîne puis le sauvegarde. `restaurer_meilleur`, garde les poids de la meilleure epoch en validation au lieu de ceux de la dernière epoch

L'archi n'est pas sauvegardée, il faut reconstruire le modèle avec sa factory (ou a la main) puis charger les poids (similaire à `torch.save(model.state_dict())`).

### Deux bugs trouvés grâce au CNN

- **Une fuite mémoire dans l'autograd depuis l'étape 00.** Chaque op garde une fonction `_backward` qui utilise sa sortie, et la sortie garde cette fonction. Python supprime pas l'objet et donc on en a de plus en plus.
 Avec le MLP les graphes faisaient quelques Mo et ça passait inaperçu, avec le CNN c'était environ 100 Mo par batch ce qui me sature la RAM et me fait tourner le SSD à 100 %. Libérer le graphe après le backward permet d'utiliser que 250Mo de ram au lieu de... 8Go.
- **La sliding variance de BatchNorm tombait à zéro.** `n / n - 1` au lieu de `n / (n - 1)` : la priorité des opérations donne `1 - 1 = 0`. En entraînement rien ne se voyait mais en éval ca donne des activations multipliées par environ 300, avec une loss de validation qui monte à 150 000.

### Résultats

Précision de validation à la meilleure epoch, 5 seeds, 10 epochs (détails dans `resultats_cnn_schedulers.md`) :

| Configuration         | Linéaire (7 850)   | MLP 256 (203 530)  | CNN (9 098)        |
|-----------------------|--------------------|--------------------|--------------------|
| SGD lr 0.1            | 91.57 ± 0.21 %     | 97.58 ± 0.13 %     | 98.09 ± 0.19 %     |
| Momentum 0.9 lr 0.01  | 91.61 ± 0.09 %     | 97.59 ± 0.05 %     | 98.32 ± 0.15 %     |
| AdamW lr 1e-3         | 91.79 ± 0.12 %     | 97.74 ± 0.07 %     | 98.26 ± 0.15 %     |
| AdamW lr 1e-3 + WSD   | **92.05 ± 0.05 %** | **98.08 ± 0.10 %** | **98.38 ± 0.13 %** |

Avec BatchNorm et deux fois plus de filtres (16 puis 32, 1 seed, 12 epochs) : **98,70 %** avec AdamW + WSD.

Ce que j'en retiens :

- Le CNN fait mieux que le MLP 256 avec 22 fois moins de paramètres. À taille égale, il gagne 6 points sur la régression logistique.
- WSD est le meilleur scheduler pour AdamW sur les trois modèles : la descente finale du lr marche bien et la meilleure epoch est toujours la dernière sur 10 epochs.
- J'ai pas encore franchi la barre des 99 %. Avec BatchNorm on a le modèle qui fini par sur-apprendre. La prochaine étape optionnelle est l'augmentation de données.

### Les points clés :

- Pourquoi on parle de convolution alors qu'on calcule une cross-correlation : la vraie convolution retourne le noyau, mais comme il est appris, ça ne change rien.
- La technique "decaler et additionner" où on calcul ce que couvre chaque poids du kernel
- Un CNN c'est un cas particulier du MLP avec des poids partagés et presque tous nuls (matrice de Toeplitz par blocs). On le calcule jamais comme ça car la majorité de
  la matrice serait vide.
- Pourquoi la convolution est équivariante par translation : décaler l'image décale la sortie d'autant.
- Le kernel a une shape `(C_out, C_in, kh, kw)` : chaque layer de l'image d'entrée a son propre filtre, et on peut decider d'avoir plusieurs layer en sortie.
  (par exemple (R,G,B,IR) -> (Noir et blanc + temperature) donnerait C_in = 4, C_out = 2). kh et kw est simplement la hauteur et largeur du filtre.
- Pourquoi une copie au forward devient une somme au backward : un pixel utilisé dans plusieurs patchs (ou un biais ajouté partout par broadcast) reçoit la somme des gradients de toutes ses copies.
- Pourquoi le CNN est lent malgré peu de paramètres : chaque poids sert à toutes les positions, et les activations sont bien grosse (8 * 28 * 28 par image contre 256 pour le MLP). Le processeur passe son temps à déplacer de la mémoire.
- Pourquoi BatchNorm a deux modes : en éval, une image doit être prédite de la même façon qu'elle soit seule ou dans un batch, donc on ne peut pas utiliser les stats du batch.
- Pourquoi une conv suivie d'une BatchNorm n'a pas de biais : BatchNorm permet déjà d'ajouter un biais, ca a rien d'ajouter deux fois un biais d'affilé
- Pourquoi pas pickle pour les poids : pickle peut exécuter n'importe quel code, et le fichier dépend du nom et de l'emplacement des classes (peut casser si on renome des trucs).
- Pourquoi les buffers : les running stats de BatchNorm sont pas des params (pas de gradient, l'optimiseur doit pas y toucher), le modèle en a quand meme besoin en eval.
- Pourquoi `state_dict()` copie les tableaux : les optimiseurs modifient `param.data` en mode "in place", donc pour réellement conserver un état, il faut pas qu'on puisse réécrire a chaque pas de l'optim


## Exemples

```python
import numpy as np
from src.s00_autograd_and_tensors.autograd import BasicTensor

x = BasicTensor(np.random.randn(8, 4))                      # un batch d'entrées
W = BasicTensor(np.random.randn(4, 3), requires_grad=True)  # des poids
b = BasicTensor(np.zeros(3), requires_grad=True)            # un biais

loss = ((x @ W) + b).relu().mean()
loss.backward()

print(W.grad.shape)  # (4, 3)
print(b.grad.shape)  # (3,) : sommé sur les 8 exemples du batch
```

Avec les modules de l'étape 01 :

```python
import numpy as np
from src.s00_autograd_and_tensors.autograd import BasicTensor
from src.s01_module_and_init.module import BasicModule
from src.s01_module_and_init.layers import Linear

class MLP(BasicModule):
    def __init__(self):
        super().__init__()
        self.fc1 = Linear(4, 8)
        self.fc2 = Linear(8, 3)

    def forward(self, x):
        return self.fc2(self.fc1(x).relu())

model = MLP()
print(len(list(model.parameters())))   # 4 : deux poids + deux biais

x = BasicTensor(np.random.randn(16, 4))
model(x).mean().backward()
print(model.fc1.weight.grad.shape)     # (8, 4)
```

Entraînement, avec l'étape 02 :

```python
import numpy as np
from src.s00_autograd_and_tensors.autograd import BasicTensor
from src.s01_module_and_init.layers import Sequential, Linear, ReLU
from src.s02_optimizer.optimizer import AdamW

rng = np.random.default_rng(0)
model = Sequential(Linear(4, 16, rng=rng), ReLU(), Linear(16, 3, rng=rng))
optim = AdamW(model.parameters(), learning_rate=1e-2)

x = BasicTensor(rng.standard_normal((32, 4)))
cibles = BasicTensor(np.eye(3)[rng.integers(0, 3, 32)])   # one-hot

for pas in range(100):
    loss = model(x).cross_entropy(cibles)
    optim.zero_grad()
    loss.backward()
    optim.step()
```

MNIST, avec l'étape 03 :

```bash
uv run python -m src.s03_mnist.mnist   # la comparaison des modèles et des optimiseurs
uv run python -m src.s03_mnist.mnist --seeds 5 --epochs 10 --processus 5   # les seeds en parallèle
uv run python -m src.s03_mnist.mnist --sans-sauvegarde   # sans écrire les poids dans weights/
uv run python -m src.s03_mnist.interface   # la démo : dessiner un chiffre
```

Sauvegarde des poids :

```python
import numpy as np
from src.s01_module_and_init.module_saving import save, load
from src.s03_mnist.common_modeles import MnistModelFactory
from src.s03_mnist.mnist import charger

# recharge depuis weights/mnist/ si le run existe, sinon entraîne puis sauvegarde
cnn = charger("CNN_classique", "AdamW lr 1e-3 + WSD", epochs=12)

save(cnn, "mon_cnn")   # écrit mon_cnn.npz
copie = load(MnistModelFactory.CNN_classique(0.0, 1.0, np.random.default_rng()), "mon_cnn")
```

## Installation

Le projet utilise [uv](https://docs.astral.sh/uv/) et Python 3.14 ou plus récent.

```bash
uv sync
```

PyTorch est installé avec la version de CUDA déclaré dans `pyproject.toml`. Il ne sert pas au code de l'étape 00 mais est utilisé 
comme référence dans les tests. Il sera utilisé pour entrainer les modèles.

## Tests

```bash
uv run pytest
```

Plus de 810 tests, construit de différentes manières :

- Tests vs NumPy pour le `BasicNDArray` : test si avec les mêmes données on a les mêmes résultats, y compris après transpose et broadcast.
- Tests vs PyTorch pour l'autograd : mêmes chose qu'au dessus.
- Gradcheck  `(f(x+ε) − f(x−ε)) / 2ε`, qui vérifie les dérivées sans les connaître à l'avance.
- Tests qui montrent les problèmes comme le softmax naïf qui renvoie `nan` sur de grands logits, alors que PyTorch marche sur la même entrée.
- Tests vs PyTorch pour les modules : mêmes paramètres dans le même ordre que `nn.Module`, mêmes sorties et gradients que `nn.Linear`, et la même trajectoire de loss que PyTorch sur 20 pas de SGD (régression et classification).
- Tests statistiques pour les initialisations : un test de Kolmogorov-Smirnov vérifie que les poids suivent la même loi que ceux de `torch.nn.init`.
- Tests vs `torch.optim` pour les optimiseurs : les mêmes paramètres que PyTorch après chaque pas, en float64, sur des minibatchs différents, avec une couche qui n'a de gradient qu'un pas sur deux, et sans `zero_grad` (les gradients s'accumulent). Plus un test qui montre qu'Adam + L2 et AdamW divergent, alors qu'avec SGD les deux sont identiques.
- Tests vs une implémentation de référence pour AdEMAMix (PyTorch n'en a pas) : l'Algorithm 1 du papier en NumPy, avec le gradient analytique de la fonction de Rosenbrock. La même trajectoire avec et sans schedulers, AdamW retrouvé quand α = 0, et une demi-vie de m₂ qui croît linéairement.
- Tests du chargement des données : le découpage et les batchs ne perdent ni ne dupliquent aucun exemple, chaque image garde son étiquette, chaque epoch donne un nouvel ordre reproductible. Et le modèle MNIST complet (`Flatten`, `Normalize`, `Linear`, cross-entropy avec des indices) comparé à PyTorch : même loss, mêmes gradients.
- Tests de la convolution : `cross_corr2d` et `cross_corr2d_fused` comparées à la version naive (plusieurs canaux, stride, dilatation, noyau rectangulaire, avec et sans biais), au gradcheck, et à `F.conv2d` de PyTorch. Plus un test d'équivariance : décaler l'image décale la sortie.
- Tests des modules du CNN : un noyau identité avec padding qui rend l'image (alignement du padding), le max-pooling comparé à une boucle sur les fenêtres avec le gradient vérifié pixel par pixel, et un petit CNN qui apprend un batch par cœur.
- Tests de BatchNorm : normalisation par canal, statistiques glissantes qui convergent vers les vraies (le test qui aurait attrapé le bug du `n / n - 1`), une image prédite pareil seule ou dans un batch, et comparaison à `nn.BatchNorm2d` en train et en eval.
- Tests de la mémoire : avec le garbage collector désactivé un tensor intermédiaire quand même doit être libéré à la fin du backward.
- Tests des schedulers : les mêmes lr pas à pas que `torch.optim.lr_scheduler`, et la même trajectoire qu'un entraînement PyTorch avec warmup.
- Tests de la sauvegarde : aller-retour d'un modèle avec BatchNorm (mêmes sorties en eval), running stats à jour après un forward, mode strict et non strict, aucun chargement partiel en cas d'erreur, fichier sans pickle, noms avec un point (`cnn_lr0.001`), ancien fichier intact si la sauvegarde plante, et les mêmes clés qu'un modèle PyTorch équivalent. 

Disclaimer : comme les tests ne sont pas forcément la partie la plus intéressante à écrire dans le projet, j'ai pris
la décision de déléguer leur écriture à des LLM (Claude pour l'instant). 

## Structure

```
src/
  s00_autograd_and_tensors/
    basic_nd_array.py    # tableau n-d à strides, en Python pur
    autograd.py          # BasicTensor, unbroadcast, no_grad, default_dtype, convolution
  s01_module_and_init/
    module.py            # BasicModule, BasicParameter
    module_saving.py     # save / load des poids en .npz
    init.py              # Initialisations (He, Xavier, LeCun...)
    layers.py            # Modules spécifiques (Linear, ReLU, Sequential, Flatten, Normalize, Conv2D, MaxPool2D, BatchNorm2D, Unsqueeze)
  s02_optimizer/
    optimizer.py         # Optimizer, SGD, MomentumGradient, Adam, AdamW, AdEMAMix
    lr_scheduler.py      # LinearScheduler, CosineScheduler, SequentialScheduler, WSDScheduler
    xor.py               # XOR : comparaison des optimiseurs, inspection des neurones
  s03_mnist/
    donnees.py           # Téléchargement et chargement de MNIST 
    utils.py             # split, minibatch, BasicDataLoader
    common_modeles.py    # Factories des modèles (MLP et CNN) et des schedulers pour mnist
    mnist.py             # Entraînement, évaluation, comparaison en parallèle, charger() / sauvegarde des poids sur mnist
    interface.py         # Démo : dessiner un chiffre, prédiction en temps réel
    resultats_mlp.md     # Résultats des MLP
    resultats_cnn_schedulers.md  # Résultats du CNN et des schedulers
tests/
  s00_autograd_and_tensors/
    basic_nd_array_test.py
    autograd_test.py
    unbroadcast_test.py
  s01_module_and_init/
    init_test.py
    module_test.py
    module_saving_test.py
    layers_test.py
  s02_optimizer/
    optimizer_test.py
    scheduler_test.py
  s03_mnist/
    mlp_test.py
```


## Ressources

- [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) et [micrograd](https://github.com/karpathy/micrograd)
- [tinygrad](https://github.com/tinygrad/tinygrad)
- [CS231n](https://cs231n.github.io/) de Stanford
- [Dive into Deep Learning](https://d2l.ai/)
- [On weight initialization in deep neural networks](https://arxiv.org/abs/1704.08863) de Siddharth Krishna Kumar pour l'init
- [La documentation PyTorch](https://docs.pytorch.org/docs/2.15/pytorch-api.html)
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) de Diederik P. Kingma et Jimmy Ba
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) de Ilya Loshchilov et Frank Hutter
- [The AdEMAMix Optimizer: Better, Faster, Older](https://arxiv.org/abs/2409.03137v2) de Matteo Pagliardini, Pierre Ablin et David Grangier
- Diverses recherches internet.
- Wikipedia. Quand c'est compréhensible.
- Claude quand vraiment je galère.
- Diverses vidéo de [3blue1brown](https://www.youtube.com/@3blue1brown) 

## Utilisation des IA génératives dans le cadre de ce projet
Par souci de transparence, je trouve important de mentionner l'utilisation de l'IA générative dans ce projet.
Comme ce projet répond a un objectif pédagogique, je limite cependant son utilisation.

J'utilise le modèle Claude d'Anthropic pour m'aider lors de ce projet :
- Maintenir les .md (dont ce readme). L'IA fait un draft que j'adapte par la suite.
- Ecriture de la grande majorité des tests PyTest.
- Verifier des codes que j'ai rédigés, trouver des problèmes et suggérer des pistes d'améliorations.
- Discuter des concepts de machine learning, expliquer différement certains concepts.
- M'expliquer des maths à 2h du mat' quand j'y comprends plus grand-chose.
- Proposer des étapes à faire quand je n'ai pas trop d'idées sur quoi avancer; aider pour la roadmap.
- Assistance lors de refactoring
- Génération partielle de code annexe au projet (ex: interface Tkinter qui n'a rien à voir avec l'IA)

Ce que l'IA ne **fait pas** :
- Ecrire la majorité du code
- Réfléchir à ma place

Le projet pourrait probablement être terminé en moins d'une après midi avec quelques agents qui tournent dessus, cependant,
il n'y aurait aucun intérêt à faire ça. Comme je m'interdis de déléguer le travail à l'IA, et que je travail sur ce
projet sur mon temps libre, il peut cependant avancer plutôt lentement.