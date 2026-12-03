# Résultats du 02/12/2026

Deux runs :
- **Run 1** : linéaire, MLP 256 et CNN, avec 7 configurations d'optimiseur et de scheduler, sur 5 seeds
- **Run 2** : un CNN plus large avec BatchNorm (CNN_bn), sur 3 configurations et 1 seed

### Script utilisé :

- mnist.py de feature/s3.5_CNN

### Durée d'exécution :
- Run 1 : 86 minutes environ (dont 80 minutes pour le CNN), 5 seeds en parallèle
- Run 2 : 91 minutes environ (30 minutes par configuration), 1 seed

## Run 1 : comparaison des modèles, des optimiseurs et des schedulers

Même principe que pour les MLP : chaque combinaison (modèle, optimiseur, scheduler) est entraînée sur les mêmes seeds,
avec le même découpage des données, et on garde la meilleure epoch de chaque seed (plus petite loss de validation).

Nouveautés par rapport au 24/11 : le CNN, et des schedulers de learning rate (cosinus, WSD).

### Interprétations des résultats

Le CNN fait mieux que le MLP 256 avec toutes les configurations (+0,3 à +0,6 point), avec 22 fois moins de paramètres (9 098 contre 203 530). 
À nombre de paramètres comparable, il fait 6 points de mieux que la régression logistique (7 850 paramètres). 
Par contre, il plafonne à 98,4 % (il ne passe pas les 99 % attendus)
Le plafond vient probablement de sa taille (8 puis 16 filtres), pas de l'optimiseur.

WSD (warmup, stable, puis decay sur les 20 % derniers pas) est le meilleur scheduler pour AdamW sur les trois modèles :
+0,26 point sur le linéaire, +0,34 sur le MLP et +0,12 sur le CNN par rapport à un lr constant. 
La meilleure epoch est toujours la dernière, sur les 15 runs, la descente de gradient finale apporte le plus gros gain. 
Avec WSD, le MLP 256 passe la barre des 98 %, ce qu'aucune autre configuration n'avait réussi.

Le cosinus (sans warmup) sur SGD et Momentum supprime les "oscillations" de la loss qu'on avait en fin d'entraînement, mais ne fait pas gagner de précision. 
Sur le MLP la precision baisse meme (-0,25 point) : le lr baisse vite ce qui fait que le modèle apprend moins avec les 10 epochs. 
Vu le faible nombre step, avoir le lr qui baisse en continue est pas top

AdEMAMix + scheduler cosinus est le moins bon sur le CNN (97,92 %). Il a déjà un lr petit (2e-4), et avec le scheduler cosinus il sous-apprend.
Comme pour les MLP, l'écart entre optimiseurs reste faible sur un même modèle (<0,5 point), alors que l'écart entre modèles va de 6 à 7 points.

Côté temps de calcul, le CNN avec mon code, sur CPU, reste lent : environ 60 s par epoch (5 seeds en parallèle), vs 2,8 s pour le MLP et 0,5 s pour le linéaire.


## Limites
Je suis principalement limité par le temps d'entrainement a ce stade, car je n'ai pas forcément envie de ne pas pouvoir
utiliser mon pc pendant 2-3h pour tester pleins de combinaisons possible. Cela cause donc certaines limitations :
- Un seul learning rate par optimiseur
- Seulement 10 epochs : SGD et Momentum n'ont pas toujours convergé, et le cosinus est désavantagé
- Un seul découpage train/validation, pas de cross validation
- Pas de comparaison entre warmup/cosinus et WSD sur AdamW (configuration non lancée)


## Paramètres :

```python
SEED_SPLIT = 42
VALIDATION_PROP = 0.1

EPOCHS = 10
BATCH_SIZE = 128
NB_SEEDS = 5
DEFAULT_SEED = 0


MODELES = {
    "lineaire": lineaire,
    "mlp 256": mlp_256,
    "CNN": CNN_classique,    # Conv(1->8) -> ReLU -> Pool -> Conv(8->16) -> ReLU -> Pool -> Linear(784 -> 10)
}

# nom -> (optimiseur, scheduler) ; None : lr constant
OPTIMISEURS = {
    "SGD lr 0.1":                 (lambda p, t: SGD(p, learning_rate=0.1), None),
    "SGD lr 0.1 + cos":           (lambda p, t: SGD(p, learning_rate=0.1), cosinus),
    "Momentum 0.9 lr 0.01":       (lambda p, t: MomentumGradient(p, learning_rate=0.01, momentum=0.9), None),
    "Momentum 0.9 lr 0.01 + cos": (lambda p, t: MomentumGradient(p, learning_rate=0.01, momentum=0.9), cosinus),
    "AdamW lr 1e-3":              (lambda p, t: AdamW(p, learning_rate=1e-3), None),
    "AdamW lr 1e-3 + WSD":        (lambda p, t: AdamW(p, learning_rate=1e-3), wsd),
    "AdEMAMix lr 2e-4 + cos":     (lambda p, t: AdEMAMix(p, learning_rate=2e-4, alpha=8.0, t_alpha=t, t_beta=t),
                                   warmup_cosinus),
}

# cosinus        : cosinus sur tout l'entrainement, sans warmup
# warmup_cosinus : warmup lineaire sur 5 % des pas (depuis 0.1 * lr), puis cosinus
# wsd            : warmup sur 5 % des pas, plateau, puis descente en 1 - sqrt sur les 20 % derniers
```


## Meilleure epoch sur 5 seed :


| Modèle   | Optimiseur                 | Acc. val             | Loss val              | Meilleure epoch    |
|----------|----------------------------|----------------------|-----------------------|--------------------|
| linéaire | SGD lr 0.1                 | 91.57 ± 0.21 %       | 0.3091 ± 0.0030       | 10, 9, 10, 7, 6    |
| linéaire | SGD lr 0.1 + cos           | 91.80 ± 0.05 %       | 0.2991 ± 0.0004       | 8, 10, 8, 10, 10   |
| linéaire | Momentum 0.9 lr 0.01       | 91.61 ± 0.09 %       | 0.3060 ± 0.0011       | 10, 9, 4, 10, 5    |
| linéaire | Momentum 0.9 lr 0.01 + cos | 91.85 ± 0.08 %       | 0.2992 ± 0.0005       | 10, 10, 9, 10, 10  |
| linéaire | AdamW lr 1e-3              | 91.79 ± 0.12 %       | 0.2994 ± 0.0006       | 10, 6, 4, 10, 5    |
| linéaire | AdamW lr 1e-3 + WSD        | **92.05 ± 0.05 %**   | **0.2930 ± 0.0007**   | 10, 10, 10, 10, 10 |
| linéaire | AdEMAMix lr 2e-4 + cos     | 91.80 ± 0.08 %       | 0.2976 ± 0.0007       | 9, 10, 8, 10, 10   |
| |||||
| mlp 256  | SGD lr 0.1                 | 97.58 ± 0.13 %       | 0.0831 ± 0.0026       | 10, 10, 10, 9, 10  |
| mlp 256  | SGD lr 0.1 + cos           | 97.36 ± 0.07 %       | 0.0921 ± 0.0026       | 9, 9, 10, 10, 10   |
| mlp 256  | Momentum 0.9 lr 0.01       | 97.59 ± 0.05 %       | 0.0836 ± 0.0020       | 10, 9, 9, 10, 10   |
| mlp 256  | Momentum 0.9 lr 0.01 + cos | 97.33 ± 0.07 %       | 0.0933 ± 0.0027       | 9, 9, 10, 10, 8    |
| mlp 256  | AdamW lr 1e-3              | 97.74 ± 0.07 %       | 0.0794 ± 0.0030       | 6, 5, 6, 5, 8      |
| mlp 256  | AdamW lr 1e-3 + WSD        | **98.08 ± 0.10 %**   | **0.0742 ± 0.0025**   | 10, 10, 10, 10, 10 |
| mlp 256  | AdEMAMix lr 2e-4 + cos     | 97.70 ± 0.08 %       | 0.0803 ± 0.0023       | 9, 9, 9, 10, 8     |
| |||||
| CNN      | SGD lr 0.1                 | 98.09 ± 0.19 %       | 0.0615 ± 0.0051       | 7, 7, 9, 9, 9      |
| CNN      | SGD lr 0.1 + cos           | 98.02 ± 0.23 %       | 0.0619 ± 0.0080       | 9, 9, 10, 10, 10   |
| CNN      | Momentum 0.9 lr 0.01       | 98.32 ± 0.15 %       | **0.0537 ± 0.0050**   | 9, 6, 9, 9, 9      |
| CNN      | Momentum 0.9 lr 0.01 + cos | 98.28 ± 0.12 %       | 0.0546 ± 0.0040       | 9, 10, 8, 10, 10   |
| CNN      | AdamW lr 1e-3              | 98.26 ± 0.15 %       | 0.0571 ± 0.0023       | 10, 9, 9, 9, 10    |
| CNN      | AdamW lr 1e-3 + WSD        | **98.38 ± 0.13 %**   | 0.0538 ± 0.0023       | 10, 10, 10, 10, 10 |
| CNN      | AdEMAMix lr 2e-4 + cos     | 97.92 ± 0.14 %       | 0.0659 ± 0.0036       | 9, 10, 8, 10, 10   |




## Run 2 : CNN avec BatchNorm

Pour essayer de passer les 99 %, un CNN deux fois plus large (16 puis 32 filtres) avec une BatchNorm après chaque
convolution. Les convolutions n'ont pas de biais : le beta de la BatchNorm le remplace.

### Interprétations des résultats

La BatchNorm fait gagner environ 0,3 point : les trois configurations finissent entre 98,6 et 98,9 %, contre 98,38 %
pour le meilleur CNN du run 1. Mais toujours pas 99 % de façon stable.

Le 98,92 % d'AdEMAMix (lr 1e-3) + WSD est un pic isolé : les epochs autour font 98,42 % et 98,20 %, et la loss de
validation mondte de 0,044 à 0,080 juste après. Avec ce lr et alpha = 8, AdEMAMix fait de grands pas.
AdamW + WSD a la meilleure loss de validation (0,0411) et la courbe la plus stable : c'est probablement lui qui
généralise le mieux.

Maintenant ce n'est plus la taille qui bloque. Le petit CNN du run 1 était limité par sa taille (loss train autour de 0,03). 
Ici, la loss train tombe presque à 0 (jusqu'à 0,0013) alors que la loss de validation reste bloquée autour de 0,04
-> le modèle sur-apprend.
AdEMAMix (3e-4 constant) atteint sa meilleur loss point dès l'epoch 8, par exemple

Idées pour passer au dessus 99%:
- Augmentation de données (petits décalages et rotations, etc.), 
- weight decay plus fort, ou dropout.

Côté temps : environ 150 s par epoch pour un seul run (mais pendant que je fais aussi tourner d'autres truc), 
contre environ 25 s pour le petit CNN seul.

### Limites
- J'utilise qu'un seule seed donc les petits écarts sont pas significatifs
- 12 epochs au lieu de 10 : pas directement comparable au run 1
- AdEMAMix n'utilise pas le même lr que dans le run 1 (3e-4 et 1e-3 contre 2e-4)

### Paramètres

```python
EPOCHS = 12
NB_SEEDS = 1

def CNN_bn(moyenne, ecart_type, rng):
    return Sequential(
        Normalize(moyenne, ecart_type),
        Unsqueeze(1),                                            # (B, 1, 28, 28)
        Conv2D(1, 16, 3, padding_size=1, rng=rng, bias=False),   # (B, 16, 28, 28)
        BatchNorm2D(16),
        ReLU(),
        MaxPool2D(),                                             # (B, 16, 14, 14)
        Conv2D(16, 32, 3, padding_size=1, rng=rng, bias=False),  # (B, 32, 14, 14)
        BatchNorm2D(32),
        ReLU(),
        MaxPool2D(),                                             # (B, 32, 7, 7)
        Flatten(),                                               # (B, 1568)
        Linear(32 * 7 * 7, 10, rng=rng, init=Init.lecun_),       # (B, 10)
    )

OPTIMISEURS = {
    "AdamW lr 1e-3 + WSD":    (lambda p, t: AdamW(p, learning_rate=1e-3), wsd),
    "AdEMAMix lr 3e-4":       (lambda p, t: AdEMAMix(p, learning_rate=3e-4, alpha=8.0, t_alpha=t, t_beta=t), None),
    "AdEMAMix lr 1e-3 + WSD": (lambda p, t: AdEMAMix(p, learning_rate=1e-3, alpha=8.0, t_alpha=t, t_beta=t), wsd),
}
```

### Meilleure epoch sur une seule seed :

| Modèle | Optimiseur             | Acc. val     | Loss val     | Meilleure epoch | Acc. val à l'epoch 12 | Loss train à l'epoch 12 |
|--------|------------------------|--------------|--------------|-----------------|-----------------------|-------------------------|
| CNN_bn | AdamW lr 1e-3 + WSD    | 98.70 %      | **0.0411**   | 11              | 98.58 %               | 0.0085                  |
| CNN_bn | AdEMAMix lr 3e-4       | 98.67 %      | 0.0443       | 8               | 98.55 %               | 0.0025                  |
| CNN_bn | AdEMAMix lr 1e-3 + WSD | **98.92 %**  | 0.0445       | 8               | 98.75 %               | 0.0013                  |



## Details des résultats

## Resultats bruts run 1
```txt

== lineaire | SGD lr 0.1
[lineaire | SGD lr 0.1 | seed 0]  loss initiale : 2.6427  (log(10) = 2.3026)
[lineaire | SGD lr 0.1 | seed 1]  loss initiale : 2.7563  (log(10) = 2.3026)
[lineaire | SGD lr 0.1 | seed 2]  loss initiale : 2.7600  (log(10) = 2.3026)
[lineaire | SGD lr 0.1 | seed 3]  loss initiale : 2.5437  (log(10) = 2.3026)
[lineaire | SGD lr 0.1 | seed 4]  loss initiale : 2.7446  (log(10) = 2.3026)
[lineaire | SGD lr 0.1 | seed 0]  epoque  1/10 | loss train 0.3814 | loss val 0.3300 | acc val 90.60 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 1]  epoque  1/10 | loss train 0.3837 | loss val 0.3406 | acc val 90.02 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 2]  epoque  1/10 | loss train 0.3814 | loss val 0.3507 | acc val 90.03 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 4]  epoque  1/10 | loss train 0.3829 | loss val 0.3291 | acc val 90.95 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 3]  epoque  1/10 | loss train 0.3805 | loss val 0.3328 | acc val 90.52 % | lr 1.00e-01 | dt=0.4 s
[lineaire | SGD lr 0.1 | seed 0]  epoque  2/10 | loss train 0.3026 | loss val 0.3226 | acc val 91.30 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 2]  epoque  2/10 | loss train 0.3034 | loss val 0.3181 | acc val 91.18 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 1]  epoque  2/10 | loss train 0.3031 | loss val 0.3270 | acc val 90.82 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 4]  epoque  2/10 | loss train 0.3027 | loss val 0.3216 | acc val 91.08 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 3]  epoque  2/10 | loss train 0.3021 | loss val 0.3273 | acc val 90.82 % | lr 1.00e-01 | dt=0.4 s
[lineaire | SGD lr 0.1 | seed 0]  epoque  3/10 | loss train 0.2904 | loss val 0.3163 | acc val 91.05 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 2]  epoque  3/10 | loss train 0.2907 | loss val 0.3143 | acc val 91.40 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 1]  epoque  3/10 | loss train 0.2904 | loss val 0.3265 | acc val 90.75 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 4]  epoque  3/10 | loss train 0.2902 | loss val 0.3191 | acc val 91.27 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 2]  epoque  4/10 | loss train 0.2828 | loss val 0.3134 | acc val 91.27 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 1]  epoque  4/10 | loss train 0.2834 | loss val 0.3225 | acc val 90.83 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 0]  epoque  4/10 | loss train 0.2829 | loss val 0.3137 | acc val 91.12 % | lr 1.00e-01 | dt=0.5 s
[lineaire | SGD lr 0.1 | seed 4]  epoque  4/10 | loss train 0.2829 | loss val 0.3150 | acc val 91.10 % | lr 1.00e-01 | dt=0.4 s
[lineaire | SGD lr 0.1 | seed 3]  epoque  3/10 | loss train 0.2905 | loss val 0.3221 | acc val 90.88 % | lr 1.00e-01 | dt=0.6 s
[lineaire | SGD lr 0.1 | seed 2]  epoque  5/10 | loss train 0.2779 | loss val 0.3160 | acc val 91.27 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 1]  epoque  5/10 | loss train 0.2783 | loss val 0.3237 | acc val 90.98 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 4]  epoque  5/10 | loss train 0.2779 | loss val 0.3110 | acc val 91.37 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 3]  epoque  4/10 | loss train 0.2831 | loss val 0.3243 | acc val 90.87 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 2]  epoque  6/10 | loss train 0.2740 | loss val 0.3068 | acc val 91.68 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 1]  epoque  6/10 | loss train 0.2750 | loss val 0.3152 | acc val 91.15 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 0]  epoque  5/10 | loss train 0.2791 | loss val 0.3150 | acc val 91.45 % | lr 1.00e-01 | dt=0.6 s
[lineaire | SGD lr 0.1 | seed 3]  epoque  5/10 | loss train 0.2789 | loss val 0.3213 | acc val 91.28 % | lr 1.00e-01 | dt=0.4 s
[lineaire | SGD lr 0.1 | seed 4]  epoque  6/10 | loss train 0.2745 | loss val 0.3108 | acc val 91.18 % | lr 1.00e-01 | dt=0.4 s
[lineaire | SGD lr 0.1 | seed 2]  epoque  7/10 | loss train 0.2706 | loss val 0.3098 | acc val 91.45 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 1]  epoque  7/10 | loss train 0.2707 | loss val 0.3144 | acc val 91.18 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 3]  epoque  6/10 | loss train 0.2742 | loss val 0.3204 | acc val 91.27 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 4]  epoque  7/10 | loss train 0.2700 | loss val 0.3306 | acc val 90.67 % | lr 1.00e-01 | dt=0.4 s
[lineaire | SGD lr 0.1 | seed 0]  epoque  6/10 | loss train 0.2742 | loss val 0.3124 | acc val 91.18 % | lr 1.00e-01 | dt=0.6 s
[lineaire | SGD lr 0.1 | seed 2]  epoque  8/10 | loss train 0.2697 | loss val 0.3141 | acc val 91.32 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 1]  epoque  8/10 | loss train 0.2685 | loss val 0.3121 | acc val 91.53 % | lr 1.00e-01 | dt=0.4 s
[lineaire | SGD lr 0.1 | seed 3]  epoque  7/10 | loss train 0.2721 | loss val 0.3124 | acc val 91.63 % | lr 1.00e-01 | dt=0.4 s
[lineaire | SGD lr 0.1 | seed 4]  epoque  8/10 | loss train 0.2685 | loss val 0.3264 | acc val 90.70 % | lr 1.00e-01 | dt=0.4 s
[lineaire | SGD lr 0.1 | seed 2]  epoque  9/10 | loss train 0.2669 | loss val 0.3094 | acc val 91.53 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 1]  epoque  9/10 | loss train 0.2663 | loss val 0.3111 | acc val 91.52 % | lr 1.00e-01 | dt=0.4 s
[lineaire | SGD lr 0.1 | seed 0]  epoque  7/10 | loss train 0.2701 | loss val 0.3103 | acc val 91.33 % | lr 1.00e-01 | dt=0.6 s
[lineaire | SGD lr 0.1 | seed 3]  epoque  8/10 | loss train 0.2682 | loss val 0.3153 | acc val 91.20 % | lr 1.00e-01 | dt=0.4 s
[lineaire | SGD lr 0.1 | seed 2]  epoque 10/10 | loss train 0.2645 | loss val 0.3066 | acc val 91.73 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 4]  epoque  9/10 | loss train 0.2661 | loss val 0.3196 | acc val 91.32 % | lr 1.00e-01 | dt=0.4 s
[lineaire | SGD lr 0.1 | seed 1]  epoque 10/10 | loss train 0.2640 | loss val 0.3145 | acc val 91.32 % | lr 1.00e-01 | dt=0.4 s
[lineaire | SGD lr 0.1 | seed 4]  epoque 10/10 | loss train 0.2641 | loss val 0.3115 | acc val 91.43 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 0]  epoque  8/10 | loss train 0.2683 | loss val 0.3071 | acc val 91.58 % | lr 1.00e-01 | dt=0.5 s
[lineaire | SGD lr 0.1 | seed 3]  epoque  9/10 | loss train 0.2662 | loss val 0.3215 | acc val 91.07 % | lr 1.00e-01 | dt=0.4 s
[lineaire | SGD lr 0.1 | seed 3]  epoque 10/10 | loss train 0.2647 | loss val 0.3125 | acc val 91.67 % | lr 1.00e-01 | dt=0.3 s
[lineaire | SGD lr 0.1 | seed 0]  epoque  9/10 | loss train 0.2659 | loss val 0.3060 | acc val 91.57 % | lr 1.00e-01 | dt=0.4 s
[lineaire | SGD lr 0.1 | seed 0]  epoque 10/10 | loss train 0.2641 | loss val 0.3044 | acc val 91.78 % | lr 1.00e-01 | dt=0.4 s
-- fini : lineaire | SGD lr 0.1 en 0.1 min

== lineaire | SGD lr 0.1 + cos
[lineaire | SGD lr 0.1 + cos | seed 1]  loss initiale : 2.7563  (log(10) = 2.3026)
[lineaire | SGD lr 0.1 + cos | seed 0]  loss initiale : 2.6427  (log(10) = 2.3026)
[lineaire | SGD lr 0.1 + cos | seed 4]  loss initiale : 2.7446  (log(10) = 2.3026)
[lineaire | SGD lr 0.1 + cos | seed 3]  loss initiale : 2.5437  (log(10) = 2.3026)
[lineaire | SGD lr 0.1 + cos | seed 2]  loss initiale : 2.7600  (log(10) = 2.3026)
[lineaire | SGD lr 0.1 + cos | seed 0]  epoque  1/10 | loss train 0.3812 | loss val 0.3297 | acc val 90.63 % | lr 9.76e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 2]  epoque  1/10 | loss train 0.3813 | loss val 0.3499 | acc val 90.07 % | lr 9.76e-02 | dt=0.5 s
[lineaire | SGD lr 0.1 + cos | seed 3]  epoque  1/10 | loss train 0.3803 | loss val 0.3325 | acc val 90.53 % | lr 9.76e-02 | dt=0.5 s
[lineaire | SGD lr 0.1 + cos | seed 1]  epoque  1/10 | loss train 0.3835 | loss val 0.3404 | acc val 90.02 % | lr 9.76e-02 | dt=0.5 s
[lineaire | SGD lr 0.1 + cos | seed 4]  epoque  1/10 | loss train 0.3828 | loss val 0.3289 | acc val 90.95 % | lr 9.76e-02 | dt=0.6 s
[lineaire | SGD lr 0.1 + cos | seed 0]  epoque  2/10 | loss train 0.3015 | loss val 0.3202 | acc val 91.30 % | lr 9.05e-02 | dt=0.3 s
[lineaire | SGD lr 0.1 + cos | seed 1]  epoque  2/10 | loss train 0.3019 | loss val 0.3255 | acc val 90.93 % | lr 9.05e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 2]  epoque  2/10 | loss train 0.3024 | loss val 0.3175 | acc val 91.25 % | lr 9.05e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 3]  epoque  2/10 | loss train 0.3010 | loss val 0.3248 | acc val 90.98 % | lr 9.05e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 0]  epoque  3/10 | loss train 0.2874 | loss val 0.3129 | acc val 91.27 % | lr 7.94e-02 | dt=0.3 s
[lineaire | SGD lr 0.1 + cos | seed 4]  epoque  2/10 | loss train 0.3016 | loss val 0.3196 | acc val 91.27 % | lr 9.05e-02 | dt=0.6 s
[lineaire | SGD lr 0.1 + cos | seed 1]  epoque  3/10 | loss train 0.2875 | loss val 0.3207 | acc val 90.95 % | lr 7.94e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 2]  epoque  3/10 | loss train 0.2877 | loss val 0.3121 | acc val 91.50 % | lr 7.94e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 3]  epoque  3/10 | loss train 0.2875 | loss val 0.3133 | acc val 91.32 % | lr 7.94e-02 | dt=0.5 s
[lineaire | SGD lr 0.1 + cos | seed 0]  epoque  4/10 | loss train 0.2776 | loss val 0.3086 | acc val 91.35 % | lr 6.55e-02 | dt=0.3 s
[lineaire | SGD lr 0.1 + cos | seed 1]  epoque  4/10 | loss train 0.2780 | loss val 0.3109 | acc val 91.25 % | lr 6.55e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 0]  epoque  5/10 | loss train 0.2710 | loss val 0.3062 | acc val 91.58 % | lr 5.00e-02 | dt=0.3 s
[lineaire | SGD lr 0.1 + cos | seed 4]  epoque  3/10 | loss train 0.2872 | loss val 0.3160 | acc val 91.35 % | lr 7.94e-02 | dt=0.6 s
[lineaire | SGD lr 0.1 + cos | seed 2]  epoque  4/10 | loss train 0.2778 | loss val 0.3071 | acc val 91.57 % | lr 6.55e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 3]  epoque  4/10 | loss train 0.2779 | loss val 0.3165 | acc val 91.00 % | lr 6.55e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 0]  epoque  6/10 | loss train 0.2642 | loss val 0.3026 | acc val 91.70 % | lr 3.45e-02 | dt=0.3 s
[lineaire | SGD lr 0.1 + cos | seed 1]  epoque  5/10 | loss train 0.2705 | loss val 0.3100 | acc val 91.33 % | lr 5.00e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 2]  epoque  5/10 | loss train 0.2705 | loss val 0.3080 | acc val 91.40 % | lr 5.00e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 3]  epoque  5/10 | loss train 0.2706 | loss val 0.3097 | acc val 91.53 % | lr 5.00e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 4]  epoque  4/10 | loss train 0.2777 | loss val 0.3100 | acc val 91.37 % | lr 6.55e-02 | dt=0.6 s
[lineaire | SGD lr 0.1 + cos | seed 0]  epoque  7/10 | loss train 0.2590 | loss val 0.3008 | acc val 91.82 % | lr 2.06e-02 | dt=0.3 s
[lineaire | SGD lr 0.1 + cos | seed 1]  epoque  6/10 | loss train 0.2646 | loss val 0.3034 | acc val 91.67 % | lr 3.45e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 2]  epoque  6/10 | loss train 0.2642 | loss val 0.3024 | acc val 91.70 % | lr 3.45e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 3]  epoque  6/10 | loss train 0.2644 | loss val 0.3022 | acc val 91.67 % | lr 3.45e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 0]  epoque  8/10 | loss train 0.2556 | loss val 0.2985 | acc val 91.72 % | lr 9.55e-03 | dt=0.3 s
[lineaire | SGD lr 0.1 + cos | seed 4]  epoque  5/10 | loss train 0.2704 | loss val 0.3038 | acc val 91.55 % | lr 5.00e-02 | dt=0.6 s
[lineaire | SGD lr 0.1 + cos | seed 1]  epoque  7/10 | loss train 0.2593 | loss val 0.3010 | acc val 91.78 % | lr 2.06e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 2]  epoque  7/10 | loss train 0.2594 | loss val 0.3004 | acc val 91.72 % | lr 2.06e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 3]  epoque  7/10 | loss train 0.2596 | loss val 0.3005 | acc val 91.67 % | lr 2.06e-02 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 0]  epoque  9/10 | loss train 0.2531 | loss val 0.2987 | acc val 91.92 % | lr 2.45e-03 | dt=0.3 s
[lineaire | SGD lr 0.1 + cos | seed 1]  epoque  8/10 | loss train 0.2558 | loss val 0.2996 | acc val 91.92 % | lr 9.55e-03 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 2]  epoque  8/10 | loss train 0.2562 | loss val 0.2996 | acc val 91.82 % | lr 9.55e-03 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 0]  epoque 10/10 | loss train 0.2517 | loss val 0.2985 | acc val 91.92 % | lr 0.00e+00 | dt=0.3 s
[lineaire | SGD lr 0.1 + cos | seed 3]  epoque  8/10 | loss train 0.2557 | loss val 0.2997 | acc val 91.70 % | lr 9.55e-03 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 4]  epoque  6/10 | loss train 0.2644 | loss val 0.3019 | acc val 91.58 % | lr 3.45e-02 | dt=0.6 s
[lineaire | SGD lr 0.1 + cos | seed 1]  epoque  9/10 | loss train 0.2532 | loss val 0.2995 | acc val 91.85 % | lr 2.45e-03 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 2]  epoque  9/10 | loss train 0.2534 | loss val 0.2996 | acc val 91.92 % | lr 2.45e-03 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 3]  epoque  9/10 | loss train 0.2532 | loss val 0.2990 | acc val 91.80 % | lr 2.45e-03 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 4]  epoque  7/10 | loss train 0.2594 | loss val 0.3024 | acc val 91.63 % | lr 2.06e-02 | dt=0.5 s
[lineaire | SGD lr 0.1 + cos | seed 1]  epoque 10/10 | loss train 0.2517 | loss val 0.2993 | acc val 91.85 % | lr 0.00e+00 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 2]  epoque 10/10 | loss train 0.2520 | loss val 0.2997 | acc val 91.90 % | lr 0.00e+00 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 3]  epoque 10/10 | loss train 0.2518 | loss val 0.2989 | acc val 91.83 % | lr 0.00e+00 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 4]  epoque  8/10 | loss train 0.2558 | loss val 0.2995 | acc val 91.78 % | lr 9.55e-03 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 4]  epoque  9/10 | loss train 0.2532 | loss val 0.2995 | acc val 91.82 % | lr 2.45e-03 | dt=0.4 s
[lineaire | SGD lr 0.1 + cos | seed 4]  epoque 10/10 | loss train 0.2518 | loss val 0.2991 | acc val 91.78 % | lr 0.00e+00 | dt=0.3 s
-- fini : lineaire | SGD lr 0.1 + cos en 0.1 min

== lineaire | Momentum 0.9 lr 0.01
[lineaire | Momentum 0.9 lr 0.01 | seed 1]  loss initiale : 2.7563  (log(10) = 2.3026)
[lineaire | Momentum 0.9 lr 0.01 | seed 0]  loss initiale : 2.6427  (log(10) = 2.3026)
[lineaire | Momentum 0.9 lr 0.01 | seed 3]  loss initiale : 2.5437  (log(10) = 2.3026)
[lineaire | Momentum 0.9 lr 0.01 | seed 4]  loss initiale : 2.7446  (log(10) = 2.3026)
[lineaire | Momentum 0.9 lr 0.01 | seed 2]  loss initiale : 2.7600  (log(10) = 2.3026)
[lineaire | Momentum 0.9 lr 0.01 | seed 0]  epoque  1/10 | loss train 0.3838 | loss val 0.3316 | acc val 90.82 % | lr 1.00e-02 | dt=0.3 s
[lineaire | Momentum 0.9 lr 0.01 | seed 1]  epoque  1/10 | loss train 0.3872 | loss val 0.3428 | acc val 90.07 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 2]  epoque  1/10 | loss train 0.3865 | loss val 0.3412 | acc val 90.32 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 3]  epoque  1/10 | loss train 0.3839 | loss val 0.3322 | acc val 90.67 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 4]  epoque  1/10 | loss train 0.3894 | loss val 0.3360 | acc val 90.53 % | lr 1.00e-02 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 | seed 0]  epoque  2/10 | loss train 0.2992 | loss val 0.3170 | acc val 91.10 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 1]  epoque  2/10 | loss train 0.3004 | loss val 0.3229 | acc val 90.87 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 2]  epoque  2/10 | loss train 0.3010 | loss val 0.3282 | acc val 90.80 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 3]  epoque  2/10 | loss train 0.3004 | loss val 0.3241 | acc val 91.05 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 0]  epoque  3/10 | loss train 0.2869 | loss val 0.3127 | acc val 91.35 % | lr 1.00e-02 | dt=0.3 s
[lineaire | Momentum 0.9 lr 0.01 | seed 4]  epoque  2/10 | loss train 0.2996 | loss val 0.3311 | acc val 90.35 % | lr 1.00e-02 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 | seed 1]  epoque  3/10 | loss train 0.2870 | loss val 0.3186 | acc val 91.03 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 2]  epoque  3/10 | loss train 0.2876 | loss val 0.3238 | acc val 91.07 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 0]  epoque  4/10 | loss train 0.2791 | loss val 0.3166 | acc val 91.03 % | lr 1.00e-02 | dt=0.3 s
[lineaire | Momentum 0.9 lr 0.01 | seed 3]  epoque  3/10 | loss train 0.2872 | loss val 0.3072 | acc val 91.52 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 1]  epoque  4/10 | loss train 0.2797 | loss val 0.3158 | acc val 91.20 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 0]  epoque  5/10 | loss train 0.2754 | loss val 0.3081 | acc val 91.50 % | lr 1.00e-02 | dt=0.3 s
[lineaire | Momentum 0.9 lr 0.01 | seed 2]  epoque  4/10 | loss train 0.2800 | loss val 0.3074 | acc val 91.52 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 4]  epoque  3/10 | loss train 0.2874 | loss val 0.3184 | acc val 91.25 % | lr 1.00e-02 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 | seed 3]  epoque  4/10 | loss train 0.2803 | loss val 0.3121 | acc val 91.35 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 0]  epoque  6/10 | loss train 0.2723 | loss val 0.3121 | acc val 91.25 % | lr 1.00e-02 | dt=0.3 s
[lineaire | Momentum 0.9 lr 0.01 | seed 1]  epoque  5/10 | loss train 0.2758 | loss val 0.3152 | acc val 90.98 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 2]  epoque  5/10 | loss train 0.2762 | loss val 0.3148 | acc val 91.07 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 3]  epoque  5/10 | loss train 0.2747 | loss val 0.3196 | acc val 91.55 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 4]  epoque  4/10 | loss train 0.2804 | loss val 0.3189 | acc val 91.30 % | lr 1.00e-02 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 | seed 0]  epoque  7/10 | loss train 0.2678 | loss val 0.3166 | acc val 91.28 % | lr 1.00e-02 | dt=0.3 s
[lineaire | Momentum 0.9 lr 0.01 | seed 1]  epoque  6/10 | loss train 0.2699 | loss val 0.3069 | acc val 91.50 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 2]  epoque  6/10 | loss train 0.2722 | loss val 0.3124 | acc val 91.33 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 0]  epoque  8/10 | loss train 0.2658 | loss val 0.3178 | acc val 91.20 % | lr 1.00e-02 | dt=0.3 s
[lineaire | Momentum 0.9 lr 0.01 | seed 3]  epoque  6/10 | loss train 0.2706 | loss val 0.3107 | acc val 91.30 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 4]  epoque  5/10 | loss train 0.2757 | loss val 0.3055 | acc val 91.68 % | lr 1.00e-02 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 | seed 1]  epoque  7/10 | loss train 0.2674 | loss val 0.3118 | acc val 91.53 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 0]  epoque  9/10 | loss train 0.2641 | loss val 0.3181 | acc val 91.27 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 2]  epoque  7/10 | loss train 0.2687 | loss val 0.3122 | acc val 91.08 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 3]  epoque  7/10 | loss train 0.2672 | loss val 0.3092 | acc val 91.58 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 0]  epoque 10/10 | loss train 0.2624 | loss val 0.3042 | acc val 91.75 % | lr 1.00e-02 | dt=0.3 s
[lineaire | Momentum 0.9 lr 0.01 | seed 1]  epoque  8/10 | loss train 0.2669 | loss val 0.3114 | acc val 91.45 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 4]  epoque  6/10 | loss train 0.2720 | loss val 0.3093 | acc val 91.38 % | lr 1.00e-02 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 | seed 2]  epoque  8/10 | loss train 0.2659 | loss val 0.3090 | acc val 91.60 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 3]  epoque  8/10 | loss train 0.2659 | loss val 0.3077 | acc val 91.52 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 1]  epoque  9/10 | loss train 0.2652 | loss val 0.3065 | acc val 91.53 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 2]  epoque  9/10 | loss train 0.2639 | loss val 0.3099 | acc val 91.53 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 3]  epoque  9/10 | loss train 0.2641 | loss val 0.3102 | acc val 91.77 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 4]  epoque  7/10 | loss train 0.2677 | loss val 0.3126 | acc val 91.53 % | lr 1.00e-02 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 | seed 1]  epoque 10/10 | loss train 0.2617 | loss val 0.3115 | acc val 91.43 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 2]  epoque 10/10 | loss train 0.2630 | loss val 0.3183 | acc val 91.23 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 3]  epoque 10/10 | loss train 0.2613 | loss val 0.3066 | acc val 91.57 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 4]  epoque  8/10 | loss train 0.2658 | loss val 0.3154 | acc val 91.08 % | lr 1.00e-02 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 | seed 4]  epoque  9/10 | loss train 0.2643 | loss val 0.3115 | acc val 91.60 % | lr 1.00e-02 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 | seed 4]  epoque 10/10 | loss train 0.2613 | loss val 0.3133 | acc val 91.38 % | lr 1.00e-02 | dt=0.3 s
-- fini : lineaire | Momentum 0.9 lr 0.01 en 0.1 min

== lineaire | Momentum 0.9 lr 0.01 + cos
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 1]  loss initiale : 2.7563  (log(10) = 2.3026)
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 0]  loss initiale : 2.6427  (log(10) = 2.3026)
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 3]  loss initiale : 2.5437  (log(10) = 2.3026)
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 4]  loss initiale : 2.7446  (log(10) = 2.3026)
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 2]  loss initiale : 2.7600  (log(10) = 2.3026)
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  1/10 | loss train 0.3837 | loss val 0.3314 | acc val 90.78 % | lr 9.76e-03 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  1/10 | loss train 0.3838 | loss val 0.3320 | acc val 90.68 % | lr 9.76e-03 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  1/10 | loss train 0.3871 | loss val 0.3422 | acc val 90.08 % | lr 9.76e-03 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  1/10 | loss train 0.3864 | loss val 0.3414 | acc val 90.28 % | lr 9.76e-03 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  1/10 | loss train 0.3893 | loss val 0.3357 | acc val 90.58 % | lr 9.76e-03 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  2/10 | loss train 0.2985 | loss val 0.3157 | acc val 91.12 % | lr 9.05e-03 | dt=0.3 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  2/10 | loss train 0.2996 | loss val 0.3215 | acc val 90.88 % | lr 9.05e-03 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  2/10 | loss train 0.2997 | loss val 0.3232 | acc val 90.95 % | lr 9.05e-03 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  2/10 | loss train 0.3004 | loss val 0.3265 | acc val 90.82 % | lr 9.05e-03 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  3/10 | loss train 0.2850 | loss val 0.3105 | acc val 91.43 % | lr 7.94e-03 | dt=0.3 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  2/10 | loss train 0.2989 | loss val 0.3284 | acc val 90.57 % | lr 9.05e-03 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  3/10 | loss train 0.2850 | loss val 0.3173 | acc val 91.17 % | lr 7.94e-03 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  3/10 | loss train 0.2852 | loss val 0.3073 | acc val 91.52 % | lr 7.94e-03 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  3/10 | loss train 0.2858 | loss val 0.3269 | acc val 90.88 % | lr 7.94e-03 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  4/10 | loss train 0.2759 | loss val 0.3113 | acc val 91.25 % | lr 6.55e-03 | dt=0.3 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  5/10 | loss train 0.2696 | loss val 0.3049 | acc val 91.68 % | lr 5.00e-03 | dt=0.3 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  3/10 | loss train 0.2855 | loss val 0.3148 | acc val 91.23 % | lr 7.94e-03 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  4/10 | loss train 0.2760 | loss val 0.3125 | acc val 91.30 % | lr 6.55e-03 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  4/10 | loss train 0.2763 | loss val 0.3081 | acc val 91.43 % | lr 6.55e-03 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  4/10 | loss train 0.2764 | loss val 0.3067 | acc val 91.62 % | lr 6.55e-03 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  6/10 | loss train 0.2642 | loss val 0.3039 | acc val 91.60 % | lr 3.45e-03 | dt=0.3 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  5/10 | loss train 0.2690 | loss val 0.3090 | acc val 91.65 % | lr 5.00e-03 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  5/10 | loss train 0.2698 | loss val 0.3128 | acc val 91.10 % | lr 5.00e-03 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  5/10 | loss train 0.2700 | loss val 0.3087 | acc val 91.42 % | lr 5.00e-03 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  4/10 | loss train 0.2764 | loss val 0.3102 | acc val 91.58 % | lr 6.55e-03 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  7/10 | loss train 0.2593 | loss val 0.3003 | acc val 91.73 % | lr 2.06e-03 | dt=0.3 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  6/10 | loss train 0.2635 | loss val 0.3019 | acc val 91.70 % | lr 3.45e-03 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  6/10 | loss train 0.2636 | loss val 0.3032 | acc val 91.67 % | lr 3.45e-03 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  6/10 | loss train 0.2642 | loss val 0.3025 | acc val 91.60 % | lr 3.45e-03 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  8/10 | loss train 0.2554 | loss val 0.2988 | acc val 91.75 % | lr 9.55e-04 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  5/10 | loss train 0.2698 | loss val 0.3047 | acc val 91.52 % | lr 5.00e-03 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  7/10 | loss train 0.2594 | loss val 0.3009 | acc val 91.78 % | lr 2.06e-03 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  7/10 | loss train 0.2591 | loss val 0.3005 | acc val 91.77 % | lr 2.06e-03 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  7/10 | loss train 0.2596 | loss val 0.3007 | acc val 91.68 % | lr 2.06e-03 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  9/10 | loss train 0.2531 | loss val 0.2986 | acc val 91.90 % | lr 2.45e-04 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  6/10 | loss train 0.2641 | loss val 0.3038 | acc val 91.53 % | lr 3.45e-03 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  8/10 | loss train 0.2560 | loss val 0.2999 | acc val 91.83 % | lr 9.55e-04 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  8/10 | loss train 0.2555 | loss val 0.2998 | acc val 91.63 % | lr 9.55e-04 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  8/10 | loss train 0.2559 | loss val 0.3003 | acc val 91.75 % | lr 9.55e-04 | dt=0.7 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque 10/10 | loss train 0.2517 | loss val 0.2984 | acc val 91.95 % | lr 0.00e+00 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  9/10 | loss train 0.2534 | loss val 0.2992 | acc val 91.83 % | lr 2.45e-04 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  7/10 | loss train 0.2595 | loss val 0.3033 | acc val 91.42 % | lr 2.06e-03 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  9/10 | loss train 0.2534 | loss val 0.2998 | acc val 91.95 % | lr 2.45e-04 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  9/10 | loss train 0.2532 | loss val 0.2995 | acc val 91.78 % | lr 2.45e-04 | dt=0.6 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque 10/10 | loss train 0.2518 | loss val 0.2991 | acc val 91.78 % | lr 0.00e+00 | dt=0.3 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque 10/10 | loss train 0.2521 | loss val 0.2998 | acc val 91.92 % | lr 0.00e+00 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  8/10 | loss train 0.2559 | loss val 0.3001 | acc val 91.75 % | lr 9.55e-04 | dt=0.5 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque 10/10 | loss train 0.2517 | loss val 0.2994 | acc val 91.82 % | lr 0.00e+00 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  9/10 | loss train 0.2532 | loss val 0.2995 | acc val 91.77 % | lr 2.45e-04 | dt=0.4 s
[lineaire | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque 10/10 | loss train 0.2519 | loss val 0.2992 | acc val 91.77 % | lr 0.00e+00 | dt=0.3 s
-- fini : lineaire | Momentum 0.9 lr 0.01 + cos en 0.1 min

== lineaire | AdamW lr 1e-3
[lineaire | AdamW lr 1e-3 | seed 0]  loss initiale : 2.6427  (log(10) = 2.3026)
[lineaire | AdamW lr 1e-3 | seed 3]  loss initiale : 2.5437  (log(10) = 2.3026)
[lineaire | AdamW lr 1e-3 | seed 1]  loss initiale : 2.7563  (log(10) = 2.3026)
[lineaire | AdamW lr 1e-3 | seed 4]  loss initiale : 2.7446  (log(10) = 2.3026)
[lineaire | AdamW lr 1e-3 | seed 2]  loss initiale : 2.7600  (log(10) = 2.3026)
[lineaire | AdamW lr 1e-3 | seed 1]  epoque  1/10 | loss train 0.4769 | loss val 0.3491 | acc val 89.98 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 2]  epoque  1/10 | loss train 0.4746 | loss val 0.3458 | acc val 90.05 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 0]  epoque  1/10 | loss train 0.4669 | loss val 0.3401 | acc val 90.38 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 4]  epoque  1/10 | loss train 0.4765 | loss val 0.3415 | acc val 90.53 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 | seed 3]  epoque  1/10 | loss train 0.4665 | loss val 0.3416 | acc val 90.48 % | lr 1.00e-03 | dt=0.7 s
[lineaire | AdamW lr 1e-3 | seed 1]  epoque  2/10 | loss train 0.3058 | loss val 0.3172 | acc val 91.18 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 2]  epoque  2/10 | loss train 0.3065 | loss val 0.3205 | acc val 90.97 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 4]  epoque  2/10 | loss train 0.3044 | loss val 0.3196 | acc val 90.90 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 0]  epoque  2/10 | loss train 0.3033 | loss val 0.3117 | acc val 91.23 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 | seed 3]  epoque  2/10 | loss train 0.3043 | loss val 0.3208 | acc val 90.80 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 | seed 1]  epoque  3/10 | loss train 0.2859 | loss val 0.3093 | acc val 91.42 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 2]  epoque  3/10 | loss train 0.2865 | loss val 0.3212 | acc val 90.88 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 4]  epoque  3/10 | loss train 0.2861 | loss val 0.3111 | acc val 91.28 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 0]  epoque  3/10 | loss train 0.2854 | loss val 0.3058 | acc val 91.63 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 | seed 1]  epoque  4/10 | loss train 0.2763 | loss val 0.3078 | acc val 91.45 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 3]  epoque  3/10 | loss train 0.2857 | loss val 0.3019 | acc val 91.78 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 | seed 2]  epoque  4/10 | loss train 0.2769 | loss val 0.3002 | acc val 91.62 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 4]  epoque  4/10 | loss train 0.2765 | loss val 0.3093 | acc val 91.45 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 0]  epoque  4/10 | loss train 0.2757 | loss val 0.3085 | acc val 91.28 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 | seed 1]  epoque  5/10 | loss train 0.2716 | loss val 0.3071 | acc val 91.45 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 2]  epoque  5/10 | loss train 0.2719 | loss val 0.3051 | acc val 91.40 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 4]  epoque  5/10 | loss train 0.2711 | loss val 0.2997 | acc val 91.92 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 3]  epoque  4/10 | loss train 0.2762 | loss val 0.3071 | acc val 91.60 % | lr 1.00e-03 | dt=0.7 s
[lineaire | AdamW lr 1e-3 | seed 1]  epoque  6/10 | loss train 0.2656 | loss val 0.2997 | acc val 91.73 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 2]  epoque  6/10 | loss train 0.2672 | loss val 0.3027 | acc val 91.57 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 0]  epoque  5/10 | loss train 0.2710 | loss val 0.3032 | acc val 91.78 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 | seed 4]  epoque  6/10 | loss train 0.2672 | loss val 0.3010 | acc val 91.90 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 3]  epoque  5/10 | loss train 0.2704 | loss val 0.3099 | acc val 91.58 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 | seed 1]  epoque  7/10 | loss train 0.2629 | loss val 0.3056 | acc val 91.68 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 2]  epoque  7/10 | loss train 0.2638 | loss val 0.3036 | acc val 91.53 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 4]  epoque  7/10 | loss train 0.2628 | loss val 0.3051 | acc val 91.68 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 0]  epoque  6/10 | loss train 0.2677 | loss val 0.3016 | acc val 91.57 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 | seed 1]  epoque  8/10 | loss train 0.2618 | loss val 0.3050 | acc val 91.73 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 2]  epoque  8/10 | loss train 0.2604 | loss val 0.3005 | acc val 91.83 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 4]  epoque  8/10 | loss train 0.2605 | loss val 0.3088 | acc val 91.42 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 3]  epoque  6/10 | loss train 0.2657 | loss val 0.3012 | acc val 91.57 % | lr 1.00e-03 | dt=0.7 s
[lineaire | AdamW lr 1e-3 | seed 0]  epoque  7/10 | loss train 0.2631 | loss val 0.3053 | acc val 91.48 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 | seed 1]  epoque  9/10 | loss train 0.2595 | loss val 0.3000 | acc val 91.95 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 4]  epoque  9/10 | loss train 0.2587 | loss val 0.3046 | acc val 91.95 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 2]  epoque  9/10 | loss train 0.2585 | loss val 0.3020 | acc val 91.60 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 3]  epoque  7/10 | loss train 0.2622 | loss val 0.3026 | acc val 91.82 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 | seed 1]  epoque 10/10 | loss train 0.2563 | loss val 0.3070 | acc val 91.63 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 0]  epoque  8/10 | loss train 0.2603 | loss val 0.3090 | acc val 91.42 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 | seed 2]  epoque 10/10 | loss train 0.2576 | loss val 0.3090 | acc val 91.35 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 4]  epoque 10/10 | loss train 0.2558 | loss val 0.3070 | acc val 91.55 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 3]  epoque  8/10 | loss train 0.2604 | loss val 0.3001 | acc val 91.63 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 | seed 0]  epoque  9/10 | loss train 0.2583 | loss val 0.3106 | acc val 91.45 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 3]  epoque  9/10 | loss train 0.2583 | loss val 0.3039 | acc val 91.82 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 0]  epoque 10/10 | loss train 0.2567 | loss val 0.2984 | acc val 91.92 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 | seed 3]  epoque 10/10 | loss train 0.2560 | loss val 0.2990 | acc val 91.77 % | lr 1.00e-03 | dt=0.4 s
-- fini : lineaire | AdamW lr 1e-3 en 0.1 min

== lineaire | AdamW lr 1e-3 + WSD
[lineaire | AdamW lr 1e-3 + WSD | seed 4]  loss initiale : 2.7446  (log(10) = 2.3026)
[lineaire | AdamW lr 1e-3 + WSD | seed 3]  loss initiale : 2.5437  (log(10) = 2.3026)
[lineaire | AdamW lr 1e-3 + WSD | seed 0]  loss initiale : 2.6427  (log(10) = 2.3026)
[lineaire | AdamW lr 1e-3 + WSD | seed 2]  loss initiale : 2.7600  (log(10) = 2.3026)
[lineaire | AdamW lr 1e-3 + WSD | seed 1]  loss initiale : 2.7563  (log(10) = 2.3026)
[lineaire | AdamW lr 1e-3 + WSD | seed 1]  epoque  1/10 | loss train 0.7463 | loss val 0.3735 | acc val 89.62 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 0]  epoque  1/10 | loss train 0.7273 | loss val 0.3626 | acc val 90.07 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 2]  epoque  1/10 | loss train 0.7441 | loss val 0.3689 | acc val 89.37 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 3]  epoque  1/10 | loss train 0.7148 | loss val 0.3666 | acc val 89.90 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 + WSD | seed 4]  epoque  1/10 | loss train 0.7497 | loss val 0.3660 | acc val 89.70 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 + WSD | seed 0]  epoque  2/10 | loss train 0.3184 | loss val 0.3185 | acc val 91.00 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 1]  epoque  2/10 | loss train 0.3227 | loss val 0.3248 | acc val 91.07 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 2]  epoque  2/10 | loss train 0.3234 | loss val 0.3274 | acc val 90.93 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 3]  epoque  2/10 | loss train 0.3200 | loss val 0.3283 | acc val 90.68 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 + WSD | seed 4]  epoque  2/10 | loss train 0.3210 | loss val 0.3266 | acc val 90.73 % | lr 1.00e-03 | dt=0.7 s
[lineaire | AdamW lr 1e-3 + WSD | seed 1]  epoque  3/10 | loss train 0.2939 | loss val 0.3131 | acc val 91.25 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 + WSD | seed 2]  epoque  3/10 | loss train 0.2944 | loss val 0.3252 | acc val 90.65 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 0]  epoque  3/10 | loss train 0.2923 | loss val 0.3087 | acc val 91.60 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 3]  epoque  3/10 | loss train 0.2929 | loss val 0.3059 | acc val 91.55 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 + WSD | seed 1]  epoque  4/10 | loss train 0.2812 | loss val 0.3094 | acc val 91.37 % | lr 1.00e-03 | dt=0.4 s
[lineaire | AdamW lr 1e-3 + WSD | seed 4]  epoque  3/10 | loss train 0.2937 | loss val 0.3139 | acc val 91.25 % | lr 1.00e-03 | dt=0.7 s
[lineaire | AdamW lr 1e-3 + WSD | seed 2]  epoque  4/10 | loss train 0.2817 | loss val 0.3023 | acc val 91.58 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 0]  epoque  4/10 | loss train 0.2800 | loss val 0.3095 | acc val 91.32 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 3]  epoque  4/10 | loss train 0.2806 | loss val 0.3083 | acc val 91.52 % | lr 1.00e-03 | dt=0.7 s
[lineaire | AdamW lr 1e-3 + WSD | seed 1]  epoque  5/10 | loss train 0.2751 | loss val 0.3081 | acc val 91.42 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 + WSD | seed 2]  epoque  5/10 | loss train 0.2752 | loss val 0.3055 | acc val 91.42 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 + WSD | seed 0]  epoque  5/10 | loss train 0.2742 | loss val 0.3038 | acc val 91.75 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 4]  epoque  4/10 | loss train 0.2812 | loss val 0.3103 | acc val 91.25 % | lr 1.00e-03 | dt=0.9 s
[lineaire | AdamW lr 1e-3 + WSD | seed 1]  epoque  6/10 | loss train 0.2684 | loss val 0.3001 | acc val 91.72 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 + WSD | seed 3]  epoque  5/10 | loss train 0.2736 | loss val 0.3103 | acc val 91.53 % | lr 1.00e-03 | dt=0.7 s
[lineaire | AdamW lr 1e-3 + WSD | seed 0]  epoque  6/10 | loss train 0.2701 | loss val 0.3015 | acc val 91.53 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 + WSD | seed 2]  epoque  6/10 | loss train 0.2698 | loss val 0.3034 | acc val 91.57 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 + WSD | seed 4]  epoque  5/10 | loss train 0.2745 | loss val 0.3007 | acc val 91.87 % | lr 1.00e-03 | dt=0.8 s
[lineaire | AdamW lr 1e-3 + WSD | seed 1]  epoque  7/10 | loss train 0.2652 | loss val 0.3054 | acc val 91.68 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 2]  epoque  7/10 | loss train 0.2660 | loss val 0.3033 | acc val 91.62 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 0]  epoque  7/10 | loss train 0.2651 | loss val 0.3050 | acc val 91.48 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 + WSD | seed 3]  epoque  6/10 | loss train 0.2682 | loss val 0.3019 | acc val 91.50 % | lr 1.00e-03 | dt=0.7 s
[lineaire | AdamW lr 1e-3 + WSD | seed 1]  epoque  8/10 | loss train 0.2637 | loss val 0.3043 | acc val 91.75 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 + WSD | seed 2]  epoque  8/10 | loss train 0.2623 | loss val 0.3001 | acc val 91.77 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 4]  epoque  6/10 | loss train 0.2698 | loss val 0.3015 | acc val 91.82 % | lr 1.00e-03 | dt=0.7 s
[lineaire | AdamW lr 1e-3 + WSD | seed 0]  epoque  8/10 | loss train 0.2620 | loss val 0.3086 | acc val 91.37 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 + WSD | seed 3]  epoque  7/10 | loss train 0.2643 | loss val 0.3023 | acc val 91.82 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 + WSD | seed 1]  epoque  9/10 | loss train 0.2543 | loss val 0.2956 | acc val 91.95 % | lr 2.93e-04 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 2]  epoque  9/10 | loss train 0.2539 | loss val 0.2969 | acc val 91.97 % | lr 2.93e-04 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 0]  epoque  9/10 | loss train 0.2534 | loss val 0.2938 | acc val 92.00 % | lr 2.93e-04 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 4]  epoque  7/10 | loss train 0.2651 | loss val 0.3050 | acc val 91.67 % | lr 1.00e-03 | dt=0.7 s
[lineaire | AdamW lr 1e-3 + WSD | seed 3]  epoque  8/10 | loss train 0.2621 | loss val 0.2998 | acc val 91.68 % | lr 1.00e-03 | dt=0.6 s
[lineaire | AdamW lr 1e-3 + WSD | seed 1]  epoque 10/10 | loss train 0.2458 | loss val 0.2927 | acc val 92.12 % | lr 0.00e+00 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 2]  epoque 10/10 | loss train 0.2458 | loss val 0.2930 | acc val 92.03 % | lr 0.00e+00 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 0]  epoque 10/10 | loss train 0.2454 | loss val 0.2921 | acc val 92.10 % | lr 0.00e+00 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 4]  epoque  8/10 | loss train 0.2624 | loss val 0.3084 | acc val 91.37 % | lr 1.00e-03 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 3]  epoque  9/10 | loss train 0.2537 | loss val 0.2963 | acc val 91.87 % | lr 2.93e-04 | dt=0.5 s
[lineaire | AdamW lr 1e-3 + WSD | seed 4]  epoque  9/10 | loss train 0.2537 | loss val 0.2943 | acc val 92.13 % | lr 2.93e-04 | dt=0.4 s
[lineaire | AdamW lr 1e-3 + WSD | seed 3]  epoque 10/10 | loss train 0.2454 | loss val 0.2942 | acc val 92.00 % | lr 0.00e+00 | dt=0.4 s
[lineaire | AdamW lr 1e-3 + WSD | seed 4]  epoque 10/10 | loss train 0.2458 | loss val 0.2931 | acc val 92.02 % | lr 0.00e+00 | dt=0.4 s
-- fini : lineaire | AdamW lr 1e-3 + WSD en 0.1 min

== lineaire | AdEMAMix lr 2e-4 + cos
[lineaire | AdEMAMix lr 2e-4 + cos | seed 4]  loss initiale : 2.7446  (log(10) = 2.3026)
[lineaire | AdEMAMix lr 2e-4 + cos | seed 3]  loss initiale : 2.5437  (log(10) = 2.3026)
[lineaire | AdEMAMix lr 2e-4 + cos | seed 1]  loss initiale : 2.7563  (log(10) = 2.3026)
[lineaire | AdEMAMix lr 2e-4 + cos | seed 2]  loss initiale : 2.7600  (log(10) = 2.3026)
[lineaire | AdEMAMix lr 2e-4 + cos | seed 0]  loss initiale : 2.6427  (log(10) = 2.3026)
[lineaire | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  1/10 | loss train 1.2037 | loss val 0.4855 | acc val 87.05 % | lr 1.99e-04 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  1/10 | loss train 1.2046 | loss val 0.4914 | acc val 86.25 % | lr 1.99e-04 | dt=0.6 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  1/10 | loss train 1.1728 | loss val 0.4790 | acc val 86.75 % | lr 1.99e-04 | dt=0.6 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  1/10 | loss train 1.1401 | loss val 0.4804 | acc val 86.83 % | lr 1.99e-04 | dt=0.6 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  1/10 | loss train 1.2153 | loss val 0.4880 | acc val 86.50 % | lr 1.99e-04 | dt=0.7 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  2/10 | loss train 0.3960 | loss val 0.3622 | acc val 90.08 % | lr 1.88e-04 | dt=0.4 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  2/10 | loss train 0.3869 | loss val 0.3562 | acc val 90.08 % | lr 1.88e-04 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  2/10 | loss train 0.3885 | loss val 0.3626 | acc val 90.08 % | lr 1.88e-04 | dt=0.6 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  2/10 | loss train 0.3974 | loss val 0.3658 | acc val 89.45 % | lr 1.88e-04 | dt=0.7 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  2/10 | loss train 0.3938 | loss val 0.3610 | acc val 89.68 % | lr 1.88e-04 | dt=0.7 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  3/10 | loss train 0.3235 | loss val 0.3289 | acc val 90.92 % | lr 1.68e-04 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  3/10 | loss train 0.3190 | loss val 0.3228 | acc val 91.07 % | lr 1.68e-04 | dt=0.4 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  3/10 | loss train 0.3241 | loss val 0.3328 | acc val 90.77 % | lr 1.68e-04 | dt=0.6 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  3/10 | loss train 0.3198 | loss val 0.3280 | acc val 91.03 % | lr 1.68e-04 | dt=0.6 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  3/10 | loss train 0.3219 | loss val 0.3281 | acc val 90.63 % | lr 1.68e-04 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  4/10 | loss train 0.2953 | loss val 0.3120 | acc val 91.42 % | lr 1.40e-04 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  4/10 | loss train 0.2926 | loss val 0.3098 | acc val 91.28 % | lr 1.40e-04 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  4/10 | loss train 0.2958 | loss val 0.3141 | acc val 91.25 % | lr 1.40e-04 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  4/10 | loss train 0.2934 | loss val 0.3140 | acc val 91.35 % | lr 1.40e-04 | dt=0.6 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  5/10 | loss train 0.2806 | loss val 0.3055 | acc val 91.65 % | lr 1.08e-04 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  5/10 | loss train 0.2786 | loss val 0.3032 | acc val 91.50 % | lr 1.08e-04 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  4/10 | loss train 0.2942 | loss val 0.3130 | acc val 91.43 % | lr 1.40e-04 | dt=0.7 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  6/10 | loss train 0.2714 | loss val 0.3016 | acc val 91.73 % | lr 7.55e-05 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  5/10 | loss train 0.2808 | loss val 0.3073 | acc val 91.40 % | lr 1.08e-04 | dt=0.7 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  6/10 | loss train 0.2702 | loss val 0.3008 | acc val 91.45 % | lr 7.55e-05 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  5/10 | loss train 0.2790 | loss val 0.3073 | acc val 91.63 % | lr 1.08e-04 | dt=0.6 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  5/10 | loss train 0.2798 | loss val 0.3056 | acc val 91.73 % | lr 1.08e-04 | dt=0.7 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  6/10 | loss train 0.2718 | loss val 0.3032 | acc val 91.70 % | lr 7.55e-05 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  7/10 | loss train 0.2655 | loss val 0.2990 | acc val 91.87 % | lr 4.53e-05 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  7/10 | loss train 0.2648 | loss val 0.2981 | acc val 91.73 % | lr 4.53e-05 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  6/10 | loss train 0.2706 | loss val 0.3035 | acc val 91.75 % | lr 7.55e-05 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  8/10 | loss train 0.2618 | loss val 0.2990 | acc val 91.90 % | lr 2.11e-05 | dt=0.4 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  8/10 | loss train 0.2611 | loss val 0.2971 | acc val 91.68 % | lr 2.11e-05 | dt=0.4 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  6/10 | loss train 0.2711 | loss val 0.3029 | acc val 91.58 % | lr 7.55e-05 | dt=0.7 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  7/10 | loss train 0.2657 | loss val 0.2992 | acc val 91.73 % | lr 4.53e-05 | dt=0.6 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  7/10 | loss train 0.2650 | loss val 0.3003 | acc val 91.75 % | lr 4.53e-05 | dt=0.6 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  9/10 | loss train 0.2591 | loss val 0.2963 | acc val 91.75 % | lr 5.42e-06 | dt=0.4 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  9/10 | loss train 0.2597 | loss val 0.2977 | acc val 91.88 % | lr 5.42e-06 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  7/10 | loss train 0.2656 | loss val 0.2995 | acc val 91.73 % | lr 4.53e-05 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  8/10 | loss train 0.2614 | loss val 0.2988 | acc val 91.80 % | lr 2.11e-05 | dt=0.6 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  8/10 | loss train 0.2622 | loss val 0.2981 | acc val 91.73 % | lr 2.11e-05 | dt=0.7 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 0]  epoque 10/10 | loss train 0.2581 | loss val 0.2963 | acc val 91.75 % | lr 0.00e+00 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 1]  epoque 10/10 | loss train 0.2587 | loss val 0.2976 | acc val 91.93 % | lr 0.00e+00 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  8/10 | loss train 0.2618 | loss val 0.2984 | acc val 91.87 % | lr 2.11e-05 | dt=0.6 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  9/10 | loss train 0.2600 | loss val 0.2982 | acc val 91.72 % | lr 5.42e-06 | dt=0.4 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  9/10 | loss train 0.2593 | loss val 0.2982 | acc val 91.80 % | lr 5.42e-06 | dt=0.5 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 2]  epoque 10/10 | loss train 0.2591 | loss val 0.2983 | acc val 91.72 % | lr 0.00e+00 | dt=0.4 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  9/10 | loss train 0.2596 | loss val 0.2980 | acc val 91.87 % | lr 5.42e-06 | dt=0.4 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 3]  epoque 10/10 | loss train 0.2583 | loss val 0.2980 | acc val 91.73 % | lr 0.00e+00 | dt=0.4 s
[lineaire | AdEMAMix lr 2e-4 + cos | seed 4]  epoque 10/10 | loss train 0.2587 | loss val 0.2978 | acc val 91.88 % | lr 0.00e+00 | dt=0.4 s
-- fini : lineaire | AdEMAMix lr 2e-4 + cos en 0.1 min

== mlp 256 | SGD lr 0.1
[mlp 256 | SGD lr 0.1 | seed 0]  loss initiale : 2.8183  (log(10) = 2.3026)
[mlp 256 | SGD lr 0.1 | seed 2]  loss initiale : 3.4346  (log(10) = 2.3026)
[mlp 256 | SGD lr 0.1 | seed 4]  loss initiale : 3.1283  (log(10) = 2.3026)
[mlp 256 | SGD lr 0.1 | seed 1]  loss initiale : 2.5916  (log(10) = 2.3026)
[mlp 256 | SGD lr 0.1 | seed 3]  loss initiale : 2.6887  (log(10) = 2.3026)
[mlp 256 | SGD lr 0.1 | seed 3]  epoque  1/10 | loss train 0.3006 | loss val 0.1958 | acc val 94.38 % | lr 1.00e-01 | dt=2.0 s
[mlp 256 | SGD lr 0.1 | seed 1]  epoque  1/10 | loss train 0.3036 | loss val 0.1859 | acc val 94.67 % | lr 1.00e-01 | dt=2.3 s
[mlp 256 | SGD lr 0.1 | seed 0]  epoque  1/10 | loss train 0.3047 | loss val 0.1943 | acc val 94.43 % | lr 1.00e-01 | dt=2.4 s
[mlp 256 | SGD lr 0.1 | seed 4]  epoque  1/10 | loss train 0.3058 | loss val 0.1869 | acc val 94.68 % | lr 1.00e-01 | dt=2.5 s
[mlp 256 | SGD lr 0.1 | seed 2]  epoque  1/10 | loss train 0.3036 | loss val 0.1931 | acc val 94.50 % | lr 1.00e-01 | dt=2.8 s
[mlp 256 | SGD lr 0.1 | seed 3]  epoque  2/10 | loss train 0.1438 | loss val 0.1364 | acc val 95.95 % | lr 1.00e-01 | dt=2.0 s
[mlp 256 | SGD lr 0.1 | seed 1]  epoque  2/10 | loss train 0.1447 | loss val 0.1361 | acc val 96.28 % | lr 1.00e-01 | dt=2.3 s
[mlp 256 | SGD lr 0.1 | seed 0]  epoque  2/10 | loss train 0.1474 | loss val 0.1466 | acc val 95.62 % | lr 1.00e-01 | dt=2.3 s
[mlp 256 | SGD lr 0.1 | seed 4]  epoque  2/10 | loss train 0.1471 | loss val 0.1428 | acc val 95.92 % | lr 1.00e-01 | dt=2.7 s
[mlp 256 | SGD lr 0.1 | seed 2]  epoque  2/10 | loss train 0.1429 | loss val 0.1383 | acc val 96.05 % | lr 1.00e-01 | dt=2.5 s
[mlp 256 | SGD lr 0.1 | seed 3]  epoque  3/10 | loss train 0.1031 | loss val 0.1205 | acc val 96.45 % | lr 1.00e-01 | dt=2.1 s
[mlp 256 | SGD lr 0.1 | seed 0]  epoque  3/10 | loss train 0.1064 | loss val 0.1179 | acc val 96.82 % | lr 1.00e-01 | dt=2.3 s
[mlp 256 | SGD lr 0.1 | seed 1]  epoque  3/10 | loss train 0.1033 | loss val 0.1150 | acc val 96.75 % | lr 1.00e-01 | dt=2.5 s
[mlp 256 | SGD lr 0.1 | seed 4]  epoque  3/10 | loss train 0.1058 | loss val 0.1150 | acc val 96.77 % | lr 1.00e-01 | dt=2.6 s
[mlp 256 | SGD lr 0.1 | seed 2]  epoque  3/10 | loss train 0.1023 | loss val 0.1118 | acc val 96.77 % | lr 1.00e-01 | dt=2.9 s
[mlp 256 | SGD lr 0.1 | seed 3]  epoque  4/10 | loss train 0.0800 | loss val 0.1009 | acc val 96.95 % | lr 1.00e-01 | dt=2.2 s
[mlp 256 | SGD lr 0.1 | seed 0]  epoque  4/10 | loss train 0.0826 | loss val 0.1081 | acc val 97.08 % | lr 1.00e-01 | dt=2.3 s
[mlp 256 | SGD lr 0.1 | seed 1]  epoque  4/10 | loss train 0.0801 | loss val 0.1003 | acc val 97.30 % | lr 1.00e-01 | dt=2.4 s
[mlp 256 | SGD lr 0.1 | seed 4]  epoque  4/10 | loss train 0.0815 | loss val 0.1035 | acc val 96.90 % | lr 1.00e-01 | dt=2.7 s
[mlp 256 | SGD lr 0.1 | seed 3]  epoque  5/10 | loss train 0.0642 | loss val 0.0967 | acc val 97.15 % | lr 1.00e-01 | dt=2.2 s
[mlp 256 | SGD lr 0.1 | seed 2]  epoque  4/10 | loss train 0.0798 | loss val 0.1049 | acc val 97.00 % | lr 1.00e-01 | dt=2.7 s
[mlp 256 | SGD lr 0.1 | seed 0]  epoque  5/10 | loss train 0.0672 | loss val 0.1008 | acc val 97.02 % | lr 1.00e-01 | dt=2.3 s
[mlp 256 | SGD lr 0.1 | seed 1]  epoque  5/10 | loss train 0.0643 | loss val 0.0902 | acc val 97.42 % | lr 1.00e-01 | dt=2.3 s
[mlp 256 | SGD lr 0.1 | seed 3]  epoque  6/10 | loss train 0.0531 | loss val 0.0928 | acc val 97.23 % | lr 1.00e-01 | dt=2.3 s
[mlp 256 | SGD lr 0.1 | seed 4]  epoque  5/10 | loss train 0.0654 | loss val 0.0944 | acc val 97.15 % | lr 1.00e-01 | dt=2.8 s
[mlp 256 | SGD lr 0.1 | seed 2]  epoque  5/10 | loss train 0.0647 | loss val 0.0946 | acc val 97.37 % | lr 1.00e-01 | dt=2.4 s
[mlp 256 | SGD lr 0.1 | seed 0]  epoque  6/10 | loss train 0.0555 | loss val 0.0963 | acc val 97.12 % | lr 1.00e-01 | dt=2.5 s
[mlp 256 | SGD lr 0.1 | seed 1]  epoque  6/10 | loss train 0.0530 | loss val 0.0869 | acc val 97.45 % | lr 1.00e-01 | dt=2.4 s
[mlp 256 | SGD lr 0.1 | seed 3]  epoque  7/10 | loss train 0.0446 | loss val 0.0864 | acc val 97.53 % | lr 1.00e-01 | dt=2.2 s
[mlp 256 | SGD lr 0.1 | seed 4]  epoque  6/10 | loss train 0.0544 | loss val 0.0911 | acc val 97.42 % | lr 1.00e-01 | dt=2.7 s
[mlp 256 | SGD lr 0.1 | seed 2]  epoque  6/10 | loss train 0.0532 | loss val 0.0898 | acc val 97.33 % | lr 1.00e-01 | dt=2.8 s
[mlp 256 | SGD lr 0.1 | seed 0]  epoque  7/10 | loss train 0.0463 | loss val 0.0908 | acc val 97.28 % | lr 1.00e-01 | dt=2.2 s
[mlp 256 | SGD lr 0.1 | seed 1]  epoque  7/10 | loss train 0.0442 | loss val 0.0867 | acc val 97.43 % | lr 1.00e-01 | dt=2.4 s
[mlp 256 | SGD lr 0.1 | seed 3]  epoque  8/10 | loss train 0.0378 | loss val 0.0865 | acc val 97.45 % | lr 1.00e-01 | dt=2.4 s
[mlp 256 | SGD lr 0.1 | seed 0]  epoque  8/10 | loss train 0.0388 | loss val 0.0922 | acc val 97.30 % | lr 1.00e-01 | dt=2.3 s
[mlp 256 | SGD lr 0.1 | seed 4]  epoque  7/10 | loss train 0.0450 | loss val 0.0875 | acc val 97.53 % | lr 1.00e-01 | dt=2.8 s
[mlp 256 | SGD lr 0.1 | seed 2]  epoque  7/10 | loss train 0.0448 | loss val 0.0868 | acc val 97.42 % | lr 1.00e-01 | dt=2.7 s
[mlp 256 | SGD lr 0.1 | seed 1]  epoque  8/10 | loss train 0.0374 | loss val 0.0863 | acc val 97.53 % | lr 1.00e-01 | dt=2.2 s
[mlp 256 | SGD lr 0.1 | seed 3]  epoque  9/10 | loss train 0.0316 | loss val 0.0823 | acc val 97.40 % | lr 1.00e-01 | dt=2.2 s
[mlp 256 | SGD lr 0.1 | seed 0]  epoque  9/10 | loss train 0.0334 | loss val 0.0877 | acc val 97.42 % | lr 1.00e-01 | dt=2.2 s
[mlp 256 | SGD lr 0.1 | seed 2]  epoque  8/10 | loss train 0.0379 | loss val 0.0845 | acc val 97.48 % | lr 1.00e-01 | dt=2.4 s
[mlp 256 | SGD lr 0.1 | seed 1]  epoque  9/10 | loss train 0.0318 | loss val 0.0812 | acc val 97.67 % | lr 1.00e-01 | dt=2.2 s
[mlp 256 | SGD lr 0.1 | seed 4]  epoque  8/10 | loss train 0.0381 | loss val 0.0884 | acc val 97.38 % | lr 1.00e-01 | dt=2.6 s
[mlp 256 | SGD lr 0.1 | seed 3]  epoque 10/10 | loss train 0.0270 | loss val 0.0830 | acc val 97.52 % | lr 1.00e-01 | dt=2.2 s
[mlp 256 | SGD lr 0.1 | seed 0]  epoque 10/10 | loss train 0.0286 | loss val 0.0869 | acc val 97.50 % | lr 1.00e-01 | dt=2.0 s
[mlp 256 | SGD lr 0.1 | seed 1]  epoque 10/10 | loss train 0.0272 | loss val 0.0805 | acc val 97.75 % | lr 1.00e-01 | dt=2.0 s
[mlp 256 | SGD lr 0.1 | seed 2]  epoque  9/10 | loss train 0.0323 | loss val 0.0846 | acc val 97.42 % | lr 1.00e-01 | dt=2.2 s
[mlp 256 | SGD lr 0.1 | seed 4]  epoque  9/10 | loss train 0.0325 | loss val 0.0924 | acc val 97.35 % | lr 1.00e-01 | dt=2.1 s
[mlp 256 | SGD lr 0.1 | seed 2]  epoque 10/10 | loss train 0.0274 | loss val 0.0805 | acc val 97.70 % | lr 1.00e-01 | dt=1.5 s
[mlp 256 | SGD lr 0.1 | seed 4]  epoque 10/10 | loss train 0.0278 | loss val 0.0854 | acc val 97.55 % | lr 1.00e-01 | dt=1.6 s
-- fini : mlp 256 | SGD lr 0.1 en 0.4 min

== mlp 256 | SGD lr 0.1 + cos
[mlp 256 | SGD lr 0.1 + cos | seed 0]  loss initiale : 2.8183  (log(10) = 2.3026)
[mlp 256 | SGD lr 0.1 + cos | seed 4]  loss initiale : 3.1283  (log(10) = 2.3026)
[mlp 256 | SGD lr 0.1 + cos | seed 1]  loss initiale : 2.5916  (log(10) = 2.3026)
[mlp 256 | SGD lr 0.1 + cos | seed 2]  loss initiale : 3.4346  (log(10) = 2.3026)
[mlp 256 | SGD lr 0.1 + cos | seed 3]  loss initiale : 2.6887  (log(10) = 2.3026)
[mlp 256 | SGD lr 0.1 + cos | seed 0]  epoque  1/10 | loss train 0.3048 | loss val 0.1945 | acc val 94.40 % | lr 9.76e-02 | dt=2.2 s
[mlp 256 | SGD lr 0.1 + cos | seed 1]  epoque  1/10 | loss train 0.3037 | loss val 0.1862 | acc val 94.75 % | lr 9.76e-02 | dt=2.3 s
[mlp 256 | SGD lr 0.1 + cos | seed 2]  epoque  1/10 | loss train 0.3037 | loss val 0.1937 | acc val 94.48 % | lr 9.76e-02 | dt=2.4 s
[mlp 256 | SGD lr 0.1 + cos | seed 4]  epoque  1/10 | loss train 0.3058 | loss val 0.1874 | acc val 94.70 % | lr 9.76e-02 | dt=2.6 s
[mlp 256 | SGD lr 0.1 + cos | seed 3]  epoque  1/10 | loss train 0.3007 | loss val 0.1960 | acc val 94.42 % | lr 9.76e-02 | dt=2.6 s
[mlp 256 | SGD lr 0.1 + cos | seed 1]  epoque  2/10 | loss train 0.1453 | loss val 0.1370 | acc val 96.33 % | lr 9.05e-02 | dt=2.2 s
[mlp 256 | SGD lr 0.1 + cos | seed 0]  epoque  2/10 | loss train 0.1478 | loss val 0.1474 | acc val 95.62 % | lr 9.05e-02 | dt=2.4 s
[mlp 256 | SGD lr 0.1 + cos | seed 3]  epoque  2/10 | loss train 0.1443 | loss val 0.1368 | acc val 95.97 % | lr 9.05e-02 | dt=2.3 s
[mlp 256 | SGD lr 0.1 + cos | seed 2]  epoque  2/10 | loss train 0.1435 | loss val 0.1392 | acc val 96.00 % | lr 9.05e-02 | dt=2.6 s
[mlp 256 | SGD lr 0.1 + cos | seed 4]  epoque  2/10 | loss train 0.1476 | loss val 0.1434 | acc val 95.90 % | lr 9.05e-02 | dt=2.7 s
[mlp 256 | SGD lr 0.1 + cos | seed 1]  epoque  3/10 | loss train 0.1048 | loss val 0.1168 | acc val 96.75 % | lr 7.94e-02 | dt=2.1 s
[mlp 256 | SGD lr 0.1 + cos | seed 0]  epoque  3/10 | loss train 0.1076 | loss val 0.1205 | acc val 96.67 % | lr 7.94e-02 | dt=2.4 s
[mlp 256 | SGD lr 0.1 + cos | seed 3]  epoque  3/10 | loss train 0.1045 | loss val 0.1226 | acc val 96.23 % | lr 7.94e-02 | dt=2.4 s
[mlp 256 | SGD lr 0.1 + cos | seed 2]  epoque  3/10 | loss train 0.1037 | loss val 0.1145 | acc val 96.72 % | lr 7.94e-02 | dt=2.5 s
[mlp 256 | SGD lr 0.1 + cos | seed 4]  epoque  3/10 | loss train 0.1071 | loss val 0.1173 | acc val 96.78 % | lr 7.94e-02 | dt=2.6 s
[mlp 256 | SGD lr 0.1 + cos | seed 1]  epoque  4/10 | loss train 0.0827 | loss val 0.1028 | acc val 97.18 % | lr 6.55e-02 | dt=2.4 s
[mlp 256 | SGD lr 0.1 + cos | seed 0]  epoque  4/10 | loss train 0.0852 | loss val 0.1117 | acc val 96.87 % | lr 6.55e-02 | dt=2.3 s
[mlp 256 | SGD lr 0.1 + cos | seed 3]  epoque  4/10 | loss train 0.0824 | loss val 0.1043 | acc val 96.93 % | lr 6.55e-02 | dt=2.4 s
[mlp 256 | SGD lr 0.1 + cos | seed 2]  epoque  4/10 | loss train 0.0823 | loss val 0.1066 | acc val 97.03 % | lr 6.55e-02 | dt=2.4 s
[mlp 256 | SGD lr 0.1 + cos | seed 4]  epoque  4/10 | loss train 0.0841 | loss val 0.1064 | acc val 96.78 % | lr 6.55e-02 | dt=2.6 s
[mlp 256 | SGD lr 0.1 + cos | seed 1]  epoque  5/10 | loss train 0.0686 | loss val 0.0951 | acc val 97.25 % | lr 5.00e-02 | dt=2.1 s
[mlp 256 | SGD lr 0.1 + cos | seed 0]  epoque  5/10 | loss train 0.0712 | loss val 0.1035 | acc val 97.07 % | lr 5.00e-02 | dt=2.3 s
[mlp 256 | SGD lr 0.1 + cos | seed 3]  epoque  5/10 | loss train 0.0682 | loss val 0.0985 | acc val 97.10 % | lr 5.00e-02 | dt=2.4 s
[mlp 256 | SGD lr 0.1 + cos | seed 2]  epoque  5/10 | loss train 0.0688 | loss val 0.0980 | acc val 97.22 % | lr 5.00e-02 | dt=2.5 s
[mlp 256 | SGD lr 0.1 + cos | seed 4]  epoque  5/10 | loss train 0.0698 | loss val 0.0993 | acc val 97.08 % | lr 5.00e-02 | dt=2.6 s
[mlp 256 | SGD lr 0.1 + cos | seed 1]  epoque  6/10 | loss train 0.0594 | loss val 0.0924 | acc val 97.47 % | lr 3.45e-02 | dt=2.1 s
[mlp 256 | SGD lr 0.1 + cos | seed 0]  epoque  6/10 | loss train 0.0618 | loss val 0.1018 | acc val 97.07 % | lr 3.45e-02 | dt=2.2 s
[mlp 256 | SGD lr 0.1 + cos | seed 3]  epoque  6/10 | loss train 0.0592 | loss val 0.0954 | acc val 97.03 % | lr 3.45e-02 | dt=2.4 s
[mlp 256 | SGD lr 0.1 + cos | seed 2]  epoque  6/10 | loss train 0.0595 | loss val 0.0946 | acc val 97.28 % | lr 3.45e-02 | dt=2.3 s
[mlp 256 | SGD lr 0.1 + cos | seed 4]  epoque  6/10 | loss train 0.0608 | loss val 0.0960 | acc val 97.25 % | lr 3.45e-02 | dt=2.5 s
[mlp 256 | SGD lr 0.1 + cos | seed 1]  epoque  7/10 | loss train 0.0534 | loss val 0.0917 | acc val 97.38 % | lr 2.06e-02 | dt=2.4 s
[mlp 256 | SGD lr 0.1 + cos | seed 0]  epoque  7/10 | loss train 0.0556 | loss val 0.0980 | acc val 97.17 % | lr 2.06e-02 | dt=2.3 s
[mlp 256 | SGD lr 0.1 + cos | seed 3]  epoque  7/10 | loss train 0.0532 | loss val 0.0928 | acc val 97.17 % | lr 2.06e-02 | dt=2.1 s
[mlp 256 | SGD lr 0.1 + cos | seed 2]  epoque  7/10 | loss train 0.0535 | loss val 0.0926 | acc val 97.33 % | lr 2.06e-02 | dt=2.5 s
[mlp 256 | SGD lr 0.1 + cos | seed 1]  epoque  8/10 | loss train 0.0497 | loss val 0.0897 | acc val 97.47 % | lr 9.55e-03 | dt=2.1 s
[mlp 256 | SGD lr 0.1 + cos | seed 4]  epoque  7/10 | loss train 0.0544 | loss val 0.0938 | acc val 97.38 % | lr 2.06e-02 | dt=2.6 s
[mlp 256 | SGD lr 0.1 + cos | seed 0]  epoque  8/10 | loss train 0.0516 | loss val 0.0970 | acc val 97.32 % | lr 9.55e-03 | dt=2.2 s
[mlp 256 | SGD lr 0.1 + cos | seed 3]  epoque  8/10 | loss train 0.0495 | loss val 0.0922 | acc val 97.28 % | lr 9.55e-03 | dt=2.4 s
[mlp 256 | SGD lr 0.1 + cos | seed 2]  epoque  8/10 | loss train 0.0498 | loss val 0.0905 | acc val 97.40 % | lr 9.55e-03 | dt=2.5 s
[mlp 256 | SGD lr 0.1 + cos | seed 1]  epoque  9/10 | loss train 0.0475 | loss val 0.0895 | acc val 97.43 % | lr 2.45e-03 | dt=2.1 s
[mlp 256 | SGD lr 0.1 + cos | seed 0]  epoque  9/10 | loss train 0.0495 | loss val 0.0967 | acc val 97.30 % | lr 2.45e-03 | dt=2.3 s
[mlp 256 | SGD lr 0.1 + cos | seed 4]  epoque  8/10 | loss train 0.0507 | loss val 0.0927 | acc val 97.30 % | lr 9.55e-03 | dt=2.6 s
[mlp 256 | SGD lr 0.1 + cos | seed 3]  epoque  9/10 | loss train 0.0474 | loss val 0.0919 | acc val 97.27 % | lr 2.45e-03 | dt=2.4 s
[mlp 256 | SGD lr 0.1 + cos | seed 2]  epoque  9/10 | loss train 0.0477 | loss val 0.0901 | acc val 97.47 % | lr 2.45e-03 | dt=2.4 s
[mlp 256 | SGD lr 0.1 + cos | seed 1]  epoque 10/10 | loss train 0.0467 | loss val 0.0897 | acc val 97.43 % | lr 0.00e+00 | dt=2.1 s
[mlp 256 | SGD lr 0.1 + cos | seed 0]  epoque 10/10 | loss train 0.0486 | loss val 0.0967 | acc val 97.28 % | lr 0.00e+00 | dt=2.1 s
[mlp 256 | SGD lr 0.1 + cos | seed 4]  epoque  9/10 | loss train 0.0485 | loss val 0.0928 | acc val 97.30 % | lr 2.45e-03 | dt=2.3 s
[mlp 256 | SGD lr 0.1 + cos | seed 3]  epoque 10/10 | loss train 0.0464 | loss val 0.0918 | acc val 97.32 % | lr 0.00e+00 | dt=1.9 s
[mlp 256 | SGD lr 0.1 + cos | seed 2]  epoque 10/10 | loss train 0.0468 | loss val 0.0900 | acc val 97.47 % | lr 0.00e+00 | dt=1.8 s
[mlp 256 | SGD lr 0.1 + cos | seed 4]  epoque 10/10 | loss train 0.0476 | loss val 0.0926 | acc val 97.30 % | lr 0.00e+00 | dt=1.5 s
-- fini : mlp 256 | SGD lr 0.1 + cos en 0.4 min

== mlp 256 | Momentum 0.9 lr 0.01
[mlp 256 | Momentum 0.9 lr 0.01 | seed 0]  loss initiale : 2.8183  (log(10) = 2.3026)
[mlp 256 | Momentum 0.9 lr 0.01 | seed 1]  loss initiale : 2.5916  (log(10) = 2.3026)
[mlp 256 | Momentum 0.9 lr 0.01 | seed 3]  loss initiale : 2.6887  (log(10) = 2.3026)
[mlp 256 | Momentum 0.9 lr 0.01 | seed 2]  loss initiale : 3.4346  (log(10) = 2.3026)
[mlp 256 | Momentum 0.9 lr 0.01 | seed 4]  loss initiale : 3.1283  (log(10) = 2.3026)
[mlp 256 | Momentum 0.9 lr 0.01 | seed 3]  epoque  1/10 | loss train 0.3210 | loss val 0.1908 | acc val 94.55 % | lr 1.00e-02 | dt=2.6 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 0]  epoque  1/10 | loss train 0.3210 | loss val 0.2008 | acc val 94.32 % | lr 1.00e-02 | dt=2.6 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 2]  epoque  1/10 | loss train 0.3259 | loss val 0.1906 | acc val 94.48 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 1]  epoque  1/10 | loss train 0.3201 | loss val 0.2042 | acc val 94.00 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 4]  epoque  1/10 | loss train 0.3270 | loss val 0.1944 | acc val 94.55 % | lr 1.00e-02 | dt=3.0 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 0]  epoque  2/10 | loss train 0.1501 | loss val 0.1526 | acc val 95.63 % | lr 1.00e-02 | dt=2.5 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 3]  epoque  2/10 | loss train 0.1460 | loss val 0.1380 | acc val 96.05 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 2]  epoque  2/10 | loss train 0.1437 | loss val 0.1363 | acc val 96.12 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 1]  epoque  2/10 | loss train 0.1489 | loss val 0.1397 | acc val 96.18 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 4]  epoque  2/10 | loss train 0.1479 | loss val 0.1396 | acc val 95.97 % | lr 1.00e-02 | dt=3.1 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 0]  epoque  3/10 | loss train 0.1089 | loss val 0.1195 | acc val 96.65 % | lr 1.00e-02 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 3]  epoque  3/10 | loss train 0.1051 | loss val 0.1228 | acc val 96.55 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 2]  epoque  3/10 | loss train 0.1042 | loss val 0.1151 | acc val 96.87 % | lr 1.00e-02 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 1]  epoque  3/10 | loss train 0.1065 | loss val 0.1159 | acc val 96.70 % | lr 1.00e-02 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 4]  epoque  3/10 | loss train 0.1066 | loss val 0.1157 | acc val 96.72 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 0]  epoque  4/10 | loss train 0.0856 | loss val 0.1111 | acc val 96.85 % | lr 1.00e-02 | dt=2.6 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 3]  epoque  4/10 | loss train 0.0809 | loss val 0.1018 | acc val 96.93 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 1]  epoque  4/10 | loss train 0.0818 | loss val 0.1032 | acc val 97.15 % | lr 1.00e-02 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 2]  epoque  4/10 | loss train 0.0812 | loss val 0.1019 | acc val 97.08 % | lr 1.00e-02 | dt=3.0 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 4]  epoque  4/10 | loss train 0.0826 | loss val 0.1057 | acc val 96.97 % | lr 1.00e-02 | dt=3.0 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 0]  epoque  5/10 | loss train 0.0687 | loss val 0.1012 | acc val 97.15 % | lr 1.00e-02 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 3]  epoque  5/10 | loss train 0.0647 | loss val 0.0958 | acc val 97.18 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 1]  epoque  5/10 | loss train 0.0659 | loss val 0.0949 | acc val 97.17 % | lr 1.00e-02 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 2]  epoque  5/10 | loss train 0.0652 | loss val 0.0952 | acc val 97.27 % | lr 1.00e-02 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 4]  epoque  5/10 | loss train 0.0663 | loss val 0.0958 | acc val 97.17 % | lr 1.00e-02 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 0]  epoque  6/10 | loss train 0.0569 | loss val 0.0978 | acc val 97.20 % | lr 1.00e-02 | dt=2.6 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 3]  epoque  6/10 | loss train 0.0537 | loss val 0.0927 | acc val 97.32 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 1]  epoque  6/10 | loss train 0.0541 | loss val 0.0891 | acc val 97.55 % | lr 1.00e-02 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 2]  epoque  6/10 | loss train 0.0544 | loss val 0.0898 | acc val 97.33 % | lr 1.00e-02 | dt=3.0 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 4]  epoque  6/10 | loss train 0.0551 | loss val 0.0923 | acc val 97.45 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 0]  epoque  7/10 | loss train 0.0479 | loss val 0.0948 | acc val 97.23 % | lr 1.00e-02 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 3]  epoque  7/10 | loss train 0.0457 | loss val 0.0866 | acc val 97.40 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 1]  epoque  7/10 | loss train 0.0452 | loss val 0.0873 | acc val 97.55 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 2]  epoque  7/10 | loss train 0.0455 | loss val 0.0885 | acc val 97.28 % | lr 1.00e-02 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 4]  epoque  7/10 | loss train 0.0459 | loss val 0.0889 | acc val 97.45 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 0]  epoque  8/10 | loss train 0.0403 | loss val 0.0908 | acc val 97.42 % | lr 1.00e-02 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 3]  epoque  8/10 | loss train 0.0378 | loss val 0.0839 | acc val 97.58 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 1]  epoque  8/10 | loss train 0.0388 | loss val 0.0844 | acc val 97.47 % | lr 1.00e-02 | dt=3.0 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 2]  epoque  8/10 | loss train 0.0385 | loss val 0.0823 | acc val 97.57 % | lr 1.00e-02 | dt=3.0 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 4]  epoque  8/10 | loss train 0.0392 | loss val 0.0882 | acc val 97.32 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 0]  epoque  9/10 | loss train 0.0344 | loss val 0.0937 | acc val 97.35 % | lr 1.00e-02 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 3]  epoque  9/10 | loss train 0.0320 | loss val 0.0839 | acc val 97.47 % | lr 1.00e-02 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 1]  epoque  9/10 | loss train 0.0323 | loss val 0.0830 | acc val 97.57 % | lr 1.00e-02 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 4]  epoque  9/10 | loss train 0.0330 | loss val 0.0867 | acc val 97.48 % | lr 1.00e-02 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 2]  epoque  9/10 | loss train 0.0326 | loss val 0.0812 | acc val 97.65 % | lr 1.00e-02 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 0]  epoque 10/10 | loss train 0.0293 | loss val 0.0861 | acc val 97.55 % | lr 1.00e-02 | dt=2.5 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 3]  epoque 10/10 | loss train 0.0276 | loss val 0.0819 | acc val 97.65 % | lr 1.00e-02 | dt=2.5 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 4]  epoque 10/10 | loss train 0.0281 | loss val 0.0856 | acc val 97.52 % | lr 1.00e-02 | dt=2.1 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 1]  epoque 10/10 | loss train 0.0277 | loss val 0.0836 | acc val 97.78 % | lr 1.00e-02 | dt=2.3 s
[mlp 256 | Momentum 0.9 lr 0.01 | seed 2]  epoque 10/10 | loss train 0.0279 | loss val 0.0817 | acc val 97.55 % | lr 1.00e-02 | dt=2.2 s
-- fini : mlp 256 | Momentum 0.9 lr 0.01 en 0.5 min

== mlp 256 | Momentum 0.9 lr 0.01 + cos
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 0]  loss initiale : 2.8183  (log(10) = 2.3026)
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 2]  loss initiale : 3.4346  (log(10) = 2.3026)
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 1]  loss initiale : 2.5916  (log(10) = 2.3026)
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 3]  loss initiale : 2.6887  (log(10) = 2.3026)
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 4]  loss initiale : 3.1283  (log(10) = 2.3026)
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  1/10 | loss train 0.3271 | loss val 0.1951 | acc val 94.50 % | lr 9.76e-03 | dt=2.5 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  1/10 | loss train 0.3260 | loss val 0.1911 | acc val 94.55 % | lr 9.76e-03 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  1/10 | loss train 0.3202 | loss val 0.2047 | acc val 93.97 % | lr 9.76e-03 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  1/10 | loss train 0.3212 | loss val 0.2011 | acc val 94.32 % | lr 9.76e-03 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  1/10 | loss train 0.3211 | loss val 0.1910 | acc val 94.52 % | lr 9.76e-03 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  2/10 | loss train 0.1487 | loss val 0.1416 | acc val 95.77 % | lr 9.05e-03 | dt=2.5 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  2/10 | loss train 0.1445 | loss val 0.1373 | acc val 96.07 % | lr 9.05e-03 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  2/10 | loss train 0.1497 | loss val 0.1412 | acc val 96.07 % | lr 9.05e-03 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  2/10 | loss train 0.1508 | loss val 0.1540 | acc val 95.68 % | lr 9.05e-03 | dt=2.6 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  2/10 | loss train 0.1469 | loss val 0.1393 | acc val 95.95 % | lr 9.05e-03 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  3/10 | loss train 0.1082 | loss val 0.1190 | acc val 96.60 % | lr 7.94e-03 | dt=2.5 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  3/10 | loss train 0.1104 | loss val 0.1227 | acc val 96.52 % | lr 7.94e-03 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  3/10 | loss train 0.1059 | loss val 0.1173 | acc val 96.83 % | lr 7.94e-03 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  3/10 | loss train 0.1083 | loss val 0.1180 | acc val 96.65 % | lr 7.94e-03 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  3/10 | loss train 0.1068 | loss val 0.1230 | acc val 96.52 % | lr 7.94e-03 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  4/10 | loss train 0.0858 | loss val 0.1086 | acc val 96.83 % | lr 6.55e-03 | dt=2.5 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  4/10 | loss train 0.0851 | loss val 0.1060 | acc val 96.95 % | lr 6.55e-03 | dt=2.6 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  4/10 | loss train 0.0883 | loss val 0.1150 | acc val 96.72 % | lr 6.55e-03 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  4/10 | loss train 0.0841 | loss val 0.1052 | acc val 97.10 % | lr 6.55e-03 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  4/10 | loss train 0.0841 | loss val 0.1046 | acc val 97.02 % | lr 6.55e-03 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  5/10 | loss train 0.0714 | loss val 0.1006 | acc val 97.13 % | lr 5.00e-03 | dt=2.5 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  5/10 | loss train 0.0709 | loss val 0.0996 | acc val 97.12 % | lr 5.00e-03 | dt=2.6 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  5/10 | loss train 0.0737 | loss val 0.1061 | acc val 97.00 % | lr 5.00e-03 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  5/10 | loss train 0.0699 | loss val 0.0990 | acc val 97.22 % | lr 5.00e-03 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  5/10 | loss train 0.0696 | loss val 0.1002 | acc val 97.23 % | lr 5.00e-03 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  6/10 | loss train 0.0623 | loss val 0.0979 | acc val 97.28 % | lr 3.45e-03 | dt=2.6 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  6/10 | loss train 0.0615 | loss val 0.0953 | acc val 97.33 % | lr 3.45e-03 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  6/10 | loss train 0.0639 | loss val 0.1034 | acc val 97.02 % | lr 3.45e-03 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  6/10 | loss train 0.0611 | loss val 0.0959 | acc val 97.27 % | lr 3.45e-03 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  6/10 | loss train 0.0607 | loss val 0.0960 | acc val 97.27 % | lr 3.45e-03 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  7/10 | loss train 0.0559 | loss val 0.0954 | acc val 97.37 % | lr 2.06e-03 | dt=2.6 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  7/10 | loss train 0.0554 | loss val 0.0937 | acc val 97.27 % | lr 2.06e-03 | dt=2.6 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  7/10 | loss train 0.0578 | loss val 0.0996 | acc val 97.15 % | lr 2.06e-03 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  7/10 | loss train 0.0551 | loss val 0.0933 | acc val 97.27 % | lr 2.06e-03 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  7/10 | loss train 0.0546 | loss val 0.0932 | acc val 97.32 % | lr 2.06e-03 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  8/10 | loss train 0.0522 | loss val 0.0940 | acc val 97.37 % | lr 9.55e-04 | dt=2.6 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  8/10 | loss train 0.0515 | loss val 0.0915 | acc val 97.28 % | lr 9.55e-04 | dt=2.6 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  8/10 | loss train 0.0537 | loss val 0.0985 | acc val 97.18 % | lr 9.55e-04 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  8/10 | loss train 0.0513 | loss val 0.0915 | acc val 97.33 % | lr 9.55e-04 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  9/10 | loss train 0.0500 | loss val 0.0941 | acc val 97.37 % | lr 2.45e-04 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  8/10 | loss train 0.0508 | loss val 0.0925 | acc val 97.40 % | lr 9.55e-04 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  9/10 | loss train 0.0493 | loss val 0.0914 | acc val 97.33 % | lr 2.45e-04 | dt=2.6 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  9/10 | loss train 0.0514 | loss val 0.0982 | acc val 97.20 % | lr 2.45e-04 | dt=2.7 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  9/10 | loss train 0.0493 | loss val 0.0910 | acc val 97.30 % | lr 2.45e-04 | dt=2.8 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque 10/10 | loss train 0.0491 | loss val 0.0940 | acc val 97.37 % | lr 0.00e+00 | dt=2.6 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  9/10 | loss train 0.0487 | loss val 0.0922 | acc val 97.38 % | lr 2.45e-04 | dt=2.9 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque 10/10 | loss train 0.0484 | loss val 0.0916 | acc val 97.37 % | lr 0.00e+00 | dt=2.5 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque 10/10 | loss train 0.0505 | loss val 0.0982 | acc val 97.17 % | lr 0.00e+00 | dt=2.4 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque 10/10 | loss train 0.0483 | loss val 0.0909 | acc val 97.33 % | lr 0.00e+00 | dt=2.2 s
[mlp 256 | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque 10/10 | loss train 0.0478 | loss val 0.0920 | acc val 97.42 % | lr 0.00e+00 | dt=1.7 s
-- fini : mlp 256 | Momentum 0.9 lr 0.01 + cos en 0.5 min

== mlp 256 | AdamW lr 1e-3
[mlp 256 | AdamW lr 1e-3 | seed 0]  loss initiale : 2.8183  (log(10) = 2.3026)
[mlp 256 | AdamW lr 1e-3 | seed 3]  loss initiale : 2.6887  (log(10) = 2.3026)
[mlp 256 | AdamW lr 1e-3 | seed 1]  loss initiale : 2.5916  (log(10) = 2.3026)
[mlp 256 | AdamW lr 1e-3 | seed 2]  loss initiale : 3.4346  (log(10) = 2.3026)
[mlp 256 | AdamW lr 1e-3 | seed 4]  loss initiale : 3.1283  (log(10) = 2.3026)
[mlp 256 | AdamW lr 1e-3 | seed 2]  epoque  1/10 | loss train 0.2673 | loss val 0.1552 | acc val 95.45 % | lr 1.00e-03 | dt=4.0 s
[mlp 256 | AdamW lr 1e-3 | seed 3]  epoque  1/10 | loss train 0.2595 | loss val 0.1491 | acc val 95.47 % | lr 1.00e-03 | dt=4.0 s
[mlp 256 | AdamW lr 1e-3 | seed 0]  epoque  1/10 | loss train 0.2592 | loss val 0.1561 | acc val 95.32 % | lr 1.00e-03 | dt=4.0 s
[mlp 256 | AdamW lr 1e-3 | seed 1]  epoque  1/10 | loss train 0.2556 | loss val 0.1462 | acc val 95.73 % | lr 1.00e-03 | dt=4.3 s
[mlp 256 | AdamW lr 1e-3 | seed 4]  epoque  1/10 | loss train 0.2726 | loss val 0.1488 | acc val 95.53 % | lr 1.00e-03 | dt=4.6 s
[mlp 256 | AdamW lr 1e-3 | seed 2]  epoque  2/10 | loss train 0.1076 | loss val 0.1083 | acc val 96.88 % | lr 1.00e-03 | dt=3.9 s
[mlp 256 | AdamW lr 1e-3 | seed 3]  epoque  2/10 | loss train 0.1048 | loss val 0.1072 | acc val 96.87 % | lr 1.00e-03 | dt=4.0 s
[mlp 256 | AdamW lr 1e-3 | seed 0]  epoque  2/10 | loss train 0.1064 | loss val 0.1061 | acc val 96.80 % | lr 1.00e-03 | dt=4.1 s
[mlp 256 | AdamW lr 1e-3 | seed 1]  epoque  2/10 | loss train 0.1048 | loss val 0.1088 | acc val 96.77 % | lr 1.00e-03 | dt=4.5 s
[mlp 256 | AdamW lr 1e-3 | seed 4]  epoque  2/10 | loss train 0.1079 | loss val 0.1039 | acc val 96.98 % | lr 1.00e-03 | dt=4.7 s
[mlp 256 | AdamW lr 1e-3 | seed 2]  epoque  3/10 | loss train 0.0692 | loss val 0.0986 | acc val 96.87 % | lr 1.00e-03 | dt=3.9 s
[mlp 256 | AdamW lr 1e-3 | seed 0]  epoque  3/10 | loss train 0.0701 | loss val 0.0898 | acc val 97.48 % | lr 1.00e-03 | dt=3.8 s
[mlp 256 | AdamW lr 1e-3 | seed 3]  epoque  3/10 | loss train 0.0694 | loss val 0.1002 | acc val 97.13 % | lr 1.00e-03 | dt=4.1 s
[mlp 256 | AdamW lr 1e-3 | seed 1]  epoque  3/10 | loss train 0.0703 | loss val 0.0927 | acc val 97.18 % | lr 1.00e-03 | dt=4.4 s
[mlp 256 | AdamW lr 1e-3 | seed 4]  epoque  3/10 | loss train 0.0712 | loss val 0.0896 | acc val 97.33 % | lr 1.00e-03 | dt=4.6 s
[mlp 256 | AdamW lr 1e-3 | seed 2]  epoque  4/10 | loss train 0.0511 | loss val 0.0850 | acc val 97.62 % | lr 1.00e-03 | dt=4.0 s
[mlp 256 | AdamW lr 1e-3 | seed 0]  epoque  4/10 | loss train 0.0515 | loss val 0.0907 | acc val 97.32 % | lr 1.00e-03 | dt=4.0 s
[mlp 256 | AdamW lr 1e-3 | seed 3]  epoque  4/10 | loss train 0.0483 | loss val 0.0919 | acc val 97.38 % | lr 1.00e-03 | dt=4.0 s
[mlp 256 | AdamW lr 1e-3 | seed 1]  epoque  4/10 | loss train 0.0479 | loss val 0.0828 | acc val 97.43 % | lr 1.00e-03 | dt=4.4 s
[mlp 256 | AdamW lr 1e-3 | seed 4]  epoque  4/10 | loss train 0.0509 | loss val 0.0929 | acc val 97.37 % | lr 1.00e-03 | dt=4.7 s
[mlp 256 | AdamW lr 1e-3 | seed 2]  epoque  5/10 | loss train 0.0373 | loss val 0.0925 | acc val 97.23 % | lr 1.00e-03 | dt=3.9 s
[mlp 256 | AdamW lr 1e-3 | seed 0]  epoque  5/10 | loss train 0.0374 | loss val 0.0871 | acc val 97.52 % | lr 1.00e-03 | dt=3.9 s
[mlp 256 | AdamW lr 1e-3 | seed 3]  epoque  5/10 | loss train 0.0364 | loss val 0.0831 | acc val 97.72 % | lr 1.00e-03 | dt=4.0 s
[mlp 256 | AdamW lr 1e-3 | seed 1]  epoque  5/10 | loss train 0.0364 | loss val 0.0756 | acc val 97.75 % | lr 1.00e-03 | dt=4.4 s
[mlp 256 | AdamW lr 1e-3 | seed 4]  epoque  5/10 | loss train 0.0386 | loss val 0.0844 | acc val 97.73 % | lr 1.00e-03 | dt=4.5 s
[mlp 256 | AdamW lr 1e-3 | seed 2]  epoque  6/10 | loss train 0.0300 | loss val 0.0765 | acc val 97.68 % | lr 1.00e-03 | dt=4.0 s
[mlp 256 | AdamW lr 1e-3 | seed 0]  epoque  6/10 | loss train 0.0297 | loss val 0.0794 | acc val 97.67 % | lr 1.00e-03 | dt=3.9 s
[mlp 256 | AdamW lr 1e-3 | seed 3]  epoque  6/10 | loss train 0.0273 | loss val 0.0838 | acc val 97.55 % | lr 1.00e-03 | dt=4.0 s
[mlp 256 | AdamW lr 1e-3 | seed 1]  epoque  6/10 | loss train 0.0282 | loss val 0.0825 | acc val 97.35 % | lr 1.00e-03 | dt=4.3 s
[mlp 256 | AdamW lr 1e-3 | seed 4]  epoque  6/10 | loss train 0.0291 | loss val 0.0846 | acc val 97.68 % | lr 1.00e-03 | dt=4.3 s
[mlp 256 | AdamW lr 1e-3 | seed 2]  epoque  7/10 | loss train 0.0222 | loss val 0.0829 | acc val 97.70 % | lr 1.00e-03 | dt=3.8 s
[mlp 256 | AdamW lr 1e-3 | seed 0]  epoque  7/10 | loss train 0.0231 | loss val 0.0938 | acc val 97.43 % | lr 1.00e-03 | dt=3.8 s
[mlp 256 | AdamW lr 1e-3 | seed 3]  epoque  7/10 | loss train 0.0227 | loss val 0.0930 | acc val 97.60 % | lr 1.00e-03 | dt=3.9 s
[mlp 256 | AdamW lr 1e-3 | seed 1]  epoque  7/10 | loss train 0.0209 | loss val 0.0839 | acc val 97.65 % | lr 1.00e-03 | dt=4.2 s
[mlp 256 | AdamW lr 1e-3 | seed 2]  epoque  8/10 | loss train 0.0196 | loss val 0.0842 | acc val 97.83 % | lr 1.00e-03 | dt=3.9 s
[mlp 256 | AdamW lr 1e-3 | seed 0]  epoque  8/10 | loss train 0.0177 | loss val 0.0948 | acc val 97.47 % | lr 1.00e-03 | dt=3.9 s
[mlp 256 | AdamW lr 1e-3 | seed 4]  epoque  7/10 | loss train 0.0222 | loss val 0.0899 | acc val 97.68 % | lr 1.00e-03 | dt=4.4 s
[mlp 256 | AdamW lr 1e-3 | seed 3]  epoque  8/10 | loss train 0.0176 | loss val 0.0941 | acc val 97.57 % | lr 1.00e-03 | dt=3.9 s
[mlp 256 | AdamW lr 1e-3 | seed 1]  epoque  8/10 | loss train 0.0173 | loss val 0.0773 | acc val 98.08 % | lr 1.00e-03 | dt=4.1 s
[mlp 256 | AdamW lr 1e-3 | seed 2]  epoque  9/10 | loss train 0.0152 | loss val 0.0861 | acc val 97.77 % | lr 1.00e-03 | dt=3.9 s
[mlp 256 | AdamW lr 1e-3 | seed 0]  epoque  9/10 | loss train 0.0151 | loss val 0.0895 | acc val 97.62 % | lr 1.00e-03 | dt=3.8 s
[mlp 256 | AdamW lr 1e-3 | seed 3]  epoque  9/10 | loss train 0.0142 | loss val 0.0970 | acc val 97.53 % | lr 1.00e-03 | dt=4.0 s
[mlp 256 | AdamW lr 1e-3 | seed 4]  epoque  8/10 | loss train 0.0183 | loss val 0.0822 | acc val 97.87 % | lr 1.00e-03 | dt=4.4 s
[mlp 256 | AdamW lr 1e-3 | seed 1]  epoque  9/10 | loss train 0.0140 | loss val 0.0886 | acc val 97.62 % | lr 1.00e-03 | dt=4.2 s
[mlp 256 | AdamW lr 1e-3 | seed 0]  epoque 10/10 | loss train 0.0118 | loss val 0.0872 | acc val 97.73 % | lr 1.00e-03 | dt=3.9 s
[mlp 256 | AdamW lr 1e-3 | seed 2]  epoque 10/10 | loss train 0.0105 | loss val 0.0968 | acc val 97.60 % | lr 1.00e-03 | dt=3.9 s
[mlp 256 | AdamW lr 1e-3 | seed 3]  epoque 10/10 | loss train 0.0119 | loss val 0.0956 | acc val 97.67 % | lr 1.00e-03 | dt=3.6 s
[mlp 256 | AdamW lr 1e-3 | seed 4]  epoque  9/10 | loss train 0.0142 | loss val 0.0922 | acc val 97.73 % | lr 1.00e-03 | dt=3.8 s
[mlp 256 | AdamW lr 1e-3 | seed 1]  epoque 10/10 | loss train 0.0121 | loss val 0.0996 | acc val 97.65 % | lr 1.00e-03 | dt=2.3 s
[mlp 256 | AdamW lr 1e-3 | seed 4]  epoque 10/10 | loss train 0.0157 | loss val 0.0999 | acc val 97.63 % | lr 1.00e-03 | dt=1.9 s
-- fini : mlp 256 | AdamW lr 1e-3 en 0.7 min

== mlp 256 | AdamW lr 1e-3 + WSD
[mlp 256 | AdamW lr 1e-3 + WSD | seed 1]  loss initiale : 2.5916  (log(10) = 2.3026)
[mlp 256 | AdamW lr 1e-3 + WSD | seed 2]  loss initiale : 3.4346  (log(10) = 2.3026)
[mlp 256 | AdamW lr 1e-3 + WSD | seed 3]  loss initiale : 2.6887  (log(10) = 2.3026)
[mlp 256 | AdamW lr 1e-3 + WSD | seed 0]  loss initiale : 2.8183  (log(10) = 2.3026)
[mlp 256 | AdamW lr 1e-3 + WSD | seed 4]  loss initiale : 3.1283  (log(10) = 2.3026)
[mlp 256 | AdamW lr 1e-3 + WSD | seed 1]  epoque  1/10 | loss train 0.4075 | loss val 0.1715 | acc val 95.20 % | lr 1.00e-03 | dt=3.7 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 2]  epoque  1/10 | loss train 0.4478 | loss val 0.1803 | acc val 94.83 % | lr 1.00e-03 | dt=4.0 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 0]  epoque  1/10 | loss train 0.4225 | loss val 0.1851 | acc val 94.53 % | lr 1.00e-03 | dt=4.1 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 4]  epoque  1/10 | loss train 0.4490 | loss val 0.1783 | acc val 94.78 % | lr 1.00e-03 | dt=4.2 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 3]  epoque  1/10 | loss train 0.4215 | loss val 0.1758 | acc val 94.93 % | lr 1.00e-03 | dt=4.7 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 1]  epoque  2/10 | loss train 0.1223 | loss val 0.1174 | acc val 96.55 % | lr 1.00e-03 | dt=3.8 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 2]  epoque  2/10 | loss train 0.1287 | loss val 0.1207 | acc val 96.37 % | lr 1.00e-03 | dt=4.2 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 0]  epoque  2/10 | loss train 0.1266 | loss val 0.1184 | acc val 96.45 % | lr 1.00e-03 | dt=4.1 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 4]  epoque  2/10 | loss train 0.1282 | loss val 0.1152 | acc val 96.68 % | lr 1.00e-03 | dt=4.5 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 3]  epoque  2/10 | loss train 0.1239 | loss val 0.1136 | acc val 96.57 % | lr 1.00e-03 | dt=4.4 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 1]  epoque  3/10 | loss train 0.0809 | loss val 0.0977 | acc val 97.08 % | lr 1.00e-03 | dt=3.8 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 0]  epoque  3/10 | loss train 0.0812 | loss val 0.0997 | acc val 97.12 % | lr 1.00e-03 | dt=4.2 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 2]  epoque  3/10 | loss train 0.0816 | loss val 0.1072 | acc val 96.92 % | lr 1.00e-03 | dt=4.3 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 4]  epoque  3/10 | loss train 0.0825 | loss val 0.0975 | acc val 97.27 % | lr 1.00e-03 | dt=4.7 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 3]  epoque  3/10 | loss train 0.0801 | loss val 0.1050 | acc val 97.05 % | lr 1.00e-03 | dt=4.5 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 1]  epoque  4/10 | loss train 0.0559 | loss val 0.0886 | acc val 97.33 % | lr 1.00e-03 | dt=3.7 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 0]  epoque  4/10 | loss train 0.0593 | loss val 0.0960 | acc val 97.20 % | lr 1.00e-03 | dt=4.3 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 2]  epoque  4/10 | loss train 0.0599 | loss val 0.0896 | acc val 97.57 % | lr 1.00e-03 | dt=4.4 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 4]  epoque  4/10 | loss train 0.0597 | loss val 0.0930 | acc val 97.43 % | lr 1.00e-03 | dt=4.7 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 3]  epoque  4/10 | loss train 0.0567 | loss val 0.0984 | acc val 97.22 % | lr 1.00e-03 | dt=4.5 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 1]  epoque  5/10 | loss train 0.0417 | loss val 0.0795 | acc val 97.60 % | lr 1.00e-03 | dt=3.8 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 0]  epoque  5/10 | loss train 0.0434 | loss val 0.0868 | acc val 97.40 % | lr 1.00e-03 | dt=4.2 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 2]  epoque  5/10 | loss train 0.0440 | loss val 0.0979 | acc val 97.22 % | lr 1.00e-03 | dt=4.3 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 3]  epoque  5/10 | loss train 0.0424 | loss val 0.0834 | acc val 97.58 % | lr 1.00e-03 | dt=4.5 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 4]  epoque  5/10 | loss train 0.0441 | loss val 0.0890 | acc val 97.40 % | lr 1.00e-03 | dt=4.6 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 1]  epoque  6/10 | loss train 0.0328 | loss val 0.0826 | acc val 97.48 % | lr 1.00e-03 | dt=3.8 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 0]  epoque  6/10 | loss train 0.0350 | loss val 0.0837 | acc val 97.72 % | lr 1.00e-03 | dt=4.2 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 2]  epoque  6/10 | loss train 0.0342 | loss val 0.0820 | acc val 97.72 % | lr 1.00e-03 | dt=4.2 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 1]  epoque  7/10 | loss train 0.0252 | loss val 0.0888 | acc val 97.38 % | lr 1.00e-03 | dt=3.8 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 3]  epoque  6/10 | loss train 0.0321 | loss val 0.0939 | acc val 97.42 % | lr 1.00e-03 | dt=4.4 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 4]  epoque  6/10 | loss train 0.0353 | loss val 0.0886 | acc val 97.72 % | lr 1.00e-03 | dt=4.5 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 0]  epoque  7/10 | loss train 0.0262 | loss val 0.1002 | acc val 97.05 % | lr 1.00e-03 | dt=4.2 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 2]  epoque  7/10 | loss train 0.0257 | loss val 0.0819 | acc val 97.67 % | lr 1.00e-03 | dt=4.1 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 1]  epoque  8/10 | loss train 0.0211 | loss val 0.0793 | acc val 97.83 % | lr 1.00e-03 | dt=3.7 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 3]  epoque  7/10 | loss train 0.0284 | loss val 0.0884 | acc val 97.55 % | lr 1.00e-03 | dt=4.4 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 4]  epoque  7/10 | loss train 0.0255 | loss val 0.0931 | acc val 97.43 % | lr 1.00e-03 | dt=4.6 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 0]  epoque  8/10 | loss train 0.0209 | loss val 0.0962 | acc val 97.50 % | lr 1.00e-03 | dt=4.1 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 2]  epoque  8/10 | loss train 0.0203 | loss val 0.0774 | acc val 97.95 % | lr 1.00e-03 | dt=4.2 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 1]  epoque  9/10 | loss train 0.0092 | loss val 0.0725 | acc val 97.88 % | lr 2.93e-04 | dt=3.8 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 3]  epoque  8/10 | loss train 0.0218 | loss val 0.0913 | acc val 97.48 % | lr 1.00e-03 | dt=4.4 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 4]  epoque  8/10 | loss train 0.0213 | loss val 0.0946 | acc val 97.60 % | lr 1.00e-03 | dt=4.5 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 0]  epoque  9/10 | loss train 0.0100 | loss val 0.0771 | acc val 97.85 % | lr 2.93e-04 | dt=4.1 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 1]  epoque 10/10 | loss train 0.0042 | loss val 0.0706 | acc val 98.02 % | lr 0.00e+00 | dt=3.8 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 2]  epoque  9/10 | loss train 0.0099 | loss val 0.0722 | acc val 98.13 % | lr 2.93e-04 | dt=4.2 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 3]  epoque  9/10 | loss train 0.0102 | loss val 0.0787 | acc val 97.95 % | lr 2.93e-04 | dt=3.8 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 4]  epoque  9/10 | loss train 0.0103 | loss val 0.0761 | acc val 98.12 % | lr 2.93e-04 | dt=3.8 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 0]  epoque 10/10 | loss train 0.0049 | loss val 0.0765 | acc val 97.92 % | lr 0.00e+00 | dt=3.2 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 2]  epoque 10/10 | loss train 0.0044 | loss val 0.0717 | acc val 98.20 % | lr 0.00e+00 | dt=3.1 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 3]  epoque 10/10 | loss train 0.0045 | loss val 0.0760 | acc val 98.07 % | lr 0.00e+00 | dt=2.5 s
[mlp 256 | AdamW lr 1e-3 + WSD | seed 4]  epoque 10/10 | loss train 0.0049 | loss val 0.0760 | acc val 98.17 % | lr 0.00e+00 | dt=2.3 s
-- fini : mlp 256 | AdamW lr 1e-3 + WSD en 0.7 min

== mlp 256 | AdEMAMix lr 2e-4 + cos
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 2]  loss initiale : 3.4346  (log(10) = 2.3026)
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 1]  loss initiale : 2.5916  (log(10) = 2.3026)
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 4]  loss initiale : 3.1283  (log(10) = 2.3026)
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 0]  loss initiale : 2.8183  (log(10) = 2.3026)
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 3]  loss initiale : 2.6887  (log(10) = 2.3026)
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  1/10 | loss train 0.7344 | loss val 0.2663 | acc val 92.38 % | lr 1.99e-04 | dt=9.0 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  1/10 | loss train 0.7927 | loss val 0.2774 | acc val 91.68 % | lr 1.99e-04 | dt=9.1 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  1/10 | loss train 0.7035 | loss val 0.2646 | acc val 92.18 % | lr 1.99e-04 | dt=9.3 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  1/10 | loss train 0.7231 | loss val 0.2668 | acc val 92.30 % | lr 1.99e-04 | dt=9.3 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  1/10 | loss train 0.7841 | loss val 0.2735 | acc val 92.12 % | lr 1.99e-04 | dt=9.4 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  2/10 | loss train 0.1953 | loss val 0.1763 | acc val 94.92 % | lr 1.88e-04 | dt=9.7 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  2/10 | loss train 0.2016 | loss val 0.1755 | acc val 95.12 % | lr 1.88e-04 | dt=9.7 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  2/10 | loss train 0.1936 | loss val 0.1649 | acc val 95.38 % | lr 1.88e-04 | dt=10.0 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  2/10 | loss train 0.1986 | loss val 0.1703 | acc val 95.10 % | lr 1.88e-04 | dt=10.1 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  2/10 | loss train 0.2015 | loss val 0.1736 | acc val 94.87 % | lr 1.88e-04 | dt=10.0 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  3/10 | loss train 0.1260 | loss val 0.1265 | acc val 96.40 % | lr 1.68e-04 | dt=10.0 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  3/10 | loss train 0.1300 | loss val 0.1293 | acc val 96.32 % | lr 1.68e-04 | dt=10.1 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  3/10 | loss train 0.1211 | loss val 0.1184 | acc val 96.67 % | lr 1.68e-04 | dt=10.3 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  3/10 | loss train 0.1247 | loss val 0.1233 | acc val 96.42 % | lr 1.68e-04 | dt=10.4 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  3/10 | loss train 0.1293 | loss val 0.1267 | acc val 96.38 % | lr 1.68e-04 | dt=10.4 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  4/10 | loss train 0.0859 | loss val 0.1056 | acc val 96.97 % | lr 1.40e-04 | dt=9.6 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  4/10 | loss train 0.0884 | loss val 0.1062 | acc val 97.05 % | lr 1.40e-04 | dt=9.5 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  4/10 | loss train 0.0799 | loss val 0.0965 | acc val 97.18 % | lr 1.40e-04 | dt=9.9 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  4/10 | loss train 0.0827 | loss val 0.0989 | acc val 97.27 % | lr 1.40e-04 | dt=9.7 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  4/10 | loss train 0.0879 | loss val 0.1037 | acc val 97.10 % | lr 1.40e-04 | dt=9.6 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  5/10 | loss train 0.0599 | loss val 0.0943 | acc val 97.28 % | lr 1.08e-04 | dt=8.7 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  5/10 | loss train 0.0615 | loss val 0.0928 | acc val 97.42 % | lr 1.08e-04 | dt=8.4 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  5/10 | loss train 0.0612 | loss val 0.0893 | acc val 97.53 % | lr 1.08e-04 | dt=8.5 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  5/10 | loss train 0.0550 | loss val 0.0874 | acc val 97.42 % | lr 1.08e-04 | dt=8.7 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  5/10 | loss train 0.0570 | loss val 0.0903 | acc val 97.33 % | lr 1.08e-04 | dt=8.7 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  6/10 | loss train 0.0429 | loss val 0.0893 | acc val 97.42 % | lr 7.55e-05 | dt=8.4 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  6/10 | loss train 0.0440 | loss val 0.0872 | acc val 97.50 % | lr 7.55e-05 | dt=8.4 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  6/10 | loss train 0.0438 | loss val 0.0850 | acc val 97.50 % | lr 7.55e-05 | dt=8.4 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  6/10 | loss train 0.0406 | loss val 0.0831 | acc val 97.63 % | lr 7.55e-05 | dt=8.5 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  6/10 | loss train 0.0390 | loss val 0.0804 | acc val 97.65 % | lr 7.55e-05 | dt=8.6 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  7/10 | loss train 0.0331 | loss val 0.0850 | acc val 97.45 % | lr 4.53e-05 | dt=8.7 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  7/10 | loss train 0.0322 | loss val 0.0849 | acc val 97.45 % | lr 4.53e-05 | dt=8.7 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  7/10 | loss train 0.0330 | loss val 0.0823 | acc val 97.73 % | lr 4.53e-05 | dt=8.7 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  7/10 | loss train 0.0301 | loss val 0.0807 | acc val 97.65 % | lr 4.53e-05 | dt=8.8 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  7/10 | loss train 0.0291 | loss val 0.0789 | acc val 97.68 % | lr 4.53e-05 | dt=9.0 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  8/10 | loss train 0.0262 | loss val 0.0820 | acc val 97.58 % | lr 2.11e-05 | dt=8.4 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  8/10 | loss train 0.0257 | loss val 0.0836 | acc val 97.55 % | lr 2.11e-05 | dt=8.5 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  8/10 | loss train 0.0264 | loss val 0.0810 | acc val 97.67 % | lr 2.11e-05 | dt=8.4 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  8/10 | loss train 0.0240 | loss val 0.0800 | acc val 97.63 % | lr 2.11e-05 | dt=8.5 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  8/10 | loss train 0.0228 | loss val 0.0769 | acc val 97.67 % | lr 2.11e-05 | dt=8.6 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  9/10 | loss train 0.0227 | loss val 0.0811 | acc val 97.60 % | lr 5.42e-06 | dt=8.4 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  9/10 | loss train 0.0222 | loss val 0.0835 | acc val 97.67 % | lr 5.42e-06 | dt=8.5 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  9/10 | loss train 0.0229 | loss val 0.0812 | acc val 97.63 % | lr 5.42e-06 | dt=8.5 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  9/10 | loss train 0.0208 | loss val 0.0796 | acc val 97.72 % | lr 5.42e-06 | dt=8.6 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  9/10 | loss train 0.0196 | loss val 0.0767 | acc val 97.75 % | lr 5.42e-06 | dt=8.7 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 2]  epoque 10/10 | loss train 0.0213 | loss val 0.0811 | acc val 97.58 % | lr 0.00e+00 | dt=8.5 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 0]  epoque 10/10 | loss train 0.0208 | loss val 0.0836 | acc val 97.65 % | lr 0.00e+00 | dt=8.5 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 4]  epoque 10/10 | loss train 0.0214 | loss val 0.0811 | acc val 97.63 % | lr 0.00e+00 | dt=8.1 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 3]  epoque 10/10 | loss train 0.0194 | loss val 0.0792 | acc val 97.82 % | lr 0.00e+00 | dt=7.8 s
[mlp 256 | AdEMAMix lr 2e-4 + cos | seed 1]  epoque 10/10 | loss train 0.0184 | loss val 0.0768 | acc val 97.77 % | lr 0.00e+00 | dt=7.5 s
-- fini : mlp 256 | AdEMAMix lr 2e-4 + cos en 1.5 min

== CNN | SGD lr 0.1
[CNN | SGD lr 0.1 | seed 3]  loss initiale : 4.5303  (log(10) = 2.3026)
[CNN | SGD lr 0.1 | seed 1]  loss initiale : 3.2357  (log(10) = 2.3026)
[CNN | SGD lr 0.1 | seed 4]  loss initiale : 3.0138  (log(10) = 2.3026)
[CNN | SGD lr 0.1 | seed 0]  loss initiale : 4.4232  (log(10) = 2.3026)
[CNN | SGD lr 0.1 | seed 2]  loss initiale : 3.1063  (log(10) = 2.3026)
[CNN | SGD lr 0.1 | seed 4]  epoque  1/10 | loss train 0.2858 | loss val 0.1045 | acc val 96.80 % | lr 1.00e-01 | dt=60.4 s
[CNN | SGD lr 0.1 | seed 2]  epoque  1/10 | loss train 0.2070 | loss val 0.1011 | acc val 96.63 % | lr 1.00e-01 | dt=61.1 s
[CNN | SGD lr 0.1 | seed 1]  epoque  1/10 | loss train 0.2429 | loss val 0.0995 | acc val 97.05 % | lr 1.00e-01 | dt=61.4 s
[CNN | SGD lr 0.1 | seed 3]  epoque  1/10 | loss train 0.4546 | loss val 0.1798 | acc val 94.08 % | lr 1.00e-01 | dt=61.5 s
[CNN | SGD lr 0.1 | seed 0]  epoque  1/10 | loss train 0.3145 | loss val 0.1908 | acc val 93.85 % | lr 1.00e-01 | dt=61.9 s
[CNN | SGD lr 0.1 | seed 4]  epoque  2/10 | loss train 0.0890 | loss val 0.0810 | acc val 97.38 % | lr 1.00e-01 | dt=61.1 s
[CNN | SGD lr 0.1 | seed 3]  epoque  2/10 | loss train 0.1386 | loss val 0.1391 | acc val 95.33 % | lr 1.00e-01 | dt=61.2 s
[CNN | SGD lr 0.1 | seed 1]  epoque  2/10 | loss train 0.0841 | loss val 0.0833 | acc val 97.52 % | lr 1.00e-01 | dt=61.3 s
[CNN | SGD lr 0.1 | seed 2]  epoque  2/10 | loss train 0.0741 | loss val 0.0862 | acc val 96.95 % | lr 1.00e-01 | dt=62.0 s
[CNN | SGD lr 0.1 | seed 0]  epoque  2/10 | loss train 0.1057 | loss val 0.0968 | acc val 97.18 % | lr 1.00e-01 | dt=61.8 s
[CNN | SGD lr 0.1 | seed 4]  epoque  3/10 | loss train 0.0697 | loss val 0.0852 | acc val 97.30 % | lr 1.00e-01 | dt=72.1 s
[CNN | SGD lr 0.1 | seed 2]  epoque  3/10 | loss train 0.0587 | loss val 0.0716 | acc val 97.67 % | lr 1.00e-01 | dt=70.8 s
[CNN | SGD lr 0.1 | seed 3]  epoque  3/10 | loss train 0.1023 | loss val 0.1032 | acc val 96.80 % | lr 1.00e-01 | dt=71.8 s
[CNN | SGD lr 0.1 | seed 0]  epoque  3/10 | loss train 0.0862 | loss val 0.0946 | acc val 97.20 % | lr 1.00e-01 | dt=70.9 s
[CNN | SGD lr 0.1 | seed 1]  epoque  3/10 | loss train 0.0663 | loss val 0.0806 | acc val 97.50 % | lr 1.00e-01 | dt=72.4 s
[CNN | SGD lr 0.1 | seed 4]  epoque  4/10 | loss train 0.0605 | loss val 0.0675 | acc val 97.78 % | lr 1.00e-01 | dt=62.8 s
[CNN | SGD lr 0.1 | seed 3]  epoque  4/10 | loss train 0.0852 | loss val 0.0922 | acc val 97.12 % | lr 1.00e-01 | dt=61.7 s
[CNN | SGD lr 0.1 | seed 0]  epoque  4/10 | loss train 0.0736 | loss val 0.0821 | acc val 97.40 % | lr 1.00e-01 | dt=62.1 s
[CNN | SGD lr 0.1 | seed 2]  epoque  4/10 | loss train 0.0502 | loss val 0.0634 | acc val 97.90 % | lr 1.00e-01 | dt=62.9 s
[CNN | SGD lr 0.1 | seed 1]  epoque  4/10 | loss train 0.0543 | loss val 0.0612 | acc val 98.17 % | lr 1.00e-01 | dt=62.9 s
[CNN | SGD lr 0.1 | seed 4]  epoque  5/10 | loss train 0.0546 | loss val 0.0672 | acc val 97.77 % | lr 1.00e-01 | dt=63.3 s
[CNN | SGD lr 0.1 | seed 3]  epoque  5/10 | loss train 0.0763 | loss val 0.0870 | acc val 97.40 % | lr 1.00e-01 | dt=63.0 s
[CNN | SGD lr 0.1 | seed 0]  epoque  5/10 | loss train 0.0658 | loss val 0.0755 | acc val 97.58 % | lr 1.00e-01 | dt=62.9 s
[CNN | SGD lr 0.1 | seed 2]  epoque  5/10 | loss train 0.0445 | loss val 0.0664 | acc val 97.87 % | lr 1.00e-01 | dt=63.1 s
[CNN | SGD lr 0.1 | seed 1]  epoque  5/10 | loss train 0.0486 | loss val 0.0653 | acc val 97.98 % | lr 1.00e-01 | dt=63.2 s
[CNN | SGD lr 0.1 | seed 4]  epoque  6/10 | loss train 0.0500 | loss val 0.0726 | acc val 97.67 % | lr 1.00e-01 | dt=63.7 s
[CNN | SGD lr 0.1 | seed 3]  epoque  6/10 | loss train 0.0686 | loss val 0.0853 | acc val 97.30 % | lr 1.00e-01 | dt=62.9 s
[CNN | SGD lr 0.1 | seed 2]  epoque  6/10 | loss train 0.0400 | loss val 0.0629 | acc val 98.18 % | lr 1.00e-01 | dt=62.8 s
[CNN | SGD lr 0.1 | seed 0]  epoque  6/10 | loss train 0.0606 | loss val 0.0708 | acc val 97.92 % | lr 1.00e-01 | dt=63.4 s
[CNN | SGD lr 0.1 | seed 1]  epoque  6/10 | loss train 0.0428 | loss val 0.0584 | acc val 98.37 % | lr 1.00e-01 | dt=64.9 s
[CNN | SGD lr 0.1 | seed 4]  epoque  7/10 | loss train 0.0462 | loss val 0.0628 | acc val 98.02 % | lr 1.00e-01 | dt=63.8 s
[CNN | SGD lr 0.1 | seed 3]  epoque  7/10 | loss train 0.0642 | loss val 0.0730 | acc val 97.78 % | lr 1.00e-01 | dt=63.9 s
[CNN | SGD lr 0.1 | seed 2]  epoque  7/10 | loss train 0.0364 | loss val 0.0592 | acc val 98.13 % | lr 1.00e-01 | dt=62.4 s
[CNN | SGD lr 0.1 | seed 0]  epoque  7/10 | loss train 0.0564 | loss val 0.0676 | acc val 97.97 % | lr 1.00e-01 | dt=63.7 s
[CNN | SGD lr 0.1 | seed 1]  epoque  7/10 | loss train 0.0390 | loss val 0.0568 | acc val 98.23 % | lr 1.00e-01 | dt=64.7 s
[CNN | SGD lr 0.1 | seed 4]  epoque  8/10 | loss train 0.0434 | loss val 0.0683 | acc val 97.90 % | lr 1.00e-01 | dt=63.0 s
[CNN | SGD lr 0.1 | seed 2]  epoque  8/10 | loss train 0.0332 | loss val 0.0593 | acc val 98.18 % | lr 1.00e-01 | dt=61.5 s
[CNN | SGD lr 0.1 | seed 3]  epoque  8/10 | loss train 0.0605 | loss val 0.0835 | acc val 97.38 % | lr 1.00e-01 | dt=63.1 s
[CNN | SGD lr 0.1 | seed 0]  epoque  8/10 | loss train 0.0532 | loss val 0.0730 | acc val 97.80 % | lr 1.00e-01 | dt=63.5 s
[CNN | SGD lr 0.1 | seed 1]  epoque  8/10 | loss train 0.0355 | loss val 0.0589 | acc val 98.35 % | lr 1.00e-01 | dt=63.8 s
[CNN | SGD lr 0.1 | seed 4]  epoque  9/10 | loss train 0.0412 | loss val 0.0601 | acc val 98.03 % | lr 1.00e-01 | dt=62.6 s
[CNN | SGD lr 0.1 | seed 2]  epoque  9/10 | loss train 0.0307 | loss val 0.0557 | acc val 98.37 % | lr 1.00e-01 | dt=63.1 s
[CNN | SGD lr 0.1 | seed 3]  epoque  9/10 | loss train 0.0566 | loss val 0.0674 | acc val 97.83 % | lr 1.00e-01 | dt=62.8 s
[CNN | SGD lr 0.1 | seed 0]  epoque  9/10 | loss train 0.0501 | loss val 0.0677 | acc val 97.92 % | lr 1.00e-01 | dt=63.0 s
[CNN | SGD lr 0.1 | seed 1]  epoque  9/10 | loss train 0.0324 | loss val 0.0569 | acc val 98.27 % | lr 1.00e-01 | dt=63.2 s
[CNN | SGD lr 0.1 | seed 4]  epoque 10/10 | loss train 0.0392 | loss val 0.0620 | acc val 98.20 % | lr 1.00e-01 | dt=61.6 s
[CNN | SGD lr 0.1 | seed 2]  epoque 10/10 | loss train 0.0287 | loss val 0.0558 | acc val 98.30 % | lr 1.00e-01 | dt=61.9 s
[CNN | SGD lr 0.1 | seed 3]  epoque 10/10 | loss train 0.0543 | loss val 0.0731 | acc val 97.82 % | lr 1.00e-01 | dt=62.1 s
[CNN | SGD lr 0.1 | seed 0]  epoque 10/10 | loss train 0.0473 | loss val 0.0689 | acc val 97.93 % | lr 1.00e-01 | dt=61.8 s
[CNN | SGD lr 0.1 | seed 1]  epoque 10/10 | loss train 0.0301 | loss val 0.0776 | acc val 98.02 % | lr 1.00e-01 | dt=60.4 s
-- fini : CNN | SGD lr 0.1 en 11.1 min

== CNN | SGD lr 0.1 + cos
[CNN | SGD lr 0.1 + cos | seed 0]  loss initiale : 4.4232  (log(10) = 2.3026)
[CNN | SGD lr 0.1 + cos | seed 3]  loss initiale : 4.5303  (log(10) = 2.3026)
[CNN | SGD lr 0.1 + cos | seed 1]  loss initiale : 3.2357  (log(10) = 2.3026)
[CNN | SGD lr 0.1 + cos | seed 2]  loss initiale : 3.1063  (log(10) = 2.3026)
[CNN | SGD lr 0.1 + cos | seed 4]  loss initiale : 3.0138  (log(10) = 2.3026)
[CNN | SGD lr 0.1 + cos | seed 2]  epoque  1/10 | loss train 0.2070 | loss val 0.1003 | acc val 96.68 % | lr 9.76e-02 | dt=61.3 s
[CNN | SGD lr 0.1 + cos | seed 3]  epoque  1/10 | loss train 0.4545 | loss val 0.1807 | acc val 94.02 % | lr 9.76e-02 | dt=62.5 s
[CNN | SGD lr 0.1 + cos | seed 4]  epoque  1/10 | loss train 0.2857 | loss val 0.1044 | acc val 96.82 % | lr 9.76e-02 | dt=62.4 s
[CNN | SGD lr 0.1 + cos | seed 0]  epoque  1/10 | loss train 0.3143 | loss val 0.1871 | acc val 94.03 % | lr 9.76e-02 | dt=62.8 s
[CNN | SGD lr 0.1 + cos | seed 1]  epoque  1/10 | loss train 0.2429 | loss val 0.0994 | acc val 97.05 % | lr 9.76e-02 | dt=62.9 s
[CNN | SGD lr 0.1 + cos | seed 2]  epoque  2/10 | loss train 0.0735 | loss val 0.0840 | acc val 97.08 % | lr 9.05e-02 | dt=62.9 s
[CNN | SGD lr 0.1 + cos | seed 0]  epoque  2/10 | loss train 0.1050 | loss val 0.0962 | acc val 97.18 % | lr 9.05e-02 | dt=61.5 s
[CNN | SGD lr 0.1 + cos | seed 1]  epoque  2/10 | loss train 0.0837 | loss val 0.0816 | acc val 97.65 % | lr 9.05e-02 | dt=62.1 s
[CNN | SGD lr 0.1 + cos | seed 3]  epoque  2/10 | loss train 0.1385 | loss val 0.1370 | acc val 95.47 % | lr 9.05e-02 | dt=62.8 s
[CNN | SGD lr 0.1 + cos | seed 4]  epoque  2/10 | loss train 0.0884 | loss val 0.0804 | acc val 97.48 % | lr 9.05e-02 | dt=63.7 s
[CNN | SGD lr 0.1 + cos | seed 2]  epoque  3/10 | loss train 0.0576 | loss val 0.0692 | acc val 97.78 % | lr 7.94e-02 | dt=62.9 s
[CNN | SGD lr 0.1 + cos | seed 3]  epoque  3/10 | loss train 0.1022 | loss val 0.1019 | acc val 96.82 % | lr 7.94e-02 | dt=61.6 s
[CNN | SGD lr 0.1 + cos | seed 1]  epoque  3/10 | loss train 0.0651 | loss val 0.0806 | acc val 97.53 % | lr 7.94e-02 | dt=62.3 s
[CNN | SGD lr 0.1 + cos | seed 4]  epoque  3/10 | loss train 0.0685 | loss val 0.0819 | acc val 97.38 % | lr 7.94e-02 | dt=62.4 s
[CNN | SGD lr 0.1 + cos | seed 0]  epoque  3/10 | loss train 0.0847 | loss val 0.0894 | acc val 97.32 % | lr 7.94e-02 | dt=64.1 s
[CNN | SGD lr 0.1 + cos | seed 3]  epoque  4/10 | loss train 0.0842 | loss val 0.0894 | acc val 97.17 % | lr 6.55e-02 | dt=62.4 s
[CNN | SGD lr 0.1 + cos | seed 1]  epoque  4/10 | loss train 0.0533 | loss val 0.0611 | acc val 98.10 % | lr 6.55e-02 | dt=62.1 s
[CNN | SGD lr 0.1 + cos | seed 2]  epoque  4/10 | loss train 0.0483 | loss val 0.0588 | acc val 98.10 % | lr 6.55e-02 | dt=63.8 s
[CNN | SGD lr 0.1 + cos | seed 4]  epoque  4/10 | loss train 0.0585 | loss val 0.0659 | acc val 97.82 % | lr 6.55e-02 | dt=62.5 s
[CNN | SGD lr 0.1 + cos | seed 0]  epoque  4/10 | loss train 0.0717 | loss val 0.0777 | acc val 97.48 % | lr 6.55e-02 | dt=64.1 s
[CNN | SGD lr 0.1 + cos | seed 3]  epoque  5/10 | loss train 0.0740 | loss val 0.0839 | acc val 97.35 % | lr 5.00e-02 | dt=62.5 s
[CNN | SGD lr 0.1 + cos | seed 1]  epoque  5/10 | loss train 0.0467 | loss val 0.0615 | acc val 98.07 % | lr 5.00e-02 | dt=62.5 s
[CNN | SGD lr 0.1 + cos | seed 2]  epoque  5/10 | loss train 0.0420 | loss val 0.0608 | acc val 98.02 % | lr 5.00e-02 | dt=62.7 s
[CNN | SGD lr 0.1 + cos | seed 0]  epoque  5/10 | loss train 0.0632 | loss val 0.0744 | acc val 97.63 % | lr 5.00e-02 | dt=62.1 s
[CNN | SGD lr 0.1 + cos | seed 4]  epoque  5/10 | loss train 0.0517 | loss val 0.0635 | acc val 97.90 % | lr 5.00e-02 | dt=63.6 s
[CNN | SGD lr 0.1 + cos | seed 3]  epoque  6/10 | loss train 0.0663 | loss val 0.0810 | acc val 97.60 % | lr 3.45e-02 | dt=64.0 s
[CNN | SGD lr 0.1 + cos | seed 2]  epoque  6/10 | loss train 0.0370 | loss val 0.0554 | acc val 98.20 % | lr 3.45e-02 | dt=62.9 s
[CNN | SGD lr 0.1 + cos | seed 1]  epoque  6/10 | loss train 0.0412 | loss val 0.0570 | acc val 98.27 % | lr 3.45e-02 | dt=63.4 s
[CNN | SGD lr 0.1 + cos | seed 4]  epoque  6/10 | loss train 0.0464 | loss val 0.0672 | acc val 97.82 % | lr 3.45e-02 | dt=62.3 s
[CNN | SGD lr 0.1 + cos | seed 0]  epoque  6/10 | loss train 0.0573 | loss val 0.0710 | acc val 97.85 % | lr 3.45e-02 | dt=63.5 s
[CNN | SGD lr 0.1 + cos | seed 3]  epoque  7/10 | loss train 0.0617 | loss val 0.0776 | acc val 97.48 % | lr 2.06e-02 | dt=65.1 s
[CNN | SGD lr 0.1 + cos | seed 2]  epoque  7/10 | loss train 0.0334 | loss val 0.0556 | acc val 98.23 % | lr 2.06e-02 | dt=64.6 s
[CNN | SGD lr 0.1 + cos | seed 1]  epoque  7/10 | loss train 0.0375 | loss val 0.0569 | acc val 98.20 % | lr 2.06e-02 | dt=64.7 s
[CNN | SGD lr 0.1 + cos | seed 0]  epoque  7/10 | loss train 0.0531 | loss val 0.0675 | acc val 97.83 % | lr 2.06e-02 | dt=64.0 s
[CNN | SGD lr 0.1 + cos | seed 4]  epoque  7/10 | loss train 0.0424 | loss val 0.0615 | acc val 98.12 % | lr 2.06e-02 | dt=65.6 s
[CNN | SGD lr 0.1 + cos | seed 2]  epoque  8/10 | loss train 0.0308 | loss val 0.0529 | acc val 98.25 % | lr 9.55e-03 | dt=61.8 s
[CNN | SGD lr 0.1 + cos | seed 0]  epoque  8/10 | loss train 0.0500 | loss val 0.0684 | acc val 97.97 % | lr 9.55e-03 | dt=61.9 s
[CNN | SGD lr 0.1 + cos | seed 1]  epoque  8/10 | loss train 0.0348 | loss val 0.0562 | acc val 98.25 % | lr 9.55e-03 | dt=62.4 s
[CNN | SGD lr 0.1 + cos | seed 3]  epoque  8/10 | loss train 0.0580 | loss val 0.0765 | acc val 97.60 % | lr 9.55e-03 | dt=63.6 s
[CNN | SGD lr 0.1 + cos | seed 4]  epoque  8/10 | loss train 0.0395 | loss val 0.0627 | acc val 97.98 % | lr 9.55e-03 | dt=63.3 s
[CNN | SGD lr 0.1 + cos | seed 2]  epoque  9/10 | loss train 0.0295 | loss val 0.0529 | acc val 98.32 % | lr 2.45e-03 | dt=61.6 s
[CNN | SGD lr 0.1 + cos | seed 1]  epoque  9/10 | loss train 0.0331 | loss val 0.0554 | acc val 98.22 % | lr 2.45e-03 | dt=61.5 s
[CNN | SGD lr 0.1 + cos | seed 0]  epoque  9/10 | loss train 0.0481 | loss val 0.0663 | acc val 97.95 % | lr 2.45e-03 | dt=62.3 s
[CNN | SGD lr 0.1 + cos | seed 3]  epoque  9/10 | loss train 0.0559 | loss val 0.0756 | acc val 97.60 % | lr 2.45e-03 | dt=62.1 s
[CNN | SGD lr 0.1 + cos | seed 4]  epoque  9/10 | loss train 0.0378 | loss val 0.0601 | acc val 97.95 % | lr 2.45e-03 | dt=63.0 s
[CNN | SGD lr 0.1 + cos | seed 2]  epoque 10/10 | loss train 0.0287 | loss val 0.0528 | acc val 98.28 % | lr 0.00e+00 | dt=62.4 s
[CNN | SGD lr 0.1 + cos | seed 1]  epoque 10/10 | loss train 0.0322 | loss val 0.0554 | acc val 98.28 % | lr 0.00e+00 | dt=62.7 s
[CNN | SGD lr 0.1 + cos | seed 0]  epoque 10/10 | loss train 0.0471 | loss val 0.0667 | acc val 97.95 % | lr 0.00e+00 | dt=62.2 s
[CNN | SGD lr 0.1 + cos | seed 3]  epoque 10/10 | loss train 0.0549 | loss val 0.0751 | acc val 97.63 % | lr 0.00e+00 | dt=63.5 s
[CNN | SGD lr 0.1 + cos | seed 4]  epoque 10/10 | loss train 0.0369 | loss val 0.0600 | acc val 98.00 % | lr 0.00e+00 | dt=62.9 s
-- fini : CNN | SGD lr 0.1 + cos en 11.1 min

== CNN | Momentum 0.9 lr 0.01
[CNN | Momentum 0.9 lr 0.01 | seed 3]  loss initiale : 4.5303  (log(10) = 2.3026)
[CNN | Momentum 0.9 lr 0.01 | seed 4]  loss initiale : 3.0138  (log(10) = 2.3026)
[CNN | Momentum 0.9 lr 0.01 | seed 1]  loss initiale : 3.2357  (log(10) = 2.3026)
[CNN | Momentum 0.9 lr 0.01 | seed 0]  loss initiale : 4.4232  (log(10) = 2.3026)
[CNN | Momentum 0.9 lr 0.01 | seed 2]  loss initiale : 3.1063  (log(10) = 2.3026)
[CNN | Momentum 0.9 lr 0.01 | seed 0]  epoque  1/10 | loss train 0.2479 | loss val 0.1109 | acc val 96.42 % | lr 1.00e-02 | dt=61.0 s
[CNN | Momentum 0.9 lr 0.01 | seed 2]  epoque  1/10 | loss train 0.2006 | loss val 0.0927 | acc val 97.03 % | lr 1.00e-02 | dt=61.6 s
[CNN | Momentum 0.9 lr 0.01 | seed 4]  epoque  1/10 | loss train 0.2154 | loss val 0.1120 | acc val 96.47 % | lr 1.00e-02 | dt=61.9 s
[CNN | Momentum 0.9 lr 0.01 | seed 3]  epoque  1/10 | loss train 0.3510 | loss val 0.1303 | acc val 96.00 % | lr 1.00e-02 | dt=62.0 s
[CNN | Momentum 0.9 lr 0.01 | seed 1]  epoque  1/10 | loss train 0.2510 | loss val 0.1098 | acc val 96.72 % | lr 1.00e-02 | dt=62.4 s
[CNN | Momentum 0.9 lr 0.01 | seed 2]  epoque  2/10 | loss train 0.0729 | loss val 0.0696 | acc val 97.78 % | lr 1.00e-02 | dt=61.6 s
[CNN | Momentum 0.9 lr 0.01 | seed 0]  epoque  2/10 | loss train 0.0874 | loss val 0.0822 | acc val 97.38 % | lr 1.00e-02 | dt=62.6 s
[CNN | Momentum 0.9 lr 0.01 | seed 3]  epoque  2/10 | loss train 0.1005 | loss val 0.1088 | acc val 96.50 % | lr 1.00e-02 | dt=62.1 s
[CNN | Momentum 0.9 lr 0.01 | seed 1]  epoque  2/10 | loss train 0.0849 | loss val 0.0762 | acc val 97.63 % | lr 1.00e-02 | dt=63.0 s
[CNN | Momentum 0.9 lr 0.01 | seed 4]  epoque  2/10 | loss train 0.0799 | loss val 0.0731 | acc val 97.78 % | lr 1.00e-02 | dt=63.6 s
[CNN | Momentum 0.9 lr 0.01 | seed 2]  epoque  3/10 | loss train 0.0559 | loss val 0.0640 | acc val 98.02 % | lr 1.00e-02 | dt=63.0 s
[CNN | Momentum 0.9 lr 0.01 | seed 3]  epoque  3/10 | loss train 0.0783 | loss val 0.0718 | acc val 98.00 % | lr 1.00e-02 | dt=62.3 s
[CNN | Momentum 0.9 lr 0.01 | seed 0]  epoque  3/10 | loss train 0.0689 | loss val 0.0704 | acc val 97.83 % | lr 1.00e-02 | dt=63.3 s
[CNN | Momentum 0.9 lr 0.01 | seed 4]  epoque  3/10 | loss train 0.0621 | loss val 0.0671 | acc val 97.85 % | lr 1.00e-02 | dt=63.6 s
[CNN | Momentum 0.9 lr 0.01 | seed 1]  epoque  3/10 | loss train 0.0646 | loss val 0.0656 | acc val 98.03 % | lr 1.00e-02 | dt=63.9 s
[CNN | Momentum 0.9 lr 0.01 | seed 3]  epoque  4/10 | loss train 0.0668 | loss val 0.0794 | acc val 97.60 % | lr 1.00e-02 | dt=62.0 s
[CNN | Momentum 0.9 lr 0.01 | seed 0]  epoque  4/10 | loss train 0.0582 | loss val 0.0670 | acc val 98.05 % | lr 1.00e-02 | dt=62.2 s
[CNN | Momentum 0.9 lr 0.01 | seed 2]  epoque  4/10 | loss train 0.0475 | loss val 0.0580 | acc val 98.13 % | lr 1.00e-02 | dt=62.6 s
[CNN | Momentum 0.9 lr 0.01 | seed 1]  epoque  4/10 | loss train 0.0537 | loss val 0.0609 | acc val 98.17 % | lr 1.00e-02 | dt=62.7 s
[CNN | Momentum 0.9 lr 0.01 | seed 4]  epoque  4/10 | loss train 0.0531 | loss val 0.0606 | acc val 98.22 % | lr 1.00e-02 | dt=62.8 s
[CNN | Momentum 0.9 lr 0.01 | seed 2]  epoque  5/10 | loss train 0.0419 | loss val 0.0568 | acc val 98.40 % | lr 1.00e-02 | dt=61.9 s
[CNN | Momentum 0.9 lr 0.01 | seed 0]  epoque  5/10 | loss train 0.0518 | loss val 0.0685 | acc val 97.83 % | lr 1.00e-02 | dt=62.2 s
[CNN | Momentum 0.9 lr 0.01 | seed 3]  epoque  5/10 | loss train 0.0604 | loss val 0.0780 | acc val 97.47 % | lr 1.00e-02 | dt=63.1 s
[CNN | Momentum 0.9 lr 0.01 | seed 1]  epoque  5/10 | loss train 0.0472 | loss val 0.0579 | acc val 98.18 % | lr 1.00e-02 | dt=62.5 s
[CNN | Momentum 0.9 lr 0.01 | seed 4]  epoque  5/10 | loss train 0.0475 | loss val 0.0567 | acc val 98.28 % | lr 1.00e-02 | dt=63.4 s
[CNN | Momentum 0.9 lr 0.01 | seed 2]  epoque  6/10 | loss train 0.0383 | loss val 0.0610 | acc val 98.05 % | lr 1.00e-02 | dt=61.7 s
[CNN | Momentum 0.9 lr 0.01 | seed 0]  epoque  6/10 | loss train 0.0478 | loss val 0.0643 | acc val 97.97 % | lr 1.00e-02 | dt=63.7 s
[CNN | Momentum 0.9 lr 0.01 | seed 3]  epoque  6/10 | loss train 0.0558 | loss val 0.0694 | acc val 98.03 % | lr 1.00e-02 | dt=63.6 s
[CNN | Momentum 0.9 lr 0.01 | seed 1]  epoque  6/10 | loss train 0.0416 | loss val 0.0501 | acc val 98.48 % | lr 1.00e-02 | dt=62.4 s
[CNN | Momentum 0.9 lr 0.01 | seed 4]  epoque  6/10 | loss train 0.0408 | loss val 0.0549 | acc val 98.37 % | lr 1.00e-02 | dt=63.3 s
[CNN | Momentum 0.9 lr 0.01 | seed 2]  epoque  7/10 | loss train 0.0338 | loss val 0.0620 | acc val 98.08 % | lr 1.00e-02 | dt=63.5 s
[CNN | Momentum 0.9 lr 0.01 | seed 3]  epoque  7/10 | loss train 0.0512 | loss val 0.0719 | acc val 97.88 % | lr 1.00e-02 | dt=62.8 s
[CNN | Momentum 0.9 lr 0.01 | seed 0]  epoque  7/10 | loss train 0.0448 | loss val 0.0628 | acc val 97.92 % | lr 1.00e-02 | dt=63.4 s
[CNN | Momentum 0.9 lr 0.01 | seed 1]  epoque  7/10 | loss train 0.0379 | loss val 0.0520 | acc val 98.53 % | lr 1.00e-02 | dt=62.2 s
[CNN | Momentum 0.9 lr 0.01 | seed 4]  epoque  7/10 | loss train 0.0374 | loss val 0.0613 | acc val 98.15 % | lr 1.00e-02 | dt=63.8 s
[CNN | Momentum 0.9 lr 0.01 | seed 2]  epoque  8/10 | loss train 0.0306 | loss val 0.0561 | acc val 98.48 % | lr 1.00e-02 | dt=64.1 s
[CNN | Momentum 0.9 lr 0.01 | seed 3]  epoque  8/10 | loss train 0.0476 | loss val 0.0778 | acc val 97.67 % | lr 1.00e-02 | dt=63.1 s
[CNN | Momentum 0.9 lr 0.01 | seed 0]  epoque  8/10 | loss train 0.0404 | loss val 0.0583 | acc val 98.32 % | lr 1.00e-02 | dt=62.9 s
[CNN | Momentum 0.9 lr 0.01 | seed 1]  epoque  8/10 | loss train 0.0359 | loss val 0.0582 | acc val 98.20 % | lr 1.00e-02 | dt=63.3 s
[CNN | Momentum 0.9 lr 0.01 | seed 4]  epoque  8/10 | loss train 0.0351 | loss val 0.0546 | acc val 98.30 % | lr 1.00e-02 | dt=62.6 s
[CNN | Momentum 0.9 lr 0.01 | seed 2]  epoque  9/10 | loss train 0.0287 | loss val 0.0525 | acc val 98.30 % | lr 1.00e-02 | dt=62.5 s
[CNN | Momentum 0.9 lr 0.01 | seed 0]  epoque  9/10 | loss train 0.0372 | loss val 0.0550 | acc val 98.27 % | lr 1.00e-02 | dt=62.7 s
[CNN | Momentum 0.9 lr 0.01 | seed 3]  epoque  9/10 | loss train 0.0448 | loss val 0.0626 | acc val 98.08 % | lr 1.00e-02 | dt=62.9 s
[CNN | Momentum 0.9 lr 0.01 | seed 4]  epoque  9/10 | loss train 0.0325 | loss val 0.0484 | acc val 98.48 % | lr 1.00e-02 | dt=61.9 s
[CNN | Momentum 0.9 lr 0.01 | seed 1]  epoque  9/10 | loss train 0.0327 | loss val 0.0512 | acc val 98.38 % | lr 1.00e-02 | dt=63.6 s
[CNN | Momentum 0.9 lr 0.01 | seed 2]  epoque 10/10 | loss train 0.0266 | loss val 0.0541 | acc val 98.33 % | lr 1.00e-02 | dt=63.6 s
[CNN | Momentum 0.9 lr 0.01 | seed 3]  epoque 10/10 | loss train 0.0430 | loss val 0.0694 | acc val 98.00 % | lr 1.00e-02 | dt=62.0 s
[CNN | Momentum 0.9 lr 0.01 | seed 4]  epoque 10/10 | loss train 0.0294 | loss val 0.0488 | acc val 98.55 % | lr 1.00e-02 | dt=62.5 s
[CNN | Momentum 0.9 lr 0.01 | seed 0]  epoque 10/10 | loss train 0.0337 | loss val 0.0634 | acc val 98.28 % | lr 1.00e-02 | dt=63.9 s
[CNN | Momentum 0.9 lr 0.01 | seed 1]  epoque 10/10 | loss train 0.0290 | loss val 0.0546 | acc val 98.48 % | lr 1.00e-02 | dt=63.3 s
-- fini : CNN | Momentum 0.9 lr 0.01 en 11.0 min

== CNN | Momentum 0.9 lr 0.01 + cos
[CNN | Momentum 0.9 lr 0.01 + cos | seed 4]  loss initiale : 3.0138  (log(10) = 2.3026)
[CNN | Momentum 0.9 lr 0.01 + cos | seed 2]  loss initiale : 3.1063  (log(10) = 2.3026)
[CNN | Momentum 0.9 lr 0.01 + cos | seed 0]  loss initiale : 4.4232  (log(10) = 2.3026)
[CNN | Momentum 0.9 lr 0.01 + cos | seed 3]  loss initiale : 4.5303  (log(10) = 2.3026)
[CNN | Momentum 0.9 lr 0.01 + cos | seed 1]  loss initiale : 3.2357  (log(10) = 2.3026)
[CNN | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  1/10 | loss train 0.3510 | loss val 0.1300 | acc val 96.02 % | lr 9.76e-03 | dt=60.1 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  1/10 | loss train 0.2481 | loss val 0.1106 | acc val 96.45 % | lr 9.76e-03 | dt=61.6 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  1/10 | loss train 0.2005 | loss val 0.0926 | acc val 97.02 % | lr 9.76e-03 | dt=61.4 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  1/10 | loss train 0.2510 | loss val 0.1099 | acc val 96.68 % | lr 9.76e-03 | dt=61.7 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  1/10 | loss train 0.2154 | loss val 0.1119 | acc val 96.48 % | lr 9.76e-03 | dt=62.1 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  2/10 | loss train 0.1005 | loss val 0.1079 | acc val 96.57 % | lr 9.05e-03 | dt=63.4 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  2/10 | loss train 0.0875 | loss val 0.0805 | acc val 97.55 % | lr 9.05e-03 | dt=61.8 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  2/10 | loss train 0.0729 | loss val 0.0688 | acc val 97.78 % | lr 9.05e-03 | dt=62.2 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  2/10 | loss train 0.0798 | loss val 0.0733 | acc val 97.82 % | lr 9.05e-03 | dt=62.8 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  2/10 | loss train 0.0848 | loss val 0.0755 | acc val 97.63 % | lr 9.05e-03 | dt=62.9 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  3/10 | loss train 0.0781 | loss val 0.0738 | acc val 97.82 % | lr 7.94e-03 | dt=61.4 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  3/10 | loss train 0.0684 | loss val 0.0684 | acc val 97.82 % | lr 7.94e-03 | dt=61.0 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  3/10 | loss train 0.0554 | loss val 0.0639 | acc val 97.92 % | lr 7.94e-03 | dt=61.3 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  3/10 | loss train 0.0614 | loss val 0.0666 | acc val 97.93 % | lr 7.94e-03 | dt=61.5 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  3/10 | loss train 0.0643 | loss val 0.0664 | acc val 98.05 % | lr 7.94e-03 | dt=61.6 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  4/10 | loss train 0.0657 | loss val 0.0767 | acc val 97.68 % | lr 6.55e-03 | dt=61.7 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  4/10 | loss train 0.0569 | loss val 0.0669 | acc val 98.00 % | lr 6.55e-03 | dt=62.0 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  4/10 | loss train 0.0466 | loss val 0.0539 | acc val 98.33 % | lr 6.55e-03 | dt=61.7 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  4/10 | loss train 0.0533 | loss val 0.0614 | acc val 98.20 % | lr 6.55e-03 | dt=60.7 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  4/10 | loss train 0.0524 | loss val 0.0648 | acc val 97.93 % | lr 6.55e-03 | dt=62.7 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  5/10 | loss train 0.0590 | loss val 0.0703 | acc val 97.83 % | lr 5.00e-03 | dt=61.7 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  5/10 | loss train 0.0498 | loss val 0.0616 | acc val 98.17 % | lr 5.00e-03 | dt=60.9 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  5/10 | loss train 0.0461 | loss val 0.0559 | acc val 98.35 % | lr 5.00e-03 | dt=61.8 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  5/10 | loss train 0.0403 | loss val 0.0557 | acc val 98.15 % | lr 5.00e-03 | dt=62.0 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  5/10 | loss train 0.0454 | loss val 0.0542 | acc val 98.30 % | lr 5.00e-03 | dt=62.4 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  6/10 | loss train 0.0533 | loss val 0.0669 | acc val 98.10 % | lr 3.45e-03 | dt=69.4 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  6/10 | loss train 0.0449 | loss val 0.0581 | acc val 98.23 % | lr 3.45e-03 | dt=69.1 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  6/10 | loss train 0.0405 | loss val 0.0542 | acc val 98.35 % | lr 3.45e-03 | dt=68.8 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  6/10 | loss train 0.0354 | loss val 0.0544 | acc val 98.22 % | lr 3.45e-03 | dt=68.8 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  6/10 | loss train 0.0402 | loss val 0.0571 | acc val 98.23 % | lr 3.45e-03 | dt=69.7 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  7/10 | loss train 0.0483 | loss val 0.0636 | acc val 98.07 % | lr 2.06e-03 | dt=61.4 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  7/10 | loss train 0.0407 | loss val 0.0554 | acc val 98.18 % | lr 2.06e-03 | dt=61.0 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  7/10 | loss train 0.0372 | loss val 0.0553 | acc val 98.38 % | lr 2.06e-03 | dt=61.5 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  7/10 | loss train 0.0322 | loss val 0.0545 | acc val 98.25 % | lr 2.06e-03 | dt=62.1 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  7/10 | loss train 0.0367 | loss val 0.0531 | acc val 98.30 % | lr 2.06e-03 | dt=61.4 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  8/10 | loss train 0.0454 | loss val 0.0634 | acc val 98.10 % | lr 9.55e-04 | dt=61.6 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  8/10 | loss train 0.0374 | loss val 0.0560 | acc val 98.22 % | lr 9.55e-04 | dt=61.7 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  8/10 | loss train 0.0344 | loss val 0.0527 | acc val 98.38 % | lr 9.55e-04 | dt=61.8 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  8/10 | loss train 0.0297 | loss val 0.0508 | acc val 98.35 % | lr 9.55e-04 | dt=61.1 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  8/10 | loss train 0.0340 | loss val 0.0544 | acc val 98.27 % | lr 9.55e-04 | dt=61.4 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque  9/10 | loss train 0.0436 | loss val 0.0625 | acc val 98.13 % | lr 2.45e-04 | dt=62.4 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque  9/10 | loss train 0.0353 | loss val 0.0548 | acc val 98.20 % | lr 2.45e-04 | dt=61.8 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque  9/10 | loss train 0.0284 | loss val 0.0515 | acc val 98.32 % | lr 2.45e-04 | dt=61.4 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque  9/10 | loss train 0.0325 | loss val 0.0526 | acc val 98.50 % | lr 2.45e-04 | dt=62.1 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque  9/10 | loss train 0.0325 | loss val 0.0531 | acc val 98.35 % | lr 2.45e-04 | dt=62.4 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 0]  epoque 10/10 | loss train 0.0344 | loss val 0.0551 | acc val 98.18 % | lr 0.00e+00 | dt=61.8 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 3]  epoque 10/10 | loss train 0.0426 | loss val 0.0622 | acc val 98.10 % | lr 0.00e+00 | dt=62.2 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 2]  epoque 10/10 | loss train 0.0276 | loss val 0.0513 | acc val 98.33 % | lr 0.00e+00 | dt=62.2 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 1]  epoque 10/10 | loss train 0.0317 | loss val 0.0522 | acc val 98.43 % | lr 0.00e+00 | dt=61.8 s
[CNN | Momentum 0.9 lr 0.01 + cos | seed 4]  epoque 10/10 | loss train 0.0316 | loss val 0.0530 | acc val 98.33 % | lr 0.00e+00 | dt=61.9 s
-- fini : CNN | Momentum 0.9 lr 0.01 + cos en 11.0 min

== CNN | AdamW lr 1e-3
[CNN | AdamW lr 1e-3 | seed 3]  loss initiale : 4.5303  (log(10) = 2.3026)
[CNN | AdamW lr 1e-3 | seed 2]  loss initiale : 3.1063  (log(10) = 2.3026)
[CNN | AdamW lr 1e-3 | seed 0]  loss initiale : 4.4232  (log(10) = 2.3026)
[CNN | AdamW lr 1e-3 | seed 1]  loss initiale : 3.2357  (log(10) = 2.3026)
[CNN | AdamW lr 1e-3 | seed 4]  loss initiale : 3.0138  (log(10) = 2.3026)
[CNN | AdamW lr 1e-3 | seed 1]  epoque  1/10 | loss train 0.3322 | loss val 0.1256 | acc val 96.35 % | lr 1.00e-03 | dt=61.1 s
[CNN | AdamW lr 1e-3 | seed 0]  epoque  1/10 | loss train 0.3387 | loss val 0.1301 | acc val 96.00 % | lr 1.00e-03 | dt=61.1 s
[CNN | AdamW lr 1e-3 | seed 2]  epoque  1/10 | loss train 0.2862 | loss val 0.1136 | acc val 96.45 % | lr 1.00e-03 | dt=61.4 s
[CNN | AdamW lr 1e-3 | seed 3]  epoque  1/10 | loss train 0.3892 | loss val 0.1554 | acc val 95.38 % | lr 1.00e-03 | dt=62.0 s
[CNN | AdamW lr 1e-3 | seed 4]  epoque  1/10 | loss train 0.3249 | loss val 0.1285 | acc val 96.30 % | lr 1.00e-03 | dt=62.2 s
[CNN | AdamW lr 1e-3 | seed 1]  epoque  2/10 | loss train 0.0938 | loss val 0.0861 | acc val 97.47 % | lr 1.00e-03 | dt=61.2 s
[CNN | AdamW lr 1e-3 | seed 0]  epoque  2/10 | loss train 0.1018 | loss val 0.0879 | acc val 97.43 % | lr 1.00e-03 | dt=61.8 s
[CNN | AdamW lr 1e-3 | seed 2]  epoque  2/10 | loss train 0.0835 | loss val 0.0793 | acc val 97.43 % | lr 1.00e-03 | dt=61.7 s
[CNN | AdamW lr 1e-3 | seed 4]  epoque  2/10 | loss train 0.0974 | loss val 0.0885 | acc val 97.23 % | lr 1.00e-03 | dt=61.1 s
[CNN | AdamW lr 1e-3 | seed 3]  epoque  2/10 | loss train 0.1129 | loss val 0.1018 | acc val 96.67 % | lr 1.00e-03 | dt=62.5 s
[CNN | AdamW lr 1e-3 | seed 1]  epoque  3/10 | loss train 0.0692 | loss val 0.0712 | acc val 97.88 % | lr 1.00e-03 | dt=61.5 s
[CNN | AdamW lr 1e-3 | seed 0]  epoque  3/10 | loss train 0.0761 | loss val 0.0750 | acc val 97.65 % | lr 1.00e-03 | dt=61.6 s
[CNN | AdamW lr 1e-3 | seed 2]  epoque  3/10 | loss train 0.0620 | loss val 0.0697 | acc val 97.83 % | lr 1.00e-03 | dt=61.7 s
[CNN | AdamW lr 1e-3 | seed 4]  epoque  3/10 | loss train 0.0711 | loss val 0.0856 | acc val 97.18 % | lr 1.00e-03 | dt=62.3 s
[CNN | AdamW lr 1e-3 | seed 3]  epoque  3/10 | loss train 0.0818 | loss val 0.0798 | acc val 97.60 % | lr 1.00e-03 | dt=62.0 s
[CNN | AdamW lr 1e-3 | seed 1]  epoque  4/10 | loss train 0.0566 | loss val 0.0710 | acc val 97.80 % | lr 1.00e-03 | dt=63.0 s
[CNN | AdamW lr 1e-3 | seed 0]  epoque  4/10 | loss train 0.0622 | loss val 0.0713 | acc val 97.78 % | lr 1.00e-03 | dt=61.9 s
[CNN | AdamW lr 1e-3 | seed 2]  epoque  4/10 | loss train 0.0521 | loss val 0.0632 | acc val 97.95 % | lr 1.00e-03 | dt=62.1 s
[CNN | AdamW lr 1e-3 | seed 4]  epoque  4/10 | loss train 0.0586 | loss val 0.0658 | acc val 98.00 % | lr 1.00e-03 | dt=62.3 s
[CNN | AdamW lr 1e-3 | seed 3]  epoque  4/10 | loss train 0.0654 | loss val 0.0751 | acc val 97.67 % | lr 1.00e-03 | dt=63.0 s
[CNN | AdamW lr 1e-3 | seed 1]  epoque  5/10 | loss train 0.0490 | loss val 0.0672 | acc val 98.07 % | lr 1.00e-03 | dt=62.1 s
[CNN | AdamW lr 1e-3 | seed 0]  epoque  5/10 | loss train 0.0548 | loss val 0.0735 | acc val 97.85 % | lr 1.00e-03 | dt=61.4 s
[CNN | AdamW lr 1e-3 | seed 2]  epoque  5/10 | loss train 0.0460 | loss val 0.0570 | acc val 98.15 % | lr 1.00e-03 | dt=62.0 s
[CNN | AdamW lr 1e-3 | seed 4]  epoque  5/10 | loss train 0.0521 | loss val 0.0630 | acc val 98.10 % | lr 1.00e-03 | dt=61.3 s
[CNN | AdamW lr 1e-3 | seed 3]  epoque  5/10 | loss train 0.0557 | loss val 0.0708 | acc val 97.82 % | lr 1.00e-03 | dt=61.2 s
[CNN | AdamW lr 1e-3 | seed 1]  epoque  6/10 | loss train 0.0427 | loss val 0.0563 | acc val 98.52 % | lr 1.00e-03 | dt=60.9 s
[CNN | AdamW lr 1e-3 | seed 0]  epoque  6/10 | loss train 0.0489 | loss val 0.0740 | acc val 97.73 % | lr 1.00e-03 | dt=61.3 s
[CNN | AdamW lr 1e-3 | seed 4]  epoque  6/10 | loss train 0.0450 | loss val 0.0632 | acc val 98.00 % | lr 1.00e-03 | dt=61.5 s
[CNN | AdamW lr 1e-3 | seed 2]  epoque  6/10 | loss train 0.0404 | loss val 0.0630 | acc val 97.98 % | lr 1.00e-03 | dt=62.2 s
[CNN | AdamW lr 1e-3 | seed 3]  epoque  6/10 | loss train 0.0503 | loss val 0.0672 | acc val 97.92 % | lr 1.00e-03 | dt=62.2 s
[CNN | AdamW lr 1e-3 | seed 0]  epoque  7/10 | loss train 0.0445 | loss val 0.0680 | acc val 97.75 % | lr 1.00e-03 | dt=61.1 s
[CNN | AdamW lr 1e-3 | seed 1]  epoque  7/10 | loss train 0.0387 | loss val 0.0547 | acc val 98.43 % | lr 1.00e-03 | dt=62.0 s
[CNN | AdamW lr 1e-3 | seed 4]  epoque  7/10 | loss train 0.0408 | loss val 0.0710 | acc val 97.95 % | lr 1.00e-03 | dt=61.1 s
[CNN | AdamW lr 1e-3 | seed 2]  epoque  7/10 | loss train 0.0357 | loss val 0.0667 | acc val 98.02 % | lr 1.00e-03 | dt=62.4 s
[CNN | AdamW lr 1e-3 | seed 3]  epoque  7/10 | loss train 0.0430 | loss val 0.0717 | acc val 97.92 % | lr 1.00e-03 | dt=62.6 s
[CNN | AdamW lr 1e-3 | seed 0]  epoque  8/10 | loss train 0.0400 | loss val 0.0611 | acc val 98.13 % | lr 1.00e-03 | dt=61.8 s
[CNN | AdamW lr 1e-3 | seed 1]  epoque  8/10 | loss train 0.0362 | loss val 0.0643 | acc val 98.18 % | lr 1.00e-03 | dt=62.4 s
[CNN | AdamW lr 1e-3 | seed 4]  epoque  8/10 | loss train 0.0373 | loss val 0.0595 | acc val 98.05 % | lr 1.00e-03 | dt=62.9 s
[CNN | AdamW lr 1e-3 | seed 2]  epoque  8/10 | loss train 0.0324 | loss val 0.0575 | acc val 98.17 % | lr 1.00e-03 | dt=62.9 s
[CNN | AdamW lr 1e-3 | seed 3]  epoque  8/10 | loss train 0.0393 | loss val 0.0644 | acc val 97.95 % | lr 1.00e-03 | dt=62.5 s
[CNN | AdamW lr 1e-3 | seed 0]  epoque  9/10 | loss train 0.0361 | loss val 0.0671 | acc val 97.92 % | lr 1.00e-03 | dt=65.2 s
[CNN | AdamW lr 1e-3 | seed 1]  epoque  9/10 | loss train 0.0323 | loss val 0.0545 | acc val 98.50 % | lr 1.00e-03 | dt=65.5 s
[CNN | AdamW lr 1e-3 | seed 4]  epoque  9/10 | loss train 0.0342 | loss val 0.0600 | acc val 98.17 % | lr 1.00e-03 | dt=65.3 s
[CNN | AdamW lr 1e-3 | seed 2]  epoque  9/10 | loss train 0.0296 | loss val 0.0558 | acc val 98.27 % | lr 1.00e-03 | dt=64.7 s
[CNN | AdamW lr 1e-3 | seed 3]  epoque  9/10 | loss train 0.0355 | loss val 0.0582 | acc val 98.32 % | lr 1.00e-03 | dt=65.2 s
[CNN | AdamW lr 1e-3 | seed 0]  epoque 10/10 | loss train 0.0334 | loss val 0.0610 | acc val 98.03 % | lr 1.00e-03 | dt=62.7 s
[CNN | AdamW lr 1e-3 | seed 1]  epoque 10/10 | loss train 0.0290 | loss val 0.0599 | acc val 98.43 % | lr 1.00e-03 | dt=62.1 s
[CNN | AdamW lr 1e-3 | seed 4]  epoque 10/10 | loss train 0.0310 | loss val 0.0560 | acc val 98.20 % | lr 1.00e-03 | dt=62.7 s
[CNN | AdamW lr 1e-3 | seed 2]  epoque 10/10 | loss train 0.0271 | loss val 0.0595 | acc val 98.18 % | lr 1.00e-03 | dt=61.6 s
[CNN | AdamW lr 1e-3 | seed 3]  epoque 10/10 | loss train 0.0330 | loss val 0.0613 | acc val 98.17 % | lr 1.00e-03 | dt=61.6 s
-- fini : CNN | AdamW lr 1e-3 en 10.9 min

== CNN | AdamW lr 1e-3 + WSD
[CNN | AdamW lr 1e-3 + WSD | seed 1]  loss initiale : 3.2357  (log(10) = 2.3026)
[CNN | AdamW lr 1e-3 + WSD | seed 0]  loss initiale : 4.4232  (log(10) = 2.3026)
[CNN | AdamW lr 1e-3 + WSD | seed 4]  loss initiale : 3.0138  (log(10) = 2.3026)
[CNN | AdamW lr 1e-3 + WSD | seed 3]  loss initiale : 4.5303  (log(10) = 2.3026)
[CNN | AdamW lr 1e-3 + WSD | seed 2]  loss initiale : 3.1063  (log(10) = 2.3026)
[CNN | AdamW lr 1e-3 + WSD | seed 0]  epoque  1/10 | loss train 0.6692 | loss val 0.1549 | acc val 95.07 % | lr 1.00e-03 | dt=60.7 s
[CNN | AdamW lr 1e-3 + WSD | seed 1]  epoque  1/10 | loss train 0.6428 | loss val 0.1465 | acc val 95.68 % | lr 1.00e-03 | dt=61.4 s
[CNN | AdamW lr 1e-3 + WSD | seed 4]  epoque  1/10 | loss train 0.6011 | loss val 0.1511 | acc val 95.48 % | lr 1.00e-03 | dt=61.6 s
[CNN | AdamW lr 1e-3 + WSD | seed 2]  epoque  1/10 | loss train 0.5678 | loss val 0.1330 | acc val 96.02 % | lr 1.00e-03 | dt=61.8 s
[CNN | AdamW lr 1e-3 + WSD | seed 3]  epoque  1/10 | loss train 0.7125 | loss val 0.1913 | acc val 94.33 % | lr 1.00e-03 | dt=62.0 s
[CNN | AdamW lr 1e-3 + WSD | seed 0]  epoque  2/10 | loss train 0.1159 | loss val 0.0968 | acc val 97.17 % | lr 1.00e-03 | dt=61.2 s
[CNN | AdamW lr 1e-3 + WSD | seed 1]  epoque  2/10 | loss train 0.1076 | loss val 0.0983 | acc val 97.12 % | lr 1.00e-03 | dt=61.2 s
[CNN | AdamW lr 1e-3 + WSD | seed 4]  epoque  2/10 | loss train 0.1127 | loss val 0.0962 | acc val 97.02 % | lr 1.00e-03 | dt=61.4 s
[CNN | AdamW lr 1e-3 + WSD | seed 2]  epoque  2/10 | loss train 0.0951 | loss val 0.0869 | acc val 97.13 % | lr 1.00e-03 | dt=61.2 s
[CNN | AdamW lr 1e-3 + WSD | seed 3]  epoque  2/10 | loss train 0.1352 | loss val 0.1165 | acc val 96.52 % | lr 1.00e-03 | dt=61.7 s
[CNN | AdamW lr 1e-3 + WSD | seed 0]  epoque  3/10 | loss train 0.0847 | loss val 0.0815 | acc val 97.35 % | lr 1.00e-03 | dt=61.0 s
[CNN | AdamW lr 1e-3 + WSD | seed 1]  epoque  3/10 | loss train 0.0767 | loss val 0.0762 | acc val 97.77 % | lr 1.00e-03 | dt=60.8 s
[CNN | AdamW lr 1e-3 + WSD | seed 2]  epoque  3/10 | loss train 0.0690 | loss val 0.0740 | acc val 97.53 % | lr 1.00e-03 | dt=60.9 s
[CNN | AdamW lr 1e-3 + WSD | seed 3]  epoque  3/10 | loss train 0.0941 | loss val 0.0885 | acc val 97.33 % | lr 1.00e-03 | dt=61.3 s
[CNN | AdamW lr 1e-3 + WSD | seed 4]  epoque  3/10 | loss train 0.0786 | loss val 0.0936 | acc val 97.00 % | lr 1.00e-03 | dt=62.4 s
[CNN | AdamW lr 1e-3 + WSD | seed 0]  epoque  4/10 | loss train 0.0691 | loss val 0.0762 | acc val 97.58 % | lr 1.00e-03 | dt=62.1 s
[CNN | AdamW lr 1e-3 + WSD | seed 1]  epoque  4/10 | loss train 0.0621 | loss val 0.0731 | acc val 97.87 % | lr 1.00e-03 | dt=61.5 s
[CNN | AdamW lr 1e-3 + WSD | seed 2]  epoque  4/10 | loss train 0.0577 | loss val 0.0679 | acc val 97.78 % | lr 1.00e-03 | dt=61.4 s
[CNN | AdamW lr 1e-3 + WSD | seed 3]  epoque  4/10 | loss train 0.0743 | loss val 0.0828 | acc val 97.47 % | lr 1.00e-03 | dt=61.8 s
[CNN | AdamW lr 1e-3 + WSD | seed 4]  epoque  4/10 | loss train 0.0641 | loss val 0.0696 | acc val 97.97 % | lr 1.00e-03 | dt=61.4 s
[CNN | AdamW lr 1e-3 + WSD | seed 0]  epoque  5/10 | loss train 0.0598 | loss val 0.0770 | acc val 97.77 % | lr 1.00e-03 | dt=64.1 s
[CNN | AdamW lr 1e-3 + WSD | seed 1]  epoque  5/10 | loss train 0.0538 | loss val 0.0696 | acc val 98.05 % | lr 1.00e-03 | dt=63.9 s
[CNN | AdamW lr 1e-3 + WSD | seed 2]  epoque  5/10 | loss train 0.0503 | loss val 0.0603 | acc val 98.22 % | lr 1.00e-03 | dt=64.1 s
[CNN | AdamW lr 1e-3 + WSD | seed 4]  epoque  5/10 | loss train 0.0566 | loss val 0.0654 | acc val 97.88 % | lr 1.00e-03 | dt=63.7 s
[CNN | AdamW lr 1e-3 + WSD | seed 3]  epoque  5/10 | loss train 0.0623 | loss val 0.0745 | acc val 97.75 % | lr 1.00e-03 | dt=64.2 s
[CNN | AdamW lr 1e-3 + WSD | seed 0]  epoque  6/10 | loss train 0.0534 | loss val 0.0801 | acc val 97.55 % | lr 1.00e-03 | dt=66.4 s
[CNN | AdamW lr 1e-3 + WSD | seed 1]  epoque  6/10 | loss train 0.0468 | loss val 0.0581 | acc val 98.43 % | lr 1.00e-03 | dt=65.8 s
[CNN | AdamW lr 1e-3 + WSD | seed 3]  epoque  6/10 | loss train 0.0562 | loss val 0.0716 | acc val 97.80 % | lr 1.00e-03 | dt=65.9 s
[CNN | AdamW lr 1e-3 + WSD | seed 2]  epoque  6/10 | loss train 0.0442 | loss val 0.0651 | acc val 97.93 % | lr 1.00e-03 | dt=67.1 s
[CNN | AdamW lr 1e-3 + WSD | seed 4]  epoque  6/10 | loss train 0.0488 | loss val 0.0655 | acc val 97.90 % | lr 1.00e-03 | dt=67.0 s
[CNN | AdamW lr 1e-3 + WSD | seed 0]  epoque  7/10 | loss train 0.0486 | loss val 0.0692 | acc val 97.72 % | lr 1.00e-03 | dt=63.6 s
[CNN | AdamW lr 1e-3 + WSD | seed 1]  epoque  7/10 | loss train 0.0423 | loss val 0.0559 | acc val 98.45 % | lr 1.00e-03 | dt=64.1 s
[CNN | AdamW lr 1e-3 + WSD | seed 3]  epoque  7/10 | loss train 0.0481 | loss val 0.0727 | acc val 97.73 % | lr 1.00e-03 | dt=63.4 s
[CNN | AdamW lr 1e-3 + WSD | seed 4]  epoque  7/10 | loss train 0.0442 | loss val 0.0711 | acc val 97.85 % | lr 1.00e-03 | dt=62.9 s
[CNN | AdamW lr 1e-3 + WSD | seed 2]  epoque  7/10 | loss train 0.0389 | loss val 0.0652 | acc val 97.97 % | lr 1.00e-03 | dt=63.6 s
[CNN | AdamW lr 1e-3 + WSD | seed 0]  epoque  8/10 | loss train 0.0438 | loss val 0.0646 | acc val 98.08 % | lr 1.00e-03 | dt=64.8 s
[CNN | AdamW lr 1e-3 + WSD | seed 1]  epoque  8/10 | loss train 0.0392 | loss val 0.0643 | acc val 98.18 % | lr 1.00e-03 | dt=64.2 s
[CNN | AdamW lr 1e-3 + WSD | seed 3]  epoque  8/10 | loss train 0.0440 | loss val 0.0655 | acc val 97.98 % | lr 1.00e-03 | dt=63.8 s
[CNN | AdamW lr 1e-3 + WSD | seed 2]  epoque  8/10 | loss train 0.0350 | loss val 0.0569 | acc val 98.20 % | lr 1.00e-03 | dt=63.9 s
[CNN | AdamW lr 1e-3 + WSD | seed 4]  epoque  8/10 | loss train 0.0402 | loss val 0.0617 | acc val 98.05 % | lr 1.00e-03 | dt=64.5 s
[CNN | AdamW lr 1e-3 + WSD | seed 0]  epoque  9/10 | loss train 0.0353 | loss val 0.0563 | acc val 98.33 % | lr 2.93e-04 | dt=62.9 s
[CNN | AdamW lr 1e-3 + WSD | seed 1]  epoque  9/10 | loss train 0.0306 | loss val 0.0541 | acc val 98.57 % | lr 2.93e-04 | dt=63.8 s
[CNN | AdamW lr 1e-3 + WSD | seed 3]  epoque  9/10 | loss train 0.0355 | loss val 0.0568 | acc val 98.35 % | lr 2.93e-04 | dt=63.5 s
[CNN | AdamW lr 1e-3 + WSD | seed 2]  epoque  9/10 | loss train 0.0276 | loss val 0.0523 | acc val 98.43 % | lr 2.93e-04 | dt=63.8 s
[CNN | AdamW lr 1e-3 + WSD | seed 4]  epoque  9/10 | loss train 0.0321 | loss val 0.0573 | acc val 98.18 % | lr 2.93e-04 | dt=64.1 s
[CNN | AdamW lr 1e-3 + WSD | seed 0]  epoque 10/10 | loss train 0.0284 | loss val 0.0555 | acc val 98.37 % | lr 0.00e+00 | dt=64.9 s
[CNN | AdamW lr 1e-3 + WSD | seed 1]  epoque 10/10 | loss train 0.0245 | loss val 0.0530 | acc val 98.55 % | lr 0.00e+00 | dt=66.3 s
[CNN | AdamW lr 1e-3 + WSD | seed 3]  epoque 10/10 | loss train 0.0296 | loss val 0.0556 | acc val 98.23 % | lr 0.00e+00 | dt=64.2 s
[CNN | AdamW lr 1e-3 + WSD | seed 2]  epoque 10/10 | loss train 0.0217 | loss val 0.0496 | acc val 98.50 % | lr 0.00e+00 | dt=63.4 s
[CNN | AdamW lr 1e-3 + WSD | seed 4]  epoque 10/10 | loss train 0.0266 | loss val 0.0555 | acc val 98.25 % | lr 0.00e+00 | dt=65.5 s
-- fini : CNN | AdamW lr 1e-3 + WSD en 11.1 min

== CNN | AdEMAMix lr 2e-4 + cos
[CNN | AdEMAMix lr 2e-4 + cos | seed 4]  loss initiale : 3.0138  (log(10) = 2.3026)
[CNN | AdEMAMix lr 2e-4 + cos | seed 1]  loss initiale : 3.2357  (log(10) = 2.3026)
[CNN | AdEMAMix lr 2e-4 + cos | seed 2]  loss initiale : 3.1063  (log(10) = 2.3026)
[CNN | AdEMAMix lr 2e-4 + cos | seed 0]  loss initiale : 4.4232  (log(10) = 2.3026)
[CNN | AdEMAMix lr 2e-4 + cos | seed 3]  loss initiale : 4.5303  (log(10) = 2.3026)
[CNN | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  1/10 | loss train 1.3046 | loss val 0.2801 | acc val 91.30 % | lr 1.99e-04 | dt=75.6 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  1/10 | loss train 1.3352 | loss val 0.3261 | acc val 90.13 % | lr 1.99e-04 | dt=76.0 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  1/10 | loss train 1.2220 | loss val 0.2660 | acc val 92.13 % | lr 1.99e-04 | dt=76.6 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  1/10 | loss train 1.1116 | loss val 0.2914 | acc val 91.27 % | lr 1.99e-04 | dt=76.8 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  1/10 | loss train 1.0971 | loss val 0.2470 | acc val 92.50 % | lr 1.99e-04 | dt=77.5 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  2/10 | loss train 0.1847 | loss val 0.1493 | acc val 95.62 % | lr 1.88e-04 | dt=86.9 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  2/10 | loss train 0.1935 | loss val 0.1545 | acc val 95.17 % | lr 1.88e-04 | dt=88.2 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  2/10 | loss train 0.2343 | loss val 0.1861 | acc val 94.25 % | lr 1.88e-04 | dt=87.8 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  2/10 | loss train 0.1946 | loss val 0.1550 | acc val 95.35 % | lr 1.88e-04 | dt=88.1 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  2/10 | loss train 0.1619 | loss val 0.1322 | acc val 96.03 % | lr 1.88e-04 | dt=88.5 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  3/10 | loss train 0.1204 | loss val 0.1106 | acc val 96.53 % | lr 1.68e-04 | dt=69.7 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  3/10 | loss train 0.1130 | loss val 0.1069 | acc val 96.93 % | lr 1.68e-04 | dt=70.3 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  3/10 | loss train 0.1463 | loss val 0.1373 | acc val 95.88 % | lr 1.68e-04 | dt=70.2 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  3/10 | loss train 0.1161 | loss val 0.1112 | acc val 96.67 % | lr 1.68e-04 | dt=70.9 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  3/10 | loss train 0.0972 | loss val 0.0962 | acc val 96.85 % | lr 1.68e-04 | dt=70.4 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  4/10 | loss train 0.0889 | loss val 0.0906 | acc val 97.25 % | lr 1.40e-04 | dt=72.5 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  4/10 | loss train 0.1049 | loss val 0.1047 | acc val 96.80 % | lr 1.40e-04 | dt=72.8 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  4/10 | loss train 0.0833 | loss val 0.0877 | acc val 97.35 % | lr 1.40e-04 | dt=74.1 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  4/10 | loss train 0.0722 | loss val 0.0789 | acc val 97.43 % | lr 1.40e-04 | dt=73.4 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  4/10 | loss train 0.0832 | loss val 0.0881 | acc val 97.07 % | lr 1.40e-04 | dt=74.1 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  5/10 | loss train 0.0720 | loss val 0.0801 | acc val 97.58 % | lr 1.08e-04 | dt=82.6 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  5/10 | loss train 0.0827 | loss val 0.0876 | acc val 97.35 % | lr 1.08e-04 | dt=82.1 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  5/10 | loss train 0.0676 | loss val 0.0774 | acc val 97.63 % | lr 1.08e-04 | dt=81.6 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  5/10 | loss train 0.0592 | loss val 0.0715 | acc val 97.77 % | lr 1.08e-04 | dt=82.0 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  5/10 | loss train 0.0666 | loss val 0.0750 | acc val 97.53 % | lr 1.08e-04 | dt=83.5 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  6/10 | loss train 0.0617 | loss val 0.0738 | acc val 97.78 % | lr 7.55e-05 | dt=79.6 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  6/10 | loss train 0.0580 | loss val 0.0712 | acc val 97.83 % | lr 7.55e-05 | dt=78.1 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  6/10 | loss train 0.0697 | loss val 0.0795 | acc val 97.50 % | lr 7.55e-05 | dt=79.9 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  6/10 | loss train 0.0500 | loss val 0.0652 | acc val 97.75 % | lr 7.55e-05 | dt=79.7 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  6/10 | loss train 0.0571 | loss val 0.0725 | acc val 97.67 % | lr 7.55e-05 | dt=79.3 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  7/10 | loss train 0.0549 | loss val 0.0704 | acc val 97.93 % | lr 4.53e-05 | dt=103.8 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  7/10 | loss train 0.0515 | loss val 0.0689 | acc val 98.02 % | lr 4.53e-05 | dt=102.4 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  7/10 | loss train 0.0610 | loss val 0.0761 | acc val 97.65 % | lr 4.53e-05 | dt=102.2 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  7/10 | loss train 0.0442 | loss val 0.0628 | acc val 98.08 % | lr 4.53e-05 | dt=101.5 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  7/10 | loss train 0.0505 | loss val 0.0679 | acc val 97.73 % | lr 4.53e-05 | dt=102.9 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  8/10 | loss train 0.0504 | loss val 0.0690 | acc val 97.88 % | lr 2.11e-05 | dt=73.1 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  8/10 | loss train 0.0476 | loss val 0.0667 | acc val 97.98 % | lr 2.11e-05 | dt=72.4 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  8/10 | loss train 0.0557 | loss val 0.0726 | acc val 97.70 % | lr 2.11e-05 | dt=71.1 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  8/10 | loss train 0.0405 | loss val 0.0605 | acc val 98.08 % | lr 2.11e-05 | dt=72.3 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  8/10 | loss train 0.0465 | loss val 0.0671 | acc val 97.80 % | lr 2.11e-05 | dt=70.9 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 0]  epoque  9/10 | loss train 0.0478 | loss val 0.0672 | acc val 97.93 % | lr 5.42e-06 | dt=77.9 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 1]  epoque  9/10 | loss train 0.0451 | loss val 0.0654 | acc val 98.02 % | lr 5.42e-06 | dt=78.3 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 3]  epoque  9/10 | loss train 0.0530 | loss val 0.0717 | acc val 97.75 % | lr 5.42e-06 | dt=79.2 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 2]  epoque  9/10 | loss train 0.0384 | loss val 0.0609 | acc val 98.00 % | lr 5.42e-06 | dt=78.6 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 4]  epoque  9/10 | loss train 0.0444 | loss val 0.0660 | acc val 97.87 % | lr 5.42e-06 | dt=79.2 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 0]  epoque 10/10 | loss train 0.0468 | loss val 0.0675 | acc val 97.90 % | lr 0.00e+00 | dt=78.8 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 1]  epoque 10/10 | loss train 0.0442 | loss val 0.0650 | acc val 98.08 % | lr 0.00e+00 | dt=78.3 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 3]  epoque 10/10 | loss train 0.0518 | loss val 0.0715 | acc val 97.73 % | lr 0.00e+00 | dt=78.6 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 4]  epoque 10/10 | loss train 0.0433 | loss val 0.0655 | acc val 97.80 % | lr 0.00e+00 | dt=77.2 s
[CNN | AdEMAMix lr 2e-4 + cos | seed 2]  epoque 10/10 | loss train 0.0376 | loss val 0.0608 | acc val 98.07 % | lr 0.00e+00 | dt=79.1 s
-- fini : CNN | AdEMAMix lr 2e-4 + cos en 14.0 min

== CNN_bn | SGD lr 0.1
[CNN_bn | SGD lr 0.1 | seed 2]  loss initiale : 3.0623  (log(10) = 2.3026)
[CNN_bn | SGD lr 0.1 | seed 4]  loss initiale : 3.1970  (log(10) = 2.3026)
[CNN_bn | SGD lr 0.1 | seed 0]  loss initiale : 4.4690  (log(10) = 2.3026)
[CNN_bn | SGD lr 0.1 | seed 1]  loss initiale : 2.8625  (log(10) = 2.3026)
[CNN_bn | SGD lr 0.1 | seed 3]  loss initiale : 3.0044  (log(10) = 2.3026)
[CNN_bn | SGD lr 0.1 | seed 2]  epoque  1/10 | loss train 0.3371 | loss val 19436.6310 | acc val 91.73 % | lr 1.00e-01 | dt=346.5 s
[CNN_bn | SGD lr 0.1 | seed 3]  epoque  1/10 | loss train 0.3354 | loss val 28461.0863 | acc val 90.33 % | lr 1.00e-01 | dt=346.1 s
[CNN_bn | SGD lr 0.1 | seed 0]  epoque  1/10 | loss train 0.3861 | loss val 46253.7763 | acc val 88.43 % | lr 1.00e-01 | dt=346.3 s
[CNN_bn | SGD lr 0.1 | seed 1]  epoque  1/10 | loss train 0.3463 | loss val 14564.1153 | acc val 93.80 % | lr 1.00e-01 | dt=346.4 s
[CNN_bn | SGD lr 0.1 | seed 4]  epoque  1/10 | loss train 0.3938 | loss val 157590.0095 | acc val 63.07 % | lr 1.00e-01 | dt=346.9 s
[CNN_bn | SGD lr 0.1 | seed 3]  epoque  2/10 | loss train 0.0725 | loss val 10629.2798 | acc val 96.53 % | lr 1.00e-01 | dt=344.3 s
[CNN_bn | SGD lr 0.1 | seed 0]  epoque  2/10 | loss train 0.0789 | loss val 26345.8006 | acc val 92.02 % | lr 1.00e-01 | dt=344.5 s
[CNN_bn | SGD lr 0.1 | seed 4]  epoque  2/10 | loss train 0.0816 | loss val 67693.7233 | acc val 80.45 % | lr 1.00e-01 | dt=344.2 s
[CNN_bn | SGD lr 0.1 | seed 1]  epoque  2/10 | loss train 0.0723 | loss val 7592.6399 | acc val 96.70 % | lr 1.00e-01 | dt=345.8 s
[CNN_bn | SGD lr 0.1 | seed 2]  epoque  2/10 | loss train 0.0723 | loss val 17591.4812 | acc val 92.43 % | lr 1.00e-01 | dt=346.9 s
```

## Resultat brut run 2
```
== CNN_bn | AdamW lr 1e-3 + WSD
[CNN_bn | AdamW lr 1e-3 + WSD | seed 0]  loss initiale : 4.4690  (log(10) = 2.3026)
[CNN_bn | AdamW lr 1e-3 + WSD | seed 0]  epoque  1/12 | loss train 0.4893 | loss val 0.1217 | acc val 96.55 % | lr 1.00e-03 | dt=142.4 s
[CNN_bn | AdamW lr 1e-3 + WSD | seed 0]  epoque  2/12 | loss train 0.0831 | loss val 0.0804 | acc val 97.68 % | lr 1.00e-03 | dt=153.1 s
[CNN_bn | AdamW lr 1e-3 + WSD | seed 0]  epoque  3/12 | loss train 0.0583 | loss val 0.0653 | acc val 97.93 % | lr 1.00e-03 | dt=154.1 s
[CNN_bn | AdamW lr 1e-3 + WSD | seed 0]  epoque  4/12 | loss train 0.0465 | loss val 0.0602 | acc val 98.15 % | lr 1.00e-03 | dt=161.9 s
[CNN_bn | AdamW lr 1e-3 + WSD | seed 0]  epoque  5/12 | loss train 0.0384 | loss val 0.0597 | acc val 98.18 % | lr 1.00e-03 | dt=153.4 s
[CNN_bn | AdamW lr 1e-3 + WSD | seed 0]  epoque  6/12 | loss train 0.0342 | loss val 0.0559 | acc val 98.18 % | lr 1.00e-03 | dt=130.5 s
[CNN_bn | AdamW lr 1e-3 + WSD | seed 0]  epoque  7/12 | loss train 0.0294 | loss val 0.0595 | acc val 98.07 % | lr 1.00e-03 | dt=136.9 s
[CNN_bn | AdamW lr 1e-3 + WSD | seed 0]  epoque  8/12 | loss train 0.0249 | loss val 0.0443 | acc val 98.63 % | lr 1.00e-03 | dt=160.1 s
[CNN_bn | AdamW lr 1e-3 + WSD | seed 0]  epoque  9/12 | loss train 0.0225 | loss val 0.0621 | acc val 98.00 % | lr 1.00e-03 | dt=161.1 s
[CNN_bn | AdamW lr 1e-3 + WSD | seed 0]  epoque 10/12 | loss train 0.0196 | loss val 0.0467 | acc val 98.53 % | lr 5.93e-04 | dt=161.8 s
[CNN_bn | AdamW lr 1e-3 + WSD | seed 0]  epoque 11/12 | loss train 0.0111 | loss val 0.0411 | acc val 98.70 % | lr 2.36e-04 | dt=141.0 s
[CNN_bn | AdamW lr 1e-3 + WSD | seed 0]  epoque 12/12 | loss train 0.0085 | loss val 0.0416 | acc val 98.58 % | lr 0.00e+00 | dt=131.3 s
-- fini : CNN_bn | AdamW lr 1e-3 + WSD en 30.5 min

== CNN_bn | AdEMAMix lr 3e-4
[CNN_bn | AdEMAMix lr 3e-4 | seed 0]  loss initiale : 4.4690  (log(10) = 2.3026)
[CNN_bn | AdEMAMix lr 3e-4 | seed 0]  epoque  1/12 | loss train 0.4326 | loss val 0.1459 | acc val 95.67 % | lr 3.00e-04 | dt=143.0 s
[CNN_bn | AdEMAMix lr 3e-4 | seed 0]  epoque  2/12 | loss train 0.0976 | loss val 0.0836 | acc val 97.58 % | lr 3.00e-04 | dt=159.6 s
[CNN_bn | AdEMAMix lr 3e-4 | seed 0]  epoque  3/12 | loss train 0.0613 | loss val 0.0647 | acc val 97.92 % | lr 3.00e-04 | dt=155.3 s
[CNN_bn | AdEMAMix lr 3e-4 | seed 0]  epoque  4/12 | loss train 0.0446 | loss val 0.0546 | acc val 98.13 % | lr 3.00e-04 | dt=147.7 s
[CNN_bn | AdEMAMix lr 3e-4 | seed 0]  epoque  5/12 | loss train 0.0328 | loss val 0.0499 | acc val 98.40 % | lr 3.00e-04 | dt=136.1 s
[CNN_bn | AdEMAMix lr 3e-4 | seed 0]  epoque  6/12 | loss train 0.0251 | loss val 0.0460 | acc val 98.43 % | lr 3.00e-04 | dt=143.0 s
[CNN_bn | AdEMAMix lr 3e-4 | seed 0]  epoque  7/12 | loss train 0.0183 | loss val 0.0469 | acc val 98.60 % | lr 3.00e-04 | dt=150.5 s
[CNN_bn | AdEMAMix lr 3e-4 | seed 0]  epoque  8/12 | loss train 0.0134 | loss val 0.0443 | acc val 98.67 % | lr 3.00e-04 | dt=150.3 s
[CNN_bn | AdEMAMix lr 3e-4 | seed 0]  epoque  9/12 | loss train 0.0092 | loss val 0.0507 | acc val 98.62 % | lr 3.00e-04 | dt=130.6 s
[CNN_bn | AdEMAMix lr 3e-4 | seed 0]  epoque 10/12 | loss train 0.0060 | loss val 0.0543 | acc val 98.45 % | lr 3.00e-04 | dt=157.3 s
[CNN_bn | AdEMAMix lr 3e-4 | seed 0]  epoque 11/12 | loss train 0.0040 | loss val 0.0549 | acc val 98.60 % | lr 3.00e-04 | dt=157.2 s
[CNN_bn | AdEMAMix lr 3e-4 | seed 0]  epoque 12/12 | loss train 0.0025 | loss val 0.0617 | acc val 98.55 % | lr 3.00e-04 | dt=160.2 s
-- fini : CNN_bn | AdEMAMix lr 3e-4 en 30.6 min

== CNN_bn | AdEMAMix lr 1e-3 + WSD
[CNN_bn | AdEMAMix lr 1e-3 + WSD | seed 0]  loss initiale : 4.4690  (log(10) = 2.3026)
[CNN_bn | AdEMAMix lr 1e-3 + WSD | seed 0]  epoque  1/12 | loss train 0.4655 | loss val 0.1035 | acc val 96.88 % | lr 1.00e-03 | dt=158.1 s
[CNN_bn | AdEMAMix lr 1e-3 + WSD | seed 0]  epoque  2/12 | loss train 0.0694 | loss val 0.0715 | acc val 97.90 % | lr 1.00e-03 | dt=127.1 s
[CNN_bn | AdEMAMix lr 1e-3 + WSD | seed 0]  epoque  3/12 | loss train 0.0449 | loss val 0.0539 | acc val 98.35 % | lr 1.00e-03 | dt=107.7 s
[CNN_bn | AdEMAMix lr 1e-3 + WSD | seed 0]  epoque  4/12 | loss train 0.0332 | loss val 0.0532 | acc val 98.43 % | lr 1.00e-03 | dt=142.2 s
[CNN_bn | AdEMAMix lr 1e-3 + WSD | seed 0]  epoque  5/12 | loss train 0.0237 | loss val 0.0492 | acc val 98.53 % | lr 1.00e-03 | dt=164.9 s
[CNN_bn | AdEMAMix lr 1e-3 + WSD | seed 0]  epoque  6/12 | loss train 0.0176 | loss val 0.0519 | acc val 98.52 % | lr 1.00e-03 | dt=139.3 s
[CNN_bn | AdEMAMix lr 1e-3 + WSD | seed 0]  epoque  7/12 | loss train 0.0119 | loss val 0.0601 | acc val 98.42 % | lr 1.00e-03 | dt=138.7 s
[CNN_bn | AdEMAMix lr 1e-3 + WSD | seed 0]  epoque  8/12 | loss train 0.0090 | loss val 0.0445 | acc val 98.92 % | lr 1.00e-03 | dt=155.9 s
[CNN_bn | AdEMAMix lr 1e-3 + WSD | seed 0]  epoque  9/12 | loss train 0.0069 | loss val 0.0803 | acc val 98.20 % | lr 1.00e-03 | dt=144.3 s
[CNN_bn | AdEMAMix lr 1e-3 + WSD | seed 0]  epoque 10/12 | loss train 0.0091 | loss val 0.0572 | acc val 98.58 % | lr 5.93e-04 | dt=141.6 s
[CNN_bn | AdEMAMix lr 1e-3 + WSD | seed 0]  epoque 11/12 | loss train 0.0034 | loss val 0.0567 | acc val 98.70 % | lr 2.36e-04 | dt=161.7 s
[CNN_bn | AdEMAMix lr 1e-3 + WSD | seed 0]  epoque 12/12 | loss train 0.0013 | loss val 0.0583 | acc val 98.75 % | lr 0.00e+00 | dt=154.6 s
-- fini : CNN_bn | AdEMAMix lr 1e-3 + WSD en 29.7 min

Temps total : 90.8 min


Meilleure epoch en validation sur 1 seed :
  modele       | optimiseur                   | acc val         | loss val          | epoch
  CNN_bn       | AdamW lr 1e-3 + WSD          | 98.70 +/- 0.00 % | 0.0411 +/- 0.0000 | [11]
  CNN_bn       | AdEMAMix lr 3e-4             | 98.67 +/- 0.00 % | 0.0443 +/- 0.0000 | [8]
  CNN_bn       | AdEMAMix lr 1e-3 + WSD       | 98.92 +/- 0.00 % | 0.0445 +/- 0.0000 | [8]
```