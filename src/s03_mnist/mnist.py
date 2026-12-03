"""
MNIST : comparer plusieurs modeles et plusieurs optimiseurs, sur plusieurs seed.

Lancer :  uv run python -m src.s03_mnist.mlp_mnist
          uv run python -m src.s03_mnist.mlp_mnist --seeds 5 --epochs 9 --processus 4

Les combinaisons (modele, optimiseur) passent une par une. Pour chacune, les seed
tournent en parallele, chacune dans son propre processus, sur son propre coeur.
"""

import argparse
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Callable, Any, Iterable

import numpy as np

from src.s01_module_and_init.module import BasicParameter
from src.s00_autograd_and_tensors.autograd import BasicTensor, no_grad
from src.s01_module_and_init.init import Init
from src.s01_module_and_init.layers import Sequential, Flatten, Normalize, Linear, ReLU, Unsqueeze, Conv2D, MaxPool2D, \
    BatchNorm2D
from src.s01_module_and_init.module import BasicModule
from src.s02_optimizer.optimizer import SGD, MomentumGradient, AdamW, AdEMAMix, Optimizer
from src.s02_optimizer.lr_scheduler import (LrScheduler, LinearScheduler, CosineScheduler,
                                         SequentialScheduler, WSDScheduler)
from src.s03_mnist.donnees import charger_mnist
from src.s03_mnist.utils import split, BasicDataLoader

# Le decoupage train / validation est le meme pour tous les runs : seuls l'initialisation
# et l'ordre des batchs changent d'une graine a l'autre.
SEED_SPLIT = 42
VALIDATION_PROP = 0.1

EPOCHS = 12
BATCH_SIZE = 128
NB_SEEDS = 1

DEFAULT_SEED = 0


# ---------------------------------------------------------------------------
# Donnees
# ---------------------------------------------------------------------------

def preparer_donnees(val_fraction: float = 0.1, data_seed=SEED_SPLIT) -> dict:
    """
    Charge MNIST, met de cote une validation, et calcule les statistiques de normalisation
    sur la partie entrainement uniquement.
    """
    x_train, y_train, x_test, y_test = charger_mnist()
    x_train, y_train, x_val, y_val = split(x_train, y_train, percent=val_fraction,
                                           rng=np.random.default_rng(data_seed))
    return {
        "train": (x_train, y_train),
        "val": (x_val, y_val),
        "test": (x_test, y_test),
        "moyenne": float(np.mean(x_train)),
        "ecart_type": float(np.std(x_train)),
    }


# ---------------------------------------------------------------------------
# Modeles : fn(moyenne, ecart_type, rng) -> modele
#
# Factory pour pouvoir renseigner moyenne et std plus tard
# ---------------------------------------------------------------------------

def lineaire(moyenne, ecart_type, rng):
    """
    Regression lineaire basique comme baseline
    :param moyenne: moyenne du dataset
    :param ecart_type: ecart-type du dataset
    :param rng: generateur de rng numpy
    :return: modèle de regression linéaire
    """
    return Sequential(
        Flatten(),
        Normalize(moyenne, ecart_type),
        Linear(784, 10, rng=rng, init=Init.lecun_),
    )


def mlp_256(moyenne, ecart_type, rng):
    """
    Petit MLP avec un seul hidden layer 784 -> 256 -> 10
    :param moyenne: moyenne du dataset
    :param ecart_type: ecart type du dataset
    :param rng: generateur de rng numpy
    :return: mlp avec un hidden layer de 256 neuron
    """
    return Sequential(
        Flatten(),
        Normalize(moyenne, ecart_type),
        Linear(784, 256, rng=rng),
        ReLU(),
        # HE marche mieux pour une couche suivie d'une ReLU, lecun est mieux pour la derniere couche
        Linear(256, 10, rng=rng, init=Init.lecun_),
    )


def mlp_512_256(moyenne, ecart_type, rng):
    """
    MLP plus gros avec deux hidden layer 784 -> 512 -> 256 -> 10
    :param moyenne: moyenne du dataset
    :param ecart_type: ecart type du dataset
    :param rng: generateur de rng numpy
    :return: mlp avec deux hidden layer
    """
    return Sequential(
        Flatten(),
        Normalize(moyenne, ecart_type),
        Linear(784, 512, rng=rng),
        ReLU(),
        Linear(512, 256, rng=rng),
        ReLU(),
        Linear(256, 10, rng=rng, init=Init.lecun_),
    )

def mlp_bottleneck(moyenne, ecart_type, rng):
    return Sequential(
        Flatten(),
        Normalize(moyenne, ecart_type),
        Linear(784, 8, rng=rng),
        ReLU(),
        Linear(8, 256, rng=rng),
        ReLU(),
        Linear(256, 10, rng=rng, init=Init.lecun_),
    )

def mlp_huge(moyenne, ecart_type, rng):
    return Sequential(
        Flatten(),
        Normalize(moyenne, ecart_type),
        Linear(784, 1024, rng=rng),
        ReLU(),
        Linear(1024, 10, rng=rng, init=Init.lecun_),
    )

def CNN_classique(moyenne, ecart_type, rng):
    return Sequential(
        Normalize(moyenne, ecart_type),
        Unsqueeze(1),                                                         # (B, 28, 28) -> (B, 1, 28, 28)
        Conv2D(1, 8, 3, padding_size=1, rng=rng),  # -> (B, 8, 28, 28)
        ReLU(),
        MaxPool2D(),                                                           # -> (B, 8, 14, 14)
        Conv2D(8, 16, 3, padding_size=1, rng=rng),  # -> (B, 16, 14, 14)
        ReLU(),
        MaxPool2D(),                                                           # -> (B, 16, 7, 7)
        Flatten(),                                                             # -> (B, 784)
        Linear(16 * 7 * 7, 10, rng=rng, init=Init.lecun_),  # -> (B, 10)
    )

def CNN_bn(moyenne, ecart_type, rng):
    return Sequential(
        Normalize(moyenne, ecart_type),
        Unsqueeze(1),                                                                       # (B, 1, 28, 28)
        Conv2D(1, 16, 3, padding_size=1, rng=rng, bias=False),   # (B, 16, 28, 28)
        BatchNorm2D(16),
        ReLU(),
        MaxPool2D(),                                                                        # (B, 16, 14, 14)
        Conv2D(16, 32, 3, padding_size=1, rng=rng, bias=False),  # (B, 32, 14, 14)
        BatchNorm2D(32),
        ReLU(),
        MaxPool2D(),                                                        # (B, 32, 7, 7)
        Flatten(),                                                          # (B, 1568)
        Linear(32 * 7 * 7, 10, rng=rng, init=Init.lecun_),       # (B, 10)
    )


# ---------------------------------------------------------------------------
# Schedulers : fn(optimiseur, pas_total) -> scheduler
# ---------------------------------------------------------------------------

def cosinus(optimizer, total_step):
    return CosineScheduler(optimizer, total_iters=total_step, eta_min=0.0)


def warmup_cosinus(optimizer, total_step, part_warmup=0.05):
    """Warmup lineaire sur 5% des pas, puis cosinus sur le reste"""
    warmup = max(1, int(part_warmup * total_step))
    return SequentialScheduler(optimizer,
                               [LinearScheduler(optimizer, start_factor=0.1, total_iters=warmup),
                                CosineScheduler(optimizer, total_iters=total_step - warmup)],
                               milestones=[warmup])


def wsd(optimizer, total_step, part_warmup=0.05, part_decay=0.2):
    """Warmup sur 5% des step, reste, puis descente en 1 - sqrt sur les 20% derniers."""
    return WSDScheduler(optimizer, total_steps=total_step,
                        warmup_steps=max(1, int(part_warmup * total_step)),
                        decay_steps=int(part_decay * total_step),
                        decay_shape="1-sqrt")


# ---------------------------------------------------------------------------
# Entrainement et evaluation
# ---------------------------------------------------------------------------

def train_une_epoch(model: BasicModule,
                    loader: BasicDataLoader,
                    optimizer,
                    loss_fn,
                    scheduler: LrScheduler | None = None) -> float:
    """
    Entraine un modèle sur l'entièreté du dataset, une fois
    :param model: model a entrainer
    :param loader: dataloader pour les batchs
    :param optimizer: optimizer a utiliser
    :param loss_fn: fonction de loss a utiliser
    :param scheduler: scheduler de lr, avance d'un pas apres chaque optimizer.step() (None : lr constant)
    :return: la losse moyenne de l'epoch
    """
    model.train()
    somme, n = 0.0, 0
    for x, y in loader:
        loss = loss_fn(model(BasicTensor(x)), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        # Ponderation par la taille du batch car le dernier batch est plus petit
        somme += float(loss.data) * len(x)
        n += len(x)
    return somme / n


def evaluer(model: BasicModule, loader: BasicDataLoader, loss_fn) -> tuple[float, float]:
    """
    Evalue le model sur le jeu de données de validation
    :param model: modele a evaluer
    :param loader: dataloader pour les batchs de validation
    :param loss_fn: fonction de loss a utiliser
    :return: loss moyenne + accuracy du modèle sur le jeu de validation
    """
    model.eval()
    somme, justes, n = 0.0, 0, 0
    with no_grad():
        for x, y in loader:
            logits = model(BasicTensor(x))
            somme += float(loss_fn(logits, y).data) * len(x)
            justes += int((logits.data.argmax(axis=-1) == y).sum())
            n += len(x)
    model.train()
    return somme / n, justes / n


def entrainer_modele(donnees: dict,
                     modele_factory: Callable[[float, float, np.random.Generator], BasicModule] = mlp_256,
                     optim_factory: Callable[[Iterable[BasicParameter],
                                              float, ], Optimizer] = lambda p, t: AdamW(p, learning_rate=1e-3),
                     scheduler_factory: Callable[[Optimizer, int], LrScheduler] | None = None,
                     epochs: int = EPOCHS,
                     batch_size: int = BATCH_SIZE,
                     seed: int = DEFAULT_SEED,
                     loss_fn=BasicTensor.cross_entropy,
                     verbose: bool = True,
                     prefixe: str = ""):
    """
    Entraine un modele avec un optimiseur pour une seed specifique.

    :param donnees: dict
        Contient les données d'entrainement et de validation
    :param modele_factory: (moyenne, ecart_type, rng) -> modele
        Instancie le modele
    :param optim_factory: (params, pas_total) -> optimiseur
        pas_total sert aux schedulers internes d'AdEMAMix (alpha et beta3)
    :param scheduler_factory:
        (optimiseur, pas_total) -> scheduler de lr, ou None pour un lr constant
    :param epochs: int
        Nombre d'epochs d'entrainement
    :param batch_size: int
        Taille des batchs
    :param seed: int
        Seed a utiliser
    :param loss_fn:
        fonction de loss a utiliser
    :param verbose: bool
        Affiche les infos
    :param prefixe: str
        Ajoute au debut de chaque ligne affichee (pour runs en parallele)
    :return (modele, historique):
        l'historique etant une liste de dicts, un par epoque
    """

    rng = np.random.default_rng(seed)
    model = modele_factory(donnees["moyenne"], donnees["ecart_type"], rng)

    x_train, y_train = donnees["train"]
    train_loader = BasicDataLoader(x_train, y_train, batch_size=batch_size, rng=rng)

    # shuffle inutile pour valider et on peut utilisr de plus gros batchs
    val_loader = BasicDataLoader(*donnees["val"], batch_size=1024, shuffle=False)

    total_step = epochs * math.ceil(len(x_train) / batch_size)
    optimizer = optim_factory(model.parameters(), total_step)
    scheduler = scheduler_factory(optimizer, total_step) if scheduler_factory is not None else None

    if verbose:
        loss_init, _ = evaluer(model, val_loader, loss_fn)
        print(f"{prefixe}  loss initiale : {loss_init:.4f}  (log(10) = {math.log(10):.4f})", flush=True)

    historique = []

    for epoch in range(epochs):
        t0 = time.perf_counter_ns()
        loss_train = train_une_epoch(model, train_loader, optimizer, loss_fn, scheduler)
        t1 = time.perf_counter_ns()
        dt = (t1 - t0) / 1_000_000  # en ms

        loss_val, acc_val = evaluer(model, val_loader, loss_fn)

        historique.append({"epoch": epoch + 1, "loss_train": loss_train,
                           "loss_val": loss_val, "acc_val": acc_val})
        if verbose:
            print(f"{prefixe}  epoque {epoch + 1:>2}/{epochs} | loss train {loss_train:.4f} "
                  f"| loss val {loss_val:.4f} | acc val {100 * acc_val:.2f} % "
                  f"| lr {optimizer.learning_rate:.2e} | dt={dt / 1000:.1f} s", flush=True)

    return model, historique


def meilleure_epoch(historique: list[dict]) -> dict:
    """Epoch avec la plus petite loss de validation"""
    return min(historique, key=lambda h: h["loss_val"])


# -----------------------------------------------------------------------
# Combinaisons de modeles et d'optim à tester
# -----------------------------------------------------------------------

MODELES = {
    #"lineaire": lineaire,
    #"mlp 256": mlp_256,
    # "mlp 512-256": mlp_512_256,
    # "mlp botteneck" : mlp_bottleneck,
    # "mlp huge" : mlp_huge,
    #"CNN": CNN_classique,
    "CNN_bn" : CNN_bn,
}

# nom -> (fn(params, pas_total) -> optimiseur, fn(optimiseur, pas_total) -> scheduler ou None)
# None : lr constant
OPTIMISEURS = {
    #"SGD lr 0.1":                 (lambda p, t: SGD(p, learning_rate=0.1), None),
    #"SGD lr 0.1 + cos":           (lambda p, t: SGD(p, learning_rate=0.1), cosinus),

    #"Momentum 0.9 lr 0.01":       (lambda p, t: MomentumGradient(p, learning_rate=0.01, momentum=0.9), None),
    #"Momentum 0.9 lr 0.01 + cos": (lambda p, t: MomentumGradient(p, learning_rate=0.01, momentum=0.9), cosinus),

    #"AdamW lr 1e-3":              (lambda p, t: AdamW(p, learning_rate=1e-3), None),
    #"AdamW lr 1e-3 + warmup/cos": (lambda p, t: AdamW(p, learning_rate=1e-3), warmup_cosinus),
    "AdamW lr 1e-3 + WSD":        (lambda p, t: AdamW(p, learning_rate=1e-3), wsd),

    # lr reduit pour compenser alpha, et schedulers internes (alpha, beta3) sur l'entrainement
    "AdEMAMix lr 3e-4":           (lambda p, t: AdEMAMix(p, learning_rate=3e-4, alpha=8.0, t_alpha=t, t_beta=t), None),
    #"AdEMAMix lr 2e-4 + cos":     (lambda p, t: AdEMAMix(p, learning_rate=2e-4, alpha=8.0, t_alpha=t, t_beta=t), warmup_cosinus),
    "AdEMAMix lr 1e-3 + WSD":     (lambda p, t: AdEMAMix(p, learning_rate=1e-3, alpha=8.0, t_alpha=t, t_beta=t), wsd),
}

# ---------------------------------------------------------------------------
# Parallelisme -> processus par run (modele, optimiseur, seed)
# ---------------------------------------------------------------------------

# Chaque processus charge le dataset dans la var globale, plutot que reload le dataset a chaque fois
_DONNEES = None


def _init_processus():
    global _DONNEES
    _DONNEES = preparer_donnees(val_fraction=VALIDATION_PROP, data_seed=SEED_SPLIT)


def _lancer_un_run(nom_modele: str, nom_optim: str, seed: int, epochs: int):
    """
    Un run complet dans son un propre thread.
    Passer les noms du modele et de l'optim pas les fcts
    """
    fabrique_optim, fabrique_scheduler = OPTIMISEURS[nom_optim]
    _, historique = entrainer_modele(_DONNEES, MODELES[nom_modele], fabrique_optim, fabrique_scheduler,
                                     epochs=epochs, seed=seed,
                                     prefixe=f"[{nom_modele} | {nom_optim} | seed {seed}]")
    return nom_modele, nom_optim, seed, historique


def choisir_nb_processus(nb_runs: int, demande: int | None) -> int:
    """
    Par defaut : un processus/run, en laissant un coeur libre pour le systeme.
    Previent si on demande plus de processus que de coeurs.
    """
    nb_coeurs = os.cpu_count() or 1
    nb = demande if demande is not None else max(1, min(nb_runs, nb_coeurs - 1))
    nb = min(nb, nb_runs)  # inutile d'avoir plus de processus que de runs

    if nb > nb_coeurs:
        print(f"ATTENTION : {nb} processus pour {nb_coeurs} coeurs logiques. Les processus vont se "
              f"partager les coeurs : chaque run sera plus lent, et les temps par epoque ne seront pas "
              f"comparables a un run seul.", file=sys.stderr, flush=True)
    elif nb == nb_coeurs:
        print(f"ATTENTION : {nb} processus pour {nb_coeurs} coeurs logiques, aucun coeur libre : "
              f"le PC risque de ramer pendant l'entrainement.", file=sys.stderr, flush=True)
    return nb


# ---------------------------------------------------------------------------
# Modele pre-entraine pour la demo en live
# ---------------------------------------------------------------------------

def get_trained_mnist(epochs: int = 5, seed: int = DEFAULT_SEED, verbose: bool = True) -> BasicModule:
    """
    Entraine et renvoie le MLP 256 avec la meilleure configuration trouvee
    (AdamW, lr 1e-3, 7 epoques), en mode eval. Reentraine a chaque appel.
    """
    donnees = preparer_donnees(val_fraction=VALIDATION_PROP, data_seed=SEED_SPLIT)
    model, _ = entrainer_modele(donnees, mlp_256, lambda p, t: AdamW(p, learning_rate=1e-3),
                                epochs=epochs, seed=seed, verbose=verbose)
    model.eval()
    return model


# -----------------------------------------------------------------------
# Test des differents modèles
# -----------------------------------------------------------------------


if __name__ == "__main__":
    # NOTE : Partie multi-threading faite a l'aide de l'IA générative car je n'ai pas encore vu ca
    parser = argparse.ArgumentParser(description="Compare modeles et optimiseurs sur MNIST, sur plusieurs seed.")
    parser.add_argument("--seeds", type=int, default=NB_SEEDS, help="nombre de seed par combinaison")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--processus", type=int, default=None,
                        help="nombre de seed en parallele (defaut : une par seed, sans depasser coeurs - 1)")
    args = parser.parse_args()

    # Chaque processus sur un coeur
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

    combinaisons = [(nom_modele, nom_optim) for nom_modele in MODELES for nom_optim in OPTIMISEURS]
    nb_processus = choisir_nb_processus(args.seeds, args.processus)
    print(f"{len(combinaisons)} combinaisons l'une apres l'autre, {args.seeds} seed chacune, "
          f"{nb_processus} seed en parallele, {args.epochs} epoques\n", flush=True)

    # historiques[(modele, optimiseur)][graine] = historique
    historiques = {}
    debut = time.perf_counter()

    # charge qu'une fois mnist
    with ProcessPoolExecutor(max_workers=nb_processus, initializer=_init_processus,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        for nom_modele, nom_optim in combinaisons:
            print(f"\n== {nom_modele} | {nom_optim}", flush=True)
            debut_combinaison = time.perf_counter()

            # fait toutes les seed d'un coup
            futures = [pool.submit(_lancer_un_run, nom_modele, nom_optim, seed, args.epochs)
                       for seed in range(args.seeds)]
            historiques[(nom_modele, nom_optim)] = {}
            for future in as_completed(futures):
                _, _, seed, historique = future.result()
                historiques[(nom_modele, nom_optim)][seed] = historique

            print(f"-- fini : {nom_modele} | {nom_optim} en "
                  f"{(time.perf_counter() - debut_combinaison) / 60:.1f} min", flush=True)

    print(f"\nTemps total : {(time.perf_counter() - debut) / 60:.1f} min", flush=True)

    resultats = []
    for (nom_modele, nom_optim), par_graine in historiques.items():
        meilleures = [meilleure_epoch(par_graine[seed]) for seed in sorted(par_graine)]
        acc = np.array([m["acc_val"] for m in meilleures])
        loss = np.array([m["loss_val"] for m in meilleures])
        epochs = [m["epoch"] for m in meilleures]
        resultats.append((nom_modele, nom_optim, acc, loss, epochs))

    # affichage de la meilleure epoch pour chaque seed pour chaque combinaison de modele et optim, + moyenne et ecart-type
    print(f"\n\nMeilleure epoch en validation sur {args.seeds} seed :")
    print(f"  {'modele':<12} | {'optimiseur':<28} | {'acc val':<15} | {'loss val':<17} | epoch")

    for nom_modele, nom_optim, acc, loss, epochs in resultats:
        print(f"  {nom_modele:<12} | {nom_optim:<28} | {100 * acc.mean():5.2f} +/- {100 * acc.std():4.2f} % "
              f"| {loss.mean():.4f} +/- {loss.std():.4f} | {epochs}")

