"""
MNIST : comparer plusieurs modeles et plusieurs optimiseurs, sur plusieurs seed.

Lancer :  uv run python -m src.s03_mnist.mnist
          uv run python -m src.s03_mnist.mnist --seeds 5 --epochs 9 --processus 4
          uv run python -m src.s03_mnist.mnist --sans-sauvegarde

Les combinaisons (modele, optimiseur) passent une par une. Pour chacune, les seed
tournent en parallele, chacune dans son propre processus, sur son propre coeur.

Les poids de chaque run (meilleure epoch en validation) sont sauvegardes des qu'il finit dans
weights/mnist/<modele>/<optimiseur>/<epochs>ep_seed<n>.npz

Pour recuperer un modele entraine (demo, interface) : charger("mlp_256", "AdamW lr 1e-3", epochs=5),
qui recharge les poids s'ils existent deja (meme s'ils viennent d'une comparaison), et sinon
entraine puis sauvegarde au meme endroit.

Refactoré a l'aide de l'IA générative pour ajouter le chargement / sauvegarde des poids
"""

import argparse
import math
import multiprocessing
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from src.s00_autograd_and_tensors.autograd import BasicTensor, no_grad
from src.s01_module_and_init.module import BasicModule, BasicParameter
from src.s01_module_and_init.module_saving import save, load
from src.s02_optimizer.optimizer import SGD, MomentumGradient, AdamW, AdEMAMix, Optimizer
from src.s02_optimizer.lr_scheduler import LrScheduler
from src.s03_mnist.common_modeles import MnistModelFactory, MnistSchedulerFactory
from src.s03_mnist.donnees import charger_mnist
from src.s03_mnist.utils import split, BasicDataLoader

# Le decoupage train / validation est le meme pour tous les runs : seuls l'initialisation
# et l'ordre des batchs changent d'une graine a l'autre.
SEED_SPLIT = 42
VALIDATION_PROP = 0.1

EPOCHS = 12
BATCH_SIZE = 128
NB_SEEDS = 5

DEFAULT_SEED = 0

# weights/ a la racine du projet
DOSSIER_POIDS = Path(__file__).resolve().parents[2] / "weights" / "mnist"


# ---------------------------------------------------------------------------
# Donnees
# ---------------------------------------------------------------------------

def preparer_donnees(val_fraction: float = VALIDATION_PROP, data_seed: int = SEED_SPLIT) -> dict:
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
# Entrainement et evaluation
# ---------------------------------------------------------------------------

def train_une_epoch(model: BasicModule,
                    loader: BasicDataLoader,
                    optimizer: Optimizer,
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
                     modele_factory: Callable[[float, float, np.random.Generator], BasicModule] = MnistModelFactory.mlp_256,
                     optim_factory: Callable[[Iterable[BasicParameter], int], Optimizer] = lambda p, t: AdamW(p, learning_rate=1e-3),
                     scheduler_factory: Callable[[Optimizer, int], LrScheduler] | None = None,
                     epochs: int = EPOCHS,
                     batch_size: int = BATCH_SIZE,
                     seed: int = DEFAULT_SEED,
                     loss_fn=BasicTensor.cross_entropy,
                     restaurer_meilleur: bool = False,
                     verbose: bool = True,
                     prefixe: str = "",
                     progression: Callable[[int, int], None] | None = None
                     ):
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
    :param restaurer_meilleur: bool
        Si true, le modele renvoyé a les poids de la meilleure epoch (plus petite loss de validation,
        comme meilleure_epoch) au lieu de ceux de la derniere.
    :param verbose: bool
        Affiche les infos
    :param prefixe: str
        Ajoute au debut de chaque ligne affichee (pour runs en parallele)
    :param progression: (epoch_finie, epochs) -> None
        Fct appellée a la fin de chaque epoch, ou None
    :return (modele, historique):
        l'historique etant une liste de dicts, un par epoque
    """

    rng = np.random.default_rng(seed)
    model = modele_factory(donnees["moyenne"], donnees["ecart_type"], rng)

    x_train, y_train = donnees["train"]
    train_loader = BasicDataLoader(x_train, y_train, batch_size=batch_size, rng=rng)

    # shuffle inutile pour valider + on peut utiliser de plus gros batchs
    val_loader = BasicDataLoader(*donnees["val"], batch_size=1024, shuffle=False)

    total_step = epochs * math.ceil(len(x_train) / batch_size)
    optimizer = optim_factory(model.parameters(), total_step)
    scheduler = scheduler_factory(optimizer, total_step) if scheduler_factory is not None else None

    if verbose:
        loss_init, _ = evaluer(model, val_loader, loss_fn)
        print(f"{prefixe}  loss initiale : {loss_init:.4f}  (log(10) = {math.log(10):.4f})", flush=True)

    historique = []
    meilleure_loss_val, meilleur_etat = math.inf, None

    for epoch in range(epochs):
        t0 = time.perf_counter_ns()
        loss_train = train_une_epoch(model, train_loader, optimizer, loss_fn, scheduler)
        t1 = time.perf_counter_ns()
        dt = (t1 - t0) / 1_000_000  # en ms

        loss_val, acc_val = evaluer(model, val_loader, loss_fn)

        historique.append({"epoch": epoch + 1, "loss_train": loss_train,
                           "loss_val": loss_val, "acc_val": acc_val})

        # copie des poids avec state dict
        if restaurer_meilleur and loss_val < meilleure_loss_val:
            meilleure_loss_val, meilleur_etat = loss_val, model.state_dict()

        if verbose:
            print(f"{prefixe}  epoque {epoch + 1:>2}/{epochs} | loss train {loss_train:.4f} "
                  f"| loss val {loss_val:.4f} | acc val {100 * acc_val:.2f} % "
                  f"| lr {optimizer.learning_rate:.2e} | dt={dt / 1000:.1f} s", flush=True)

        if progression is not None:
            progression(epoch + 1, epochs)

    if meilleur_etat is not None:
        model.load_state_dict(meilleur_etat)
        if verbose:
            print(f"{prefixe} weight restaurés : epoque {meilleure_epoch(historique)['epoch']}", flush=True)

    return model, historique


def meilleure_epoch(historique: list[dict]) -> dict:
    """Epoch avec la plus petite loss de validation"""
    return min(historique, key=lambda h: h["loss_val"])


# ---------------------------------------------------------------------------
# Modele entraine : recharge depuis le disque, ou entraine puis sauvegarde
# ---------------------------------------------------------------------------

def _factory(nom_modele: str) -> Callable[[float, float, np.random.Generator], BasicModule]:
    """Factory de MnistModelFactory a partir de son nom ("mlp_256", "CNN_bn", ...)."""
    factory = getattr(MnistModelFactory, nom_modele, None)
    if factory is None or nom_modele.startswith("_"):
        disponibles = [nom for nom in vars(MnistModelFactory) if not nom.startswith("_")]
        raise KeyError(f"Modele '{nom_modele}' inconnu. Disponibles : {disponibles}")
    return factory


def charger(nom_modele: str,
            nom_optim: str = "AdamW lr 1e-3",
            epochs: int = 5,
            seed: int = DEFAULT_SEED,
            retrain: bool = False,
            verbose: bool = True,
            progression: Callable[[int, int], None] | None = None) -> BasicModule:
    """
    Charge le modele entrainé en mode eval.

    - Si les poids existent deja, les charge directement (qu'ils viennent de charger() ou d'une comparaison)
    - sinon ou si retrain, entraine et sauvegarde la meilleure epoch en validation

    Les poids sont sauvegardés sous (voir chemin_poids) :
        weights/mnist/<nom_modele>/<nom_optim>/<epochs>ep_seed<seed>.npz


    :param nom_modele:
        nom d'une fonction de MnistModelFactory. ex : "mlp_256", "CNN_bn" etc
    :param nom_optim:
        nom d'une entree de OPTIMISEURS. ex : "AdamW lr 1e-3", "AdamW lr 1e-3 + WSD" etc
    :param epochs:
        nombre d'epochs si le modele doit etre entrainé
    :param seed:
        seed de l'entrainement si besoin
    :param retrain:
        re-entraine le modele meme si les poids existents
    :param verbose:
        print les etapes d'entrainement
    :param progression:
            (epoch_finie, epochs) -> None, fct appelee a chaque fin d'epoch si le modele doit etre entraine
    :return:
        le modele entrainé et en mode eval
    """
    factory = _factory(nom_modele)
    fabrique_optim, fabrique_scheduler = _optimiseur(nom_optim)
    chemin = chemin_poids(nom_modele, nom_optim, epochs, seed)

    if chemin.exists() and not retrain:
        model = factory(0.0, 1.0, np.random.default_rng(seed))

        try:
            load(model, chemin)

        except (RuntimeError, ValueError) as erreur:
            raise RuntimeError(f"{chemin.name} does not match factory '{nom_modele}' "
                               f"Did you change the architecture ? Retry with retrain=True.") from erreur
        if verbose:
            print(f"Loaded weight from {chemin}", flush=True)
    else:
        donnees = preparer_donnees()
        model, _ = entrainer_modele(donnees, factory, fabrique_optim, fabrique_scheduler,
                                    epochs=epochs, seed=seed, restaurer_meilleur=True, verbose=verbose,
                                    progression=progression)
        save(model, chemin)
        if verbose:
            print(f"Saved weight (path: {chemin})", flush=True)

    model.eval()
    return model


def get_trained_mnist(epochs: int = 5, seed: int = DEFAULT_SEED, verbose: bool = True) -> BasicModule:
    """
    MLP 256 entraine pour la demo (interface.py), en mode eval.
    Recharge les poids s'ils existent, sinon entraine (~30 s) puis sauvegarde. Voir charger().
    """
    return charger("mlp_256", "AdEMAMix lr 1e-3 + WSD", epochs=epochs, seed=seed, verbose=verbose)


# -----------------------------------------------------------------------
# Optimiseurs disponibles + combinaisons de modeles et d'optim à tester
# -----------------------------------------------------------------------

cosinus = MnistSchedulerFactory.cosinus
warmup_cosinus = MnistSchedulerFactory.warmup_cosinus
wsd = MnistSchedulerFactory.wsd

# nom -> (fn(params, pas_total) -> optimiseur, fn(optimiseur, pas_total) -> scheduler ou None). None : lr constant
# Ne pas commenter d'entree ici (charger() en a besoin pour reentrainer). Commenter /  choisir dans OPTIMISEURS_A_TESTER
OPTIMISEURS = {
    "SGD lr 0.1":                 (lambda p, t: SGD(p, learning_rate=0.1), None),
    "SGD lr 0.1 + cos":           (lambda p, t: SGD(p, learning_rate=0.1), cosinus),

    "Momentum 0.9 lr 0.01":       (lambda p, t: MomentumGradient(p, learning_rate=0.01, momentum=0.9), None),
    "Momentum 0.9 lr 0.01 + cos": (lambda p, t: MomentumGradient(p, learning_rate=0.01, momentum=0.9), cosinus),

    "AdamW lr 1e-3":              (lambda p, t: AdamW(p, learning_rate=1e-3), None),
    "AdamW lr 1e-3 + warmup/cos": (lambda p, t: AdamW(p, learning_rate=1e-3), warmup_cosinus),
    "AdamW lr 1e-3 + WSD":        (lambda p, t: AdamW(p, learning_rate=1e-3), wsd),

    # lr reduit pour compenser alpha, et schedulers internes (alpha, beta3) sur l'entrainement
    "AdEMAMix lr 3e-4":           (lambda p, t: AdEMAMix(p, learning_rate=3e-4, alpha=8.0, t_alpha=t, t_beta=t), None),
    "AdEMAMix lr 2e-4 + cos":     (lambda p, t: AdEMAMix(p, learning_rate=2e-4, alpha=8.0, t_alpha=t, t_beta=t), warmup_cosinus),
    "AdEMAMix lr 1e-3 + WSD":     (lambda p, t: AdEMAMix(p, learning_rate=1e-3, alpha=8.0, t_alpha=t, t_beta=t), wsd),
}


def _optimiseur(nom_optim: str):
    """(fabrique_optim, fabrique_scheduler) depuis optim a partir des noms."""
    try:
        return OPTIMISEURS[nom_optim]
    except KeyError:
        raise KeyError(f"Optimiseur '{nom_optim}' inconnu. Disponibles : {list(OPTIMISEURS)}") from None


# Truc que main() lance
MODELES_A_TESTER = [
    "lineaire",
    "mlp_256",
    # "mlp_512_256",
    "mlp_bottleneck",
    # "mlp_huge",
    "CNN_classique",
    #"CNN_bn",
]

OPTIMISEURS_A_TESTER = [
    "SGD lr 0.1",
    # "SGD lr 0.1 + cos",
     "Momentum 0.9 lr 0.01",
    # "Momentum 0.9 lr 0.01 + cos",
    # "AdamW lr 1e-3",
    # "AdamW lr 1e-3 + warmup/cos",
    "AdamW lr 1e-3 + WSD",
    "AdEMAMix lr 3e-4",
    # "AdEMAMix lr 2e-4 + cos",
    "AdEMAMix lr 1e-3 + WSD",
]


def nom_fichier(texte: str) -> str:
    """
    Converti vers un nom de fichier
    ex : "AdamW lr 1e-3 + WSD" -> "AdamW_lr_1e-3_WSD"
    """
    return re.sub(r"[^A-Za-z0-9.\-]+", "_", texte).strip("_")


def chemin_poids(nom_modele: str, nom_optim: str, epochs: int, seed: int) -> Path:
    """
    Emplacement des poids d'un entrainement
    Format weights/mnist/<modele>/<optimiseur>/<epochs>ep_seed<n>.npz
    """
    return DOSSIER_POIDS / nom_fichier(nom_modele) / nom_fichier(nom_optim) / f"{epochs}ep_seed{seed}.npz"


# ---------------------------------------------------------------------------
# Parallelisme -> processus par run (modele, optimiseur, seed)
# ---------------------------------------------------------------------------

# Chaque processus charge le dataset dans la var globale, plutot que reload le dataset a chaque fois
_DONNEES = None


def _init_processus():
    global _DONNEES
    _DONNEES = preparer_donnees()


def _lancer_un_run(nom_modele: str, nom_optim: str, seed: int, epochs: int, sauvegarder: bool):
    """
    Lance un run dans son process
    Passer les noms des modele et de l'optim

    :return:
        (nom_modele, nom_optim, seed, historique, chemin des poids ou None)
    """
    fabrique_optim, fabrique_scheduler = _optimiseur(nom_optim)

    model, historique = entrainer_modele(_DONNEES, _factory(nom_modele), fabrique_optim, fabrique_scheduler,
                                         epochs=epochs, seed=seed, restaurer_meilleur=True,
                                         prefixe=f"[{nom_modele} | {nom_optim} | seed {seed}]")

    chemin = save(model, chemin_poids(nom_modele, nom_optim, epochs, seed)) if sauvegarder else None

    return nom_modele, nom_optim, seed, historique, chemin


def choisir_nb_processus(nb_runs: int, demande: int | None) -> int:
    """
    Par defaut : 1 processus/run avec  un coeur libre pour le systeme.
    Previent si on demande plus de processus que de coeurs.
    """
    nb_coeurs = os.cpu_count() or 1
    nb = demande if demande is not None else max(1, min(nb_runs, nb_coeurs - 1))
    nb = min(nb, nb_runs)  # inutile d'avoir plus de processus que de runs

    if nb > nb_coeurs:
        print(f"WARNING : {nb} process for {nb_coeurs} corse. Process will share core. "
              f"Each run might be longer and epoch time won't be comparable ", file=sys.stderr, flush=True)

    elif nb == nb_coeurs:
        print(f"WARNING : {nb} process {nb_coeurs} cores. No free cores "
              f"Computer might struggle during training.", file=sys.stderr, flush=True)

    return nb


# -----------------------------------------------------------------------
# Comparaison des modeles
# -----------------------------------------------------------------------

def afficher_resultats(historiques: dict, nb_seeds: int) -> None:
    """Meilleure epoch pour chaque seed de chaque combinaison, + moyenne et ecart-type."""

    print(f"\n\nMeilleure epoch en validation sur {nb_seeds} seed :")
    print(f"  {'modele':<14} | {'optimiseur':<28} | {'acc val':<15} | {'loss val':<17} | epoch")

    for (nom_modele, nom_optim), par_seed in historiques.items():
        meilleures = [meilleure_epoch(par_seed[seed]) for seed in sorted(par_seed)]

        acc = np.array([m["acc_val"] for m in meilleures])
        loss = np.array([m["loss_val"] for m in meilleures])

        epochs = [m["epoch"] for m in meilleures]

        print(f"  {nom_modele:<12} | {nom_optim:<28} | {100 * acc.mean():5.2f} +/- {100 * acc.std():4.2f} % "
              f"| {loss.mean():.4f} +/- {loss.std():.4f} | {epochs}")


def main():
    # NOTE : Partie multi-threading faite a l'aide de l'IA générative car je n'ai pas encore vu ca
    parser = argparse.ArgumentParser(description="Compare modeles et optimiseurs sur MNIST, sur plusieurs seed.")
    parser.add_argument("--seeds", type=int, default=NB_SEEDS, help="nombre de seed par combinaison")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--processus", type=int, default=None,
                        help="nombre de seed en parallele (defaut : une par seed, sans depasser coeurs - 1)")
    parser.add_argument("--sans-sauvegarde", action="store_true",
                        help="ne pas ecrire les poids des runs dans weights/mnist/")

    args = parser.parse_args()

    # Chaque processus sur un coeur
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

    combinaisons = [(nom_modele, nom_optim) for nom_modele in MODELES_A_TESTER for nom_optim in OPTIMISEURS_A_TESTER]
    nb_processus = choisir_nb_processus(args.seeds, args.processus)
    print(f"{len(combinaisons)} combinaisons l'une apres l'autre, {args.seeds} seed chacune, "
          f"{nb_processus} seed en parallele, {args.epochs} epoques\n", flush=True)

    # historiques[(modele, optimiseur)][seed] = historique
    historiques = {}
    debut = time.perf_counter()

    # charge qu'une fois mnist par process
    with ProcessPoolExecutor(max_workers=nb_processus, initializer=_init_processus,
                             mp_context=multiprocessing.get_context("spawn")) as pool:

        for nom_modele, nom_optim in combinaisons:
            print(f"\n== {nom_modele} | {nom_optim}", flush=True)
            debut_combinaison = time.perf_counter()

            # toutes les seed d'un coup
            futures = [pool.submit(_lancer_un_run, nom_modele, nom_optim, seed, args.epochs,
                                   not args.sans_sauvegarde)
                       for seed in range(args.seeds)]

            historiques[(nom_modele, nom_optim)] = {}

            for future in as_completed(futures):

                _, _, seed, historique, chemin = future.result()
                historiques[(nom_modele, nom_optim)][seed] = historique

                if chemin is not None:
                    print(f"   poids seed {seed} -> {chemin}", flush=True)

            print(f"-- fini : {nom_modele} | {nom_optim} en "
                  f"{(time.perf_counter() - debut_combinaison) / 60:.1f} min", flush=True)

    print(f"\nTemps total : {(time.perf_counter() - debut) / 60:.1f} min", flush=True)
    afficher_resultats(historiques, args.seeds)


if __name__ == "__main__":
    main()