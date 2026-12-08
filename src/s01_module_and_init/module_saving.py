from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np

from src.s01_module_and_init.module import BasicModule


def _chemin_npz(path: Path | str) -> Path:
    """
        ajoute .npz a la fin si il y est pas deja
    """
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_name(path.name + ".npz")

    return path


def save(module: BasicModule, path: Path | str) -> Path:
    """
    Sauvegarde le state_dict du module dans un fichier .npz.
    Ecrit d'abord dans un fichier tmp.npz

    :param module:
        le module à sauvegarder
    :param path:
        chemin du fichier
    :return:
        le chemin ecrit
    """
    path = _chemin_npz(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_name(path.name + ".tmp.npz")
    try:
        np.savez(temp, **module.state_dict())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)

    return path


def load(module: BasicModule, path: Path | str, strict: bool = True) -> BasicModule:
    """
    Charge le .npz créé avec save() dans un BasicModule.


    :param module:
        le module a charger
    :param path:
        chemin du fichier
    :param strict:
        si True raise une erreur en cas de clés manquantes ou en trop
        sinon charge les clé commune et renvoit un warning
    :return:
        module chargé
    """
    path = _chemin_npz(path)

    with np.load(path, allow_pickle=False) as fichier:
        state_dict = {cle: fichier[cle] for cle in fichier.files} # force le chargement de toutes les clés

    missing, unexpected = module.load_state_dict(state_dict, strict=strict)

    if missing or unexpected:
        warnings.warn(f"Partially loaded {path.name} :"
                      f"\n Missing keys (unmodified) : {sorted(missing)}"
                      f"\n Ignored keys : {sorted(unexpected)}",
                      stacklevel=2)

    return module