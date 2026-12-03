import math
from abc import ABC, abstractmethod
from unittest import case

from sympy.strategies.core import switch


class LrScheduler(ABC):

    def __init__(self, optimizer):
        self.optimizer = optimizer

        self.base_lr = optimizer.initial_lr

        self.last_lr = None
        self.step_count = 0

    @abstractmethod
    def get_lr(self):
        ...

    def get_last_lr(self):
        return self.last_lr


    def step(self):
        self.step_count += 1
        self._appliquer_lr()


    def _appliquer_lr(self):
        lr = self.get_lr()
        self.last_lr = lr
        self.optimizer.learning_rate = lr


    @staticmethod
    def compute_total_step(batch_size, n_epochs, x_train):
        return n_epochs * math.ceil(len(x_train) / batch_size)


class LinearScheduler(LrScheduler):
    def __init__(self,
                 optimizer,
                 start_factor = 1/3,
                 end_factor = 1.0,
                 total_iters = 5):

        if total_iters < 1:
            raise ValueError("total_iters must be strictly positive")

        super().__init__(optimizer)

        self.start_factor = start_factor
        self.end_factor = end_factor
        self.total_iters = total_iters

        self._appliquer_lr()

    def get_lr(self):

        fact = (self.end_factor - self.start_factor) * min(self.step_count / self.total_iters, 1.0) + self.start_factor
        lr = self.base_lr * fact
        return lr


class CosineScheduler(LrScheduler):
    """
        lr(t) = eta_min + (base_lr - eta_min) * (1 + cos(pi * t / t_max)) / 2

    """

    def __init__(self,
                 optimizer,
                 total_iters: int,
                 eta_min: float = 0.0):
        if total_iters < 1:
            raise ValueError("t_max must be strictly positive")
        if eta_min < 0:
            raise ValueError("eta_min cannot be negative")

        super().__init__(optimizer)
        self.t_max = total_iters
        self.eta_min = eta_min
        self._appliquer_lr()

    def get_lr(self):
        t = min(self.step_count, self.t_max)
        return self.eta_min + (self.base_lr - self.eta_min) * (1 + math.cos(math.pi * t / self.t_max)) / 2


class SequentialScheduler(LrScheduler):
    """
    Enchaine plusieurs schedulers : schedulers[0] jusqu'a milestones[0], puis schedulers[1]....
    Equivalent au SequentialLR de PyTorch.

    Exemple:
        warmup = LinearScheduler(optim, start_factor=0.1, total_iters=100)
        cosinus = CosineScheduler(optim, total_iters=total - 100)
        sched = SequentialScheduler(optim, [warmup, cosinus], milestones=[100])

    """

    def __init__(self, optimizer,
                 schedulers: list,
                 milestones: list[int]):
        """
        Enchaine plusieurs scheduler

        :param optimizer:
            optimizer commun à utiliser
        :param schedulers:
            liste de schedulers, déjà instanciés
        :param milestones:
            listes des etape qui font passer a l'autre scheduler

        """

        if len(schedulers) < 1:
            raise ValueError("You must have at least one scheduler")

        if len(milestones) != len(schedulers) - 1:
            raise ValueError(f"There must bet {len(schedulers) - 1} milestones for {len(schedulers)} schedulers, given {len(milestones)}")

        if any(b <= a for a, b in zip(milestones, milestones[1:])) or (milestones and milestones[0] < 1):
            raise ValueError(f"Milestones must be strictly increasing and >= 1, given : {milestones}")

        if any(s.optimizer is not optimizer for s in schedulers):
            raise ValueError("All schedulers must use the same optimizer")

        super().__init__(optimizer)

        self.schedulers = list(schedulers)
        self.milestones = list(milestones)
        self._appliquer_lr()

    def _get_current_scheduler_indices(self):
        """Index du scheduler courant + son pas de début."""
        i = 0

        while i < len(self.milestones) and self.step_count >= self.milestones[i]:
            i += 1

        debut = 0 if i == 0 else self.milestones[i - 1]

        return i, debut

    def get_lr(self):

        i, debut = self._get_current_scheduler_indices()

        current_scheduler = self.schedulers[i]
        current_scheduler.step_count = self.step_count - debut  # override le step_counter du scheduler

        return current_scheduler.get_lr()


class WSDScheduler(LrScheduler):
    """
    enchaine Warmup -> Stable -> Decay.

    Formes:
      - "linear" : 1 - p
      - "cosine" : (1 + cos(pi * p)) / 2
      - "1-sqrt" : 1 - sqrt(p)     (vite au debut, puis doucement)
    """

    FORMES = ("linear", "cosine", "1-sqrt")

    def __init__(self,
                 optimizer,
                 total_steps: int,
                 decay_steps: int,
                 warmup_steps: int = 0,
                 start_factor: float = 0.1,
                 final_factor: float = 0.0,
                 decay_shape: str = "linear"):
        """
        :param optimizer:
            optimiseur utilisé
        :param total_steps:
            nb de pas total (>= 1)
        :param decay_steps:
            nb de pas dédiés au decay (>= 0)
        :param warmup_steps:
            nb de pas dédiés au warmup (>= 0). (0 -> pas de warmup)
        :param start_factor:
            lr di premier pas du warmup
        :param final_factor:
            facteur du lr a la fin
        :param decay_shape:
            forme de la descente : "linear", "cosine" ou "1-sqrt"
        """
        self._verifier_entier(total_steps, "total_steps", minimum=1)
        self._verifier_entier(decay_steps, "decay_steps", minimum=0)
        self._verifier_entier(warmup_steps, "warmup_steps", minimum=0)

        if warmup_steps + decay_steps > total_steps:
            raise ValueError(f"warmup_steps ({warmup_steps}) + decay_steps ({decay_steps}) "
                             f"depasse total_steps ({total_steps})")
        if start_factor < 0 or final_factor < 0:
            raise ValueError(f"start_factor et final_factor doivent etre >= 0, "
                             f"recu {start_factor} et {final_factor}")
        if decay_shape not in self.FORMES:
            raise ValueError(f"decay_shape doit etre parmi {self.FORMES}, recu {decay_shape!r}")

        super().__init__(optimizer)
        self.total_steps = total_steps
        self.decay_steps = decay_steps
        self.warmup_steps = warmup_steps
        self.decay_debut = total_steps - decay_steps
        self.start_factor = start_factor
        self.final_factor = final_factor
        self.decay_shape = decay_shape
        self._appliquer_lr()

    @staticmethod
    def _verifier_entier(valeur, nom: str, minimum: int):
        if not isinstance(valeur, int):
            raise TypeError(f"{nom} must be a int")

        if valeur < minimum:
            raise ValueError(f"{nom} must be >= {minimum}, given {valeur}")

    def _facteur(self, t: int) -> float:
        # Warmup : de start_factor a 1
        if t < self.warmup_steps:
            return self.start_factor + (1 - self.start_factor) * t / self.warmup_steps

        # Stable
        if t < self.decay_debut or self.decay_steps == 0:
            return 1.0

        # Descente : p va de 0 (debut du decay) a 1 (fin), puis reste a 1
        p = min((t - self.decay_debut) / self.decay_steps, 1.0)

        match self.decay_shape:
            case "linear":
                descente = 1 - p
            case "cosine":
                descente = (1 + math.cos(math.pi * p)) / 2
            case "1-sqrt":
                descente = 1 - math.sqrt(p)
            case _:
                raise ValueError(f"Unknown decay shape. Must be in {self.FORMES}")

        return self.final_factor + (1 - self.final_factor) * descente

    def get_lr(self):
        return self.base_lr * self._facteur(self.step_count)

