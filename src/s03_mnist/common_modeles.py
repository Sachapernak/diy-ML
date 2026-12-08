from src.s01_module_and_init.init import Init
from src.s01_module_and_init.layers import (
    Sequential, Flatten, Normalize, Linear, ReLU,
    Unsqueeze, Conv2D, MaxPool2D, BatchNorm2D
)

from src.s02_optimizer.lr_scheduler import (
    LinearScheduler, CosineScheduler,
    SequentialScheduler, WSDScheduler
)


class MnistModelFactory:

    @staticmethod
    def lineaire(moyenne, ecart_type, rng):
        """
        Regression logistique basique comme baseline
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

    @staticmethod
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

    @staticmethod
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

    @staticmethod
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

    @staticmethod
    def mlp_huge(moyenne, ecart_type, rng):
        return Sequential(
            Flatten(),
            Normalize(moyenne, ecart_type),
            Linear(784, 1024, rng=rng),
            ReLU(),
            Linear(1024, 10, rng=rng, init=Init.lecun_),
        )

    @staticmethod
    def CNN_classique(moyenne, ecart_type, rng):
        return Sequential(
            Normalize(moyenne, ecart_type),
            Unsqueeze(1),  # (B, 28, 28) -> (B, 1, 28, 28)
            Conv2D(1, 8, 3, padding_size=1, rng=rng),  # -> (B, 8, 28, 28)
            ReLU(),
            MaxPool2D(),  # -> (B, 8, 14, 14)
            Conv2D(8, 16, 3, padding_size=1, rng=rng),  # -> (B, 16, 14, 14)
            ReLU(),
            MaxPool2D(),  # -> (B, 16, 7, 7)
            Flatten(),  # -> (B, 784)
            Linear(16 * 7 * 7, 10, rng=rng, init=Init.lecun_),  # -> (B, 10)
        )

    @staticmethod
    def CNN_bn(moyenne, ecart_type, rng):
        return Sequential(
            Normalize(moyenne, ecart_type),
            Unsqueeze(1),  # (B, 1, 28, 28)
            Conv2D(1, 16, 3, padding_size=1, rng=rng, bias=False),  # (B, 16, 28, 28)
            BatchNorm2D(16),
            ReLU(),
            MaxPool2D(),  # (B, 16, 14, 14)
            Conv2D(16, 32, 3, padding_size=1, rng=rng, bias=False),  # (B, 32, 14, 14)
            BatchNorm2D(32),
            ReLU(),
            MaxPool2D(),  # (B, 32, 7, 7)
            Flatten(),  # (B, 1568)
            Linear(32 * 7 * 7, 10, rng=rng, init=Init.lecun_),  # (B, 10)
        )


class MnistSchedulerFactory:

    @staticmethod
    def cosinus(optimizer, total_step):
        return CosineScheduler(optimizer, total_iters=total_step, eta_min=0.0)

    @staticmethod
    def warmup_cosinus(optimizer, total_step, part_warmup=0.05):
        """Warmup lineaire sur 5% des pas, puis cosinus sur le reste"""
        warmup = max(1, int(part_warmup * total_step))
        return SequentialScheduler(optimizer,
                                   [LinearScheduler(optimizer, start_factor=0.1, total_iters=warmup),
                                    CosineScheduler(optimizer, total_iters=total_step - warmup)],
                                   milestones=[warmup])

    @staticmethod
    def wsd(optimizer, total_step, part_warmup=0.05, part_decay=0.2):
        """Warmup sur 5% des step, reste, puis descente en 1 - sqrt sur les 20% derniers."""
        return WSDScheduler(optimizer, total_steps=total_step,
                            warmup_steps=max(1, int(part_warmup * total_step)),
                            decay_steps=int(part_decay * total_step),
                            decay_shape="1-sqrt")