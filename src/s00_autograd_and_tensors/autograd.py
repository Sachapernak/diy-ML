from __future__ import annotations

from contextlib import contextmanager
from functools import reduce
from typing import Callable

import numpy as np

_GRAD_ENABLED = True

@contextmanager
def no_grad():
    global _GRAD_ENABLED
    previous = _GRAD_ENABLED
    _GRAD_ENABLED = False
    try:
        yield
    finally:
        _GRAD_ENABLED = previous


# =============
# dtype par défaut
# =============
# Le type utilisé quand on crée un tensor sans préciser de dtype.
_DEFAULT_DTYPE = np.float32


def get_default_dtype():
    return _DEFAULT_DTYPE


def set_default_dtype(dtype):
    """
    Change le dtype par défaut des tensors créés ensuite.
    Seuls les flottants sont acceptés : un gradient n'a pas de sens sur des entiers.
    """
    global _DEFAULT_DTYPE
    dtype = np.dtype(dtype)
    if not np.issubdtype(dtype, np.floating):
        raise TypeError(f"Le dtype par défaut doit être flottant, pas {dtype}")
    _DEFAULT_DTYPE = dtype.type


@contextmanager
def default_dtype(dtype):
    """
    Change le dtype par défaut le temps d'un bloc, puis restaure l'ancien.

    ex :
        with default_dtype(np.float64):
            x = BasicTensor([1.0, 2.0])   # float64
    """
    previous = _DEFAULT_DTYPE
    set_default_dtype(dtype)
    try:
        yield
    finally:
        set_default_dtype(previous)


def unbroadcast(array: np.ndarray, shape) -> np.ndarray:
    """
    Fait l'inverse du broadcast en accumulant les résultats sur les axes restants

    ex:
       shape = (3,4) -----→ shape =(4,)
    [[1, 2, 5, 4],            [1+3+5, 2+1+3, 5+4+2, 4+4+6]    soit   [9, 6, 11, 14]
     [3, 1, 4, 4],
     [5, 3, 2, 6]]

        shape = (3,4) --------→ shape = (3, 1)
    [[1, 2, 5, 4],             [[1+2+5+4],                    soit   [[12],
     [3, 1, 4, 4],              [3+1+4+4],                            [12],
     [5, 3, 2, 6]]              [5+3+2+6]]                            [16]]

    """
    reduced_axis = array.ndim - len(shape)

    if reduced_axis < 0:
        raise ValueError("Shape too big !")

    for i in range(len(shape)):
        if shape[-i - 1] != 1 and shape[-i - 1] != array.shape[-i - 1]:
            raise ValueError(
                f"Given axis {len(shape) - i - 1} of size {shape[-i - 1]} is not compatible with {array.shape[-i - 1]}")

    # np.sum(array, (0,1,2,...)) fait la somme sur chaques axes
    reduced = np.sum(array, axis=tuple(range(reduced_axis)))

    to_reduce = tuple()
    for i in range(len(shape)):
        if shape[i] == 1:
            to_reduce += (i,)

    if len(to_reduce) > 0:
        reduced = np.sum(reduced, axis=to_reduce, keepdims=True)

    if reduced.shape != tuple(shape):
        raise ValueError("Unexpected shape")

    return reduced


class BasicTensor:
    data: np.ndarray
    grad: np.ndarray
    parents: list[BasicTensor]
    requires_grad: bool
    _backward: Callable[[], None] | None

    __array_priority__ = 1000  # pour eviter d'utiliser l'op numpy au lieu de celle du tensor

    def __init__(self, data, requires_grad=False, dtype=None):
        # dtype explicite, sinon le dtype par défaut (float32 sauf changement)
        self.data = np.asarray(data, dtype=dtype if dtype is not None else _DEFAULT_DTYPE)
        self.requires_grad = requires_grad
        self._backward = None  # La fonction de backward
        self.parents = []
        self.grad = None

    @staticmethod
    def _from_op(data):
        """
        Construit le résultat d'une op en gardant le dtype calculé par NumPy.
        """
        return BasicTensor(data, dtype=np.asarray(data).dtype)

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def ndim(self):
        return self.data.ndim

    def backward(self, retain_graph = False):
        """
        Fonction pour calculer le gradient

        Compatible uniquement avec les scalaires.

        Fonctionnement :

            1. On calcul l'ordre dans le graph de calcul
            2. On init le gradient à 1.0
            3. Pour chaque element dans l'ordre, on appelle sa fonction backward (si il en a une)
            4. On vide le graphe si retain_graph est a false -> t._backward = None et t.parents = []
               Permet d'eviter de remplir la mémoire avec les graphes des batchs précédents

        """

        if self.data.size != 1:
            raise ValueError("Backward only works for scalars")

        order = self._backward_order()

        for t in order:
            if t._backward is not None:
                t.grad = None

        self.grad = np.ones_like(self.data)

        for t in order:
            if t._backward is not None:
                t._backward()
                if not retain_graph:
                    t._backward = None
                    t.parents = []

    def zero_grad(self):
        self.grad = None

    def detach(self):
        return BasicTensor(self.data, requires_grad=False, dtype=self.data.dtype)

    @staticmethod
    def _needs_grad(*tensors):
        return _GRAD_ENABLED and any(t.requires_grad for t in tensors)



    # =============
    # Op avec symbol python
    # =============

    def __mul__(self, other):
        if not isinstance(other, BasicTensor):
            other = BasicTensor(other)

        # operation: multiplication
        op = lambda a, b: a * b

        data = op(self.data, other.data)

        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self, other):
            out.requires_grad = True
            out.parents = [self, other]

            # calcul gradient
            def _backward():
                # Fonction de backward pour mul qui calcul ∂L/∂a  =  ∂L/∂c * ∂c/∂a
                # On a :
                # - ∂L/∂a le gradient du parent,
                # - ∂L/∂c le gradient de out,
                # - ∂c/∂a la dérivée de c par rapport à a,
                # - c = a * b
                #
                # ∂(a*b)/∂a = b -> grad_parent = grad_out * data_other
                self._accumulate(unbroadcast(out.grad * other.data, self.data.shape))
                other._accumulate(unbroadcast(out.grad * self.data, other.data.shape))

            out._backward = _backward

        return out

    def __add__(self, other):
        if not isinstance(other, BasicTensor):
            other = BasicTensor(other)

        # operation : addition
        op = lambda a, b: a + b

        data = op(self.data, other.data)

        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self, other):
            out.requires_grad = True
            out.parents = [self, other]

            # calcul gradient
            def _backward():
                # Fonction de backward pour add : on ajoute le gradient du nouveau parent a ses deux parents
                # pour c = a + b le gradient est ∂L/∂a  =  ∂L/∂c * ∂c/∂a
                # avec ∂L/∂a le gradient du parent, ∂L/∂c le gradient de out et ∂c/∂a la dérivée de c par rapport à a
                # La dérivée locale vaut 1 ici, donc on a gradient parent = gradient enfant
                self._accumulate(unbroadcast(out.grad, self.data.shape))
                other._accumulate(unbroadcast(out.grad, other.data.shape))

            out._backward = _backward

        return out

    def __neg__(self):
        data = np.negative(self.data)

        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self):
            out.requires_grad = True
            out.parents = [self]

            def _backward():
                self._accumulate(np.negative(out.grad))

            out._backward = _backward

        return out

    def __sub__(self, other):
        if not isinstance(other, BasicTensor):
            other = BasicTensor(other)

        # operation : soustraction
        op = lambda a, b: a - b

        data = op(self.data, other.data)

        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self, other):
            out.requires_grad = True
            out.parents = [self, other]

            # calcul gradient
            def _backward():
                # a - b -> = a + (-b), seul b est passé en negatif du coup
                self._accumulate(unbroadcast(out.grad, self.data.shape))
                other._accumulate(unbroadcast(np.negative(out.grad), other.data.shape))

            out._backward = _backward

        return out

    def __matmul__(self, other):
        if not isinstance(other, BasicTensor):
            other = BasicTensor(other)

        op = lambda a, b: np.matmul(a, b)

        data = op(self.data, other.data)

        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self, other):
            out.requires_grad = True
            out.parents = [self, other]

            # calcul gradient
            #
            # grad_A = grad @ B.T
            # grad_B = A.T @ grad
            #
            # si a ou b sont des vect, les transforme en matrice "1D" pour que ca marche pareil
            def _backward():
                a = self.data
                b = other.data

                g = out.grad

                if b.ndim == 1:
                    b = b[:, None] # b passe en shape (shape_b, 1)
                    g = np.expand_dims(g, -1) # ajout d'un axe a g en dernière pos

                # promotion vers matrice pour que ca marche aussi pour les vect (1D)
                if a.ndim == 1:
                    a = a[None, :] # a passe en shape (1, shape_a)
                    g = np.expand_dims(g, -2) # ajout d'un axe a g en avant dernière pos



                self._accumulate(unbroadcast(np.matmul(g, np.swapaxes(b, -1, -2)),
                                             a.shape).reshape(self.shape))
                other._accumulate(unbroadcast(np.matmul(np.swapaxes(a, -1, -2), g),
                                              b.shape).reshape(other.shape))


            out._backward = _backward

        return out

    def __truediv__(self, other):
        if not isinstance(other, BasicTensor):
            other = BasicTensor(other)

        op = lambda a, b: np.divide(a, b)

        data = op(self.data, other.data)

        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self, other):
            out.requires_grad = True
            out.parents = [self, other]

            # calcul gradient
            #
            # grad_A = grad * 1/b
            # grad_B = grad * -a/b²

            def _backward():
                if self.requires_grad:
                    self._accumulate(unbroadcast(out.grad * (1 / other.data), self.data.shape))
                if other.requires_grad:
                    other._accumulate(
                        unbroadcast(out.grad * (-np.divide(self.data, np.power(other.data, 2))), other.data.shape))

            out._backward = _backward
        return out

    def __pow__(self, other):
        if not isinstance(other, BasicTensor):
            other = BasicTensor(other)

        op = lambda a, b: np.power(a, b)

        data = op(self.data, other.data)

        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self, other):

            out.requires_grad = True
            out.parents = [self, other]

            def _backward():
                # sensibilité de z :
                # a = ba^(b-1)
                # b = a^b * ln(a)
                if self.requires_grad:
                    self._accumulate(
                        unbroadcast(out.grad * other.data * np.power(self.data, np.subtract(other.data, 1)),
                                    self.data.shape))
                if other.requires_grad:
                    other._accumulate(unbroadcast(out.grad * out.data * np.log(self.data),
                                                  other.data.shape))

            out._backward = _backward

        return out

    # OP inversées
    def __radd__(self, other):
        return self.add(other)

    def __rmul__(self, other):
        return self.mul(other)

    def __rsub__(self, other):
        if not isinstance(other, BasicTensor):
            other = BasicTensor(other)
        return other.sub(self)  # other - self

    def __rtruediv__(self, other):
        if not isinstance(other, BasicTensor):
            other = BasicTensor(other)
        return other.div(self)  # other / self

    def __rmatmul__(self, other):
        if not isinstance(other, BasicTensor):
            other = BasicTensor(other)
        return other.matmul(self)

    def __rpow__(self, other):
        if not isinstance(other, BasicTensor):
            other = BasicTensor(other)
        return other.pow(self)

    # =============
    # OP de base
    # =============
    def mul(self, other):
        return self.__mul__(other)

    def add(self, other):
        return self.__add__(other)

    def sum(self, axis=None, keepdims=False):
        """
        Somme le long d'un axe (ou de tous si axis est None).
        """

        data = np.sum(self.data, axis=axis, keepdims=keepdims)

        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self):
            out.requires_grad = True
            out.parents = [self]

            def _backward():
                if axis is None:
                    # somme globale
                    grad_aligne = out.grad
                elif keepdims:
                    # shape deja alignee sur celle de l'entree
                    grad_aligne = out.grad
                else:
                    # on remet l'axe pour que le broadcast marche
                    grad_aligne = np.expand_dims(out.grad, axis)

                contribution = np.broadcast_to(grad_aligne, self.data.shape)

                self._accumulate(contribution.astype(self.data.dtype))

            out._backward = _backward

        return out

    def matmul(self, other):
        return self.__matmul__(other)

    def neg(self):
        return self.__neg__()

    def sub(self, other):
        return self.__sub__(other)

    def pow(self, other):
        return self.__pow__(other)

    def exp(self):
        """
        Exponentielle, element par element.
        """
        data = np.exp(self.data)

        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self):
            out.requires_grad = True
            out.parents = [self]

            def _backward():
                self._accumulate(out.grad * out.data)

            out._backward = _backward

        return out

    def div(self, other):
        return self.__truediv__(other)

    def maximum(self, other):
        if not isinstance(other, BasicTensor):
            other = BasicTensor(other)

        op = lambda a, b: np.maximum(a, b)

        data = op(self.data, other.data)

        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self, other):
            out.requires_grad = True
            out.parents = [self, other]

            def _backward():
                self._accumulate(unbroadcast(out.grad * (self.data > other.data), self.data.shape))
                other._accumulate(unbroadcast(out.grad * (other.data >= self.data), other.data.shape))

            out._backward = _backward

        return out

    def max(self, axis=None, keepdims=False):

        data = np.max(self.data, axis=axis, keepdims=keepdims)

        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self):
            out.requires_grad = True
            out.parents = [self]

            def _backward():
                if axis is None:
                    # max global, out.data et out.grad sont des scalaires
                    masque = (self.data == out.data)
                    contribution = out.grad * (masque / masque.sum())
                else:
                    # shape reduite alignée sur la shape d'entree
                    if keepdims:
                        data_alignee = out.data
                        grad_aligne = out.grad
                    else:
                        data_alignee = np.expand_dims(out.data, axis)
                        grad_aligne = np.expand_dims(out.grad, axis)

                    masque = (self.data == data_alignee)
                    contribution = grad_aligne * (masque / masque.sum(axis=axis, keepdims=True))

                self._accumulate(contribution.astype(self.data.dtype))

            out._backward = _backward

        return out

    def mean(self, axis=None, keepdims=False):
        if axis is None:
            n = self.data.size
        else:
            axes = axis if isinstance(axis, tuple) else (axis,)
            n = 1
            for a in axes:
                n *= self.data.shape[a]

        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def log(self):
        """
        ln, elem par elem
        """
        data = np.log(self.data)

        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self):
            out.requires_grad = True
            out.parents = [self]

            def _backward():
                self._accumulate(out.grad / self.data)

            out._backward = _backward

        return out

    # =============
    # Op complexes
    # =============

    def relu(self):

        data = np.maximum(0, self.data)

        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self):
            out.requires_grad = True
            out.parents = [self]

            def _backward():
                self._accumulate(out.grad * (self.data > 0))

            out._backward = _backward

        return out

    def ultra_naive_conv(self, kernel, stride, dilation):
        """
        Version ultra-naive de la convolution
        :param kernel: kernel de la conv de shape (..., kh, kw)
        :param stride: stride
        :param dilation: dilatation du kernel
        :return:
        """

        # convention pytorch
        h_in = self.shape[-2]
        w_in = self.shape[-1]

        k_shape = kernel.shape

        patchs_item = []

        i_range = range(0, h_in - (dilation[0] * (k_shape[-2] - 1)), stride[0])
        j_range = range(0, w_in -  (dilation[1] * (k_shape[-1] - 1)), stride[1])

        h_out = len(i_range)
        w_out = len(j_range)

        for i in i_range:
            for j in j_range:
                # (B, C, kernel_width * kernel_height)
                patch = BasicTensor.stack([self[..., i + i_k, j + j_k]  # 1 pixel pour chaque image et canal
                                           for i_k in range(0, k_shape[-2] * dilation[0], dilation[0])
                                            for j_k in range(0, k_shape[-1] *  dilation[1], dilation[1])], # shape (B, C)
                                          axis = -1)

                patchs_item.append(patch)
        # (h_out * w_out, B, C, kernel_width * kernel_height
        patchs = BasicTensor.stack(patchs_item)

        # shape = (h_out * w_out, B, C) puis reshape vers (h_out, w_out, B, C) avec (B, C) = self.shape[:-2]
        res = (patchs @ kernel.flatten(start_axis=0)).reshape(h_out, w_out, *self.shape[:-2])

        # On transpose pour paser de (h_out, w_out, b, c) a (b, c, h_out, w_out)
        return res.transpose((2, 3, 0, 1,))


    def cross_corr2d(self,
                     kernel:BasicTensor,
                     stride,
                     dilation ,
                     biais):
        """
        Calcul la cross-correlation en 2D pour les CNN

        :param kernel:
            les kernel a appliquer, de format (C_out, C_in, kernel_height, kernel_width)
            C_out sont les channel de sortie (l'image de sortie a C_out layer)
            C_in sont les channel d'entré (on a un filtre par layer de l'image d'entrée)
        :param stride:
            le nombre de case à sauter dans chaque direction d'image au format (hauteur, largeur)
        :param dilation:
            espace entre les point du kernel, de shape (hauteur, largeur)
        :param biais:
            biais a appliquer a chaque channel, format (C_out)
        :return:
            BasicTensor de shape (Batch, C_out, h_out, w_out)
        """

        h_in = self.shape[-2]
        w_in = self.shape[-1]

        k_h = kernel.shape[-2]
        k_w = kernel.shape[-1]


        h_out = (h_in - dilation[0] * (k_h - 1) - 1) // stride[0] + 1
        w_out = (w_in - dilation[1] * (k_w - 1) - 1) // stride[1] + 1

        x = self.transpose((0, 2, 3, 1)) # pour passer de (B, C, H, W) à (B, H, W, C) avant le matmult

        # pour chaque case du kernel ou calcul toutes ses valeurs d'un coup
        # l'astuce est que chaque poids s'applique sur une zone fixe qui fait la taille de la sortie et qui démare a
        # la position du poid dans le kernel
        #
        # ex :
        # [ 1 2 3 4 ]
        # [ 5 6 7 8 ]          [a b c]                     [1 2]        [2 3] (on a juste décalé d'1 a gauche
        # [ 9 1 2 3 ] avec K = [d e f] -> a s'applique sur [5 6], b sur [6 7]  dans l'image comme dans le res)
        # [ 4 5 6 7 ]          [g h i]
        #
        #
        # Pour prendre en compte la stride, on multiplie la "fin" de chaque morceau par la stride
        # et on utilise [ : : stride] pour préciser de combien on avance a chaque fois
        #
        # Pour la dilation, on multiplie le debut par la dilation
        #
        data = sum(x[...,
        u * dilation[0]: u * dilation[0] + stride[0] * (h_out - 1) + 1: stride[0],
        v * dilation[1]: v * dilation[1] + stride[1] * (w_out - 1) + 1: stride[1], :]
                   @ kernel[: , : , u, v].T  # Si on a plusieurs canaux on passe par @
                   for u in range(0, k_h) for v in range(0, k_w)
                ) # Format (B, h_out, w_out, c_out)

        if biais is not None:
            data = data + biais # on a (..., c_out), or le biais doit s'ajouter a chaque canal
                                # numpy transforme biais de shape (C_out) en (1, 1, 1, C_out) tout seul

        out = data.transpose((0, 3, 1, 2)) # format (B, c_out, h_out, w_out)

        return out

    def cross_corr2d_im2col(self,
               kernel: BasicTensor,
               stride,
               dilation,
               biais):
        """
        Fait la cross correlation via la méthode im2col, plus rapide d'environ 20% mais K fois plus de mémoire

        :param kernel:
            les kernel a appliquer, de format (C_out, C_in, kernel_height, kernel_width)
            C_out sont les channel de sortie (l'image de sortie a C_out layer)
            C_in sont les channel d'entré (on a un filtre par layer de l'image d'entrée)
        :param stride:
            le nombre de case à sauter dans chaque direction d'image au format (hauteur, largeur)
        :param dilation:
            espace entre les point du kernel, de shape (hauteur, largeur)
        :param biais:
            biais a appliquer a chaque channel, format (C_out)
        :return:
            BasicTensor de shape (Batch, C_out, h_out, w_out)
        """

        h_in = self.shape[-2]
        w_in = self.shape[-1]

        k_h = kernel.shape[-2]
        k_w = kernel.shape[-1]

        h_out = (h_in - dilation[0] * (k_h - 1) - 1) // stride[0] + 1
        w_out = (w_in - dilation[1] * (k_w - 1) - 1) // stride[1] + 1

        # Kernel (C_out, C_in, kernel_height, kernel_width) -> (C_out, C_in * kernel_height * kernel_width)
        # En notant K = k_h * k_w ca donne (C_out, C_in * K)
        k = kernel.flatten(start_axis = 1)


        # image (B, C, H, W) -> ([K, [B, C, h_out, w_out]])
        data = (self[...,
                    u * dilation[0]: u * dilation[0] + stride[0] * (h_out - 1) + 1: stride[0],
                    v * dilation[1]: v * dilation[1] + stride[1] * (w_out - 1) + 1: stride[1],]
                   for u in range(0, k_h) for v in range(0, k_w)
                )

        stacked = BasicTensor.stack(data, axis = -1) # converti en un tensor (B, C, h_out, w_out, K)
        stacked = stacked.transpose((0, 2, 3, 1, 4)) # passage en (B, h_out, w_out, C, K)
        flat = stacked.flatten(start_axis = 3) # Devient (B, w_out, h_out, C*K)

        # (B, w_out, h_out, C_in*K) @ (C_out, C_in * K).T ->  donne (B, h_out, w_out, C_out)
        out = flat @ k.T

        if biais is not None:
            out = out + biais # ajout du biais

        return out.transpose((0, 3, 1, 2)) # passage vers (B, C_out, h_out, w_out)

    def cross_corr2d_fused(self,
                           kernel: BasicTensor,
                           stride,
                           dilation,
                           biais : BasicTensor | None):
        """
        cross correlation 2D fait avec forward et backward entièrement en numpy sans créer
        de noeud intermediaire dans le DAG de l'autograd

        Beaucoup plus rapide que cross_corr2d 'classique' et plus rapide que cross_corr2d_im2col.
        Demande K fois la mémoire de cross_corr2d.
        """
        x = self.data  # (B, C_in, H, W)
        w = kernel.data  # (C_out, C_in, k_h, k_w)

        B, c_in, h_in, w_in = x.shape

        c_out, kc_in,k_h, k_w = w.shape

        if kc_in != c_in:
            raise ValueError("Kernel shape[1] doesn't match input shape[1]")

        K = k_h * k_w
        h_out = (h_in - dilation[0] * (k_h - 1) - 1) // stride[0] + 1
        w_out = (w_in - dilation[1] * (k_w - 1) - 1) // stride[1] + 1

        def tranche(u, v):
            """index de la zone couverte par la case (u, v) du noyau sur les 2 derniers axes."""
            return (...,
                    slice(u * dilation[0], u * dilation[0] + stride[0] * (h_out - 1) + 1, stride[0]),
                    slice(v * dilation[1], v * dilation[1] + stride[1] * (w_out - 1) + 1, stride[1]))

        # ---------- forward ----------
        cols = np.empty((B, h_out, w_out, c_in, K), dtype = x.dtype)

        # Slice de l'image pour chaque elem du kernel
        for u in range(0, k_h):
            for v in range(0, k_w):
                # On récup la tranche (B, C_in, h_out, w_out), qu'on transforme en (B, h_out, w_out, C_in)
                # et on la met a l'index de la case du Kernel : (B, h_out, w_out, C_in, K)
                cols[..., u * k_w + v ] = x[tranche(u, v)].transpose(0, 2, 3, 1)

        # kernel applatit (C_out, C_in, k_h, k_w) -> (C_out, c_in * K) on applatit
        w_plat = w.reshape((c_out,c_in * K))

        # (B, h_out, w_out, C_in, K) -> (B, h_out, w_out, C_in·K) on applatit aussi
        cols_plat = cols.reshape((B, h_out, w_out, c_in * K))

        data = cols_plat @ w_plat.T # renvoit (B, h_out, w_out, c_out)

        # Ajout du biais
        if biais is not None:
            data += biais.data

        # passage en (B, c_out, h_out, w_out) pour la sortie
        data = data.transpose((0,3,1,2))

        out = BasicTensor._from_op(data)

        # ----------- backward ------------

        parents = [t for t in (self, kernel, biais) if t is not None]
        if BasicTensor._needs_grad(*parents):
            out.requires_grad = True
            out.parents = parents

            def _backward():
                g = out.grad.transpose((0, 2, 3, 1)) # inverse du dernier transpose

                # === Recup du biais, on somme tout sauf le dernier axe (C_out,) car on a un biais/channel
                g_biais = np.sum(g, axis = tuple(range(g.ndim - 1)))

                # === Recup du Kernel
                g_plat = g.reshape(B*h_out*w_out, c_out)
                backw_cols_plat = cols_plat.reshape(B*h_out*w_out, c_in * K)

                # g viens de cols_plat @ w_plat.T -> pour recup kernel on fait grad.T @ backw_cols_plat
                backw_w = g_plat.T @ backw_cols_plat
                backw_w = backw_w.reshape(w.shape) # on revient a la shape du kernel de base (C_out, C_in, k_h, k_w)

                # === Recup de l'image
                # g viens de cols_plat @ w_plat.T => cols -> g @ w_plat
                g_cols = g @ w_plat # les slices (B, h_out, w_out, C_in * K)
                g_cols = g_cols.reshape((B, h_out, w_out, c_in, K))

                # inverse de la Slice
                g_x = np.zeros_like(x)
                for u in range(0, k_h):
                    for v in range(0, k_w):
                        # la 'tranche' entière de l'image devient la col du gradient
                        g_x[tranche(u,v)] += g_cols[..., u * k_w + v].transpose((0, 3, 1, 2))

                # === distrib vers les parents
                self._accumulate(g_x)
                kernel._accumulate(backw_w)

                if biais is not None:
                    biais._accumulate(g_biais)

            out._backward = _backward

        return out


    def max_pool2d(self,
                     kernel:tuple = (2, 2),
                     stride = None,
                     dilation= (1,1) ,):
        """
        Fait un max pool en 2D suivant un kernel

        :param kernel:
            tuple decrivant la taille du kernel du max pool
        :param stride:
            le nombre de case à sauter dans chaque direction d'image au format (hauteur, largeur).
            Si 'None', elle devient égale au kernel pour eviter que deux zone se chevauche.
        :param dilation:
            espace entre les point du kernel, de shape (hauteur, largeur)
        :return:
            BasicTensor de shape (Batch, C, h_out, w_out)
        """

        if stride is None:
            stride = kernel

        h_in = self.shape[-2]
        w_in = self.shape[-1]

        k_h = kernel[0]
        k_w = kernel[1]

        h_out = (h_in - dilation[0] * (k_h - 1) - 1) // stride[0] + 1
        w_out = (w_in - dilation[1] * (k_w - 1) - 1) // stride[1] + 1

        # meme chose qu'avec le cross_corr2d
        data = (self[...,
        u * dilation[0]: u * dilation[0] + stride[0] * (h_out - 1) + 1: stride[0],
        v * dilation[1]: v * dilation[1] + stride[1] * (w_out - 1) + 1: stride[1],]
                   for u in range(0, k_h) for v in range(0, k_w)
                )

        # reduce pour faire le maximum deux à deux
        out = reduce(BasicTensor.maximum, data)

        return out


    def lse(self, axis=-1, keepdims=False):
        """
        Log Sum Exp stable : log(sum(exp(x))) sur un axe

        Utilisation du log-sum-exp trick pour eviter que ca explose.
        Soustraire le max ne change pas le grad car LSE dépend pas du max choisi
        """
        max_logits = np.max(self.data, axis=axis, keepdims=True)

        out = self.sub(max_logits).exp().sum(axis=axis, keepdims=True).log().add(max_logits)

        if not keepdims:
            out = out.squeeze(axis)
        return out

    def naive_softmax(self):
        """
        Fait softmax de version naive. Pose problème avec des logits grands
        -> Préférer stable ou log softmax
        """
        self_exp = self.exp()
        return self_exp.div(self_exp.sum(axis=-1, keepdims=True))

    def stable_softmax(self):
        """
        Version du softmax qui casse pas avec les logits grand.
        Résultat entre [0, 1], mais peut underflow
        -> Utile pour calculer les vraies probabilitiés
        """
        # Recup de la valeur max
        max_logits = np.max(self.data, axis=-1, keepdims=True)

        # Soustraction du max (les vals valent <= 0, donc e^x <= 1)
        exp_logits = self.sub(max_logits).exp()

        # Calcule du softmax normal
        return exp_logits.div(exp_logits.sum(axis=-1, keepdims=True))

    def log_softmax(self, axis=-1):
        """
        Version stable pour logits grand et petit
        Renvoie la log-probabilitée entre (-inf, 0], sans underflow et overflow
        Permet de transformer des logits en des proba
        -> Utile pour le calcul de loss
        """
        return self.sub(self.lse(axis=axis, keepdims=True))

    # =============
    # Losses
    # =============

    def naive_cross_entropy(self, target):
        # H(P,Q) = - Sum ( log( Q(x) ) * P(x) )
        # P(x) : vrai proba
        # Q(x) : ce qu'on à calculé
        # Pour prendre en compte les batchs on fait mean(H(P,Q))

        return self.log().mul(target).sum(axis=-1).neg().mean()

    def cross_entropy(self, target):
        """
        Cross entropy moyenne entre logits et cible.

        Accepte deux format :
          - Indice de la classe, entier de shape logits.shape[:-1]
            ex : [1, 2], equivalent à [[0, 1, 0] , [0, 0, 1]] en one-hot
          - deja en one-hot ou des probabilités : floats de la même shape que les logits.

        """
        # recuperation de l'array numpy
        cible = target.data if isinstance(target, BasicTensor) else np.asarray(target)

        # Cas 1 : indices de classe -> on a un des int -> On prend direct la log-proba de la bonne classe
        if np.issubdtype(cible.dtype, np.integer):
            # check si l'indice est pas negatif
            if cible.shape != self.shape[:-1]:
                raise ValueError(f"indices de shape {cible.shape}, attendu {self.shape[:-1]} "
                                 f"(la shape des logits {self.shape} sans le dernier axe)")

            nb_classes = self.shape[-1]

            # check si ca rentre dans les bonr
            if cible.size and (cible.min() < 0 or cible.max() >= nb_classes):
                raise IndexError(f"indices de classe hors de [0, {nb_classes - 1}]")

            # calcul les log_probas de chaque logits et reshape en tableau 2D
            log_probas = self.log_softmax().reshape(-1, nb_classes)
            # reshape en tableau 2d
            indices = cible.reshape(-1)

            # calcul la log proba de la bonne classe de chaque truc
            return log_probas[np.arange(len(indices)), indices].neg().mean()


        # Cas 2 avec dejà des one-hot ou probas, de même shape que les logits
        if not isinstance(target, BasicTensor):
            target = BasicTensor(target)

        if self.shape != target.shape:
            raise ValueError(f"cible de shape {target.shape}, logits de shape {self.shape}. La cible doit "
                             f"être soit un one-hot de la même shape, soit des indices entiers de shape "
                             f"{self.shape[:-1]}.")

        # H(P,Q) = - Sum ( log_softmax( Q(x) ) * P(x) )
        # P(x) : vrai proba
        # Q(x) : logits
        return self.log_softmax().mul(target).sum(axis=-1).neg().mean()

    def mse_loss(self, target):
        if not isinstance(target, BasicTensor):
            target = BasicTensor(target)

        if self.shape != target.shape:
            raise ValueError(f"target shape: {target.shape} dont match this logits shape : {self.shape}")
        return self.sub(target).pow(2).mean()


    # =============
    # OP de forme
    # =============


    @property
    def shape(self):
        return self.data.shape

    @property
    def size(self):
        return self.data.size

    def reshape(self, *shape):
        """
        Passe change la shape du tensor vers une autre, tant que c'est compatible
        """
        # Change la shape, tant qu'elle est compatible
        data = self.data.reshape(*shape)
        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self):
            out.requires_grad = True
            out.parents = [self]

            def _backward():
                # Meme grad, juste reshape
                self._accumulate(out.grad.reshape(self.data.shape))

            out._backward = _backward

        return out

    def flatten(self, start_axis=1):
        """
        Aplatit toutes les dimensions à partir de start_axis.
        Par defaut, garde l'axe du batch et applatit vers un tableau 2D : (B, C, H, W) -> (B, C.H.W)
        """
        # (B, C, H, W) -> (B, C*H*W) par défaut
        return self.reshape(*self.data.shape[:start_axis], -1)

    def expand_dims(self, axis):
        """
        Ajoute un axe à la pos indiquée en emballant dans une nouvelle dim
        ( [a,b,c] -> [[a,b,c]] par exemple)

        Ex : a = (2, 3)
        - a.expand_dims(0) -> (1, 2, 3)
        - a.expand_dims(-1) -> (2, 3, 1)
        """
        return self.reshape(np.expand_dims(self.data, axis).shape)

    def squeeze(self, axis=None):
        """
        Supprime un axe de taille 1 (tous ou celui donnée en param)
        ([[a,b,c]] -> [a,b,c] par exemple)

        Ex : a = (1, 2, 1, 3)
        - a.squeeze() -> (2, 3)
        - a.squeeze(0) -> (2, 1, 3)
        """
        return self.reshape(np.squeeze(self.data, axis).shape)

    def transpose(self, axes=None):
        """
        Fait la transposée
        """
        if axes is None:
            axes = tuple(reversed(range(self.data.ndim)))

        axes = tuple(a % self.data.ndim for a in axes)

        data = np.transpose(self.data, axes)
        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self):
            out.requires_grad = True
            out.parents = [self]

            inverse = np.argsort(axes)

            def _backward():
                self._accumulate(np.transpose(out.grad, inverse))

            out._backward = _backward

        return out

    def swapaxes(self, a1, a2):
        """
        Echange deux axes (change l'ordre des données !)

        Ex : a = (2, 3)
        - a.swapaxes(0, 1) -> (3, 2)
        """
        axes = list(range(self.data.ndim))
        axes[a1], axes[a2] = axes[a2], axes[a1]
        return self.transpose(tuple(axes))

    @property
    def T(self):
        return self.transpose()

    @staticmethod
    def stack(tensors, axis = 0):
        """
        empile des tensors sur un axe
        ex: a = [1, 2]  b = [3, 4]  c = [5, 6]

        stack([a, b, c], axis = 0)
        Donne :
        a -> [[1, 2],
        b -> [3, 4],
        c -> [5, 6]]

         stack([a, b, c], axis = 1)
         Donne :
           a  b  c
           v  v  v
         [[1, 3, 5],
          [2, 4, 6]]

         le backward "dépile" le grad vers les tensors d'origine

        :param tensors: list de tensors
        :param axis: axe pour empiler
        :return: un nouveau BasicTensor empilé
        """
        tensors = list(tensors)

        if not tensors:
            raise ValueError("Tensor list cannot be empty")

        data = np.stack([tensor.data for tensor in tensors], axis)
        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(*tensors):
            out.requires_grad = True
            out.parents = tensors

            def _backward():
                # Fait l'inverse de stack : on redistribue aux trucs
                for i, tensor in enumerate(tensors):
                    tensor._accumulate(np.take(out.grad, i, axis=axis))

            out._backward = _backward
        return out

    def zero_pad2D(self, padding_size):
        """
        Ajoute un padding de zero, en 2D
        :param padding_size:
            int ou tuple 2D. Si c'est un int, le padding sera (padding_size * padding_size)
        :return:
        """
        if isinstance(padding_size, int):
            if padding_size < 0:
                raise ValueError("Padding size cannot be negative")
            p = padding_size, padding_size
        elif isinstance(padding_size, tuple):
            if len(padding_size) != 2:
                raise ValueError(f"If Padding size is passed as a tuple, it's len should be equal to two. Got {padding_size}.")
            if padding_size[0] < 0 or padding_size[1] < 0:
                raise ValueError("Padding size cannot be negative")
            p = padding_size
        else:
            raise TypeError("Padding size should be either a int or a tuple of len 2")

        original_h = self.data.shape[-2]
        original_w = self.data.shape[-1]

        data = np.pad(self.data, [(0, 0)] * (self.data.ndim - 2) + [(p[0], p[0]), (p[1], p[1])])
        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self):
            out.requires_grad = True
            out.parents = [self]

            def _backward():
                self._accumulate(out.grad[..., p[0] : p[0] + original_h, p[1] : p[1] + original_w])

            out._backward = _backward

        return out

    # =============
    # Autres OP
    # =============

    def argmax(self, axis=-1):
        return self.data.argmax(axis=axis)

    def item(self):
        return self.data.item()

    def __getitem__(self, index):
        # si on indexe avec des tensor, on récupère leurs données (en entiers)
        idx = index
        if isinstance(index, BasicTensor):
            idx = index.data.astype(np.int64)
        elif isinstance(index, tuple):
            idx = tuple(i.data.astype(np.int64) if isinstance(i, BasicTensor) else i for i in index)

        data = self.data[idx]
        out = BasicTensor._from_op(data)

        if BasicTensor._needs_grad(self):
            out.requires_grad = True
            out.parents = [self]

            def _backward():
                # On fait np.add.at car on doit ajouter au gradient, chaque fois
                # qu'il est utilisé
                # ex :
                #   x = [1., 2., 3., 4., 5.]; idx = [1, 1, 3]; y = x[idx]                # [2., 2., 4.]  -> y[0] et y[1] viennent de x[1], y[2] de x[3]
                #
                #   si par exemple out.grad = [10, 20, 30] :
                #   grad[1] = out.grad[0] + out.grad[1] = 30
                #   grad[3] = out.grad[2]               = 30
                #   grad    = [0, 30, 0, 30, 0]
                grad = np.zeros_like(self.data)
                np.add.at(grad, idx, out.grad)
                self._accumulate(grad)

            out._backward = _backward

        return out

    # =============
    # fonctions internes
    # =============

    def _tri_topo_rec(self, seen, res):
        """
        Tri topologique récursif basé sur un parcours en profondeur "post-order" (on ajoute après les parents)

        1. On check si on a deja vu le courant (exit si oui)
        2. On marque courant comme seen
        3. On check tous ses parents (marque + ajoute)
        4. On ajoute le courant en dernier
        """
        if self not in seen and self.requires_grad:
            seen.add(self)
            for parent in self.parents:
                parent._tri_topo_rec(seen, res)
            res.append(self)

    def _backward_order_rec(self):
        """
        Construit l'ordre de visite pour backward.

        Le Tensor connait ses parents, ce qui permet de créer un graph "DAG" (directed acyclic graph).
        En faisant l'inverse d'un tri topologique, on obtient l'ordre pour backward

        Version recursive qui peut casser pour les arbres profonds

        """
        seen = set()
        res = list()

        self._tri_topo_rec(seen, res)

        return res[::-1]

    def _backward_order(self):
        """
        Construit l'ordre de visite pour backward.

        Le Tensor connait ses parents, ce qui permet de créer un graph "DAG" (directed acyclic graph).
        En faisant l'inverse d'un tri topologique, on obtient l'ordre pour backward

        Version itérative
        """
        vus = set()  # check si on a déjà vu le noeud
        ordre = []  # ordre a renvoyer
        pile = [(self, False)]  # les noeuds + si on a déjà traité les parents

        while pile:
            noeud, parents_traites = pile.pop()

            if parents_traites:
                # Tous les parents sont déjà dans ordre : on peut enfin l'ajouter
                ordre.append(noeud)
                continue

            if noeud in vus or not noeud.requires_grad:  # check si on a déjà traité le noeud ou si il est hors du graph
                continue

            # == Noeud pas vu, qui a besoins de grade, et dont les parents sont pas traités
            vus.add(noeud)  # On le rajoute

            # Revenir sur le noeud après les parents (pile LIFO)
            pile.append((noeud, True))

            for parent in noeud.parents:
                pile.append((parent, False))

        return ordre[::-1]  # remise dans le bon ordre

    def _accumulate(self, contribution: np.ndarray) -> None:
        """
        Accumule au gradient du tensor.

        - vérifie que requires grad est a vrai
        - vérifie le format de l'accumulation
        - init le gradient s'il ne l'est pas
        - ajoute la valeur au gradient
        """
        if not self.requires_grad:
            return

        assert contribution.shape == self.data.shape, (
            f"grad shape {contribution.shape} != data shape {self.data.shape}"
        )

        # Le gradient a toujours le dtype de ses données (meme si des dtypes ont été mélangés)
        contribution = np.asarray(contribution, dtype=self.data.dtype)

        if self.grad is None:
            self.grad = contribution.copy()
        else:
            self.grad += contribution

    def __len__(self) -> int:
        return len(self.data)