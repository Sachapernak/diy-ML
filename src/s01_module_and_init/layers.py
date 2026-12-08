
import numpy as np

from src.s00_autograd_and_tensors.autograd import BasicTensor
from src.s01_module_and_init.init import Init
from src.s01_module_and_init.module import BasicParameter, BasicModule


class Linear(BasicModule):
    def __init__(self,
                 in_features: int,
                 out_features: int,
                 bias : bool = True,
                 rng : np.random.Generator | None = None,
                 init = Init.he_):
        """
        Initialise un layer Linéaire qui transforme in_features en out_features

        :param in_features:
            Taille de l'entrée
        :param out_features:
            Taille de la sortie
        :param bias:
            Activer ou non l'ajout de biais
        :param rng:
            Générateur random de numpy. Si None, en genere un
        :init:
            Méthode initialisation du module. Par défaut : He

        """
        super().__init__()

        self.init = init

        # convention Pytorch out puis in
        self.weight = BasicParameter(np.zeros((out_features, in_features)))

        self.bias = None

        if bias:
            self.bias = BasicParameter(np.zeros(out_features))

        self.rng = rng if rng is not None else np.random.default_rng()

        self.reset_parameters()


    def reset_parameters(self):
        self.init(self.weight, self.rng)
        if self.bias is not None:
            Init.zeros_(self.bias)


    def forward(self, x: BasicTensor) -> BasicTensor:
        self._check_is_correct_type(x)

        if self.bias is not None:
            return (x @ self.weight.T) + self.bias
        else:
            return x @ self.weight.T

class ReLU(BasicModule):
    def forward(self, x: BasicTensor) -> BasicTensor:
        self._check_is_correct_type(x)
        return x.relu()

class Sequential(BasicModule):
    def __init__(self, *children: BasicModule):
        super().__init__()

        for count, child in enumerate(children):
            self.add_child(str(count), child)

    def forward(self, x: BasicTensor) -> BasicTensor:
        for child in self.children():
            x = child(x)
        return x

    def __len__(self) -> int:
        return len(self._children)

    def __getitem__(self, index: int | slice) -> BasicModule:
        """
        Exemple d'utilisation :
        seq[0] : la première couche
        seq[-1] : la dernière
        seq[1:3] : nouveau Sequential avec ces couches (les couches sont partagées / les memes objets)
        """
        couches = list(self._children.values())
        if isinstance(index, slice):
            return Sequential(*couches[index])
        return couches[index]

class Flatten(BasicModule):
    """
        Permet d'aplatir un batch d'image vers un tableau 2D (B, d1, d2...) -> B(B, d1 * d2 * ...)
    """
    def forward(self, x: BasicTensor) -> BasicTensor:
        self._check_is_correct_type(x)

        return x.flatten()




class Normalize(BasicModule):
    """
        Normalisation pour avoir la moyenne à zero et la variance à 1

        Généralement moyenne et ecart_type viennent des données d'entrainement.
    """
    def __init__(self, moyenne: float, ecart_type: float):
        super().__init__()

        if ecart_type <= 0:
            raise ValueError(f"ecart_type {ecart_type} must be strictly above 0.")

        self.moyenne = np.array(moyenne, dtype=np.float32)
        self.add_buffer("moyenne", self.moyenne)

        self.ecart_type = np.array(ecart_type, dtype=np.float32)
        self.add_buffer("ecart_type", self.ecart_type)

    def forward(self, x: BasicTensor) -> BasicTensor:
        self._check_is_correct_type(x)
        return (x - self.moyenne) / self.ecart_type


class Conv2D(BasicModule):
    """
        Layer convolutionnel en 2D
    """
    def __init__(self,
                 in_channel : int,
                 out_channel : int,
                 kernel : int | tuple[int, int],
                 stride : int | tuple[int, int] = 1,
                 dilation : int | tuple[int, int] = 1,
                 padding_size : int | tuple[int, int] = 0,
                 padding_mode = 'zero',
                 rng: np.random.Generator | None = None,
                 init=Init.he_,
                 bias = True ):
        """
        Créer un layer de convolution 2D

        :param in_channel:
            Nombre de channel d'entrée de l'image
        :param out_channel:
            Nombre de channel de sortie a produire
        :param kernel:
            tuple 2D ou int qui décrit la taille du kernel. Si int, produit un kernel carrée de taille (kernel, kernel)
        :param stride:
            tuple 2D ou int qui décrit la stride.
        :param dilation:
            tuple 2D ou int qui décrit la dilation
        :param padding_size:
            tuple 2D ou int qui décrit le padding
        :param padding_mode:
            mode de padding a utiliser.
        :param rng:
            generateur rng numpy pour la reproductibilité
        :param init:
            méthode d'initialisation des param et poids
        :param bias:
            ajouter ou non un biais
        """
        super().__init__()

        self.init = init
        self.rng = rng if rng is not None else np.random.default_rng()

        self.in_channel = in_channel
        self.out_channel = out_channel

        self.kernel = self._to_tuple(kernel, "kernel")
        self.stride = self._to_tuple(stride, "stride")
        self.dilation = self._to_tuple(dilation, "dilation")
        self.padding_size = self._to_tuple(padding_size, "padding_size", minimum = 0)

        self.padding_mode = padding_mode

        supported_padding = ['zero']

        if self.padding_mode not in supported_padding:
            raise ValueError(f"Padding mode {self.padding_mode} is not supported. Supported padding : {supported_padding}")


        self.bias = None
        if bias:
            self.bias = BasicParameter(np.zeros(out_channel))


        # format des kernel : C_out, C_in, kernel_height, kernel_width
        self.weight = BasicParameter(np.zeros((self.out_channel, self.in_channel, self.kernel[0], self.kernel[1],)))

        self.reset_parameters()


    def reset_parameters(self):
        self.init(self.weight, self.rng)

        if self.bias is not None:
            Init.zeros_(self.bias)

    def forward(self, x: BasicTensor) -> BasicTensor:
        self._check_is_correct_type(x)

        if x.ndim != 4:
            raise ValueError("Le Tensor doit être de dimension 4")

        if self.padding_size != (0,0):
            x = x.zero_pad2D(self.padding_size)

        if x.shape[1] != self.in_channel:
            raise ValueError(f"Expected {self.in_channel} input but got {x.shape[1]}.")
        return x.cross_corr2d_fused(self.weight, self.stride, self.dilation, self.bias)


class Unsqueeze(BasicModule):
    """
        Ajoute une dimension a l'axe indiqué
    """
    def __init__(self, axis: int):
        """
        :param axis:
            axe où ajouter la dimension
        :return:
        """
        super().__init__()
        self.axis = axis

    def forward(self, x: BasicTensor) -> BasicTensor:
        self._check_is_correct_type(x)
        return x.expand_dims(axis=self.axis)


class MaxPool2D(BasicModule):
    """
        fait un maxpool en 2D
    """
    def __init__(self,
                 kernel: int | tuple = (2, 2),
                 stride = None,
                 dilation= (1,1) ):
        """
        Fait un maxpool en 2D
        :param kernel:
            Kernel du maxpool. Par défaut 2 x 2 : divise les pixels par quatre (divise par 2 en longueur et 2 en largeur)
        :param stride:
            Stride du maxpool. Si none, devient egale au kernel
        :param dilation:
            Dilation du maxpool (espace entre les elements du kernel)
        """

        super().__init__()
        self.kernel = self._to_tuple(kernel, "kernel")

        if stride is None:
            stride= self.kernel
        self.stride = self._to_tuple(stride, "stride")

        self.dilation = self._to_tuple(dilation, "dilation")



    def forward(self, x: BasicTensor) -> BasicTensor:
        self._check_is_correct_type(x)

        return x.max_pool2d(self.kernel, self.stride, self.dilation)

class BatchNorm2D(BasicModule):
    """
    Normalise les image 2D
    """

    def __init__(self,
                 nb_channel: int,
                 eps= 1e-05,
                 momentum= 0.1,
                 affine= True,
                 bias=True,
                 track_running_stats=True):
        super().__init__()

        self.nb_channel = nb_channel

        self.eps = eps
        self.momentum = momentum
        self.track_running_stats = track_running_stats

        self.affine = None
        if affine:
            self.affine = BasicParameter(np.zeros((nb_channel,)))

        self.bias = None
        if bias:
            self.bias = BasicParameter(np.zeros(nb_channel,))

        self.running_mean = None
        self.running_var = None

        if track_running_stats:

            self.running_mean = np.zeros((1,nb_channel, 1, 1), dtype=np.float32)
            self.add_buffer("running_mean", self.running_mean) # enregistrement dans le state_dict

            self.running_var = np.ones((1,nb_channel, 1, 1), dtype=np.float32)
            self.add_buffer("running_var", self.running_var)

        self.reset_parameters()

    def reset_parameters(self):
        if self.bias is not None:
            Init.zeros_(self.bias)

        if self.affine is not None :
            Init.ones_(self.affine)


    def forward(self, x: BasicTensor) -> BasicTensor:
        self._check_is_correct_type(x)
        if x.shape[1] != self.nb_channel:
            raise ValueError(f"Expected {self.nb_channel} as x.shape[1] but got {x.shape[1]}.")

        # on enregistre les moyennes pendant l'entrainement
        if self.training or not self.track_running_stats:
            # format attendu : (B, C, H, W)
            # on fait sur nb_channel donc on fait le mean sur tout sauf le C
            esp_x = x.mean(axis=(0, 2, 3), keepdims=True)
            var_x = ((x - esp_x) ** 2).mean(axis=(0, 2, 3), keepdims=True)

            if self.track_running_stats:
                n = x.shape[0] * x.shape[2] * x.shape[3] # B * H * W le nombre de pixels
                self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * esp_x.data
                # n / n - 1 pour debiaiser
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * (var_x.data * (n / (n - 1)))
        else:
            esp_x = self.running_mean
            var_x = self.running_var


        out = (x - esp_x) / ((var_x + self.eps) ** 0.5)

        # biais et affine sur les channels
        if self.affine is not None :
            out = out * self.affine.reshape((1, self.nb_channel, 1, 1))

        if self.bias is not None:
            out = out + self.bias.reshape((1, self.nb_channel, 1, 1))

        return out





