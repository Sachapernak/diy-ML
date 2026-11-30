import numpy as np
import pytest

from src.s00_autograd_and_tensors.autograd import BasicTensor, default_dtype
from src.s01_module_and_init.layers import Conv2D, Unsqueeze, MaxPool2D, Sequential, ReLU, Flatten, Linear


def _conv(in_c, out_c, kernel, seed=0, **kwargs):
    return Conv2D(in_c, out_c, kernel, rng=np.random.default_rng(seed), **kwargs)


# ---------------------------------------------------------------------------
# Le padding est-il bien aligne ?
# ---------------------------------------------------------------------------

def test_conv2d_noyau_identite_rend_l_image():
    """
    Un noyau 3x3 avec un 1 au centre, padding 1 : la sortie doit etre l'image, bords compris.
    Un padding decale d'un pixel (ou oublie) decalerait ou rognerait le resultat.
    """
    conv = _conv(1, 1, 3, padding_size=1, bias=False)
    conv.weight.data[...] = 0
    conv.weight.data[0, 0, 1, 1] = 1
    x0 = np.random.default_rng(1).standard_normal((2, 1, 6, 5)).astype(np.float32)
    assert np.array_equal(conv(BasicTensor(x0)).data, x0)


def test_conv2d_les_bords_voient_moins_de_pixels():
    """
    Noyau de 1, image de 1, padding 1 : chaque sortie compte les vrais pixels sous la fenetre.
    Coins 4, bords 6, centre 9 : les zeros du padding ne contribuent pas.
    """
    conv = _conv(1, 1, 3, padding_size=1, bias=False)
    conv.weight.data[...] = 1
    sortie = conv(BasicTensor(np.ones((1, 1, 4, 4)))).data[0, 0]
    attendu = np.array([[4, 6, 6, 4],
                        [6, 9, 9, 6],
                        [6, 9, 9, 6],
                        [4, 6, 6, 4]])
    assert np.array_equal(sortie, attendu)


# (C_in, C_out, noyau, stride, dilatation, padding, taille de l'image)
CAS_CONV2D = [
    (1, 8, 3, 1, 1, 1, (28, 28)),             # "same" : 28 x 28 en sortie, le cas du CNN MNIST
    (3, 4, (3, 5), 1, 1, (1, 2), (9, 11)),    # noyau et padding rectangulaires
    (2, 3, 3, 2, 1, 1, (28, 28)),             # stride 2 + padding
    (2, 2, 3, 1, 2, 2, (10, 10)),             # dilatation + padding
    (1, 2, 5, (2, 1), (1, 2), (0, 3), (12, 9)),
]


@pytest.mark.parametrize("c_in, c_out, k, s, d, p, hw", CAS_CONV2D)
def test_conv2d_taille_de_sortie(c_in, c_out, k, s, d, p, hw):
    """h_out = (h + 2p - d(k-1) - 1) // s + 1, sur chaque axe."""
    conv = _conv(c_in, c_out, k, stride=s, dilation=d, padding_size=p)
    sortie = conv(BasicTensor(np.zeros((2, c_in, *hw))))
    k, s, d, p = conv.kernel, conv.stride, conv.dilation, conv.padding_size
    attendu = tuple((hw[i] + 2 * p[i] - d[i] * (k[i] - 1) - 1) // s[i] + 1 for i in range(2))
    assert sortie.shape == (2, c_out, *attendu)


@pytest.mark.parametrize("c_in, c_out, k, s, d, p, hw", CAS_CONV2D)
def test_conv2d_comme_pytorch(c_in, c_out, k, s, d, p, hw):
    """Meme poids, meme entree : meme sortie et memes gradients (entree, poids, biais) que nn.Conv2d."""
    torch = pytest.importorskip("torch")
    conv = _conv(c_in, c_out, k, stride=s, dilation=d, padding_size=p)
    t_conv = torch.nn.Conv2d(c_in, c_out, k, stride=s, dilation=d, padding=p)
    with torch.no_grad():
        t_conv.weight.copy_(torch.tensor(conv.weight.data))
        t_conv.bias.copy_(torch.tensor(np.random.default_rng(2).standard_normal(c_out).astype(np.float32)))
    conv.bias.data = t_conv.bias.detach().numpy().copy()

    x0 = np.random.default_rng(3).standard_normal((2, c_in, *hw)).astype(np.float32)
    x, tx = BasicTensor(x0, requires_grad=True), torch.tensor(x0, requires_grad=True)
    sortie, t_sortie = conv(x), t_conv(tx)
    assert np.allclose(sortie.data, t_sortie.detach().numpy(), atol=1e-4)

    poids = np.random.default_rng(4).standard_normal(sortie.shape).astype(np.float32)
    (sortie * BasicTensor(poids)).sum().backward()
    (t_sortie * torch.tensor(poids)).sum().backward()
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-4)
    assert np.allclose(conv.weight.grad, t_conv.weight.grad.numpy(), atol=1e-4)
    assert np.allclose(conv.bias.grad, t_conv.bias.grad.numpy(), atol=1e-4)


# ---------------------------------------------------------------------------
# Parametres et initialisation
# ---------------------------------------------------------------------------

def test_conv2d_parametres_enregistres():
    """Un parametre non enregistre ne serait jamais mis a jour par l'optimiseur, sans erreur."""
    assert sorted(p.shape for p in _conv(3, 8, 5).parameters()) == [(8,), (8, 3, 5, 5)]
    assert [p.shape for p in _conv(3, 8, 5, bias=False).parameters()] == [(8, 3, 5, 5)]


def test_conv2d_init_he_avec_le_bon_fan_in():
    """
    fan_in d'un noyau = C_in * kh * kw, pas seulement C_in.
    Avec C_in = 16 et un noyau 3x3, l'ecart-type doit etre sqrt(2 / 144), pas sqrt(2 / 16) (3 fois trop grand).
    """
    conv = _conv(16, 64, 3)
    assert conv.weight.data.std() == pytest.approx(np.sqrt(2 / (16 * 9)), rel=0.05)
    assert np.all(conv.bias.data == 0)


def test_conv2d_meme_graine_memes_poids():
    assert np.array_equal(_conv(2, 4, 3, seed=7).weight.data, _conv(2, 4, 3, seed=7).weight.data)
    assert not np.array_equal(_conv(2, 4, 3, seed=7).weight.data, _conv(2, 4, 3, seed=8).weight.data)


def test_conv2d_reset_parameters_change_les_poids():
    conv = _conv(2, 4, 3)
    avant = conv.weight.data.copy()
    conv.reset_parameters()
    assert not np.array_equal(conv.weight.data, avant)


def test_conv2d_un_pas_de_descente_fait_baisser_la_loss():
    """Le gradient de la couche pointe dans la bonne direction (padding compris)."""
    rng = np.random.default_rng(5)
    with default_dtype(np.float64):
        conv = _conv(2, 3, 3, padding_size=1)
        x = BasicTensor(rng.standard_normal((4, 2, 6, 6)))
        cible = BasicTensor(rng.standard_normal((4, 3, 6, 6)))
        loss = lambda: ((conv(x) - cible) ** 2).mean()

        avant = loss()
        avant.backward()
        for p in conv.parameters():
            p.data -= 0.1 * p.grad
        assert loss().item() < avant.item()


# ---------------------------------------------------------------------------
# Erreurs
# ---------------------------------------------------------------------------

def test_conv2d_mauvais_nombre_de_canaux():
    with pytest.raises(ValueError):
        _conv(3, 4, 3)(BasicTensor(np.zeros((1, 1, 8, 8))))


def test_conv2d_refuse_un_tableau_numpy():
    with pytest.raises(TypeError):
        _conv(1, 1, 3)(np.zeros((1, 1, 8, 8)))


@pytest.mark.parametrize("kwargs, erreur", [
    ({"kernel": (3, 3, 3)}, ValueError),
    ({"kernel": 3.0}, TypeError),
    ({"kernel": 3, "stride": [1, 1]}, TypeError),
    ({"kernel": 3, "padding_mode": "reflect"}, ValueError),
    ({"kernel": 3, "stride": 0}, ValueError)
])
def test_conv2d_refuse_les_arguments_invalides(kwargs, erreur):
    with pytest.raises(erreur):
        Conv2D(1, 1, **kwargs)


# ---------------------------------------------------------------------------
# Unsqueeze
# ---------------------------------------------------------------------------

def test_unsqueeze_ajoute_l_axe_des_canaux():
    """Les images MNIST (B, 28, 28) deviennent (B, 1, 28, 28), et le gradient reprend la shape d'origine."""
    x = BasicTensor(np.random.default_rng(6).standard_normal((5, 28, 28)), requires_grad=True)
    sortie = Unsqueeze(1)(x)
    assert sortie.shape == (5, 1, 28, 28)
    assert np.array_equal(sortie.data[:, 0], x.data)
    sortie.sum().backward()
    assert x.grad.shape == (5, 28, 28)


def test_unsqueeze_puis_conv():
    modele_debut = [Unsqueeze(1), _conv(1, 4, 3, padding_size=1)]
    x = BasicTensor(np.zeros((2, 28, 28)))
    for couche in modele_debut:
        x = couche(x)
    assert x.shape == (2, 4, 28, 28)





# ---------------------------------------------------------------------------
# MaxPool2D
# ---------------------------------------------------------------------------

def test_maxpool2d_par_defaut_divise_chaque_cote_par_deux():
    assert MaxPool2D()(BasicTensor(np.zeros((4, 8, 28, 28)))).shape == (4, 8, 14, 14)


def test_maxpool2d_stride_par_defaut_egal_au_noyau():
    pool = MaxPool2D(3)
    assert pool.kernel == (3, 3) and pool.stride == (3, 3)
    assert pool(BasicTensor(np.zeros((1, 1, 9, 9)))).shape == (1, 1, 3, 3)


def test_maxpool2d_garde_un_stride_donne():
    pool = MaxPool2D(3, stride=2)
    assert pool.stride == (2, 2)
    assert pool(BasicTensor(np.zeros((1, 1, 9, 9)))).shape == (1, 1, 4, 4)


def test_maxpool2d_n_a_pas_de_parametres():
    assert list(MaxPool2D().parameters()) == []


def test_maxpool2d_comme_le_reshape():
    x0 = np.random.default_rng(0).standard_normal((2, 3, 6, 8))
    attendu = x0.reshape(2, 3, 3, 2, 4, 2).max(axis=(3, 5))
    assert np.allclose(MaxPool2D()(BasicTensor(x0)).data, attendu)


def test_maxpool2d_refuse_un_tableau_numpy():
    with pytest.raises(TypeError):
        MaxPool2D()(np.zeros((1, 1, 4, 4)))


@pytest.mark.parametrize("kwargs, erreur", [
    ({"kernel": 0}, ValueError),
    ({"kernel": (2, 0)}, ValueError),
    ({"kernel": 2, "stride": 0}, ValueError),
    ({"kernel": 2, "stride": (1, 0)}, ValueError),
    ({"kernel": 2, "dilation": 0}, ValueError),
    ({"kernel": 2.0}, TypeError),
    ({"kernel": (2, 2, 2)}, ValueError),
])
def test_maxpool2d_refuse_les_arguments_invalides(kwargs, erreur):
    with pytest.raises(erreur):
        MaxPool2D(**kwargs)


# ---------------------------------------------------------------------------
# Un petit CNN complet (celui prevu pour MNIST)
# ---------------------------------------------------------------------------

def _petit_cnn(seed=0):
    rng = np.random.default_rng(seed)
    return Sequential(
        Unsqueeze(1),                                   # (B, 28, 28) -> (B, 1, 28, 28)
        Conv2D(1, 8, 3, padding_size=1, rng=rng),       # -> (B, 8, 28, 28)
        ReLU(),
        MaxPool2D(),                                    # -> (B, 8, 14, 14)
        Conv2D(8, 16, 3, padding_size=1, rng=rng),      # -> (B, 16, 14, 14)
        ReLU(),
        MaxPool2D(),                                    # -> (B, 16, 7, 7)
        Flatten(),                                      # -> (B, 784)
        Linear(16 * 7 * 7, 10, rng=rng),                # -> (B, 10)
    )


def test_cnn_shape_de_sortie():
    assert _petit_cnn()(BasicTensor(np.zeros((3, 28, 28)))).shape == (3, 10)


def test_cnn_tous_les_parametres_recoivent_un_gradient():
    """Si une couche est mal branchee, ses poids restent sans gradient et n'apprennent rien."""
    modele = _petit_cnn()
    rng = np.random.default_rng(1)
    x = BasicTensor(rng.standard_normal((4, 28, 28)))
    y = rng.integers(0, 10, size=4)
    modele(x).cross_entropy(y).backward()

    parametres = list(modele.parameters())
    assert len(parametres) == 6                         # 2 conv + 1 linear, chacune poids + biais
    for p in parametres:
        assert p.grad is not None and p.grad.shape == p.shape
        assert np.any(p.grad != 0)


def test_cnn_apprend_un_petit_batch_par_coeur():
    """
    Sur 8 images aleatoires, quelques pas de descente doivent faire chuter la loss.
    C'est le test le plus simple qui dit "tout le pipeline apprend" avant de lancer MNIST.
    """
    rng = np.random.default_rng(2)
    with default_dtype(np.float64):
        modele = _petit_cnn(seed=3)
        x = BasicTensor(rng.standard_normal((8, 28, 28)))
        y = rng.integers(0, 10, size=8)

        pertes = []
        for _ in range(30):
            loss = modele(x).cross_entropy(y)
            pertes.append(loss.item())
            modele.zero_grad()
            loss.backward()
            for p in modele.parameters():
                p.data -= 0.05 * p.grad

        assert pertes[-1] < 0.5 * pertes[0]