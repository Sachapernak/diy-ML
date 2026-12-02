"""
Tests pour BasicTensor (autograd).
"""
import pytest
import numpy as np
import gc
import weakref

from src.s00_autograd_and_tensors.autograd import BasicTensor, no_grad, default_dtype, get_default_dtype, \
    set_default_dtype


def gradcheck(f, entrees, eps=1e-3, atol=1e-3, rtol=1e-2):
    """
    Vérifie les calcul de dérivées via le taux d'accroissement

    f       : callable qui prend *entrees et renvoie un BasicTensor qui ne contient qu'un scalaire (shape = (,) )
    entrees : liste de BasicTensor (avec requires_grad=True)

    Compare le gradient analytique de chaque entree au gradient numerique.
    Leve une AssertionError si l'ecart depasse tol.
    """

    out = f(*entrees)
    out.backward()
    i = -1
    # pour chaque tensors
    for i, entree in enumerate(entrees):

        num = np.zeros_like(entree.data) # resultat calcul
        grad_analytique = np.copy(entree.grad) # res du grad apres .backward

        # (f(x+eps) - f(x-eps)) / (2 * eps)
        for idx in np.ndindex(entree.data.shape):
            valeur = entree.data[idx]  # sauvegarde val courante

            # On bouge une valeur
            entree.data[idx] = valeur + eps

            # On vérifie l'impact sur la sortie de f
            sortie_plus = f(*entrees).data

            # On bouge dans l'autre sens
            entree.data[idx] = valeur - eps

            # On réevalue le changement sur f
            sortie_moins = f(*entrees).data

            entree.data[idx] = valeur  # on remet la valeur initiale

            # calcul numérique de la dérivée partielle
            num[idx] = (sortie_plus - sortie_moins) / (2 * eps)

        # check si les deux sont proches

        ecart = np.abs(grad_analytique - num).max()
        assert np.allclose(grad_analytique, num, rtol=rtol, atol=atol), (
            f"gradcheck : entree {i}, ecart max {ecart:.2e}\n"
            f"analytique :\n{grad_analytique}\nnumerique :\n{num}"
        )

# ---------------------------------------------------------------------------
# 1. Construction
# ---------------------------------------------------------------------------

def test_construction_depuis_liste():
    t = BasicTensor([[1.0, 2.0], [3.0, 4.0]])
    assert t.data.shape == (2, 2)
    assert t.data.dtype == np.float32


def test_construction_depuis_scalaire():
    t = BasicTensor(5.0)
    assert t.data.shape == ()
    assert t.data.size == 1


def test_construction_depuis_ndarray():
    t = BasicTensor(np.arange(6.0).reshape(2, 3))
    assert t.data.shape == (2, 3)
    assert t.data.dtype == np.float32


def test_etat_initial():
    t = BasicTensor([1.0])
    assert t.grad is None
    assert t.parents == []
    assert t._backward is None
    assert t.requires_grad is False


def test_requires_grad_explicite():
    assert BasicTensor([1.0], requires_grad=True).requires_grad


# ---------------------------------------------------------------------------
# 2. Construction du graphe
# ---------------------------------------------------------------------------

def test_add_pose_les_deux_parents():
    a = BasicTensor([1.0], requires_grad=True)
    b = BasicTensor([2.0], requires_grad=True)
    c = a + b
    assert len(c.parents) == 2
    assert c.parents[0] is a
    assert c.parents[1] is b


def test_mul_pose_les_deux_parents():
    a = BasicTensor([1.0], requires_grad=True)
    b = BasicTensor([2.0], requires_grad=True)
    c = a * b
    assert c.parents[0] is a and c.parents[1] is b


def test_requires_grad_se_propage():
    a = BasicTensor([1.0], requires_grad=True)
    b = BasicTensor([2.0])
    assert (a + b).requires_grad
    assert (b + a).requires_grad


def test_pas_de_graphe_sans_requires_grad():
    a = BasicTensor([1.0])
    b = BasicTensor([2.0])
    c = a + b
    assert not c.requires_grad
    assert c.parents == []
    assert c._backward is None


def test_scalaire_python_est_enveloppe():
    a = BasicTensor([1.0, 2.0], requires_grad=True)
    c = a + 3.0
    assert isinstance(c.parents[1], BasicTensor)
    assert np.allclose(c.data, [4.0, 5.0])


def test_valeurs_forward():
    a = BasicTensor([[1.0, 2.0], [3.0, 4.0]])
    b = BasicTensor([[5.0, 6.0], [7.0, 8.0]])
    assert np.allclose((a + b).data, [[6.0, 8.0], [10.0, 12.0]])
    assert np.allclose((a * b).data, [[5.0, 12.0], [21.0, 32.0]])


def test_forward_avec_broadcast():
    a = BasicTensor(np.ones((3, 4)))
    b = BasicTensor([1.0, 2.0, 3.0, 4.0])
    assert (a + b).data.shape == (3, 4)


# ---------------------------------------------------------------------------
# 3. Tri topologique
# ---------------------------------------------------------------------------

def test_ordre_commence_par_la_racine():
    a = BasicTensor([1.0], requires_grad=True)
    b = BasicTensor([2.0], requires_grad=True)
    c = a + b
    ordre = c._backward_order()
    assert ordre[0] is c


def test_ordre_contient_tout_le_graphe():
    a = BasicTensor([1.0], requires_grad=True)
    b = BasicTensor([2.0], requires_grad=True)
    c = a * b
    d = c + a
    ordre = d._backward_order()
    assert set(id(t) for t in ordre) == {id(a), id(b), id(c), id(d)}


def test_ordre_sans_doublon():
    a = BasicTensor([1.0], requires_grad=True)
    b = BasicTensor([2.0], requires_grad=True)
    c = BasicTensor([3.0], requires_grad=True)
    d = (a * b) + (a * c)
    ordre = d._backward_order()
    assert len(ordre) == len(set(id(t) for t in ordre))


def test_ordre_parent_apres_enfant():
    a = BasicTensor([1.0], requires_grad=True)
    b = BasicTensor([2.0], requires_grad=True)
    c = a * b
    d = c + a
    ordre = d._backward_order()
    pos = {id(t): i for i, t in enumerate(ordre)}
    assert pos[id(d)] < pos[id(c)]
    assert pos[id(c)] < pos[id(a)]
    assert pos[id(c)] < pos[id(b)]


def test_ordre_ignore_sans_requires_grad():
    a = BasicTensor([1.0], requires_grad=True)
    b = BasicTensor([2.0])          # pas de requires_grad
    c = a + b
    ordre = c._backward_order()
    assert all(t is not b for t in ordre)


# ---------------------------------------------------------------------------
# 4. Backward : cas simples
# ---------------------------------------------------------------------------

def test_backward_refuse_non_scalaire():
    a = BasicTensor([1.0, 2.0], requires_grad=True)
    b = BasicTensor([3.0, 4.0], requires_grad=True)
    with pytest.raises(ValueError):
        (a + b).backward()


def test_backward_grad_racine_vaut_un():
    a = BasicTensor(1.0, requires_grad=True)
    b = BasicTensor(2.0, requires_grad=True)
    c = a + b
    c.backward()
    assert np.allclose(c.grad, 1.0)


def test_backward_add():
    """d(a+b)/da = 1, d(a+b)/db = 1"""
    a = BasicTensor(3.0, requires_grad=True)
    b = BasicTensor(4.0, requires_grad=True)
    (a + b).backward()
    assert np.allclose(a.grad, 1.0)
    assert np.allclose(b.grad, 1.0)


def test_backward_mul():
    """d(a*b)/da = b, d(a*b)/db = a"""
    a = BasicTensor(3.0, requires_grad=True)
    b = BasicTensor(4.0, requires_grad=True)
    (a * b).backward()
    assert np.allclose(a.grad, 4.0)
    assert np.allclose(b.grad, 3.0)


def test_backward_regle_de_la_chaine():
    """d((a*b)*c)/da = b*c"""
    a = BasicTensor(2.0, requires_grad=True)
    b = BasicTensor(3.0, requires_grad=True)
    c = BasicTensor(4.0, requires_grad=True)
    ((a * b) * c).backward()
    assert np.allclose(a.grad, 12.0)
    assert np.allclose(b.grad, 8.0)
    assert np.allclose(c.grad, 6.0)


def test_backward_pas_de_grad_sans_requires_grad():
    a = BasicTensor(3.0, requires_grad=True)
    b = BasicTensor(4.0)
    (a * b).backward()
    assert a.grad is not None
    assert b.grad is None


# ---------------------------------------------------------------------------
# 5. Backward : accumulation
# ---------------------------------------------------------------------------

def test_noeud_partage_accumule():
    a = BasicTensor(3.0, requires_grad=True)
    (a * a).backward()
    assert np.allclose(a.grad, 6.0)


def test_noeud_partage_deux_branches():
    a = BasicTensor(2.0, requires_grad=True)
    b = BasicTensor(3.0, requires_grad=True)
    c = BasicTensor(5.0, requires_grad=True)
    ((a * b) + (a * c)).backward()
    assert np.allclose(a.grad, 8.0)


def test_a_plus_a():
    a = BasicTensor(3.0, requires_grad=True)
    (a + a).backward()
    assert np.allclose(a.grad, 2.0)


def test_backward_deux_fois_accumule():
    a = BasicTensor(3.0, requires_grad=True)
    b = BasicTensor(4.0, requires_grad=True)
    (a * b).backward()
    premier = a.grad.copy()
    (a * b).backward()
    assert np.allclose(a.grad, 2 * premier)


# ---------------------------------------------------------------------------
# 6. Backward avec broadcast
# ---------------------------------------------------------------------------


def test_backward_biais_broadcast():
    a = BasicTensor(np.zeros((3, 4)), requires_grad=True)
    b = BasicTensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    out = a + b
    out.grad = np.ones((3, 4), dtype=np.float32)
    out._backward()
    assert b.grad.shape == (4,)
    assert np.allclose(b.grad, [3.0, 3.0, 3.0, 3.0])
    assert a.grad.shape == (3, 4)


def test_backward_scalaire_broadcast():
    a = BasicTensor(np.arange(6.0).reshape(2, 3), requires_grad=True)
    s = BasicTensor(2.0, requires_grad=True)
    out = a * s
    out.grad = np.ones((2, 3), dtype=np.float32)
    out._backward()
    assert s.grad.shape == ()
    assert np.allclose(s.grad, np.arange(6.0).sum())


# ---------------------------------------------------------------------------
# 7. Comparaison avec PyTorch
# ---------------------------------------------------------------------------

def test_contre_pytorch_expression_simple():
    torch = pytest.importorskip("torch")

    ta = torch.tensor(2.0, requires_grad=True)
    tb = torch.tensor(3.0, requires_grad=True)
    ((ta * tb) + ta).backward()

    a = BasicTensor(2.0, requires_grad=True)
    b = BasicTensor(3.0, requires_grad=True)
    ((a * b) + a).backward()

    assert np.allclose(a.grad, ta.grad.numpy())
    assert np.allclose(b.grad, tb.grad.numpy())


def test_contre_pytorch_noeud_partage():
    torch = pytest.importorskip("torch")

    ta = torch.tensor(2.0, requires_grad=True)
    tb = torch.tensor(3.0, requires_grad=True)
    tc = torch.tensor(5.0, requires_grad=True)
    ((ta * tb) + (ta * tc)).backward()

    a = BasicTensor(2.0, requires_grad=True)
    b = BasicTensor(3.0, requires_grad=True)
    c = BasicTensor(5.0, requires_grad=True)
    ((a * b) + (a * c)).backward()

    assert np.allclose(a.grad, ta.grad.numpy())
    assert np.allclose(b.grad, tb.grad.numpy())
    assert np.allclose(c.grad, tc.grad.numpy())


# ---------------------------------------------------------------------------
# 8. sum
# ---------------------------------------------------------------------------

def test_sum_forward():
    a = BasicTensor([[1.0, 2.0], [3.0, 4.0]])
    assert a.sum().data.shape == ()
    assert np.allclose(a.sum().data, 10.0)


def test_sum_backward_un_partout():
    a = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    a.sum().backward()
    assert a.grad.shape == (3, 4)
    assert np.allclose(a.grad, np.ones((3, 4)))


def test_sum_pose_un_seul_parent():
    a = BasicTensor([1.0, 2.0], requires_grad=True)
    s = a.sum()
    assert len(s.parents) == 1
    assert s.parents[0] is a


def test_sum_sans_requires_grad():
    a = BasicTensor([1.0, 2.0])
    s = a.sum()
    assert not s.requires_grad
    assert s._backward is None


def test_sum_scalaire():
    a = BasicTensor(5.0, requires_grad=True)
    s = a.sum()
    s.backward()
    assert np.allclose(s.data, 5.0)
    assert np.allclose(a.grad, 1.0)


def test_sum_dtype_preserve():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    a.sum().backward()
    assert a.grad.dtype == np.float32


def test_sum_apres_mul():
    """d(sum(a*b))/da = b"""
    a = BasicTensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    b = BasicTensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
    (a * b).sum().backward()
    assert np.allclose(a.grad, b.data)
    assert np.allclose(b.grad, a.data)


def test_sum_contre_pytorch():
    torch = pytest.importorskip("torch")
    donnees = np.random.randn(3, 4).astype(np.float32)

    ta = torch.tensor(donnees, requires_grad=True)
    (ta * ta).sum().backward()

    a = BasicTensor(donnees, requires_grad=True)
    (a * a).sum().backward()

    assert np.allclose(a.grad, ta.grad.numpy(), atol=1e-5)


# ---------------------------------------------------------------------------
# 9. gradcheck
# ---------------------------------------------------------------------------

def test_gradcheck_mul_scalaires():
    """Valide gradcheck lui-meme sur le cas le plus simple."""
    a = BasicTensor(2.0, requires_grad=True)
    b = BasicTensor(3.0, requires_grad=True)
    gradcheck(lambda x, y: x * y, [a, b])


def test_gradcheck_add_scalaires():
    a = BasicTensor(2.0, requires_grad=True)
    b = BasicTensor(3.0, requires_grad=True)
    gradcheck(lambda x, y: x + y, [a, b])


def test_gradcheck_add():
    a = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    b = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    gradcheck(lambda x, y: (x + y).sum(), [a, b])


def test_gradcheck_mul():
    a = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    b = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    gradcheck(lambda x, y: (x * y).sum(), [a, b])


def test_gradcheck_expression_mixte():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    b = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    gradcheck(lambda x, y: ((x * y) + x).sum(), [a, b])


def test_gradcheck_avec_broadcast():
    a = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    b = BasicTensor(np.random.randn(4), requires_grad=True)
    gradcheck(lambda x, y: (x + y).sum(), [a, b])


def test_gradcheck_broadcast_mul():
    a = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    b = BasicTensor(np.random.randn(4), requires_grad=True)
    gradcheck(lambda x, y: (x * y).sum(), [a, b])


def test_gradcheck_broadcast_scalaire():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    s = BasicTensor(2.0, requires_grad=True)
    gradcheck(lambda x, y: (x * y).sum(), [a, s])


def test_gradcheck_broadcast_keepdims():
    a = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    b = BasicTensor(np.random.randn(3, 1), requires_grad=True)
    gradcheck(lambda x, y: (x + y).sum(), [a, b])


def test_gradcheck_noeud_partage():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    b = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    c = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    gradcheck(lambda x, y, z: ((x * y) + (x * z)).sum(), [a, b, c])


def test_gradcheck_carre():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    gradcheck(lambda x: (x * x).sum(), [a])


def test_gradcheck_chaine_profonde():
    a = BasicTensor(np.random.randn(2, 2), requires_grad=True)
    b = BasicTensor(np.random.randn(2, 2), requires_grad=True)
    gradcheck(lambda x, y: (((x * y) + x) * (x + y)).sum(), [a, b])


def test_gradcheck_avec_constante():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    gradcheck(lambda x: ((x * 3.0) + 2.0).sum(), [a])


def test_gradcheck_une_seule_entree_derivable():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    b = BasicTensor(np.random.randn(2, 3))
    gradcheck(lambda x: (x * b).sum(), [a])
    assert b.grad is None


# ---------------------------------------------------------------------------
# 10. neg / sub
# ---------------------------------------------------------------------------

def test_neg_forward():
    a = BasicTensor([[1.0, -2.0], [3.0, -4.0]])
    assert np.allclose((-a).data, [[-1.0, 2.0], [-3.0, 4.0]])


def test_neg_backward():
    a = BasicTensor(3.0, requires_grad=True)
    (-a).backward()
    assert np.allclose(a.grad, -1.0)


def test_gradcheck_neg():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    gradcheck(lambda x: (-x).sum(), [a])


def test_sub_forward():
    a = BasicTensor([5.0, 7.0])
    b = BasicTensor([2.0, 3.0])
    assert np.allclose((a - b).data, [3.0, 4.0])


def test_sub_backward_signes_opposes():
    a = BasicTensor(5.0, requires_grad=True)
    b = BasicTensor(2.0, requires_grad=True)
    (a - b).backward()
    assert np.allclose(a.grad, 1.0)
    assert np.allclose(b.grad, -1.0)


def test_gradcheck_sub():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    b = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    gradcheck(lambda x, y: (x - y).sum(), [a, b])


def test_gradcheck_sub_broadcast():
    a = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    b = BasicTensor(np.random.randn(4), requires_grad=True)
    gradcheck(lambda x, y: (x - y).sum(), [a, b])


# ---------------------------------------------------------------------------
# 11. matmul
# ---------------------------------------------------------------------------

def test_matmul_forward():
    a = BasicTensor([[1.0, 2.0], [3.0, 4.0]])
    b = BasicTensor([[5.0, 6.0], [7.0, 8.0]])
    assert np.allclose((a @ b).data, [[19.0, 22.0], [43.0, 50.0]])


def test_matmul_shape():
    a = BasicTensor(np.random.randn(2, 3))
    b = BasicTensor(np.random.randn(3, 4))
    assert (a @ b).data.shape == (2, 4)


def test_matmul_backward_shapes():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    b = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    (a @ b).sum().backward()
    assert a.grad.shape == (2, 3)
    assert b.grad.shape == (3, 4)


def test_matmul_backward_valeurs():
    A = np.random.randn(2, 3).astype(np.float32)
    B = np.random.randn(3, 4).astype(np.float32)
    a = BasicTensor(A, requires_grad=True)
    b = BasicTensor(B, requires_grad=True)
    (a @ b).sum().backward()
    ones = np.ones((2, 4), dtype=np.float32)
    assert np.allclose(a.grad, ones @ B.T, atol=1e-5)
    assert np.allclose(b.grad, A.T @ ones, atol=1e-5)


def test_gradcheck_matmul():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    b = BasicTensor(np.random.randn(3, 2), requires_grad=True)
    gradcheck(lambda x, y: (x @ y).sum(), [a, b])


def test_gradcheck_matmul_non_carre():
    a = BasicTensor(np.random.randn(3, 5), requires_grad=True)
    b = BasicTensor(np.random.randn(5, 2), requires_grad=True)
    gradcheck(lambda x, y: (x @ y).sum(), [a, b])


def test_matmul_contre_pytorch():
    torch = pytest.importorskip("torch")
    A = np.random.randn(3, 4).astype(np.float32)
    B = np.random.randn(4, 2).astype(np.float32)

    ta = torch.tensor(A, requires_grad=True)
    tb = torch.tensor(B, requires_grad=True)
    (ta @ tb).sum().backward()

    a = BasicTensor(A, requires_grad=True)
    b = BasicTensor(B, requires_grad=True)
    (a @ b).sum().backward()

    assert np.allclose(a.grad, ta.grad.numpy(), atol=1e-4)
    assert np.allclose(b.grad, tb.grad.numpy(), atol=1e-4)


def test_matmul_couche_lineaire():
    x = BasicTensor(np.random.randn(8, 4), requires_grad=True)
    W = BasicTensor(np.random.randn(4, 3), requires_grad=True)
    b = BasicTensor(np.random.randn(3), requires_grad=True)
    ((x @ W) + b).sum().backward()
    assert x.grad.shape == (8, 4)
    assert W.grad.shape == (4, 3)
    assert b.grad.shape == (3,)
    assert np.allclose(b.grad, 8.0)  # 8 lignes de batch


# ---------------------------------------------------------------------------
# 12. pow / div
# ---------------------------------------------------------------------------

def test_pow_forward():
    a = BasicTensor([2.0, 3.0])
    assert np.allclose(a.pow(2.0).data, [4.0, 9.0])


def test_pow_backward_exposant_constant():
    """d(a^2)/da = 2a"""
    a = BasicTensor(3.0, requires_grad=True)
    a.pow(2.0).backward()
    assert np.allclose(a.grad, 6.0)


def test_gradcheck_pow_carre():
    a = BasicTensor(np.random.rand(2, 3) + 1.0, requires_grad=True)  # > 0
    gradcheck(lambda x: x.pow(2.0).sum(), [a])


def test_gradcheck_pow_inverse():
    a = BasicTensor(np.random.rand(2, 3) + 1.0, requires_grad=True)
    gradcheck(lambda x: x.pow(-1.0).sum(), [a])


def test_div_forward():
    a = BasicTensor([6.0, 8.0])
    b = BasicTensor([2.0, 4.0])
    assert np.allclose((a / b).data, [3.0, 2.0])


def test_gradcheck_div():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    b = BasicTensor(np.random.rand(2, 3) + 1.0, requires_grad=True)  # loin de 0
    gradcheck(lambda x, y: (x / y).sum(), [a, b])


# ---------------------------------------------------------------------------
# 13. relu
# ---------------------------------------------------------------------------

def test_relu_forward():
    a = BasicTensor([-2.0, -0.5, 0.0, 1.0, 3.0])
    assert np.allclose(a.relu().data, [0.0, 0.0, 0.0, 1.0, 3.0])


def test_relu_backward_est_une_indicatrice():
    a = BasicTensor([-2.0, 5.0, 3.0], requires_grad=True)
    a.relu().sum().backward()
    assert np.allclose(a.grad, [0.0, 1.0, 1.0])


def test_relu_backward_zero_exclu():
    a = BasicTensor([0.0], requires_grad=True)
    a.relu().sum().backward()
    assert np.allclose(a.grad, [0.0])


def test_gradcheck_relu():
    donnees = np.random.randn(2, 4)
    donnees = np.where(np.abs(donnees) < 0.1, 0.5, donnees)
    a = BasicTensor(donnees, requires_grad=True)
    gradcheck(lambda x: x.relu().sum(), [a])


def test_relu_contre_pytorch():
    torch = pytest.importorskip("torch")
    donnees = np.array([[-2.0, 1.0], [0.5, -0.3]], dtype=np.float32)

    ta = torch.tensor(donnees, requires_grad=True)
    torch.relu(ta).sum().backward()

    a = BasicTensor(donnees, requires_grad=True)
    a.relu().sum().backward()

    assert np.allclose(a.grad, ta.grad.numpy())


# ---------------------------------------------------------------------------
# 14. maximum (element par element)
# ---------------------------------------------------------------------------

def test_maximum_forward():
    a = BasicTensor([1.0, 5.0, 3.0])
    b = BasicTensor([4.0, 2.0, 3.0])
    assert np.allclose(a.maximum(b).data, [4.0, 5.0, 3.0])


def test_maximum_backward_va_au_plus_grand():
    a = BasicTensor([1.0, 5.0], requires_grad=True)
    b = BasicTensor([4.0, 2.0], requires_grad=True)
    a.maximum(b).sum().backward()
    assert np.allclose(a.grad, [0.0, 1.0])
    assert np.allclose(b.grad, [1.0, 0.0])


def test_maximum_egalite_un_seul_recoit():
    a = BasicTensor([3.0], requires_grad=True)
    b = BasicTensor([3.0], requires_grad=True)
    a.maximum(b).sum().backward()
    total = float(a.grad[0]) + float(b.grad[0])
    assert np.isclose(total, 1.0)


def test_gradcheck_maximum():
    a = BasicTensor(np.random.randn(2, 3) + 5.0, requires_grad=True)
    b = BasicTensor(np.random.randn(2, 3) - 5.0, requires_grad=True)
    gradcheck(lambda x, y: x.maximum(y).sum(), [a, b], eps=1e-2, atol=1e-2)


def test_maximum_broadcast():
    a = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    z = BasicTensor(0.0)
    out = a.maximum(z)
    assert out.data.shape == (3, 4)


# ---------------------------------------------------------------------------
# 15. max (reduction)
# ---------------------------------------------------------------------------

def test_max_global_forward():
    a = BasicTensor([[1.0, 7.0], [3.0, 2.0]])
    assert np.allclose(a.max().data, 7.0)
    assert a.max().data.shape == ()


def test_max_axe_forward():
    a = BasicTensor([[1.0, 7.0], [3.0, 2.0]])
    assert np.allclose(a.max(axis=1).data, [7.0, 3.0])
    assert np.allclose(a.max(axis=0).data, [3.0, 7.0])


def test_max_keepdims():
    a = BasicTensor([[1.0, 7.0], [3.0, 2.0]])
    assert a.max(axis=1, keepdims=True).data.shape == (2, 1)


def test_max_global_backward():
    a = BasicTensor([[1.0, 7.0], [3.0, 2.0]], requires_grad=True)
    a.max().backward()
    assert np.allclose(a.grad, [[0.0, 1.0], [0.0, 0.0]])


def test_max_axe_backward():
    a = BasicTensor([[1.0, 7.0], [3.0, 2.0]], requires_grad=True)
    a.max(axis=1).sum().backward()
    assert np.allclose(a.grad, [[0.0, 1.0], [1.0, 0.0]])


def test_max_keepdims_backward():
    a = BasicTensor([[1.0, 7.0], [3.0, 2.0]], requires_grad=True)
    a.max(axis=1, keepdims=True).sum().backward()
    assert np.allclose(a.grad, [[0.0, 1.0], [1.0, 0.0]])


def test_max_grad_shape_preservee():
    a = BasicTensor(np.random.randn(3, 4, 5), requires_grad=True)
    a.max(axis=1).sum().backward()
    assert a.grad.shape == (3, 4, 5)


def test_max_contre_pytorch():
    torch = pytest.importorskip("torch")
    donnees = np.random.randn(3, 4).astype(np.float32)

    ta = torch.tensor(donnees, requires_grad=True)
    ta.max(dim=1).values.sum().backward()

    a = BasicTensor(donnees, requires_grad=True)
    a.max(axis=1).sum().backward()

    assert np.allclose(a.grad, ta.grad.numpy())


def test_max_dtype():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    a.max(axis=1).sum().backward()
    assert a.grad.dtype == np.float32


# ---------------------------------------------------------------------------
# 16. Compositions
# ---------------------------------------------------------------------------

def test_gradcheck_couche_lineaire_relu():
    x = BasicTensor(np.random.randn(4, 3), requires_grad=True)
    W = BasicTensor(np.random.randn(3, 2), requires_grad=True)
    b = BasicTensor(np.random.randn(2), requires_grad=True)
    gradcheck(lambda a, w, c: ((a @ w) + c).relu().sum(), [x, W, b])


def test_gradcheck_deux_couches():
    x = BasicTensor(np.random.randn(4, 3), requires_grad=True)
    W1 = BasicTensor(np.random.randn(3, 5), requires_grad=True)
    W2 = BasicTensor(np.random.randn(5, 2), requires_grad=True)
    gradcheck(lambda a, w1, w2: ((a @ w1).relu() @ w2).sum(), [x, W1, W2], atol=1e-1, eps=1e-3)


def test_mlp_contre_pytorch():
    torch = pytest.importorskip("torch")
    X = np.random.randn(4, 3).astype(np.float32)
    W1 = np.random.randn(3, 5).astype(np.float32)
    W2 = np.random.randn(5, 2).astype(np.float32)

    tx = torch.tensor(X, requires_grad=True)
    tw1 = torch.tensor(W1, requires_grad=True)
    tw2 = torch.tensor(W2, requires_grad=True)
    (torch.relu(tx @ tw1) @ tw2).sum().backward()

    x = BasicTensor(X, requires_grad=True)
    w1 = BasicTensor(W1, requires_grad=True)
    w2 = BasicTensor(W2, requires_grad=True)
    ((x @ w1).relu() @ w2).sum().backward()

    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-4)
    assert np.allclose(w1.grad, tw1.grad.numpy(), atol=1e-4)
    assert np.allclose(w2.grad, tw2.grad.numpy(), atol=1e-4)


# ---------------------------------------------------------------------------
# 17. sum avec axe
# ---------------------------------------------------------------------------

def test_sum_axe_forward():
    a = BasicTensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert np.allclose(a.sum(axis=0).data, [5.0, 7.0, 9.0])
    assert np.allclose(a.sum(axis=1).data, [6.0, 15.0])


def test_sum_axe_shape():
    a = BasicTensor(np.random.randn(3, 4, 5))
    assert a.sum(axis=0).data.shape == (4, 5)
    assert a.sum(axis=1).data.shape == (3, 5)
    assert a.sum(axis=2).data.shape == (3, 4)


def test_sum_keepdims_shape():
    a = BasicTensor(np.random.randn(3, 4))
    assert a.sum(axis=1, keepdims=True).data.shape == (3, 1)
    assert a.sum(axis=0, keepdims=True).data.shape == (1, 4)


def test_sum_global_inchange():
    a = BasicTensor([[1.0, 2.0], [3.0, 4.0]])
    assert a.sum().data.shape == ()
    assert np.allclose(a.sum().data, 10.0)


def test_sum_axe_backward_un_partout():
    a = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    a.sum(axis=1).sum().backward()
    assert a.grad.shape == (3, 4)
    assert np.allclose(a.grad, np.ones((3, 4)))


def test_sum_keepdims_backward():
    a = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    a.sum(axis=0, keepdims=True).sum().backward()
    assert a.grad.shape == (3, 4)
    assert np.allclose(a.grad, np.ones((3, 4)))


def test_sum_axe_backward_pondere():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    poids = BasicTensor([10.0, 100.0], requires_grad=False)
    (a.sum(axis=1) * poids).sum().backward()
    assert np.allclose(a.grad[0], 10.0)
    assert np.allclose(a.grad[1], 100.0)


def test_sum_grad_dtype():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    a.sum(axis=1).sum().backward()
    assert a.grad.dtype == np.float32


def test_sum_accumule_deux_fois():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    a.sum(axis=1).sum().backward()
    a.sum(axis=1).sum().backward()
    assert np.allclose(a.grad, 2.0)


def test_gradcheck_sum_axe():
    a = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    gradcheck(lambda x: x.sum(axis=1).sum(), [a])


def test_gradcheck_sum_keepdims():
    a = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    gradcheck(lambda x: x.sum(axis=0, keepdims=True).sum(), [a])


def test_gradcheck_sum_axe_3d():
    a = BasicTensor(np.random.randn(2, 3, 4), requires_grad=True)
    gradcheck(lambda x: x.sum(axis=1).sum(), [a])


def test_sum2_contre_pytorch():
    torch = pytest.importorskip("torch")
    donnees = np.random.randn(3, 4).astype(np.float32)

    ta = torch.tensor(donnees, requires_grad=True)
    (ta.sum(dim=1) * ta.sum(dim=1)).sum().backward()

    a = BasicTensor(donnees, requires_grad=True)
    (a.sum(axis=1) * a.sum(axis=1)).sum().backward()

    assert np.allclose(a.grad, ta.grad.numpy(), atol=1e-4)


# ---------------------------------------------------------------------------
# 18. mean
# ---------------------------------------------------------------------------

def test_mean_forward():
    a = BasicTensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert np.allclose(a.mean().data, 3.5)
    assert np.allclose(a.mean(axis=1).data, [2.0, 5.0])


def test_mean_backward():
    a = BasicTensor(np.random.randn(2, 5), requires_grad=True)
    a.mean().backward()
    assert np.allclose(a.grad, 1.0 / 10.0, atol=1e-6)


def test_mean_axe_backward():
    a = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    a.mean(axis=1).sum().backward()
    assert np.allclose(a.grad, 1.0 / 4.0, atol=1e-6)


def test_gradcheck_mean():
    a = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    gradcheck(lambda x: x.mean(axis=1).sum(), [a])


# ---------------------------------------------------------------------------
# 19. exp
# ---------------------------------------------------------------------------

def test_exp_forward():
    a = BasicTensor([0.0, 1.0, 2.0])
    assert np.allclose(a.exp().data, [1.0, np.e, np.e ** 2], atol=1e-5)


def test_exp_backward_egale_la_sortie():
    a = BasicTensor([0.0, 1.0, 2.0], requires_grad=True)
    out = a.exp()
    out.sum().backward()
    assert np.allclose(a.grad, out.data, atol=1e-5)


def test_gradcheck_exp():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    gradcheck(lambda x: x.exp().sum(), [a], atol=1e-1, eps=1e-1)


def test_exp_contre_pytorch():
    torch = pytest.importorskip("torch")
    donnees = np.random.randn(2, 3).astype(np.float32)

    ta = torch.tensor(donnees, requires_grad=True)
    ta.exp().sum().backward()

    a = BasicTensor(donnees, requires_grad=True)
    a.exp().sum().backward()

    assert np.allclose(a.grad, ta.grad.numpy(), atol=1e-4)


def test_exp_deborde_sur_grands_logits():
    """exp(800) = inf. -> log-sum-exp trick"""
    with pytest.warns(RuntimeWarning, match="overflow"):
        a = BasicTensor([800.0])
        assert np.isinf(a.exp().data[0])


# ---------------------------------------------------------------------------
# 20. log
# ---------------------------------------------------------------------------

def test_log_forward():
    a = BasicTensor([1.0, np.e, np.e ** 2])
    assert np.allclose(a.log().data, [0.0, 1.0, 2.0], atol=1e-5)


def test_log_backward_inverse():
    a = BasicTensor([1.0, 2.0, 4.0], requires_grad=True)
    a.log().sum().backward()
    assert np.allclose(a.grad, [1.0, 0.5, 0.25], atol=1e-5)


def test_gradcheck_log():
    a = BasicTensor(np.random.rand(2, 3) + 1.0, requires_grad=True)
    gradcheck(lambda x: x.log().sum(), [a])


def test_log_contre_pytorch():
    torch = pytest.importorskip("torch")
    donnees = (np.random.rand(2, 3) + 1.0).astype(np.float32)

    ta = torch.tensor(donnees, requires_grad=True)
    ta.log().sum().backward()

    a = BasicTensor(donnees, requires_grad=True)
    a.log().sum().backward()

    assert np.allclose(a.grad, ta.grad.numpy(), atol=1e-4)


def test_log_exp_est_identite():
    a = BasicTensor(np.random.rand(2, 3) + 1.0, requires_grad=True)
    assert np.allclose(a.exp().log().data, a.data, atol=1e-4)


def test_gradcheck_log_exp():
    a = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    gradcheck(lambda x: x.exp().log().sum(), [a])


# ---------------------------------------------------------------------------
# 21. Composition softmax naif
# ---------------------------------------------------------------------------

def test_softmax_naif_somme_a_un():
    logits = BasicTensor(np.random.randn(3, 5), requires_grad=True)
    e = logits.exp()
    probas = e / e.sum(axis=1, keepdims=True)
    assert np.allclose(probas.data.sum(axis=1), 1.0, atol=1e-5)


def test_gradcheck_softmax_naif():
    logits = BasicTensor(np.random.randn(3, 4) * 0.5, requires_grad=True)

    def softmax_somme(x):
        e = x.exp()
        return (e / e.sum(axis=1, keepdims=True)).sum()

    gradcheck(softmax_somme, [logits])


def test_softmax_naif_deborde():
    """exp deborde et softmax donne des NaN."""
    with pytest.warns(RuntimeWarning):
        logits = BasicTensor([[800.0, 1.0, 2.0]])
        e = logits.exp()
        probas = e / e.sum(axis=1, keepdims=True)
        assert np.isnan(probas.data).any() or np.isinf(probas.data).any()

# ---------------------------------------------------------------------------
# 22. naive_softmax
# ---------------------------------------------------------------------------

def one_hot(indices, nb_classes):
    """Helper de test : indices (N,) -> one-hot (N, C) en BasicTensor."""
    indices = np.asarray(indices)
    m = np.zeros((len(indices), nb_classes), dtype=np.float32)
    m[np.arange(len(indices)), indices] = 1.0
    return BasicTensor(m)


def test_softmax_valeurs_connues():
    z = BasicTensor([[2.0, 1.0, 0.0]])
    p = z.naive_softmax()
    assert np.allclose(p.data, [[0.665, 0.245, 0.090]], atol=1e-3)


def test_softmax_chaque_ligne_somme_a_un():
    z = BasicTensor(np.random.randn(5, 4))
    p = z.naive_softmax()
    assert np.allclose(p.data.sum(axis=-1), 1.0, atol=1e-5)


def test_softmax_shape():
    z = BasicTensor(np.random.randn(5, 4))
    assert z.naive_softmax().data.shape == (5, 4)


def test_softmax_positif():
    z = BasicTensor(np.random.randn(5, 4) * 3)
    assert (z.naive_softmax().data > 0).all()


def test_softmax_logits_egaux_donne_uniforme():
    z = BasicTensor(np.zeros((2, 4)))
    assert np.allclose(z.naive_softmax().data, 0.25)


def test_softmax_invariant_par_translation():
    z = np.random.randn(3, 4).astype(np.float32)
    p1 = BasicTensor(z).naive_softmax().data
    p2 = BasicTensor(z + 5.0).naive_softmax().data
    assert np.allclose(p1, p2, atol=1e-5)


def test_softmax_1d():
    z = BasicTensor([2.0, 1.0, 0.0])
    p = z.naive_softmax()
    assert np.isclose(p.data.sum(), 1.0, atol=1e-5)


def test_softmax_contre_pytorch():
    torch = pytest.importorskip("torch")
    z = np.random.randn(3, 4).astype(np.float32)
    ref = torch.softmax(torch.tensor(z), dim=-1).numpy()
    assert np.allclose(BasicTensor(z).naive_softmax().data, ref, atol=1e-5)


def test_gradcheck_softmax():
    z = BasicTensor(np.random.randn(3, 4) * 0.5, requires_grad=True)
    poids = BasicTensor(np.random.randn(3, 4))
    gradcheck(lambda x: (x.naive_softmax() * poids).sum(), [z])


# ---------------------------------------------------------------------------
# 23. naive_cross_entropy
# ---------------------------------------------------------------------------

def test_ce_valeur_connue():
    """z = [2, 1, 0], bonne classe 0 -> -log(0.665) = 0.408"""
    z = BasicTensor([[2.0, 1.0, 0.0]])
    loss = z.naive_softmax().naive_cross_entropy(one_hot([0], 3))
    assert loss.data.shape == ()
    assert np.isclose(loss.data, 0.408, atol=1e-3)


def test_ce_renvoie_un_scalaire():
    z = BasicTensor(np.random.randn(8, 5))
    loss = z.naive_softmax().naive_cross_entropy(one_hot(np.random.randint(0, 5, 8), 5))
    assert loss.data.shape == ()


def test_ce_logits_uniformes_donne_log_c():
    z = BasicTensor(np.zeros((4, 10)))
    loss = z.naive_softmax().naive_cross_entropy(one_hot([0, 3, 7, 9], 10))
    assert np.isclose(loss.data, np.log(10), atol=1e-4)


def test_ce_bonne_prediction_loss_faible():
    z = BasicTensor([[10.0, 0.0, 0.0]])
    loss = z.naive_softmax().naive_cross_entropy(one_hot([0], 3))
    assert loss.data < 0.01


def test_ce_mauvaise_prediction_loss_forte():
    z = BasicTensor([[10.0, 0.0, 0.0]])
    loss = z.naive_softmax().naive_cross_entropy(one_hot([2], 3))
    assert loss.data > 5.0


def test_ce_toujours_positive():
    z = BasicTensor(np.random.randn(6, 4))
    loss = z.naive_softmax().naive_cross_entropy(one_hot(np.random.randint(0, 4, 6), 4))
    assert loss.data >= 0


def test_ce_moyenne_independante_de_la_taille_du_batch():
    z = np.random.randn(3, 4).astype(np.float32)
    cibles = [0, 2, 1]
    l1 = BasicTensor(z).naive_softmax().naive_cross_entropy(one_hot(cibles, 4))
    l2 = BasicTensor(np.concatenate([z, z])).naive_softmax().naive_cross_entropy(
        one_hot(cibles + cibles, 4))
    assert np.isclose(l1.data, l2.data, atol=1e-5)


def test_ce_accepte_soft_target():
    """La forme generale -sum(y * log p) marche aussi avec des cibles non one-hot."""
    z = BasicTensor([[2.0, 1.0, 0.0]])
    cible = BasicTensor([[0.5, 0.5, 0.0]])
    loss = z.naive_softmax().naive_cross_entropy(cible)
    attendu = -(0.5 * np.log(0.665) + 0.5 * np.log(0.245))
    assert np.isclose(loss.data, attendu, atol=1e-2)


def test_ce_contre_pytorch():
    torch = pytest.importorskip("torch")
    z = np.random.randn(5, 4).astype(np.float32)
    cibles = np.random.randint(0, 4, 5)

    ref = torch.nn.functional.cross_entropy(torch.tensor(z), torch.tensor(cibles, dtype=torch.long))

    loss = BasicTensor(z).naive_softmax().naive_cross_entropy(one_hot(cibles, 4))
    assert np.isclose(loss.data, ref.item(), atol=1e-5)


# ---------------------------------------------------------------------------
# 24. Gradients de softmax + CE
# ---------------------------------------------------------------------------

def test_gradcheck_ce():
    z = BasicTensor(np.random.randn(4, 3) * 0.5, requires_grad=True)
    cible = one_hot([0, 2, 1, 1], 3)
    gradcheck(lambda x: x.naive_softmax().naive_cross_entropy(cible), [z])


def test_ce_gradient_vaut_p_moins_y_sur_n():
    N, C = 4, 3
    z = BasicTensor(np.random.randn(N, C), requires_grad=True)
    cible = one_hot([0, 2, 1, 1], C)

    p = z.naive_softmax()
    p.naive_cross_entropy(cible).backward()

    attendu = (p.data - cible.data) / N
    assert np.allclose(z.grad, attendu, atol=1e-5)


def test_ce_gradient_contre_pytorch():
    torch = pytest.importorskip("torch")
    z = np.random.randn(5, 4).astype(np.float32)
    cibles = np.random.randint(0, 4, 5)

    tz = torch.tensor(z, requires_grad=True)
    torch.nn.functional.cross_entropy(tz, torch.tensor(cibles, dtype=torch.long)).backward()

    bz = BasicTensor(z, requires_grad=True)
    bz.naive_softmax().naive_cross_entropy(one_hot(cibles, 4)).backward()

    assert np.allclose(bz.grad, tz.grad.numpy(), atol=1e-5)


def test_ce_cible_sans_gradient():
    z = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    cible = one_hot([0, 1], 3)
    z.naive_softmax().naive_cross_entropy(cible).backward()
    assert cible.grad is None


# ---------------------------------------------------------------------------
# 25. Version naive casse sur de grands logits
#
# Ces tests permettent de voir pourquoi on utilise une autre formule pour la CE
# ---------------------------------------------------------------------------

@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_softmax_naif_casse_sur_grands_logits():
    z = BasicTensor([[1000.0, 0.0, 0.0]])
    p = z.naive_softmax()
    assert np.isnan(p.data).any()       # exp(1000) = inf, inf / inf = nan


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_ce_naive_casse_sur_grands_logits():
    z = BasicTensor([[1000.0, 0.0, 0.0]])
    loss = z.naive_softmax().naive_cross_entropy(one_hot([0], 3))
    assert not np.isfinite(loss.data)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_ce_naive_casse_sur_logits_tres_negatifs():
    """exp(-1000) = 0, proba devient 0, log(0) = -inf."""
    z = BasicTensor([[0.0, 1000.0, 0.0]])
    loss = z.naive_softmax().naive_cross_entropy(one_hot([0], 3))
    assert not np.isfinite(loss.data)


def test_pytorch_ne_casse_pas_lui():
    """Meme entree, PyTorch donne un resultat fini"""
    torch = pytest.importorskip("torch")
    ref = torch.nn.functional.cross_entropy(
        torch.tensor([[1000.0, 0.0, 0.0]]), torch.tensor([0]))
    assert np.isfinite(ref.item())


def test_softmax_stable_sur_grands_logits():
    z = BasicTensor([[1000.0, 0.0, 0.0]])
    p = z.stable_softmax()
    # Ne casse plus !
    assert not np.isnan(p.data).any()

# ---------------------------------------------------------------------------
# 26. __getitem__
# ---------------------------------------------------------------------------

def test_getitem_forward():
    x = BasicTensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert np.allclose(x[1].data, [4.0, 5.0, 6.0])
    assert np.allclose(x[:, 0].data, [1.0, 4.0])

def test_getitem_backward_place_le_gradient():
    x = BasicTensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    x[1].backward()
    assert np.allclose(x.grad, [0.0, 1.0, 0.0, 0.0])

def test_getitem_indices_repetes_accumulent():
    """le meme indice deux fois doit s'add"""
    x = BasicTensor([1.0, 2.0, 3.0, 4.0, 5.0], requires_grad=True)
    y = x[np.array([1, 1, 3])]
    (y * BasicTensor([10.0, 20.0, 30.0])).sum().backward()
    assert np.allclose(x.grad, [0.0, 30.0, 0.0, 30.0, 0.0])

def test_getitem_selection_par_ligne():
    """CE: un element par ligne."""
    x = BasicTensor(np.arange(6.0).reshape(2, 3), requires_grad=True)
    y = x[np.arange(2), np.array([2, 0])]
    assert np.allclose(y.data, [2.0, 3.0])
    y.sum().backward()
    assert np.allclose(x.grad, [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])

def test_getitem_index_tensor():
    x = BasicTensor([1.0, 2.0, 3.0], requires_grad=True)
    idx = BasicTensor([2, 0])
    assert np.allclose(x[idx].data, [3.0, 1.0])

def test_gradcheck_getitem_slice():
    x = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    gradcheck(lambda a: (a[1:, ::2] * a[1:, ::2]).sum(), [x])

# ---------------------------------------------------------------------------
# 27. transpose / swapaxes / .T
# ---------------------------------------------------------------------------

def test_transpose_forward():
    x = BasicTensor(np.arange(6.0).reshape(2, 3))
    assert x.T.data.shape == (3, 2)
    assert np.allclose(x.T.data, np.arange(6.0).reshape(2, 3).T)

def test_transpose_axes():
    x = BasicTensor(np.random.randn(2, 3, 4))
    assert x.transpose((2, 0, 1)).data.shape == (4, 2, 3)
    assert x.transpose((-1, 0, 1)).data.shape == (4, 2, 3)

def test_transpose_backward_shape():
    x = BasicTensor(np.random.randn(2, 3, 4), requires_grad=True)
    x.transpose((2, 0, 1)).sum().backward()
    assert x.grad.shape == (2, 3, 4)

def test_gradcheck_transpose_axes():
    """Poids non symetriques"""
    x = BasicTensor(np.random.randn(2, 3, 4), requires_grad=True)
    w = BasicTensor(np.random.randn(4, 2, 3))
    gradcheck(lambda a: (a.transpose((2, 0, 1)) * w).sum(), [x])

def test_swapaxes():
    x = BasicTensor(np.random.randn(2, 3, 4))
    assert x.swapaxes(0, 2).data.shape == (4, 3, 2)
    assert np.allclose(x.swapaxes(1, 2).data, np.swapaxes(x.data, 1, 2))

def test_gradcheck_swapaxes():
    x = BasicTensor(np.random.randn(2, 3, 4), requires_grad=True)
    w = BasicTensor(np.random.randn(2, 4, 3))
    gradcheck(lambda a: (a.swapaxes(1, 2) * w).sum(), [x])

# ---------------------------------------------------------------------------
# 28? reshape / flatten / squeeze / expand_dims
# ---------------------------------------------------------------------------

def test_reshape_forward():
    x = BasicTensor(np.arange(6.0))
    assert x.reshape(2, 3).data.shape == (2, 3)
    assert x.reshape((3, 2)).data.shape == (3, 2)
    assert x.reshape(-1, 2).data.shape == (3, 2)

def test_gradcheck_reshape():
    x = BasicTensor(np.random.randn(2, 6), requires_grad=True)
    w = BasicTensor(np.random.randn(3, 4))
    gradcheck(lambda a: (a.reshape(3, 4) * w).sum(), [x])

def test_flatten():
    x = BasicTensor(np.random.randn(5, 2, 3, 4))
    assert x.flatten().data.shape == (5, 24)
    assert x.flatten(start_axis=2).data.shape == (5, 2, 12)

def test_flatten_backward_shape():
    x = BasicTensor(np.random.randn(5, 2, 3), requires_grad=True)
    x.flatten().sum().backward()
    assert x.grad.shape == (5, 2, 3)

def test_squeeze():
    x = BasicTensor(np.random.randn(1, 2, 1, 3))
    assert x.squeeze().data.shape == (2, 3)
    assert x.squeeze(0).data.shape == (2, 1, 3)

def test_expand_dims():
    x = BasicTensor(np.random.randn(2, 3))
    assert x.expand_dims(0).data.shape == (1, 2, 3)
    assert x.expand_dims(-1).data.shape == (2, 3, 1)

def test_squeeze_expand_dims_backward():
    x = BasicTensor(np.random.randn(2, 3), requires_grad=True)
    x.expand_dims(0).squeeze(0).sum().backward()
    assert x.grad.shape == (2, 3)
    assert np.allclose(x.grad, 1.0)

# ---------------------------------------------------------------------------
# 29. div / pow en primitives
# ---------------------------------------------------------------------------

def test_div_backward_valeurs():
    """d(a/b)/da = 1/b, d(a/b)/db = -a/b^2"""
    a = BasicTensor(6.0, requires_grad=True)
    b = BasicTensor(2.0, requires_grad=True)
    (a / b).backward()
    assert np.isclose(a.grad, 0.5)
    assert np.isclose(b.grad, -1.5)

def test_div_par_constante():
    a = BasicTensor([2.0, 4.0], requires_grad=True)
    (a / 2.0).sum().backward()
    assert np.allclose(a.grad, 0.5)

def test_gradcheck_div_broadcast():
    a = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    b = BasicTensor(np.random.rand(4) + 1.0, requires_grad=True)
    gradcheck(lambda x, y: (x / y).sum(), [a, b])

def test_pow_exposant_constant_sur_negatifs():
    """Exposant sans requires_grad : pas de log calcule, donc pas de NaN."""
    x = BasicTensor([-2.0, 3.0], requires_grad=True)
    (x ** 2).sum().backward()
    assert np.allclose(x.grad, [-4.0, 6.0])
    assert not np.isnan(x.grad).any()

def test_pow_backward_exposant():
    """d(a^b)/db = a^b * ln(a)"""
    a = BasicTensor(2.0)
    b = BasicTensor(3.0, requires_grad=True)
    (a ** b).backward()
    assert np.isclose(b.grad, 8.0 * np.log(2.0), atol=1e-5)

def test_gradcheck_pow_deux_entrees():
    a = BasicTensor(np.random.rand(2, 3) + 1.0, requires_grad=True)
    b = BasicTensor(np.random.rand(2, 3) + 0.5, requires_grad=True)
    gradcheck(lambda x, y: (x ** y).sum(), [a, b])

# ---------------------------------------------------------------------------
# 30. Ops inversees
# ---------------------------------------------------------------------------

def test_radd_rmul():
    x = BasicTensor([1.0, 2.0], requires_grad=True)
    (2.0 + x * 1.0 + 3.0 * x).sum().backward()
    assert np.allclose(x.grad, 4.0)

def test_rsub_ordre_des_operandes():
    x = BasicTensor([1.0, 2.0], requires_grad=True)
    y = 5.0 - x
    assert np.allclose(y.data, [4.0, 3.0])
    y.sum().backward()
    assert np.allclose(x.grad, -1.0)

def test_rtruediv():
    x = BasicTensor([1.0, 2.0], requires_grad=True)
    y = 1.0 / x
    assert np.allclose(y.data, [1.0, 0.5])
    y.sum().backward()
    assert np.allclose(x.grad, [-1.0, -0.25])  # -1/x^2

def test_rpow():
    x = BasicTensor([1.0, 3.0], requires_grad=True)
    y = 2.0 ** x
    assert np.allclose(y.data, [2.0, 8.0])
    y.sum().backward()
    assert np.allclose(x.grad, y.data * np.log(2.0), atol=1e-5)

def test_rmatmul_ndarray():
    """__array_priority__ doit forcer numpy a deleguer au tenseur."""
    A = np.random.randn(2, 3).astype(np.float32)
    x = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    y = A @ x
    assert isinstance(y, BasicTensor)
    assert np.allclose(y.data, A @ x.data, atol=1e-5)
    y.sum().backward()
    assert x.grad.shape == (3, 4)

def test_ndarray_a_gauche_des_autres_ops():
    a = np.array([1.0, 2.0], dtype=np.float32)
    x = BasicTensor([3.0, 4.0], requires_grad=True)
    for y in (a + x, a * x, a - x, a / x):
        assert isinstance(y, BasicTensor)

# ---------------------------------------------------------------------------
# 31. lse / stable_softmax / log_softmax
# ---------------------------------------------------------------------------

def test_lse_valeur():
    x = np.random.randn(3, 4).astype(np.float32)
    attendu = np.log(np.exp(x).sum(axis=-1))
    assert np.allclose(BasicTensor(x).lse().data, attendu, atol=1e-5)

def test_lse_keepdims_shape():
    x = BasicTensor(np.random.randn(3, 4))
    assert x.lse().data.shape == (3,)
    assert x.lse(keepdims=True).data.shape == (3, 1)

def test_lse_grands_logits():
    x = BasicTensor([[1000.0, 1000.0]])
    assert np.isclose(x.lse().data[0], 1000.0 + np.log(2.0), atol=1e-3)

def test_gradient_lse_est_le_softmax():
    """d lse(z) / dz = softmax(z)"""
    z = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    z.lse().sum().backward()
    e = np.exp(z.data - z.data.max(axis=-1, keepdims=True))
    assert np.allclose(z.grad, e / e.sum(axis=-1, keepdims=True), atol=1e-5)

def test_stable_softmax_egal_naif_sur_petits_logits():
    z = np.random.randn(3, 4).astype(np.float32)
    assert np.allclose(BasicTensor(z).stable_softmax().data,
                       BasicTensor(z).naive_softmax().data, atol=1e-6)

def test_stable_softmax_grands_logits():
    p = BasicTensor([[1000.0, 0.0, 0.0]]).stable_softmax().data
    assert np.isfinite(p).all()
    assert np.allclose(p, [[1.0, 0.0, 0.0]], atol=1e-6)

def test_gradcheck_stable_softmax():
    z = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    w = BasicTensor(np.random.randn(3, 4))
    gradcheck(lambda x: (x.stable_softmax() * w).sum(), [z])

def test_log_softmax_cas_qui_cassait():
    z = BasicTensor([[0.0, 1000.0, 0.0]])
    assert np.allclose(z.log_softmax().data, [[-1000.0, 0.0, -1000.0]])

def test_log_softmax_egal_log_du_softmax():
    z = np.random.randn(3, 4).astype(np.float32)
    assert np.allclose(BasicTensor(z).log_softmax().data,
                       np.log(BasicTensor(z).stable_softmax().data), atol=1e-5)

def test_gradcheck_log_softmax():
    z = BasicTensor(np.random.randn(3, 4), requires_grad=True)
    w = BasicTensor(np.random.randn(3, 4))
    gradcheck(lambda x: (x.log_softmax() * w).sum(), [z])

# ---------------------------------------------------------------------------
# 32. cross_entropy (sur logits)
# ---------------------------------------------------------------------------


def test_cross_entropy_valeur_connue():
    z = BasicTensor([[2.0, 1.0, 0.0]])
    assert np.isclose(z.cross_entropy(one_hot([0], 3)).data, 0.4076, atol=1e-3)

def test_cross_entropy_grands_logits():
    z = BasicTensor([[0.0, 1000.0, 0.0]])
    loss = z.cross_entropy(one_hot([0], 3))
    assert np.isfinite(loss.data)
    assert np.isclose(loss.data, 1000.0)

def test_cross_entropy_gradient_p_moins_y():
    N, C = 4, 3
    z = BasicTensor(np.random.randn(N, C), requires_grad=True)
    y = one_hot([0, 2, 1, 1], C)
    z.cross_entropy(y).backward()
    e = np.exp(z.data - z.data.max(axis=-1, keepdims=True))
    p = e / e.sum(axis=-1, keepdims=True)
    assert np.allclose(z.grad, (p - y.data) / N, atol=1e-5)

def test_cross_entropy_contre_pytorch():
    torch = pytest.importorskip("torch")
    z = np.random.randn(5, 4).astype(np.float32)
    cibles = np.random.randint(0, 4, 5)

    tz = torch.tensor(z, requires_grad=True)
    ref = torch.nn.functional.cross_entropy(tz, torch.tensor(cibles, dtype=torch.long))
    ref.backward()

    bz = BasicTensor(z, requires_grad=True)
    loss = bz.cross_entropy(one_hot(cibles, 4))
    loss.backward()

    assert np.isclose(loss.data, ref.item(), atol=1e-5)
    assert np.allclose(bz.grad, tz.grad.numpy(), atol=1e-5)

# ---------------------------------------------------------------------------
# 33. detach / no_grad
# ---------------------------------------------------------------------------

def test_detach_coupe_le_graphe():
    x = BasicTensor([1.0, 2.0], requires_grad=True)
    d = x.detach()
    assert not d.requires_grad
    assert d.parents == []
    assert np.allclose(d.data, x.data)

def test_detach_bloque_le_gradient():
    """y = x * detach(x) : seule la branche non detachee donne du gradient."""
    x = BasicTensor([3.0], requires_grad=True)
    (x * x.detach()).sum().backward()
    assert np.allclose(x.grad, [3.0])  # et pas 6 = 2x

def test_no_grad_ne_construit_pas_de_graphe():
    x = BasicTensor([1.0, 2.0], requires_grad=True)
    with no_grad():
        y = (x * 2.0).sum()
    assert not y.requires_grad
    assert y.parents == []
    assert y._backward is None

def test_no_grad_restaure_apres():
    x = BasicTensor([1.0], requires_grad=True)
    with no_grad():
        pass
    assert (x * 2.0).requires_grad

def test_no_grad_imbrique():
    x = BasicTensor([1.0], requires_grad=True)
    with no_grad():
        with no_grad():
            pass
        assert not (x * 2.0).requires_grad
    assert (x * 2.0).requires_grad

def test_no_grad_restaure_meme_apres_exception():
    x = BasicTensor([1.0], requires_grad=True)
    with pytest.raises(RuntimeError):
        with no_grad():
            raise RuntimeError
    assert (x * 2.0).requires_grad


# ---------------------------------------------------------------------------
# dtype par defaut
# ---------------------------------------------------------------------------

def test_dtype_par_defaut_float32():
    assert get_default_dtype() == np.float32
    assert BasicTensor([1.0, 2.0]).dtype == np.float32


def test_ndarray_float64_converti_par_defaut():
    """les donnees de l'utilisateur passent au dtype par defaut."""
    assert BasicTensor(np.random.randn(3)).dtype == np.float32


def test_dtype_explicite():
    assert BasicTensor([1.0], dtype=np.float64).dtype == np.float64


def test_default_dtype_contexte():
    with default_dtype(np.float64):
        assert BasicTensor([1.0]).dtype == np.float64
    assert BasicTensor([1.0]).dtype == np.float32


def test_default_dtype_restaure_apres_exception():
    with pytest.raises(RuntimeError):
        with default_dtype(np.float64):
            raise RuntimeError
    assert get_default_dtype() == np.float32


def test_default_dtype_refuse_les_entiers():
    with pytest.raises(TypeError):
        set_default_dtype(np.int32)
    assert get_default_dtype() == np.float32


# ---------------------------------------------------------------------------
# Propagation du dtype dans les ops
# ---------------------------------------------------------------------------

def test_ops_gardent_le_float64():
    """Calcul float64 doit pas repasser en float32 a chaque op."""
    x = BasicTensor(np.random.randn(3, 4), dtype=np.float64)
    W = BasicTensor(np.random.randn(4, 2), dtype=np.float64)
    out = ((x @ W).relu().exp() + 1.0).log_softmax().sum()
    assert out.dtype == np.float64


def test_ops_float32_inchangees():
    x = BasicTensor(np.random.randn(3, 4))
    assert ((x * 2.0).exp().sum()).dtype == np.float32


def test_constantes_suivent_le_contexte():
    """x * 2.0 avec le dtype par defaut."""
    with default_dtype(np.float64):
        x = BasicTensor([1.0, 2.0])
        assert (x * 2.0).dtype == np.float64


def test_detach_garde_le_dtype():
    x = BasicTensor([1.0], dtype=np.float64)
    assert x.detach().dtype == np.float64


def test_grad_a_le_dtype_des_donnees():
    with default_dtype(np.float64):
        x = BasicTensor(np.random.randn(3), requires_grad=True)
        (x * x).sum().backward()
    assert x.grad.dtype == np.float64


def test_melange_float32_float64():
    """resultat passe en float64, mais grad garde le dtype de ses donnees."""
    w = BasicTensor(np.random.randn(3), requires_grad=True)                     # float32
    x = BasicTensor(np.random.randn(3), dtype=np.float64, requires_grad=True)   # float64
    out = (w * x).sum()
    assert out.dtype == np.float64
    out.backward()
    assert w.grad.dtype == np.float32
    assert x.grad.dtype == np.float64


# ---------------------------------------------------------------------------
# gradcheck precis en float64
# ---------------------------------------------------------------------------

def test_gradcheck_float64_tolerances_serrees():
    """avec float64 on peut descendre eps et les tolerances de plusieurs ordres de grandeur."""
    with default_dtype(np.float64):
        a = BasicTensor(np.random.randn(3, 4), requires_grad=True)
        b = BasicTensor(np.random.rand(4) + 1.0, requires_grad=True)
        gradcheck(lambda x, y: ((x / y).exp() * x).sum(), [a, b],
                  eps=1e-6, atol=1e-7, rtol=1e-6)


def test_gradcheck_float64_matmul_log_softmax():
    with default_dtype(np.float64):
        x = BasicTensor(np.random.randn(4, 3), requires_grad=True)
        W = BasicTensor(np.random.randn(3, 5), requires_grad=True)
        poids = BasicTensor(np.random.randn(4, 5))
        gradcheck(lambda a, w: ((a @ w).log_softmax() * poids).sum(), [x, W],
                  eps=1e-6, atol=1e-7, rtol=1e-6)


# ---------------------------------------------------------------------------
# stack
# ---------------------------------------------------------------------------

def _tenseurs(n=3, shape=(2, 4), seed=0):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(shape).astype(np.float32) for _ in range(n)]


@pytest.mark.parametrize("axis", [0, 1, 2, -1, -2])
def test_stack_forward_comme_numpy(axis):
    donnees = _tenseurs()
    sortie = BasicTensor.stack([BasicTensor(d) for d in donnees], axis=axis)
    assert np.array_equal(sortie.data, np.stack(donnees, axis=axis))


@pytest.mark.parametrize("axis", [0, 1, 2, -1])
def test_stack_redistribue_le_gradient(axis):
    """Chaque tenseur recoit exactement sa tranche du gradient de la sortie."""
    donnees = _tenseurs()
    tenseurs = [BasicTensor(d, requires_grad=True) for d in donnees]
    sortie = BasicTensor.stack(tenseurs, axis=axis)

    poids = np.random.default_rng(1).standard_normal(sortie.shape).astype(np.float32)
    (sortie * BasicTensor(poids)).sum().backward()

    for i, t in enumerate(tenseurs):
        assert np.allclose(t.grad, np.take(poids, i, axis=axis))


def test_stack_un_tenseur_present_deux_fois_accumule():
    """Le meme tenseur a deux places : ses deux gradients s'additionnent."""
    a = BasicTensor(np.array([1.0, 2.0]), requires_grad=True)
    b = BasicTensor(np.array([3.0, 4.0]), requires_grad=True)
    sortie = BasicTensor.stack([a, b, a])

    poids = np.array([[1.0, 10.0], [100.0, 1000.0], [2.0, 20.0]], dtype=np.float32)
    (sortie * BasicTensor(poids)).sum().backward()

    assert np.allclose(a.grad, [1.0 + 2.0, 10.0 + 20.0])
    assert np.allclose(b.grad, [100.0, 1000.0])


def test_stack_accepte_un_generateur():
    """Un generateur ne se parcourt qu'une fois : il ne doit pas etre consomme par le forward."""
    a = BasicTensor(np.array([1.0, 2.0]), requires_grad=True)
    sortie = BasicTensor.stack(t * 2 for t in [a, a])
    assert sortie.shape == (2, 2)
    sortie.sum().backward()
    assert np.allclose(a.grad, [4.0, 4.0])


def test_stack_sans_gradient_ne_construit_pas_de_graphe():
    sortie = BasicTensor.stack([BasicTensor(d) for d in _tenseurs()])
    assert not sortie.requires_grad
    assert sortie.parents == []


def test_stack_liste_vide():
    with pytest.raises(ValueError):
        BasicTensor.stack([])


def test_stack_shapes_differentes():
    with pytest.raises(ValueError):
        BasicTensor.stack([BasicTensor(np.zeros(2)), BasicTensor(np.zeros(3))])


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_stack_comme_pytorch(axis):
    torch = pytest.importorskip("torch")
    donnees = _tenseurs()

    nous = [BasicTensor(d, requires_grad=True) for d in donnees]
    eux = [torch.tensor(d, requires_grad=True) for d in donnees]
    s_nous = BasicTensor.stack(nous, axis=axis)
    s_eux = torch.stack(eux, dim=axis)
    assert np.allclose(s_nous.data, s_eux.detach().numpy())

    poids = np.random.default_rng(2).standard_normal(s_nous.shape).astype(np.float32)
    (s_nous * BasicTensor(poids)).sum().backward()
    (s_eux * torch.tensor(poids)).sum().backward()
    for t_nous, t_eux in zip(nous, eux):
        assert np.allclose(t_nous.grad, t_eux.grad.numpy())


# A coller dans tests/s00_autograd_and_tensors/autograd_test.py
# (numpy, pytest, BasicTensor et default_dtype y sont deja importes)


# ---------------------------------------------------------------------------
# matmul avec des vecteurs 1-D
# ---------------------------------------------------------------------------

# (shape de a, shape de b) : tous les cas ou un des deux est un vecteur, plus un cas sans vecteur
CAS_MATMUL = [
    ((4,), (4, 3)),        # vecteur @ matrice
    ((5, 4), (4,)),        # matrice @ vecteur
    ((4,), (4,)),          # produit scalaire : la sortie est un scalaire
    ((2, 5, 4), (4,)),     # batch @ vecteur
    ((4,), (2, 4, 3)),     # vecteur @ batch
    ((2, 5, 4), (4, 3)),   # batch @ matrice, sans vecteur (non-regression)
]


@pytest.mark.parametrize("shape_a, shape_b", CAS_MATMUL)
def test_matmul_vecteurs_gradcheck(shape_a, shape_b):
    rng = np.random.default_rng(0)
    with default_dtype(np.float64):
        a = BasicTensor(rng.standard_normal(shape_a), requires_grad=True)
        b = BasicTensor(rng.standard_normal(shape_b), requires_grad=True)
        # des poids aléatoires : sinon chaque case de la sortie a le même gradient amont (1)
        poids = BasicTensor(rng.standard_normal(np.matmul(a.data, b.data).shape))
        gradcheck(lambda a, b: (a @ b * poids).sum(), [a, b], eps=1e-6, atol=1e-6, rtol=1e-5)
        assert a.grad.shape == shape_a and b.grad.shape == shape_b

@pytest.mark.parametrize("shape_a, shape_b", CAS_MATMUL)
def test_matmul_vecteurs_ne_modifie_pas_les_entrees(shape_a, shape_b):
    """Le backward ne doit jamais changer la shape des donnees des tenseurs."""
    rng = np.random.default_rng(1)
    a = BasicTensor(rng.standard_normal(shape_a), requires_grad=True)
    b = BasicTensor(rng.standard_normal(shape_b), requires_grad=True)
    (a @ b).sum().backward()
    assert a.data.shape == shape_a and b.data.shape == shape_b


@pytest.mark.parametrize("shape_a, shape_b", CAS_MATMUL)
def test_matmul_vecteurs_comme_pytorch(shape_a, shape_b):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    a0 = rng.standard_normal(shape_a).astype(np.float32)
    b0 = rng.standard_normal(shape_b).astype(np.float32)
    poids = rng.standard_normal(np.matmul(a0, b0).shape).astype(np.float32)

    a, b = BasicTensor(a0, requires_grad=True), BasicTensor(b0, requires_grad=True)
    ta, tb = torch.tensor(a0, requires_grad=True), torch.tensor(b0, requires_grad=True)

    sortie = a @ b
    t_sortie = ta @ tb
    assert sortie.shape == tuple(t_sortie.shape)
    assert np.allclose(sortie.data, t_sortie.detach().numpy(), atol=1e-5)

    (sortie * BasicTensor(poids)).sum().backward()
    (t_sortie * torch.tensor(poids)).sum().backward()
    assert np.allclose(a.grad, ta.grad.numpy(), atol=1e-5)
    assert np.allclose(b.grad, tb.grad.numpy(), atol=1e-5)


# ---------------------------------------------------------------------------
# cross_corr2d
# ---------------------------------------------------------------------------


def _conv_par_la_version_naive(x0, k0, b0, stride, dilation):
    """
    utilise la version naive de la conv et ajoute le support pour les differents channel
    """
    sorties = []
    for o in range(k0.shape[0]):
        canal = sum(BasicTensor(x0[:, c:c + 1]).ultra_naive_conv(BasicTensor(k0[o, c]), stride, dilation).data[:, 0]
                    for c in range(k0.shape[1]))
        if b0 is not None:
            canal = canal + b0[o]
        sorties.append(canal)
    return np.stack(sorties, axis=1)          # (B, C_out, h_out, w_out)


# (shape de l'entree, shape du noyau, stride, dilatation)
CAS_CONV = [
    ((2, 1, 7, 7), (1, 1, 3, 3), (1, 1), (1, 1)),     # le cas le plus simple
    ((2, 3, 9, 9), (4, 3, 3, 3), (1, 1), (1, 1)),     # plusieurs canaux d'entree et de sortie
    ((2, 2, 10, 9), (3, 2, 3, 2), (2, 1), (1, 2)),    # noyau rectangulaire, stride et dilatation differents par axe
    ((1, 1, 28, 28), (2, 1, 3, 3), (2, 2), (1, 1)),   # stride 2 sur une taille paire : la division ne tombe pas juste
    ((2, 2, 11, 11), (2, 2, 3, 3), (3, 3), (2, 2)),   # stride et dilatation ensemble
    ((1, 2, 5, 5), (3, 2, 5, 5), (1, 1), (1, 1)),     # noyau aussi grand que l'image : sortie 1 x 1
]


@pytest.mark.parametrize("shape_x, shape_k, stride, dilation", CAS_CONV)
@pytest.mark.parametrize("avec_biais", [True, False])
@pytest.mark.parametrize("methode", [BasicTensor.cross_corr2d, BasicTensor.cross_corr2d_fused])
def test_cross_corr2d_comme_la_version_naive(shape_x, shape_k, stride, dilation, avec_biais, methode):
    rng = np.random.default_rng(0)
    with default_dtype(np.float64):
        x0, k0 = rng.standard_normal(shape_x), rng.standard_normal(shape_k)
        b0 = rng.standard_normal(shape_k[0]) if avec_biais else None

        sortie = methode(BasicTensor(x0),BasicTensor(k0), stride, dilation,
                                              BasicTensor(b0) if avec_biais else None)
        attendu = _conv_par_la_version_naive(x0, k0, b0, stride, dilation)

        assert sortie.shape == attendu.shape
        assert np.allclose(sortie.data, attendu)


@pytest.mark.parametrize("shape_x, shape_k, stride, dilation", CAS_CONV[:5])
@pytest.mark.parametrize("methode", [BasicTensor.cross_corr2d, BasicTensor.cross_corr2d_fused])
def test_cross_corr2d_gradcheck(shape_x, shape_k, stride, dilation, methode):
    """Les gradients de l'entree, du noyau et du biais, par differences finies."""
    rng = np.random.default_rng(1)
    with default_dtype(np.float64):
        x = BasicTensor(rng.standard_normal(shape_x), requires_grad=True)
        k = BasicTensor(rng.standard_normal(shape_k), requires_grad=True)
        b = BasicTensor(rng.standard_normal(shape_k[0]), requires_grad=True)
        sortie_shape = methode(x, k, stride, dilation, b).shape
        poids = BasicTensor(rng.standard_normal(sortie_shape))

        gradcheck(lambda x, k, b: (methode(x, k, stride, dilation, b) * poids).sum(),
                  [x, k, b], eps=1e-6, atol=1e-6, rtol=1e-5)

@pytest.mark.parametrize("methode", [BasicTensor.cross_corr2d, BasicTensor.cross_corr2d_fused])
def test_cross_corr2d_equivariance_par_translation(methode):
    """
    Decale l'image d'un pixel decale la sortie d'un pixel, avec les memes valeurs
    (a l'interieur, loin des bords)
    """
    rng = np.random.default_rng(3)
    x = rng.standard_normal((1, 2, 12, 12))
    k = BasicTensor(rng.standard_normal((3, 2, 3, 3)))
    decale = np.roll(x, shift=(1, 2), axis=(2, 3))       # 1 pixel vers le bas, 2 vers la droite

    y = methode(BasicTensor(x), k, (1, 1), (1, 1), None).data
    y_decale = methode(BasicTensor(decale), k, (1, 1), (1, 1), None).data

    # On ignore la bordure que np.roll a fait "reboucler"
    assert np.allclose(y_decale[..., 1:, 2:], y[..., :-1, :-2], atol=1e-5)

@pytest.mark.parametrize("methode", [BasicTensor.cross_corr2d, BasicTensor.cross_corr2d_fused])
def test_cross_corr2d_noyau_nul_donne_le_biais(methode):
    x = BasicTensor(np.random.default_rng(4).standard_normal((2, 3, 6, 6)))
    k = BasicTensor(np.zeros((4, 3, 3, 3)))
    b = BasicTensor(np.array([1.0, -2.0, 3.0, 0.5]))
    sortie = methode(x, k, (1, 1), (1, 1), b)
    assert sortie.shape == (2, 4, 4, 4)
    assert np.allclose(sortie.data, b.data[None, :, None, None])

@pytest.mark.parametrize("methode", [BasicTensor.cross_corr2d, BasicTensor.cross_corr2d_fused])
def test_cross_corr2d_garde_le_float32(methode):
    x = BasicTensor(np.zeros((1, 1, 8, 8)))
    k = BasicTensor(np.zeros((2, 1, 3, 3)))
    b = BasicTensor(np.zeros(2))

    assert methode(x, k, (1, 1), (1, 1), b).dtype == np.float32


@pytest.mark.parametrize("shape_x, shape_k, stride, dilation", CAS_CONV)
@pytest.mark.parametrize("methode", [BasicTensor.cross_corr2d, BasicTensor.cross_corr2d_fused])
def test_cross_corr2d_comme_pytorch(shape_x, shape_k, stride, dilation, methode):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(5)
    x0 = rng.standard_normal(shape_x).astype(np.float32)
    k0 = rng.standard_normal(shape_k).astype(np.float32)
    b0 = rng.standard_normal(shape_k[0]).astype(np.float32)

    x, k, b = (BasicTensor(a, requires_grad=True) for a in (x0, k0, b0))
    tx, tk, tb = (torch.tensor(a, requires_grad=True) for a in (x0, k0, b0))

    sortie = methode(x,k, stride, dilation, b)
    t_sortie = torch.nn.functional.conv2d(tx, tk, tb, stride=stride, dilation=dilation)
    assert sortie.shape == tuple(t_sortie.shape)
    assert np.allclose(sortie.data, t_sortie.detach().numpy(), atol=1e-4)

    poids = rng.standard_normal(sortie.shape).astype(np.float32)
    (sortie * BasicTensor(poids)).sum().backward()
    (t_sortie * torch.tensor(poids)).sum().backward()
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-4)
    assert np.allclose(k.grad, tk.grad.numpy(), atol=1e-4)
    assert np.allclose(b.grad, tb.grad.numpy(), atol=1e-4)


def test_cross_corr2d_fused_comme_cross_corr2d():
    """Les deux versions donnent exactement la meme chose : sortie et trois gradients."""
    rng = np.random.default_rng(10)
    x0, k0, b0 = rng.standard_normal((2, 3, 9, 8)), rng.standard_normal((4, 3, 3, 2)), rng.standard_normal(4)
    resultats = []
    with default_dtype(np.float64):
        for methode in (BasicTensor.cross_corr2d, BasicTensor.cross_corr2d_fused):
            x, k, b = (BasicTensor(a, requires_grad=True) for a in (x0, k0, b0))
            sortie = methode(x, k, (2, 1), (1, 2), b)
            (sortie * BasicTensor(np.arange(sortie.data.size).reshape(sortie.shape) % 7)).sum().backward()
            resultats.append((sortie.data, x.grad, k.grad, b.grad))
    for a, b in zip(*resultats):
        assert np.allclose(a, b)


def test_cross_corr2d_fused_accumule_les_gradients():
    """
    x utilise par deux convolutions : son gradient est la somme des deux.
    Attrape un backward qui ferait self.grad = ... au lieu de _accumulate.
    """
    rng = np.random.default_rng(11)
    with default_dtype(np.float64):
        x = BasicTensor(rng.standard_normal((2, 2, 6, 6)), requires_grad=True)
        k = BasicTensor(rng.standard_normal((3, 2, 3, 3)), requires_grad=True)

        x.cross_corr2d_fused(k, (1, 1), (1, 1), None).sum().backward()
        une_fois_x, une_fois_k = x.grad.copy(), k.grad.copy()

        x.zero_grad(), k.zero_grad()
        (x.cross_corr2d_fused(k, (1, 1), (1, 1), None) + x.cross_corr2d_fused(k, (1, 1), (1, 1), None)).sum().backward()
        assert np.allclose(x.grad, 2 * une_fois_x)
        assert np.allclose(k.grad, 2 * une_fois_k)


def test_cross_corr2d_fused_seule_l_image_demande_un_gradient():
    """Un noyau fige (pas de requires_grad) : pas d'erreur, et il ne recoit rien."""
    rng = np.random.default_rng(12)
    x = BasicTensor(rng.standard_normal((1, 2, 5, 5)), requires_grad=True)
    k = BasicTensor(rng.standard_normal((3, 2, 3, 3)))
    b = BasicTensor(rng.standard_normal(3))
    x.cross_corr2d_fused(k, (1, 1), (1, 1), b).sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape
    assert k.grad is None and b.grad is None


def test_cross_corr2d_fused_sous_no_grad():
    x = BasicTensor(np.ones((1, 1, 5, 5)), requires_grad=True)
    k = BasicTensor(np.ones((1, 1, 3, 3)), requires_grad=True)
    with no_grad():
        sortie = x.cross_corr2d_fused(k, (1, 1), (1, 1), None)
    assert not sortie.requires_grad


def test_cross_corr2d_fused_ne_modifie_pas_les_entrees():
    rng = np.random.default_rng(13)
    x0, k0 = rng.standard_normal((2, 2, 6, 6)), rng.standard_normal((3, 2, 3, 3))
    x, k = BasicTensor(x0.copy(), requires_grad=True), BasicTensor(k0.copy(), requires_grad=True)
    x.cross_corr2d_fused(k, (1, 1), (1, 1), None).sum().backward()
    assert np.array_equal(x.data, x0.astype(x.dtype)) and np.array_equal(k.data, k0.astype(k.dtype))


def test_cross_corr2d_fused_refuse_un_mauvais_nombre_de_canaux():
    x = BasicTensor(np.zeros((1, 3, 6, 6)))
    k = BasicTensor(np.zeros((2, 1, 3, 3)))
    with pytest.raises(ValueError):
        x.cross_corr2d_fused(k, (1, 1), (1, 1), None)


# ---------------------------------------------------------------------------
# zero_pad2D
# ---------------------------------------------------------------------------

# (shape de l'entree, padding) : 2, 3 et 4 axes, carre, rectangulaire, nul
CAS_PAD = [
    ((5, 5), 1),
    ((3, 6, 4), (2, 1)),  # padding different en hauteur et en largeur
    ((2, 3, 7, 5), (0, 3)),  # un seul des deux axes est padde
    ((2, 1, 4, 4), 0),  # padding nul : rien ne change
]


@pytest.mark.parametrize("shape, padding", CAS_PAD)
def test_zero_pad2D_comme_np_pad(shape, padding):
    """Seuls les deux derniers axes sont paddes, avec des zeros."""
    x0 = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    p_h, p_w = (padding, padding) if isinstance(padding, int) else padding
    attendu = np.pad(x0, [(0, 0)] * (x0.ndim - 2) + [(p_h, p_h), (p_w, p_w)])

    sortie = BasicTensor(x0).zero_pad2D(padding)
    assert sortie.shape == attendu.shape
    assert np.array_equal(sortie.data, attendu)


@pytest.mark.parametrize("shape, padding", CAS_PAD)
def test_zero_pad2D_gradcheck(shape, padding):
    """Le centre recoit son gradient, la bordure (des constantes) est jetee."""
    rng = np.random.default_rng(1)
    with default_dtype(np.float64):
        x = BasicTensor(rng.standard_normal(shape), requires_grad=True)
        poids = BasicTensor(rng.standard_normal(x.zero_pad2D(padding).shape))
        gradcheck(lambda x: (x.zero_pad2D(padding) * poids).sum(), [x], eps=1e-6, atol=1e-6, rtol=1e-5)


def test_zero_pad2D_le_gradient_est_la_tranche_centrale():
    """Un cas lisible a la main : le gradient d'amont est numerote, on doit retrouver son centre."""
    x = BasicTensor(np.zeros((2, 3)), requires_grad=True)
    sortie = x.zero_pad2D((1, 2))  # (4, 7)
    poids = np.arange(28, dtype=np.float32).reshape(4, 7)
    (sortie * BasicTensor(poids)).sum().backward()
    assert np.array_equal(x.grad, poids[1:3, 2:5])


def test_zero_pad2D_puis_conv_gradcheck():
    """Le padding compose avec cross_corr2d : c'est exactement ce que fera Conv2D."""
    rng = np.random.default_rng(2)
    with default_dtype(np.float64):
        x = BasicTensor(rng.standard_normal((2, 2, 6, 5)), requires_grad=True)
        k = BasicTensor(rng.standard_normal((3, 2, 3, 3)), requires_grad=True)
        b = BasicTensor(rng.standard_normal(3), requires_grad=True)
        f = lambda x, k, b: x.zero_pad2D((1, 2)).cross_corr2d(k, (1, 1), (1, 1), b)
        poids = BasicTensor(rng.standard_normal(f(x, k, b).shape))
        gradcheck(lambda x, k, b: (f(x, k, b) * poids).sum(), [x, k, b], eps=1e-6, atol=1e-6, rtol=1e-5)


def test_zero_pad2D_sous_no_grad():
    x = BasicTensor(np.ones((3, 3)), requires_grad=True)
    with no_grad():
        sortie = x.zero_pad2D(1)
    assert not sortie.requires_grad


def test_zero_pad2D_garde_le_dtype():
    assert BasicTensor(np.zeros((1, 1, 4, 4))).zero_pad2D(2).dtype == np.float32


@pytest.mark.parametrize("padding, erreur", [
    (-1, ValueError),
    ((1, -1), ValueError),
    ((1, 1, 1), ValueError),
    (1.5, TypeError),
    ([1, 1], TypeError),
])
def test_zero_pad2D_refuse_les_paddings_invalides(padding, erreur):
    with pytest.raises(erreur):
        BasicTensor(np.zeros((4, 4))).zero_pad2D(padding)


@pytest.mark.parametrize("shape, padding", CAS_PAD)
def test_zero_pad2D_comme_pytorch(shape, padding):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    x0 = rng.standard_normal(shape).astype(np.float32)
    p_h, p_w = (padding, padding) if isinstance(padding, int) else padding

    x = BasicTensor(x0, requires_grad=True)
    tx = torch.tensor(x0, requires_grad=True)
    sortie = x.zero_pad2D(padding)
    t_sortie = torch.nn.functional.pad(tx, (p_w, p_w, p_h, p_h))  # PyTorch : dernier axe d'abord
    assert np.array_equal(sortie.data, t_sortie.detach().numpy())

    poids = rng.standard_normal(sortie.shape).astype(np.float32)
    (sortie * BasicTensor(poids)).sum().backward()
    (t_sortie * torch.tensor(poids)).sum().backward()
    assert np.allclose(x.grad, tx.grad.numpy())


# ---------------------------------------------------------------------------
# max_pool2d
# ---------------------------------------------------------------------------

def _max_pool_fenetre_par_fenetre(x0, kernel, stride, dilation):
    """
    La reference : une double boucle sur les fenetres, chacune decoupee a la main.
    Renvoie la sortie et, pour chaque sortie, la position (ligne, colonne) du max dans l'image.
    """
    (k_h, k_w), (s_h, s_w), (d_h, d_w) = kernel, stride, dilation
    h_out = (x0.shape[-2] - d_h * (k_h - 1) - 1) // s_h + 1
    w_out = (x0.shape[-1] - d_w * (k_w - 1) - 1) // s_w + 1
    sortie = np.zeros(x0.shape[:-2] + (h_out, w_out))
    position = np.zeros(x0.shape[:-2] + (h_out, w_out, 2), dtype=int)
    for i in range(h_out):
        for j in range(w_out):
            lignes = i * s_h + d_h * np.arange(k_h)
            colonnes = j * s_w + d_w * np.arange(k_w)
            fenetre = x0[..., lignes[:, None], colonnes[None, :]].reshape(x0.shape[:-2] + (-1,))
            sortie[..., i, j] = fenetre.max(axis=-1)
            k = fenetre.argmax(axis=-1)
            position[..., i, j, 0] = lignes[k // k_w]
            position[..., i, j, 1] = colonnes[k % k_w]
    return sortie, position


# (shape de l'entree, noyau, stride, dilatation)
CAS_POOL = [
    ((2, 3, 8, 8), (2, 2), (2, 2), (1, 1)),     # le cas classique : 8 x 8 -> 4 x 4
    ((2, 3, 7, 9), (2, 2), (2, 2), (1, 1)),     # tailles impaires : la derniere ligne / colonne est rognee
    ((1, 2, 9, 12), (3, 2), (3, 2), (1, 1)),    # noyau rectangulaire
    ((2, 2, 9, 9), (3, 3), (2, 2), (1, 1)),     # fenetres qui se chevauchent
    ((1, 2, 10, 11), (2, 3), (1, 2), (2, 1)),   # dilatation
    ((3, 6, 6), (2, 2), (2, 2), (1, 1)),        # une image seule (C, H, W), sans batch
]


@pytest.mark.parametrize("shape, kernel, stride, dilation", CAS_POOL)
def test_max_pool2d_comme_la_boucle_sur_les_fenetres(shape, kernel, stride, dilation):
    x0 = np.random.default_rng(0).standard_normal(shape)
    attendu, _ = _max_pool_fenetre_par_fenetre(x0, kernel, stride, dilation)
    sortie = BasicTensor(x0).max_pool2d(kernel, stride, dilation)
    assert sortie.shape == attendu.shape
    assert np.allclose(sortie.data, attendu)


def test_max_pool2d_comme_le_reshape_quand_les_fenetres_ne_se_chevauchent_pas():
    """Le cas k = s : l'image se decoupe en blocs, un reshape suffit."""
    x0 = np.random.default_rng(1).standard_normal((2, 3, 8, 6))
    attendu = x0.reshape(2, 3, 4, 2, 3, 2).max(axis=(3, 5))
    assert np.allclose(BasicTensor(x0).max_pool2d((2, 2)).data, attendu)


def test_max_pool2d_stride_par_defaut_egal_au_noyau():
    x = BasicTensor(np.zeros((1, 1, 9, 9)))
    assert x.max_pool2d((3, 3)).shape == (1, 1, 3, 3)


@pytest.mark.parametrize("shape, kernel, stride, dilation", CAS_POOL)
def test_max_pool2d_le_gradient_va_au_max_de_chaque_fenetre(shape, kernel, stride, dilation):
    """
    Chaque sortie renvoie son gradient d'amont au pixel qui a gagne, et a lui seul.
    Quand les fenetres se chevauchent, un pixel qui gagne deux fois recoit les deux.
    """
    rng = np.random.default_rng(2)
    x0 = rng.standard_normal(shape)
    _, position = _max_pool_fenetre_par_fenetre(x0, kernel, stride, dilation)

    x = BasicTensor(x0, requires_grad=True)
    sortie = x.max_pool2d(kernel, stride, dilation)
    poids = rng.standard_normal(sortie.shape)
    (sortie * BasicTensor(poids)).sum().backward()

    attendu = np.zeros(shape)
    for idx in np.ndindex(sortie.shape):
        ligne, colonne = position[idx]
        attendu[idx[:-2] + (ligne, colonne)] += poids[idx]
    assert np.allclose(x.grad, attendu, atol=1e-6)


@pytest.mark.parametrize("shape, kernel, stride, dilation", CAS_POOL[:5])
def test_max_pool2d_gradcheck(shape, kernel, stride, dilation):
    rng = np.random.default_rng(3)
    with default_dtype(np.float64):
        x = BasicTensor(rng.standard_normal(shape), requires_grad=True)
        poids = BasicTensor(rng.standard_normal(x.max_pool2d(kernel, stride, dilation).shape))
        gradcheck(lambda x: (x.max_pool2d(kernel, stride, dilation) * poids).sum(), [x],
                  eps=1e-6, atol=1e-6, rtol=1e-5)


def test_max_pool2d_egalites_le_gradient_n_est_pas_duplique():
    """
    Apres une ReLU, des fenetres entieres valent 0 : tout est a egalite.
    Chaque sortie doit quand meme renvoyer son gradient une seule fois, pas une fois par case.
    """
    x = BasicTensor(np.zeros((2, 3, 8, 8)), requires_grad=True)
    sortie = x.max_pool2d((2, 2))
    sortie.sum().backward()
    assert x.grad.sum() == sortie.data.size                       # 2 * 3 * 4 * 4, pas 4 fois plus
    assert np.all(x.grad.reshape(2, 3, 4, 2, 4, 2).sum(axis=(3, 5)) == 1)   # un 1 par fenetre


def test_max_pool2d_garde_le_dtype():
    assert BasicTensor(np.zeros((1, 1, 4, 4))).max_pool2d((2, 2)).dtype == np.float32


@pytest.mark.parametrize("shape, kernel, stride, dilation", CAS_POOL)
def test_max_pool2d_comme_pytorch(shape, kernel, stride, dilation):
    """Valeurs aleatoires continues : pas d'egalite, donc le meme pixel gagne des deux cotes."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(4)
    x0 = rng.standard_normal(shape).astype(np.float32)
    x, tx = BasicTensor(x0, requires_grad=True), torch.tensor(x0, requires_grad=True)

    sortie = x.max_pool2d(kernel, stride, dilation)
    t_sortie = torch.nn.functional.max_pool2d(tx, kernel, stride, dilation=dilation)
    assert sortie.shape == tuple(t_sortie.shape)
    assert np.allclose(sortie.data, t_sortie.detach().numpy())

    poids = rng.standard_normal(sortie.shape).astype(np.float32)
    (sortie * BasicTensor(poids)).sum().backward()
    (t_sortie * torch.tensor(poids)).sum().backward()
    assert np.allclose(x.grad, tx.grad.numpy(), atol=1e-6)

# ---------------------------------------------------------------------------
# backward : liberation du graphe et retain_graph
# ---------------------------------------------------------------------------

def _graphe_avec_un_intermediaire():
    """x -> h = relu(x * 2) -> loss = h.sum(). Renvoie x, la loss et une reference faible vers h."""
    x = BasicTensor(np.random.default_rng(0).standard_normal((50, 50)), requires_grad=True)
    h = (x * 2).relu()
    loss = h.sum()
    return x, loss, weakref.ref(h)

def test_backward_libere_le_graphe_sans_ramasse_miettes():
    """
    Le bug du CNN : out._backward utilise out, et out garde _backward -> un cycle.
    Le graphe n'etait libere que par le ramasse-miettes des cycles, trop rarement : la RAM se remplissait.
    Ramasse-miettes coupe : h doit disparaitre des que la loss n'est plus utilisee.
    """
    gc.collect()
    gc.disable()
    try:
        x, loss, h_faible = _graphe_avec_un_intermediaire()
        loss.backward()
        del loss
        assert h_faible() is None, "le tenseur intermediaire est encore en memoire : le graphe n'est pas libere"
        assert x.grad is not None  # le gradient, lui, est bien la
    finally:
        gc.enable()

def test_backward_le_gradient_est_le_meme_avec_ou_sans_retain_graph():
    x1, loss1, _ = _graphe_avec_un_intermediaire()
    x2, loss2, _ = _graphe_avec_un_intermediaire()
    loss1.backward()
    loss2.backward(retain_graph=True)
    assert np.array_equal(x1.grad, x2.grad)

def test_backward_retain_graph_permet_un_deuxieme_backward():
    """Graphe garde : le deuxieme backward repasse partout, les gradients s'accumulent (x2)."""
    x, loss, _ = _graphe_avec_un_intermediaire()
    loss.backward(retain_graph=True)
    premier = x.grad.copy()
    loss.backward()
    assert np.allclose(x.grad, 2 * premier)

def test_backward_retain_graph_garde_l_intermediaire():
    gc.collect()
    gc.disable()
    try:
        x, loss, h_faible = _graphe_avec_un_intermediaire()
        loss.backward(retain_graph=True)
        assert h_faible() is not None
    finally:
        gc.enable()

def test_backward_les_feuilles_restent_utilisables():
    """Liberer le graphe ne doit pas toucher aux parametres : on peut refaire un forward et un backward."""
    w = BasicTensor(np.ones(3), requires_grad=True)
    for _ in range(3):
        w.zero_grad()
        (w * w).sum().backward()
        assert np.allclose(w.grad, 2 * w.data)




