import numpy as np
import pytest

from src.s00_autograd_and_tensors.autograd import BasicTensor, default_dtype
from src.s01_module_and_init.module import BasicParameter
from src.s02_optimizer.optimizer import SGD, AdamW
from src.s02_optimizer.lr_scheduler import LinearScheduler, CosineScheduler, SequentialScheduler, WSDScheduler


def _sgd(lr=1.0):
    return SGD([BasicParameter(np.zeros(3))], learning_rate=lr)


def _lrs(scheduler, nb_pas):
    lrs = []
    for _ in range(nb_pas):
        lrs.append(scheduler.optimizer.learning_rate)
        scheduler.step()
    return lrs


# ---------------------------------------------------------------------------
# Les valeurs du learning rate
# ---------------------------------------------------------------------------

def test_linear_valeurs_a_la_main():
    """lr 1e-3, de 1/3 a 1 en 4 pas, puis bloque a 1."""
    sched = LinearScheduler(_sgd(1e-3), start_factor=1/3, end_factor=1.0, total_iters=4)
    attendu = [1e-3 / 3, 0.5e-3, 2e-3 / 3, 2.5e-3 / 3, 1e-3, 1e-3, 1e-3]
    assert np.allclose(_lrs(sched, 7), attendu)


def test_linear_applique_le_lr_de_depart_des_la_creation():
    """Le premier pas d'entrainement doit deja utiliser start_factor * lr, pas le lr de base."""
    optim = _sgd(0.3)
    sched = LinearScheduler(optim, start_factor=0.1, total_iters=10)
    assert optim.learning_rate == pytest.approx(0.03)
    assert sched.get_last_lr() == pytest.approx(0.03)


def test_linear_get_last_lr_suit_l_optimiseur():
    optim = _sgd(1.0)
    sched = LinearScheduler(optim, start_factor=0.5, total_iters=3)
    for _ in range(5):
        assert sched.get_last_lr() == optim.learning_rate
        sched.step()


def test_linear_descente():
    """Le meme scheduler sert aussi a faire descendre le lr (fin d'un WSD)."""
    sched = LinearScheduler(_sgd(1.0), start_factor=1.0, end_factor=0.1, total_iters=3)
    assert np.allclose(_lrs(sched, 5), [1.0, 0.7, 0.4, 0.1, 0.1])


def test_linear_ne_change_pas_le_lr_de_base():
    """base_lr reste la reference : sinon chaque pas multiplierait un lr deja multiplie."""
    sched = LinearScheduler(_sgd(0.2), start_factor=0.5, total_iters=4)
    _lrs(sched, 10)
    assert sched.base_lr == 0.2


def test_linear_refuse_total_iters_nul():
    with pytest.raises(ValueError):
        LinearScheduler(_sgd(), total_iters=0)


@pytest.mark.parametrize("start, end, total", [(1/3, 1.0, 5), (0.01, 1.0, 10), (1.0, 0.0, 7), (0.5, 0.5, 3)])
def test_linear_comme_pytorch(start, end, total):
    torch = pytest.importorskip("torch")
    t_optim = torch.optim.SGD([torch.zeros(3, requires_grad=True)], lr=0.1)
    t_sched = torch.optim.lr_scheduler.LinearLR(t_optim, start_factor=start, end_factor=end, total_iters=total)
    attendu = []
    for _ in range(total + 4):
        attendu.append(t_optim.param_groups[0]["lr"])
        t_optim.step()
        t_sched.step()

    sched = LinearScheduler(_sgd(0.1), start_factor=start, end_factor=end, total_iters=total)
    assert np.allclose(_lrs(sched, total + 4), attendu)


# ---------------------------------------------------------------------------
# L'optimiseur utilise bien le lr du scheduler
# ---------------------------------------------------------------------------

def test_sgd_avance_du_lr_du_scheduler():
    """Avec un gradient de 1, SGD doit avancer exactement du lr prevu a chaque pas."""
    with default_dtype(np.float64):
        w = BasicParameter(np.zeros(1))
        optim = SGD([w], learning_rate=1.0)
        sched = LinearScheduler(optim, start_factor=0.25, total_iters=3)
        positions = []
        for _ in range(5):
            optim.zero_grad()
            w.sum().backward()            # gradient = 1
            optim.step()
            sched.step()
            positions.append(-w.data[0])
        # pas de 0.25, 0.5, 0.75, 1, 1 -> positions cumulees
        assert np.allclose(positions, [0.25, 0.75, 1.5, 2.5, 3.5])


def _probleme():
    cible = np.array([1.0, -2.0, 0.5, 3.0])
    poids = np.array([1.0, 10.0, 0.1, 3.0])
    return cible, poids


@pytest.mark.parametrize("optim_name", ["sgd", "adamw"])
def test_trajectoire_avec_scheduler_comme_pytorch(optim_name):
    """Un vrai entrainement de 30 pas : warmup sur 10 pas, memes parametres que PyTorch a la fin."""
    torch = pytest.importorskip("torch")
    cible, poids = _probleme()
    nb_pas, warmup = 30, 10

    with default_dtype(np.float64):
        w = BasicParameter(np.zeros(4))
        optim = SGD([w], learning_rate=0.05) if optim_name == "sgd" else AdamW([w], learning_rate=0.1)
        sched = LinearScheduler(optim, start_factor=0.1, total_iters=warmup)
        for _ in range(nb_pas):
            optim.zero_grad()
            (((w - BasicTensor(cible)) ** 2) * BasicTensor(poids)).sum().backward()
            optim.step()
            sched.step()

    tw = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    t_optim = (torch.optim.SGD([tw], lr=0.05) if optim_name == "sgd"
               else torch.optim.AdamW([tw], lr=0.1))
    t_sched = torch.optim.lr_scheduler.LinearLR(t_optim, start_factor=0.1, total_iters=warmup)
    tc, tp = torch.tensor(cible), torch.tensor(poids)
    for _ in range(nb_pas):
        t_optim.zero_grad()
        (((tw - tc) ** 2) * tp).sum().backward()
        t_optim.step()
        t_sched.step()

    assert np.allclose(w.data, tw.detach().numpy(), atol=1e-10)


# ---------------------------------------------------------------------------
# Cosinus
# ---------------------------------------------------------------------------

def test_cosinus_valeurs_a_la_main():
    """t_max = 4 : lr, puis (1 + cos(pi/4)) / 2, la moitie, ..., eta_min."""
    sched = CosineScheduler(_sgd(1.0), total_iters=4, eta_min=0.0)
    attendu = [1.0, (1 + np.cos(np.pi / 4)) / 2, 0.5, (1 + np.cos(3 * np.pi / 4)) / 2, 0.0]
    assert np.allclose(_lrs(sched, 5), attendu)


def test_cosinus_reste_en_bas_apres_t_max():
    """PyTorch remonte apres t_max (cosinus periodique) : ici on reste a eta_min."""
    sched = CosineScheduler(_sgd(1.0), total_iters=3, eta_min=0.05)
    assert np.allclose(_lrs(sched, 8)[3:], 0.05)


def test_cosinus_symetrique_autour_du_milieu():
    """A mi-parcours, on est exactement entre base_lr et eta_min."""
    sched = CosineScheduler(_sgd(2.0), total_iters=10, eta_min=0.4)
    assert _lrs(sched, 6)[5] == pytest.approx((2.0 + 0.4) / 2)


@pytest.mark.parametrize("t_max, eta_min", [(5, 0.0), (20, 1e-3), (7, 0.05)])
def test_cosinus_comme_pytorch(t_max, eta_min):
    """Compare jusqu'a t_max inclus (apres, PyTorch remonte et nous non)."""
    torch = pytest.importorskip("torch")
    t_optim = torch.optim.SGD([torch.zeros(3, requires_grad=True)], lr=0.1)
    t_sched = torch.optim.lr_scheduler.CosineAnnealingLR(t_optim, T_max=t_max, eta_min=eta_min)
    attendu = []
    for _ in range(t_max + 1):
        attendu.append(t_optim.param_groups[0]["lr"])
        t_optim.step()
        t_sched.step()

    sched = CosineScheduler(_sgd(0.1), total_iters=t_max, eta_min=eta_min)
    assert np.allclose(_lrs(sched, t_max + 1), attendu)


# ---------------------------------------------------------------------------
# Enchainement (warmup puis cosinus)
# ---------------------------------------------------------------------------

def _warmup_puis_cosinus(lr=1.0, warmup=4, cos=6, start=0.25):
    optim = _sgd(lr)
    warm = LinearScheduler(optim, start_factor=start, total_iters=warmup)
    cosinus = CosineScheduler(optim, total_iters=cos)
    return SequentialScheduler(optim, [warm, cosinus], milestones=[warmup])


def test_sequential_valeurs_a_la_main():
    sched = _warmup_puis_cosinus(lr=1.0, warmup=4, cos=4, start=0.25)
    warmup = [0.25, 0.4375, 0.625, 0.8125]
    cosinus = [1.0, (1 + np.cos(np.pi / 4)) / 2, 0.5, (1 + np.cos(3 * np.pi / 4)) / 2, 0.0]
    assert np.allclose(_lrs(sched, 9), warmup + cosinus)


def test_sequential_le_deuxieme_scheduler_part_du_vrai_lr_de_base():
    """
    Le cosinus est cree APRES le warmup, qui a deja mis le lr a 0.25 * lr.
    Il doit quand meme partir de lr, pas de 0.25 * lr.
    """
    sched = _warmup_puis_cosinus(lr=1.0, warmup=4, cos=4, start=0.25)
    assert sched.schedulers[1].base_lr == 1.0
    assert _lrs(sched, 5)[4] == pytest.approx(1.0)


def test_sequential_applique_le_lr_du_premier_scheduler_a_la_creation():
    optim = _sgd(1.0)
    warm = LinearScheduler(optim, start_factor=0.1, total_iters=3)
    cosinus = CosineScheduler(optim, total_iters=5)          # ecrit 1.0 dans l'optimiseur a sa creation
    SequentialScheduler(optim, [warm, cosinus], milestones=[3])
    assert optim.learning_rate == pytest.approx(0.1)


def test_sequential_trois_phases():
    """Warmup, plateau (un lineaire de 1 a 1), puis descente lineaire."""
    optim = _sgd(1.0)
    s1 = LinearScheduler(optim, start_factor=0.5, total_iters=2)
    s2 = LinearScheduler(optim, start_factor=1.0, end_factor=1.0, total_iters=1)
    s3 = LinearScheduler(optim, start_factor=1.0, end_factor=0.0, total_iters=2)
    sched = SequentialScheduler(optim, [s1, s2, s3], milestones=[2, 5])
    assert np.allclose(_lrs(sched, 8), [0.5, 0.75, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0])


@pytest.mark.parametrize("milestones", [[], [3, 5], [0], ])
def test_sequential_refuse_de_mauvais_milestones(milestones):
    optim = _sgd()
    a, b = LinearScheduler(optim), CosineScheduler(optim, total_iters=5)
    with pytest.raises(ValueError):
        SequentialScheduler(optim, [a, b], milestones=milestones)


def test_sequential_refuse_un_autre_optimiseur():
    optim, autre = _sgd(), _sgd()
    with pytest.raises(ValueError):
        SequentialScheduler(optim, [LinearScheduler(optim), CosineScheduler(autre, total_iters=5)], milestones=[3])


def test_sequential_comme_pytorch():
    torch = pytest.importorskip("torch")
    warmup, cos = 5, 10
    t_optim = torch.optim.SGD([torch.zeros(3, requires_grad=True)], lr=0.1)
    t_warm = torch.optim.lr_scheduler.LinearLR(t_optim, start_factor=0.1, total_iters=warmup)
    t_cos = torch.optim.lr_scheduler.CosineAnnealingLR(t_optim, T_max=cos)
    t_sched = torch.optim.lr_scheduler.SequentialLR(t_optim, [t_warm, t_cos], milestones=[warmup])
    attendu = []
    for _ in range(warmup + cos + 1):
        attendu.append(t_optim.param_groups[0]["lr"])
        t_optim.step()
        t_sched.step()

    sched = _warmup_puis_cosinus(lr=0.1, warmup=warmup, cos=cos, start=0.1)
    assert np.allclose(_lrs(sched, warmup + cos + 1), attendu)


# ---------------------------------------------------------------------------
# WSD
# ---------------------------------------------------------------------------

def test_wsd_trois_phases_lineaire():
    """10 pas : 2 de warmup, plateau, 4 de descente lineaire jusqu'a 0."""
    sched = WSDScheduler(_sgd(1.0), total_steps=10, warmup_steps=2, decay_steps=4,
                         start_factor=0.0, final_factor=0.0, decay_shape="linear")
    attendu = [0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0, 0.0]
    assert np.allclose(_lrs(sched, 12), attendu)


def test_wsd_proportion_convertie_a_l_appel():
    """Les 20 % derniers de 50 pas : decay_steps = 10, la descente commence au pas 40."""
    total = 50
    sched = WSDScheduler(_sgd(1.0), total_steps=total, decay_steps=int(0.2 * total))
    assert sched.decay_debut == 40
    lrs = _lrs(sched, 51)
    assert lrs[39] == 1.0 and lrs[40] == 1.0 and lrs[41] < 1.0 and lrs[50] == pytest.approx(0.0)


def test_wsd_warmup_ne_part_pas_de_zero_par_defaut():
    """start_factor par defaut : le premier pas a deja un lr non nul."""
    sched = WSDScheduler(_sgd(1.0), total_steps=10, decay_steps=2, warmup_steps=4)
    assert sched.get_last_lr() == pytest.approx(0.1)


@pytest.mark.parametrize("forme", WSDScheduler.FORMES)
def test_wsd_formes_de_descente(forme):
    """Toutes les formes partent du lr de base, finissent a final_factor, et descendent sans jamais remonter."""
    sched = WSDScheduler(_sgd(1.0), total_steps=30, decay_steps=20, final_factor=0.1, decay_shape=forme)
    lrs = np.array(_lrs(sched, 31))
    descente = lrs[10:]
    assert descente[0] == pytest.approx(1.0) and descente[-1] == pytest.approx(0.1)
    assert np.all(np.diff(descente) <= 1e-12)


def test_wsd_1_moins_racine_descend_plus_vite_au_debut():
    """A 25 % de la descente : 1 - sqrt(0.25) = 0.5, contre 0.75 en lineaire."""
    lin = WSDScheduler(_sgd(1.0), total_steps=8, decay_steps=8, decay_shape="linear")
    rac = WSDScheduler(_sgd(1.0), total_steps=8, decay_steps=8, decay_shape="1-sqrt")
    assert _lrs(lin, 3)[2] == pytest.approx(0.75)
    assert _lrs(rac, 3)[2] == pytest.approx(0.5)


def test_wsd_sans_warmup_ni_decay_est_constant():
    sched = WSDScheduler(_sgd(0.3), total_steps=10, decay_steps=0, warmup_steps=0)
    assert np.allclose(_lrs(sched, 12), 0.3)


@pytest.mark.parametrize("kwargs, erreur", [
    ({"total_steps": 10, "warmup_steps": 6, "decay_steps": 5}, ValueError),     # warmup + decay > total
    ({"total_steps": 10, "decay_steps": 2, "decay_shape": "exp"}, ValueError),  # forme inconnue
    ({"total_steps": 0, "decay_steps": 0}, ValueError),
    ({"total_steps": 10, "decay_steps": -1}, ValueError),
    ({"total_steps": 10, "decay_steps": 2, "final_factor": -0.1}, ValueError),
    ({"total_steps": 10, "decay_steps": 0.2}, TypeError),                       # plus de fractions
    ({"total_steps": 10, "decay_steps": 2, "warmup_steps": 1.0}, TypeError),
    ({"total_steps": 10.0, "decay_steps": 2}, TypeError),
])
def test_wsd_refuse_les_arguments_invalides(kwargs, erreur):
    with pytest.raises(erreur):
        WSDScheduler(_sgd(), **kwargs)