
import warnings

import numpy as np
import pytest

from src.s00_autograd_and_tensors.autograd import BasicTensor, no_grad
from src.s01_module_and_init.layers import (Conv2D)
from src.s01_module_and_init.layers import Sequential, Linear, BatchNorm2D, ReLU, Flatten, Normalize
from src.s01_module_and_init.module import BasicModule, BasicParameter
from src.s01_module_and_init.module_saving import save, load


# ---------------------------------------------------------------------------
# Modules fictifs
# ---------------------------------------------------------------------------

class Feuille(BasicModule):
    def __init__(self, n_in=2, n_out=3, rng=None):
        super().__init__()
        rng = rng if rng is not None else np.random.default_rng()
        self.W = BasicParameter(rng.normal(size=(n_in, n_out)))
        self.b = BasicParameter(rng.normal(size=n_out))

    def forward(self, x):
        return x @ self.W + self.b


class Conteneur(BasicModule):
    def __init__(self, rng=None):
        super().__init__()
        self.fc1 = Feuille(2, 3, rng)
        self.fc2 = Feuille(3, 1, rng)


class Profond(BasicModule):
    """Profond -> echelle (param propre) + bloc (Conteneur) -> fc1, fc2."""
    def __init__(self, rng=None):
        super().__init__()
        self.echelle = BasicParameter(np.ones(1))
        self.bloc = Conteneur(rng)


class AvecBuffer(BasicModule):
    """Un param + un buffer réassigné à chaque forward (comme BatchNorm)."""
    def __init__(self):
        super().__init__()
        self.poids = BasicParameter(np.ones(2))
        self.compteur = np.zeros(2, dtype=np.float32)
        self.add_buffer("compteur", self.compteur)

    def forward(self):
        self.compteur = self.compteur + 1.0


def modele_bn(rng=None):
    """Petit modèle avec Normalize + BatchNorm2D : contient des paramètres ET des buffers."""
    rng = rng if rng is not None else np.random.default_rng()
    return Sequential(
        Normalize(0.5, 2.0),
        BatchNorm2D(4),
        ReLU(),
        Flatten(),
        Linear(4 * 3 * 3, 2, rng=rng),
    )


def entrainer_stats(modele, rng, n=3):
    """Quelques forwards en mode train : les running stats de BatchNorm bougent."""
    modele.train()
    with no_grad():
        for _ in range(n):
            modele(BasicTensor(rng.normal(1.0, 3.0, size=(8, 4, 3, 3))))


# ---------------------------------------------------------------------------
# 1. state_dict : clés
# ---------------------------------------------------------------------------

def test_cles_chemins_complets():
    attendu = {"echelle", "bloc.fc1.W", "bloc.fc1.b", "bloc.fc2.W", "bloc.fc2.b"}
    assert set(Profond().state_dict()) == attendu


def test_cles_freres_ne_s_accumulent_pas():
    # bug classique : prefix réassigné dans la boucle -> "0.", "0.1.", "0.1.2."
    seq = Sequential(Feuille(), ReLU(), Feuille())
    assert set(seq.state_dict()) == {"0.W", "0.b", "2.W", "2.b"}


def test_state_dict_est_plat():
    for valeur in Profond().state_dict().values():
        assert isinstance(valeur, np.ndarray)


def test_module_sans_parametre_vide():
    assert ReLU().state_dict() == {}


def test_state_dict_keys_coherent_avec_state_dict():
    for modele in (Profond(), modele_bn(), BatchNorm2D(3, track_running_stats=False)):
        cles = modele._state_dict_keys()
        assert len(cles) == len(set(cles))  # pas de doublon
        assert set(cles) == set(modele.state_dict())


# ---------------------------------------------------------------------------
# 2. state_dict : valeurs et copies
# ---------------------------------------------------------------------------

def test_valeurs_egales_aux_parametres():
    modele = Profond(np.random.default_rng(0))
    for cle, valeur in modele.state_dict().items():
        np.testing.assert_array_equal(valeur, modele.get_subparam(cle).data)


def test_state_dict_est_une_copie_du_modele():
    # sinon un "meilleur état" gardé en mémoire suit l'entraînement (optimiseurs : data -= ...)
    modele = Profond(np.random.default_rng(0))
    sd = modele.state_dict()
    avant = sd["bloc.fc1.W"].copy()
    modele.bloc.fc1.W.data -= 10.0
    np.testing.assert_array_equal(sd["bloc.fc1.W"], avant)


def test_modifier_state_dict_ne_touche_pas_le_modele():
    modele = Profond(np.random.default_rng(0))
    avant = modele.bloc.fc1.W.data.copy()
    modele.state_dict()["bloc.fc1.W"][...] = 123.0
    np.testing.assert_array_equal(modele.bloc.fc1.W.data, avant)


# ---------------------------------------------------------------------------
# 3. Buffers
# ---------------------------------------------------------------------------

def test_buffers_dans_state_dict_mais_pas_dans_parameters():
    bn = BatchNorm2D(4)
    assert {"running_mean", "running_var"} <= set(bn.state_dict())
    ids_params = {id(p) for p in bn.parameters()}
    assert id(bn.running_mean) not in ids_params
    assert id(bn.running_var) not in ids_params


def test_buffer_none_ignore():
    bn = BatchNorm2D(4, track_running_stats=False)
    assert set(bn.state_dict()) == {"affine", "bias"}


def test_buffer_reassigne_reste_synchronise():
    # forward fait self.compteur = ... (nouveau tableau) : _buffers doit suivre
    m = AvecBuffer()
    m.forward()
    m.forward()
    np.testing.assert_array_equal(m.state_dict()["compteur"], [2.0, 2.0])


def test_running_stats_batchnorm_a_jour_dans_state_dict():
    bn = BatchNorm2D(4)
    entrainer_stats(bn, np.random.default_rng(0))
    sd = bn.state_dict()
    assert not np.allclose(sd["running_mean"], 0.0)  # garde-fou : les stats ont bougé
    np.testing.assert_array_equal(sd["running_mean"], bn.running_mean)
    np.testing.assert_array_equal(sd["running_var"], bn.running_var)


def test_buffers_normalize():
    sd = Normalize(0.1307, 0.3081).state_dict()
    assert set(sd) == {"moyenne", "ecart_type"}
    np.testing.assert_allclose(sd["moyenne"], 0.1307, rtol=1e-6)
    np.testing.assert_allclose(sd["ecart_type"], 0.3081, rtol=1e-6)


def test_buffer_remplace_par_parametre_pas_de_doublon():
    # un nom ne doit appartenir qu'à une catégorie, comme param <-> module
    m = AvecBuffer()
    m.compteur = BasicParameter(np.full(2, 7.0))
    assert m._state_dict_keys().count("compteur") == 1
    np.testing.assert_array_equal(m.state_dict()["compteur"], [7.0, 7.0])
    assert "compteur" not in m._buffers


# ---------------------------------------------------------------------------
# 4. load_state_dict : chargement correct
# ---------------------------------------------------------------------------

def test_aller_retour_meme_valeurs():
    a, b = Profond(np.random.default_rng(0)), Profond(np.random.default_rng(1))
    b.load_state_dict(a.state_dict())
    for cle in a.state_dict():
        np.testing.assert_array_equal(b.get_subparam(cle).data, a.get_subparam(cle).data)


def test_aller_retour_batchnorm_memes_sorties_en_eval():
    rng = np.random.default_rng(0)
    a = modele_bn(np.random.default_rng(1))
    entrainer_stats(a, rng)

    b = modele_bn(np.random.default_rng(2))
    b.load_state_dict(a.state_dict())

    x = BasicTensor(rng.normal(size=(5, 4, 3, 3)))
    a.eval()
    b.eval()
    np.testing.assert_allclose(b(x).data, a(x).data, rtol=1e-6)


def test_buffer_charge_attribut_et_dict_synchronises():
    # forward lit l'attribut, state_dict lit _buffers : les deux doivent être à jour
    a = BatchNorm2D(4)
    entrainer_stats(a, np.random.default_rng(0))
    b = BatchNorm2D(4)
    b.load_state_dict(a.state_dict())
    np.testing.assert_array_equal(b.running_mean, a.running_mean)
    np.testing.assert_array_equal(b._buffers["running_mean"], a.running_mean)


def test_cle_sans_point_module_racine():
    bn = BatchNorm2D(2)
    sd = bn.state_dict()
    sd["running_mean"] = np.full((1, 2, 1, 1), 4.0, dtype=np.float32)
    bn.load_state_dict(sd)
    np.testing.assert_array_equal(bn.running_mean.ravel(), [4.0, 4.0])


def test_load_garde_les_objets_parametres():
    # un optimiseur indexe ses moments par l'objet param : il doit rester valide
    a, b = Profond(np.random.default_rng(0)), Profond(np.random.default_rng(1))
    ids_avant = [id(p) for p in b.parameters()]
    b.load_state_dict(a.state_dict())
    assert [id(p) for p in b.parameters()] == ids_avant


def test_load_garde_le_dtype():
    m = Profond(np.random.default_rng(0))
    sd = {cle: valeur.astype(np.float64) for cle, valeur in m.state_dict().items()}
    m.load_state_dict(sd)
    for p in m.parameters():
        assert p.data.dtype == np.float32


def test_load_copie_les_valeurs():
    a, b = Profond(np.random.default_rng(0)), Profond(np.random.default_rng(1))
    sd = a.state_dict()
    b.load_state_dict(sd)
    sd["bloc.fc1.W"][...] = 123.0
    assert not np.any(b.bloc.fc1.W.data == 123.0)


def test_module_partage_aller_retour():
    partage = Feuille(rng=np.random.default_rng(0))
    a = Sequential(partage, ReLU(), partage)
    assert {"0.W", "2.W"} <= set(a.state_dict())

    b = Sequential(Feuille(rng=np.random.default_rng(1)), ReLU(), Feuille(rng=np.random.default_rng(2)))
    b.load_state_dict(a.state_dict())
    np.testing.assert_array_equal(b[0].W.data, partage.W.data)
    np.testing.assert_array_equal(b[2].W.data, partage.W.data)


def test_load_renvoie_ensembles_vides_si_tout_correspond():
    a, b = Profond(np.random.default_rng(0)), Profond(np.random.default_rng(1))
    missing, unexpected = b.load_state_dict(a.state_dict())
    assert not missing and not unexpected


# ---------------------------------------------------------------------------
# 5. load_state_dict : erreurs (mode strict, shapes)
# ---------------------------------------------------------------------------

def test_strict_cle_manquante_leve_et_la_nomme():
    m = Profond(np.random.default_rng(0))
    sd = m.state_dict()
    del sd["bloc.fc2.b"]
    with pytest.raises(RuntimeError, match="bloc.fc2.b"):
        m.load_state_dict(sd)


def test_strict_cle_en_trop_leve_et_la_nomme():
    m = Profond(np.random.default_rng(0))
    sd = m.state_dict()
    sd["bloc.fc3.W"] = np.ones(1)
    with pytest.raises(RuntimeError, match="bloc.fc3.W"):
        m.load_state_dict(sd)


def test_strict_dict_vide_leve():
    # un state_dict vide ne doit jamais "réussir" en laissant les poids d'init
    with pytest.raises(RuntimeError):
        Profond().load_state_dict({})


def test_shape_differente_leve_valueerror_avec_toutes_les_cles():
    m = Profond(np.random.default_rng(0))
    sd = m.state_dict()
    sd["bloc.fc1.W"] = sd["bloc.fc1.W"].T          # (2, 3) -> (3, 2)
    sd["bloc.fc2.b"] = np.ones(5)
    with pytest.raises(ValueError) as erreur:
        m.load_state_dict(sd)
    assert "bloc.fc1.W" in str(erreur.value)
    assert "bloc.fc2.b" in str(erreur.value)


def test_shape_differente_buffer_leve():
    bn = BatchNorm2D(4)
    sd = bn.state_dict()
    sd["running_mean"] = np.zeros(4)                # (4,) au lieu de (1, 4, 1, 1)
    with pytest.raises(ValueError, match="running_mean"):
        bn.load_state_dict(sd)


def test_erreur_shape_ne_charge_rien():
    # vérifications avant écriture : pas de modèle à moitié chargé
    a, b = Profond(np.random.default_rng(0)), Profond(np.random.default_rng(1))
    avant = b.state_dict()
    sd = a.state_dict()
    sd["bloc.fc2.b"] = np.ones(5)
    with pytest.raises(ValueError):
        b.load_state_dict(sd)
    for cle, valeur in avant.items():
        np.testing.assert_array_equal(b.get_subparam(cle).data, valeur)


def test_erreur_strict_ne_charge_rien():
    a, b = Profond(np.random.default_rng(0)), Profond(np.random.default_rng(1))
    avant = b.state_dict()
    sd = a.state_dict()
    sd["inconnu"] = np.ones(1)
    with pytest.raises(RuntimeError):
        b.load_state_dict(sd)
    for cle, valeur in avant.items():
        np.testing.assert_array_equal(b.get_subparam(cle).data, valeur)


# ---------------------------------------------------------------------------
# 6. load_state_dict : mode non strict
# ---------------------------------------------------------------------------

def test_non_strict_charge_les_cles_communes_et_renvoie_le_reste():
    a, b = Profond(np.random.default_rng(0)), Profond(np.random.default_rng(1))
    w_fc2_avant = b.bloc.fc2.W.data.copy()

    sd = a.state_dict()
    del sd["bloc.fc2.W"]
    sd["bloc.fc3.W"] = np.ones(1)

    missing, unexpected = b.load_state_dict(sd, strict=False)

    assert set(missing) == {"bloc.fc2.W"}
    assert set(unexpected) == {"bloc.fc3.W"}
    np.testing.assert_array_equal(b.bloc.fc1.W.data, a.bloc.fc1.W.data)   # chargée
    np.testing.assert_array_equal(b.bloc.fc2.W.data, w_fc2_avant)         # intacte


def test_non_strict_shape_differente_leve_quand_meme():
    m = Profond(np.random.default_rng(0))
    sd = m.state_dict()
    sd["bloc.fc1.W"] = np.ones((5, 5))
    with pytest.raises(ValueError):
        m.load_state_dict(sd, strict=False)


# ---------------------------------------------------------------------------
# 7. test vs pytorch
# ---------------------------------------------------------------------------

def test_cles_comme_pytorch():
    torch = pytest.importorskip("torch")
    nn = torch.nn

    rng = np.random.default_rng(0)
    nous = Sequential(
        Sequential(Conv2D(1, 4, 3, rng=rng), BatchNorm2D(4)),
        ReLU(),
        Flatten(),
        Linear(4 * 4 * 4, 10, rng=rng),
    )
    ref = nn.Sequential(
        nn.Sequential(nn.Conv2d(1, 4, 3), nn.BatchNorm2d(4)),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(4 * 4 * 4, 10),
    )

    # écarts de nommage connus : notre gamma s'appelle "affine" (PyTorch : "weight"),
    # et PyTorch a un buffer en plus (num_batches_tracked) qu'on n'a pas
    cles_ref = {cle for cle in ref.state_dict() if not cle.endswith("num_batches_tracked")}
    nos_cles = {cle.replace("0.1.affine", "0.1.weight") for cle in nous.state_dict()}
    assert nos_cles == cles_ref

    # shapes identiques pour Conv / Linear (même convention (out, in, ...))
    sd_ref = ref.state_dict()
    for cle in ("0.0.weight", "0.0.bias", "3.weight", "3.bias"):
        assert nous.state_dict()[cle].shape == tuple(sd_ref[cle].shape)



##############
# Tests pour save / load (fichiers .npz).
#
# Les tests utilisent tmp_path (dossier temporaire fourni par pytest, supprimé après).
##############





def modele(rng=None, n_sortie=2):
    rng = rng if rng is not None else np.random.default_rng()
    return Sequential(
        Normalize(0.5, 2.0),
        BatchNorm2D(4),
        ReLU(),
        Flatten(),
        Linear(4 * 3 * 3, n_sortie, rng=rng),
    )


@pytest.fixture
def modele_entraine():
    """Modèle dont les running stats ont bougé (sinon un oubli des buffers passerait inaperçu)."""
    m = modele(np.random.default_rng(1))
    rng = np.random.default_rng(0)
    with no_grad():
        for _ in range(3):
            m(BasicTensor(rng.normal(1.0, 3.0, size=(8, 4, 3, 3))))
    return m


# ---------------------------------------------------------------------------
# 1. Aller-retour
# ---------------------------------------------------------------------------

def test_aller_retour_memes_sorties_en_eval(tmp_path, modele_entraine):
    save(modele_entraine, tmp_path / "poids.npz")
    charge = load(modele(np.random.default_rng(2)), tmp_path / "poids.npz")

    x = BasicTensor(np.random.default_rng(3).normal(size=(5, 4, 3, 3)))
    modele_entraine.eval()
    charge.eval()
    np.testing.assert_allclose(charge(x).data, modele_entraine(x).data, rtol=1e-6)


def test_aller_retour_meme_state_dict(tmp_path, modele_entraine):
    save(modele_entraine, tmp_path / "poids")
    charge = load(modele(np.random.default_rng(2)), tmp_path / "poids")

    attendu, obtenu = modele_entraine.state_dict(), charge.state_dict()
    assert set(obtenu) == set(attendu)
    for cle in attendu:
        np.testing.assert_array_equal(obtenu[cle], attendu[cle])
        assert obtenu[cle].dtype == attendu[cle].dtype


def test_load_renvoie_le_meme_objet(tmp_path, modele_entraine):
    save(modele_entraine, tmp_path / "poids")
    cible = modele()
    assert load(cible, tmp_path / "poids") is cible


# ---------------------------------------------------------------------------
# 2. Format du fichier
# ---------------------------------------------------------------------------

def test_fichier_lisible_sans_pickle_une_entree_par_cle(tmp_path, modele_entraine):
    # np.savez(path, state_dict) sans ** donnerait un seul "arr_0" en pickle
    chemin = save(modele_entraine, tmp_path / "poids")
    with np.load(chemin, allow_pickle=False) as fichier:
        assert set(fichier.files) == set(modele_entraine.state_dict())
        for cle in fichier.files:
            assert fichier[cle].dtype != object


# ---------------------------------------------------------------------------
# 3. Chemins
# ---------------------------------------------------------------------------

def test_extension_ajoutee_et_chemin_renvoye(tmp_path, modele_entraine):
    chemin = save(modele_entraine, tmp_path / "modele")
    assert chemin == tmp_path / "modele.npz"
    assert chemin.exists()


def test_extension_npz_pas_doublee(tmp_path, modele_entraine):
    chemin = save(modele_entraine, tmp_path / "modele.npz")
    assert chemin == tmp_path / "modele.npz"
    assert not (tmp_path / "modele.npz.npz").exists()


def test_point_dans_le_nom_pas_remplace(tmp_path):
    # with_suffix(".npz") ferait cnn_lr0.001 -> cnn_lr0.npz, et lr0.003 écraserait lr0.001
    a, b = modele(np.random.default_rng(0)), modele(np.random.default_rng(1))
    save(a, tmp_path / "cnn_lr0.001")
    save(b, tmp_path / "cnn_lr0.003")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cnn_lr0.001.npz", "cnn_lr0.003.npz"]

    charge = load(modele(), tmp_path / "cnn_lr0.001")
    np.testing.assert_array_equal(charge[4].weight.data, a[4].weight.data)


def test_load_avec_ou_sans_extension(tmp_path, modele_entraine):
    save(modele_entraine, tmp_path / "poids")
    load(modele(), tmp_path / "poids")
    load(modele(), tmp_path / "poids.npz")


def test_accepte_un_str(tmp_path, modele_entraine):
    save(modele_entraine, str(tmp_path / "poids"))
    load(modele(), str(tmp_path / "poids"))


def test_dossiers_parents_crees(tmp_path, modele_entraine):
    chemin = save(modele_entraine, tmp_path / "runs" / "cnn" / "poids")
    assert chemin.exists()


def test_fichier_inexistant_leve(tmp_path):
    with pytest.raises(FileNotFoundError):
        load(modele(), tmp_path / "absent")


# ---------------------------------------------------------------------------
# 4. Écriture sûre
# ---------------------------------------------------------------------------

def test_ecrase_un_fichier_existant(tmp_path):
    a, b = modele(np.random.default_rng(0)), modele(np.random.default_rng(1))
    save(a, tmp_path / "poids")
    save(b, tmp_path / "poids")
    charge = load(modele(), tmp_path / "poids")
    np.testing.assert_array_equal(charge[4].weight.data, b[4].weight.data)
    assert [p.name for p in tmp_path.iterdir()] == ["poids.npz"]   # pas de .tmp qui traîne


def test_echec_pendant_save_garde_l_ancien_fichier(tmp_path, modele_entraine):
    chemin = save(modele_entraine, tmp_path / "poids")
    avant = chemin.read_bytes()

    class Casse(Sequential):
        def state_dict(self):
            raise RuntimeError("plantage pendant la sauvegarde")

    with pytest.raises(RuntimeError):
        save(Casse(), chemin)

    assert chemin.read_bytes() == avant
    assert [p.name for p in tmp_path.iterdir()] == ["poids.npz"]


def test_fichier_ferme_apres_load(tmp_path, modele_entraine):
    # surtout utile sous Windows : un fichier encore ouvert ne peut être ni supprimé ni écrasé
    chemin = save(modele_entraine, tmp_path / "poids")
    load(modele(), chemin)
    chemin.unlink()
    assert not chemin.exists()


# ---------------------------------------------------------------------------
# 5. strict / non strict
# ---------------------------------------------------------------------------

def test_strict_par_defaut(tmp_path):
    save(modele(), tmp_path / "poids")
    sans_lineaire = Sequential(Normalize(0.5, 2.0), BatchNorm2D(4))
    with pytest.raises(RuntimeError):
        load(sans_lineaire, tmp_path / "poids")


def test_non_strict_charge_et_previent(tmp_path, modele_entraine):
    save(modele_entraine, tmp_path / "poids")
    sans_lineaire = Sequential(Normalize(0.5, 2.0), BatchNorm2D(4))

    with pytest.warns(UserWarning, match="4.weight"):
        load(sans_lineaire, tmp_path / "poids", strict=False)

    np.testing.assert_array_equal(sans_lineaire[1].running_mean, modele_entraine[1].running_mean)


def test_pas_de_warning_si_tout_correspond(tmp_path, modele_entraine):
    save(modele_entraine, tmp_path / "poids")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load(modele(), tmp_path / "poids", strict=False)


def test_shape_differente_leve(tmp_path, modele_entraine):
    save(modele_entraine, tmp_path / "poids")
    with pytest.raises(ValueError):
        load(modele(n_sortie=5), tmp_path / "poids")