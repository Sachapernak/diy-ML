from __future__ import annotations

import numpy as np

from src.s00_autograd_and_tensors.autograd import BasicTensor

class BasicParameter(BasicTensor):
    def __init__(self, data):
        super().__init__(data, requires_grad=True)


class BasicModule:
    def __init__(self):
        self._children = {} # sous-modules
        self._parameters = {} # paramètre de ce module
        self._buffers = {} # 'buffer' : des données qui sont pas des params
        self.training = True

    def state_dict(self):
        """
        Exporte les données des paramètres dans un state_dict réutilisable pour charger le module plus tard.
        :return:
            Le state_dict pour charger les paramètres
        """
        return self._prefix_state_dict("")

    def _prefix_state_dict(self, prefix: str):
        state_dict = {}

        # enregistrement des paramètres du module courrant
        for key, param in self._parameters.items():
            state_dict[prefix + key] = param.data.copy()

        for key, buffer in self._buffers.items():
            if buffer is not None:
                state_dict[prefix + key] = buffer.copy()

        # enregistrement des enfants
        for key, child in self._children.items():
            child_prefix = prefix + key + "."
            state_dict.update(child._prefix_state_dict(child_prefix))

        return state_dict

    def _state_dict_keys(self):
        return self._prefix_state_dict_keys("")

    def _prefix_state_dict_keys(self, prefix):
        state_dict_keys = []

        # enregistrement des clés des paramètres du module courrant
        for key in self._parameters.keys():
            state_dict_keys.append(prefix + key)

        for key in self._buffers.keys():
            if self._buffers[key] is not None:
                state_dict_keys.append(prefix + key)

        # enregistrement des clés enfants
        for key, child in self._children.items():
            child_prefix = prefix + key + "."
            state_dict_keys.extend(child._prefix_state_dict_keys(child_prefix))

        return state_dict_keys


    def load_state_dict(self, state_dict, strict=True):
        """
        Charge les données du stat_dict fournis dans les parametres du module
        :param state_dict:
            state_dict contenant les données des paramètres
        :param strict:
            Interdit tout state_dict n'ayant pas exactement les même parametre que ce module.
            Si false, n'enregistre que les parametres communs
        :return:
            renvois missing, unexpected : les clés des parametres manquant et en trop du state_dict fourni
        """
        this_model_key = set(self._state_dict_keys())
        given_keys = set(state_dict.keys())

        # Calcul des ensembles : clé manquante, en trop, et clé communes
        missing = this_model_key - given_keys
        unexpected = given_keys  - this_model_key
        to_load = given_keys  & this_model_key

        if strict and (missing or unexpected):
            raise RuntimeError(f"State dict does not match and strict mode is enabled."
                           f"\n missing keys : {missing} "
                           f"\n unexpected keys : {unexpected} ")


        # === check des shapes
        non_matching_shape = {}
        for key in to_load:
            value = state_dict[key]

            # recup du module et param de la cle a charger
            _, module, name = self._resolve(key)

            # check si param ou buffer
            if name in module._parameters:
                current_shape = module._parameters[name].data.shape
            else:
                current_shape = module._buffers[name].shape

            # check que la shape est compatible
            if current_shape != value.shape:
                non_matching_shape[key] = (current_shape, value.shape)

        if len(non_matching_shape) > 0:
            raise ValueError(f"Some of the given data shape does not match the shape of this object parameters : {non_matching_shape}")

        # === chargement des données
        for key in to_load:
            value = state_dict[key]
            _, module, name = self._resolve(key)

            if name in module._parameters:
                param = module._parameters[name]
                param.data = value.astype(param.data.dtype)
            else:
                buffer = module._buffers[name]
                setattr(module, name, value.astype(buffer.dtype)) # passe par __setattr__ & ajoute l'attribut + _buffers

        return missing, unexpected



    def add_child(self, name: str, child: BasicModule):
        """
        Ajoute ou remplace un module de nom "name" sous-module au module actuel
        """
        self._children[name] = child

    def add_param(self, name: str, param: BasicParameter):
        """
        Ajoute ou remplace un param de nom "name" au module actuel
        """
        self._parameters[name] = param

    def add_buffer(self, name: str, buffer : np.ndarray):
        """
        Ajoute ou remplace un buffer de nom "name" au module actuel
        """
        self._buffers[name] = buffer
        setattr(self, name, buffer)

    def get_param(self, name: str):
        """
        Récupère le paramètre de nom "name" dans les paramètres du module courant
        """
        try:
            return self._parameters[name]
        except KeyError:
            raise KeyError(f"Le paramètre de nom '{name}' n'existe pas dans les paramètres de ce module.") from None


    def get_buffer(self, name :str):
        try:
            return self._buffers[name]
        except KeyError:
            raise KeyError(f"Le buffer de nom '{name}' n'existe pas dans les buffers de ce module.") from None

    def get_child(self, name: str):
        """
        Récupère le sous-module de nom "name" dans les enfants du module actuel
        """
        try:
            return self._children[name]
        except KeyError:
            raise KeyError(f"Le module de nom '{name}' n'existe pas dans les sous-modules de ce module.") from None

    def get_submodule(self, name: str):
        """
        Renvoie le sous-module de nom "name".
        Permet de chercher récursivement un module de format "sous-module.sous-sous-module.[...].module", sans
        récupérer les sous-modules des sous-modules
        """
        splited = name.split(".")
        current = self
        path = []
        try:
            for elem in splited:
                path.append(elem)
                current = current.get_child(elem)

            return current
        except KeyError:
            raise KeyError(f"Le module de nom '{name}' n'existe pas dans les sous-modules de ce module. "
                           f"Echec au niveau de : {".".join(path)} ") from None

    def _resolve(self, name: str):
        """
        Renvoie la chemin du module, le sous module, ainsi que le nom de l'element
        """
        splited = name.split(".")
        if len(splited) == 1:
            module_path = None
            sub_module = self
        else:
            module_path = ".".join(splited[:-1])

            sub_module = self.get_submodule(module_path)

        return module_path, sub_module, splited[-1]

    def get_subparam(self, name: str):
        """
        Renvoie le paramètre de nom "name".
        Permet de chercher récursivement un module de format "sous-module.sous-sous-module.[...].param", sans
        récupérer les sous-modules.
        """

        module_path, sub_module, name = self._resolve(name)

        try:
            return sub_module.get_param(name)
        except KeyError:
            if module_path is not None:
                raise KeyError(f"Le module {module_path} existe dans ce module "
                           f"mais ne contient pas de paramètre '{name}'") from None
            else:
                raise KeyError(f"Le paramètre '{name}' n'existe pas dans le module") from None

    def get_subbuffer(self, name: str):
        """
        Renvoie le buffer de nom "name".
        Permet de chercher récursivement un module de format "sous-module.sous-sous-module.[...].buffer", sans
        récupérer les sous-modules.
        """

        module_path, sub_module, name = self._resolve(name)

        try:
            return sub_module.get_buffer(name)
        except KeyError:
            if module_path is not None:
                raise KeyError(f"Le module {module_path} existe dans ce module "
                               f"mais ne contient pas de buffer '{name}'") from None
            else:
                raise KeyError(f"Le buffer '{name}' n'existe pas dans le module") from None

    def children(self, recursive=False, _seen=None):
        """
        Renvoie un itérateur sur les sous-modules du module courant.
        Si recursive est à "True", renvoie tous les sous-modules, récursivement.
        Un module enregistré à plusieurs endroits n'est renvoyé qu'une fois.
        """
        if not recursive:
            yield from self._children.values()
            return

        if _seen is None:
            _seen = set()

        for child in self._children.values():
            if child not in _seen:
                _seen.add(child)
                yield child
                yield from child.children(recursive=True, _seen=_seen)

    def parameters(self, recursive=True):
        """
        Renvoie un itérateur sur les paramètres du module courant.
        Si recursive est à "True", renvoie aussi les paramètres des sous-modules, récursivement.
        Ne renvoie qu'une fois un même paramètre, même s'il est utilisé à deux endroits différents
        """
        modules = [self]
        if recursive:
            modules.extend(self.children(recursive=True))

        seen = set()
        for module in modules:
            for param in module._parameters.values():
                if param not in seen:
                    seen.add(param)
                    yield param


    def apply(self, fn):
        """
        Applique une même fonction 'fn' récursivement à ce module et ses sous-modules

        fn doit être une lambda de forme fn(Module) -> None
        """
        fn(self)
        for module in self.children(recursive=True):
            fn(module)
        return self

    def train(self, mode=True):
        """Passe le module et tous ses descendants en mode entraînement (ou éval si mode=False)."""
        self.apply(lambda m: setattr(m, "training", mode))
        return self

    def eval(self):
        """Equivalent à train(False)."""
        return self.train(False)

    def zero_grad(self):
        for param in self.parameters(recursive=True):
            param.zero_grad()
        return self

    def forward(self, *args, **kwargs):
        raise NotImplementedError("Forward n'est pas défini pour ce module.")

    # Dans BasicModule

    def reset_parameters(self):
        """
        Reninitialise les paramètre du module. Par défaut ne fait rien et doit etre implémenté par les
        modules concrets
        """
        pass

    def reset_all_parameters(self):
        """Réinitialise tous les paramètres du modèle."""
        return self.apply(lambda m: m.reset_parameters())


    def __setattr__(self, name, value):
        super().__setattr__(name, value)

        if hasattr(self, "_parameters") and hasattr(self, "_children") and hasattr(self, "_buffers"):
            self._parameters.pop(name, None)
            self._children.pop(name, None)

            if isinstance(value, BasicModule):
                self.add_child(name, value)
                if name in self._buffers:
                    self._buffers.pop(name)
            if isinstance(value, BasicParameter):
                self.add_param(name, value)
                if name in self._buffers:
                    self._buffers.pop(name)

            if not isinstance(value, BasicParameter) and name in self._buffers:
                self._buffers[name] = value

        else:
            if isinstance(value, BasicModule):
                raise AttributeError("Ajout d'un sous-module avant d'avoir initialisé les dictionnaires. Veuillez faire "
                                 "'super().__init__()' avant tout ajout de module")
            if isinstance(value, BasicParameter):
                raise AttributeError("Ajout d'un paramètre avant d'avoir initialisé les dictionnaires. Veuillez faire "
                                 "'super().__init__()' avant tout ajout de paramètre")

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


    def _check_is_correct_type(self, x):
        if not isinstance(x, BasicTensor):
            raise TypeError("input must be a BasicTensor")

    @staticmethod
    def _to_tuple(value, value_name, minimum = 1):
        if isinstance(value, int):
            if value < minimum:
                raise ValueError(f"{value_name} must be >= {minimum}, given {value}")
            return value, value
        elif isinstance(value, tuple):
            if len(value) != 2:
                raise ValueError(f"If {value_name} is given as a tuple, it must have a len of exactly two.")
            if value[0] < minimum or value[1] < minimum:
                raise ValueError(f"{value_name} must be >= {minimum}, given : {value}")
            return value
        else:
            raise TypeError(f"{value_name} must either be a int or a tuple of len = 2.")
