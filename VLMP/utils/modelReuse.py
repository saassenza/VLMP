import json
import pickle


class modelReuse:
    """Build only once the models that are repeated in a simulation pool (replicas, different forces, ...).

    A model is repeated if it has the same type, the same parameters, and the same units, types and ensemble as
    another model of the pool. Only the classes with the attribute "reusable = True" are considered. A model can
    declare it if it depends on nothing else: no random numbers, no information from the other models of the
    simulation, and its only effect on the "types" component is to call addType.

    The first time, the model is built as usual and stored (pickle). The other times a copy is loaded, which
    shares nothing with the first one: a simulation can modify its model without changing the others. A stored
    model is deleted after its last use.
    """

    def __init__(self, simulationPool, modelClasses):
        # modelClasses: function, model type (string) -> class, or None if the type does not exist
        self._modelClasses = modelClasses
        self._pending = {}   # key -> how many times the model is still needed
        self._stored  = {}   # key -> (pickled model, calls to addType)

        for simulationInfo in simulationPool:
            for model in simulationInfo.get("models", []):
                key = self._key(simulationInfo, model.get("type"), model.get("parameters"))
                if key is not None:
                    self._pending[key] = self._pending.get(key, 0) + 1

    def _key(self, simulationInfo, modelType, parameters):
        # vars: declared by the class itself, not inherited (a derived class may not be reusable)
        modelClass = self._modelClasses(modelType)
        if not isinstance(modelClass, type) or not vars(modelClass).get("reusable", False):
            return None
        try:
            return json.dumps([modelType, parameters or {}] +
                              [simulationInfo.get(section) for section in ("units", "types", "ensemble")])
        except (TypeError, ValueError):   # parameters that cannot be compared as text: always build the model
            return None

    def get(self, simulationInfo, modelType, parameters, build, name, units, types, ensemble):
        """The model: a copy of the stored one, or the result of build()."""

        key = self._key(simulationInfo, modelType, parameters)
        if key is None or key not in self._pending:
            return build()

        self._pending[key] -= 1

        if key in self._stored:
            pickled, addTypeCalls = self._stored[key]
            if self._pending[key] == 0:
                del self._stored[key]

            model = pickle.loads(pickled)
            model._name     = name
            model._units    = units
            model._types    = types
            model._ensemble = ensemble
            for components in addTypeCalls:
                types.addType(**components)
            return model

        if self._pending[key] == 0:   # not repeated
            return build()

        # First of several: build it, taking note of the types it adds
        addTypeCalls = []
        addType      = types.addType

        def recordAddType(**components):
            addTypeCalls.append(dict(components))
            addType(**components)

        types.addType = recordAddType
        try:
            model = build()
        finally:
            del types.addType             # back to the method of the class

        # The components belong to this simulation: they are not stored
        model._units = model._types = model._ensemble = None
        try:
            self._stored[key] = (pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL), addTypeCalls)
        finally:
            model._units    = units
            model._types    = types
            model._ensemble = ensemble

        return model
