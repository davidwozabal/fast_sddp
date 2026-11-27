# Contains the body of StochasticModel.addConstr from MSPPy (https://github.com/lingquant/msppy,
# commit bdb10ef), msppy/sp.py: Copyright (c) 2019, Lingquan Ding. All rights reserved.
# Distributed under the BSD 3-Clause License of MSPPy, reproduced in LICENSE.msppy in this folder.
# Change: the gurobipy call (addLConstr instead of addConstr with sense=/rhs=).
"""Compatibility shim for MSPPy (2021) on gurobipy 12/13 (the only pip versions whose bundled
size-limited license has not expired). gurobipy >= 12 removed the `sense=`/`rhs=` keywords of
Model.addConstr, which MSPPy's StochasticModel.addConstr always passes. This replaces that one
method with MSPPy's own body, changing only the gurobipy call. Nothing else is patched."""
import gurobipy
from msppy.sp import StochasticModel


def addConstr(self, lhs, sense=None, rhs=None, name="", uncertainty=None, uncertainty_dependent=None):
    if sense is None and rhs is None:
        constr = self._model.addConstr(lhs, name=name)
    else:
        constr = self._model.addLConstr(lhs, sense, rhs, name=name)
    self._model.update()
    if uncertainty is not None:
        uncertainty = self._check_uncertainty(uncertainty, 1, 1)
        for key, value in uncertainty.items():
            if type(key) == gurobipy.Var:
                if callable(value):
                    self.uncertainty_coef_continuous[(constr, key)] = value
                else:
                    self.uncertainty_coef[(constr, key)] = value
            elif type(key) == str and key.lower() == "rhs":
                if callable(value):
                    self.uncertainty_rhs_continuous[constr] = value
                else:
                    self.uncertainty_rhs[constr] = value
            else:
                raise ValueError("wrong uncertainty key!")
    if uncertainty_dependent is not None:
        uncertainty_dependent = self._check_uncertainty_dependent(uncertainty_dependent, 1, 1)
        for key, value in uncertainty_dependent.items():
            if type(key) == gurobipy.Var:
                if not any(key is item for item in self._model.getVars()):
                    raise ValueError("wrong uncertainty key!")
                self.uncertainty_coef_dependent[(constr, key)] = value
            elif type(key) == str and key.lower() == "rhs":
                self.uncertainty_rhs_dependent[constr] = value
            else:
                raise ValueError("wrong uncertainty key!")
    return constr


StochasticModel.addConstr = addConstr
