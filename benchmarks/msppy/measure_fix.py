# Derived from MSPPy (https://github.com/lingquant/msppy, commit bdb10ef), msppy/utils/measure.py,
# function Expectation_AVaR: Copyright (c) 2019, Lingquan Ding. All rights reserved.
# Distributed under the BSD 3-Clause License of MSPPy, reproduced in LICENSE.msppy in this folder.
# Changes: the CVaR tail is chosen by sort position instead of by value (lines marked FIX), and
# make_counting() was added.
"""Optional fix (env CVAR_FIX=1) for MSPPy's msppy.utils.measure.Expectation_AVaR.

MSPPy picks the VaR child kappa by sorting the child values and accumulating probability up to
1-a (correct), but then puts every child with value >= VaR (minimisation; <= for maximisation)
into the CVaR tail *by value*. Children whose value ties with the VaR but come before kappa in the
sort order are therefore also in the tail. That does not change the risk-adjusted value at the
trial point (their excess over the VaR is 0), but it changes the cut gradient: the implied child
weights leave the CVaR risk envelope (kappa's weight can become negative), so the cut is not a
valid bound away from the trial point. Ties are common when a state makes the next stage
deterministic (a policy that holds only cash makes every child's value equal).

The fix assigns the tail by sort position instead (children after kappa in the order, kappa gets
the remaining mass), which is the standard greedy CVaR weight vector. Same cost, same value at the
trial point."""
import numpy


def Expectation_AVaR(obj, grad, p, a, l, sense):
    """MSPPy's Expectation_AVaR line by line, except that the tail is chosen by sort position
    (children after kappa) instead of by value (marked FIX), so the timing stays comparable."""
    n_samples, n_states = grad.shape
    if p is None:
        p = numpy.ones(n_samples)/n_samples
    objAvg = numpy.dot(p, obj)
    gradAvg = numpy.dot(p, grad)
    objSortedIndex = numpy.argsort(obj)
    if sense == -1:
        objSortedIndex = objSortedIndex[::-1]
    tempSum = 0
    for pos, index in enumerate(objSortedIndex):
        tempSum += p[index]
        if tempSum >= 1 - a:
            kappa = index
            break
    in_tail = numpy.zeros(n_samples, dtype=bool)          # FIX
    in_tail[objSortedIndex[pos + 1:]] = True               # FIX
    objLP = (1 - l) * objAvg + l * obj[kappa]
    gradLP = (1 - l) * gradAvg + l * grad[kappa]
    gradTerm = numpy.zeros((n_samples, n_states))
    objTerm = numpy.zeros(n_samples)
    for j in range(n_samples):
        if in_tail[j]:                                     # FIX (was: sense*(obj[j]-obj[kappa]) >= 0)
            gradTerm[j] = sense * (grad[j] - grad[kappa])
            objTerm[j] = sense * (obj[j] - obj[kappa])
    objLP += sense * l * numpy.dot(p, objTerm) / a
    gradLP += sense * l * numpy.dot(p, gradTerm) / a
    return (objLP, gradLP)


def make_counting(orig, counter):
    """Wraps MSPPy's measure for check runs (env TIE_COUNT=1): returns MSPPy's own result but counts
    the calls in which the fixed weights would give a different cut (|gradient difference| >
    1e-9 * scale): counter[0] calls, counter[1] differing calls. Zero differing calls means the
    CVAR_FIX run would be identical."""
    def measure(obj, grad, p, a, l, sense):
        r0 = orig(obj, grad, p, a, l, sense)
        r1 = Expectation_AVaR(obj, grad, p, a, l, sense)
        scale = 1.0 + float(numpy.max(numpy.abs(grad)))
        diff = float(numpy.max(numpy.abs(numpy.asarray(r0[1]) - numpy.asarray(r1[1])))) > 1e-9 * scale
        with counter.get_lock():
            counter[0] += 1
            if diff:
                counter[1] += 1
        return r0
    return measure
