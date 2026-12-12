Examples
========

These are the test problems of the `paper <https://arxiv.org/abs/2612.08576>`_ (Section 4.1),
each with its mathematical formulation, its random data, the lattice of the benchmarks, the risk
measures and a script that builds and solves it.

The scripts are in ``docs/source/examples/`` of the repository and run with an installed
``fast_sddp`` (``python3 -m pip install .`` in the repository). The Brazilian case has its own
runner, ``cases/brazil/run.py``, which needs the editable install (``python3 -m pip install -e .``).

.. toctree::
   :maxdepth: 1

   inventory
   aggregate_planning
   battery
   gas_storage
   portfolio
   brazil
