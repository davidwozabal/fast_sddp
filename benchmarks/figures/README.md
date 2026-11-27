# Figures of the paper

Both scripts write their figure into the current directory. They use LaTeX for the labels if it is
installed, and matplotlib's Computer Modern fonts otherwise.

1. `make_quickstart_figure.py`, Figure fig:quickstart. It runs the listing of the quick start
   (Section 3.7) as printed in the paper, which takes about two seconds, writes `quickstart.pdf` and
   prints every number the text quotes: 199 iterations, the optimistic bound 38.61, the five tests
   after the iterations 50, 100, 124, 144 and 199 with 8,000 test paths in all, the certified gap
   0.81 % of the last one, and the out-of-sample value 38.15 ± 0.32.

   ```bash
   PYTHONPATH=python python3 benchmarks/figures/make_quickstart_figure.py
   ```

2. `make_bounds_figure.py`, Figure fig:bounds. It reads the time-budget runs in
   `benchmarks/results_m1` (Brazil 120 and Brazil SA100 with 20 minutes and one hour, the portfolio
   case with 1,000 nodes per stage with one hour, and StOpt's runs with several forward paths per
   iteration), writes `bounds.pdf` and `bounds.png`, and prints the best bound of every panel
   (246,392,876, 756,322,776, 198,662,993 and 104.0286022). It needs no solver. On Brazil SA100 the runs of SDDP.jl
   and MSPPy ran without a memory guard. The figure cuts them at the first iteration whose physical footprint exceeds
   14 GB, the limit that ended their runs on the portfolio case, and marks the cut with a cross: after 1,179 s for
   SDDP.jl and 479 s for MSPPy (`harness/footprint_cut.py`, its output in `results_m1/footprint_cut/`).

   ```bash
   python3 benchmarks/figures/make_bounds_figure.py
   ```
