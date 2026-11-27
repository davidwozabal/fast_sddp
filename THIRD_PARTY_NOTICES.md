# Third-party software and data

fast_sddp is licensed under the MIT License ([LICENSE](LICENSE)). The wheels and this repository
contain the following third-party components, each under its own license. The license texts are in
[licenses/](licenses/).

1. **Clp and CoinUtils** (COIN-OR). The extension module links them statically, so every wheel
   contains them. The default build (`build/coin_versions.txt`, variant `release`) uses CoinUtils
   2.11.13 and Clp 1.17.11, which are distributed under the Eclipse Public License 1.0
   ([licenses/EPL-1.0.txt](licenses/EPL-1.0.txt)). The variant `master` (the development branches)
   is distributed under the Eclipse Public License 2.0 ([licenses/EPL-2.0.txt](licenses/EPL-2.0.txt)).
   Their source code is available from the COIN-OR projects at https://github.com/coin-or/CoinUtils
   and https://github.com/coin-or/Clp (tags `releases/2.11.13` and `releases/1.17.11`, and for the
   variant `master` the commits listed in `build/coin_versions.txt`). The copyright holders are listed
   in the AUTHORS files of the two projects.
2. **pybind11**, compiled into the extension module. BSD 3-Clause License, Copyright (c) 2016 Wenzel
   Jakob ([licenses/pybind11-LICENSE.txt](licenses/pybind11-LICENSE.txt)).
3. **mimalloc**, linked into the Windows wheels only. MIT License, Copyright (c) 2018-2025 Microsoft
   Corporation, Daan Leijen ([licenses/mimalloc-LICENSE.txt](licenses/mimalloc-LICENSE.txt)).
4. **Data of MSPPy.** The Brazilian hydrothermal case (`cases/brazil/data`) and the portfolio case
   (`cases/portfolio/data`) use the example data of MSPPy. BSD 3-Clause License, Copyright (c) 2019,
   Lingquan Ding (`LICENSE-MSPPy` in both folders). The MSPPy drivers of the benchmarks
   (`benchmarks/msppy`) contain one function of MSPPy with a changed call
   (`benchmarks/msppy/LICENSE.msppy`).

The checksum XXH64 (`include/fsddp/xxhash64.hpp`) is implemented from the xxHash specification of
Yann Collet and contains no code of the xxHash library.
