"""Sphinx configuration of the fast_sddp documentation.

The documentation is built from the Python sources without compiling the extension module:
``fast_sddp._fast_sddp`` is replaced by a mock (``autodoc_mock_imports``), which works because the
package makes no calls into the extension at import time.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))


def _version():
    with open(os.path.join(ROOT, "python", "fast_sddp", "__init__.py")) as f:
        return re.search(r'^__version__ = "([^"]+)"', f.read(), re.M).group(1)


# -- project ---------------------------------------------------------------------------------
project = "fast_sddp"
author = "David Wozabal"
copyright = "2026, David Wozabal"
release = _version()
version = ".".join(release.split(".")[:2])

# -- general ---------------------------------------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "myst_nb",
    # Anchors for the parameters of every documented function and class, so that the text can
    # link a parameter: :paramref:`~fast_sddp.DynamicOptimizer.params.window_size`.
    "sphinx_paramlinks",
]
templates_path = ["_templates"]
exclude_patterns = ["_build", "**.ipynb_checkpoints"]

# Tutorials are Jupyter notebooks stored with their outputs (myst-nb renders them as they are, so
# the documentation build needs neither a kernel nor the compiled extension).
nb_execution_mode = "off"
myst_enable_extensions = ["dollarmath", "amsmath"]

# The role :tt: sets the name of the library in typewriter font without the box and the color of
# code (span.tt in _static/custom.css), as the paper does. The notebooks use <samp> for it.
rst_prolog = ".. role:: tt\n"

# The macros of the paper (main.tex), so that formulas read the same in both: \Ed expectation,
# \Pd probability, \Rd the reals, \xib the random process.
mathjax3_config = {
    "tex": {
        "macros": {
            "Ed": r"\mathbb{E}",
            "Pd": r"\mathbb{P}",
            "Rd": r"\mathbb{R}",
            "xib": r"\boldsymbol{\xi}",
        }
    }
}
nitpicky = False

# The compiled core is not needed to document the Python layer.
autodoc_mock_imports = ["fast_sddp._fast_sddp"]

autosummary_generate = True
autosummary_imported_members = False
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
    "member-order": "groupwise",
}
autodoc_typehints = "none"
autodoc_class_signature = "mixed"
autoclass_content = "class"

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
napoleon_use_param = True
napoleon_use_ivar = False
napoleon_preprocess_types = True
napoleon_type_aliases = {
    "array_like": ":term:`array_like <numpy:array_like>`",
    "array-like": ":term:`array_like <numpy:array_like>`",
    "sequence": ":term:`sequence`",
    "callable": ":term:`callable`",
    "os.PathLike": ":class:`os.PathLike`",
    # polars documents DataFrame as a page, not as a Python object of its inventory.
    "polars.DataFrame": ":doc:`polars.DataFrame <polars:reference/dataframe/index>`",
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "polars": ("https://docs.pola.rs/api/python/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
}
intersphinx_timeout = 30

# -- HTML ------------------------------------------------------------------------------------
html_theme = "furo"
html_title = "fast_sddp %s" % release
html_static_path = ["_static"]
# Tables in the style of LaTeX booktabs, code blocks without horizontal scrolling (see the file).
html_css_files = ["custom.css"]
html_theme_options = {
    "navigation_with_keys": True,
}
