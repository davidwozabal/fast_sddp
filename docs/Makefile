# Sphinx documentation: "make html" builds docs/_build/html (warnings are errors).
SPHINXBUILD ?= sphinx-build
SPHINXOPTS  ?= -W --keep-going -n
SOURCEDIR    = source
BUILDDIR     = _build

.PHONY: html clean linkcheck

html:
	$(SPHINXBUILD) -b html $(SPHINXOPTS) $(SOURCEDIR) $(BUILDDIR)/html

linkcheck:
	$(SPHINXBUILD) -b linkcheck $(SPHINXOPTS) $(SOURCEDIR) $(BUILDDIR)/linkcheck

clean:
	rm -rf $(BUILDDIR) $(SOURCEDIR)/generated
