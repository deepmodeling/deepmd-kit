SPHINXBUILD ?= sphinx-build
# Schema and command help depend on the installed package outside the source tree.
SPHINXOPTS ?= -E -W
BUILDDIR ?= ../build/doc

.PHONY: help Makefile
help:
	@$(SPHINXBUILD) -M help . "$(BUILDDIR)" $(SPHINXOPTS) $(O)

%: Makefile
	@$(SPHINXBUILD) -M $@ . "$(BUILDDIR)" $(SPHINXOPTS) $(O)
