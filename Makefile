install:
	pip install -e .

install-extended:
	pip install -e ".[extended]"

test:
	python -m pip install -e ".[test]"
	pytest -q

NOTEBOOKS_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))notebooks

.PHONY: install install-extended test docs clean-docs notebooks version release-start release-major _check-main

notebooks:
	find "$(NOTEBOOKS_DIR)" -type f -name '*.py' -not -path '*/.ipynb_checkpoints/*' -print0 | xargs -0 -r jupytext --to ipynb

docs:
	python -m sphinx -W --keep-going -b html docs docs/_build/html

clean-docs:
	python -m sphinx -M clean docs docs/_build

# Versions are git tags vMAJOR.MINOR.PATCH (read by setuptools-scm). Merges
# into main are tagged automatically (.github/workflows/version-tag.yml: next
# patch, or next minor with the "minor" pull-request label); the first tag and
# major versions are made here, on an up-to-date and clean main:
#   make version                              # latest tag and this commit's version
#   make release-start                        # first tag, v0.1.0
#   make release-major MSG="DR1 P1D paper"    # next major, e.g. v0.4.2 -> v1.0.0
VERSION_TAGS = git tag --list 'v[0-9]*.[0-9]*.[0-9]*' --sort=-v:refname

version:
	@git fetch --quiet --tags origin || true
	@echo "latest tag: $$($(VERSION_TAGS) | head -n 1)"
	@base=$$($(VERSION_TAGS) --merged HEAD | head -n 1); \
	if [ -z "$$base" ]; then echo "this commit: no version tag in its history yet"; \
	else echo "this commit: $$base + $$(git rev-list --count $$base..HEAD) commits"; fi

_check-main:
	@test "$$(git rev-parse --abbrev-ref HEAD)" = main || { echo "Check out main first."; exit 1; }
	@test -z "$$(git status --porcelain --untracked-files=no)" || { echo "Commit your changes first."; exit 1; }
	@git fetch --quiet --tags origin
	@test "$$(git rev-parse HEAD)" = "$$(git rev-parse origin/main)" || { echo "main differs from origin/main: pull or push first."; exit 1; }

release-start: _check-main
	@test -z "$$($(VERSION_TAGS) | head -n 1)" || { echo "Already tagged: $$($(VERSION_TAGS) | head -n 1)."; exit 1; }
	git tag -a v0.1.0 -m "v0.1.0: first version"
	git push origin v0.1.0

release-major: _check-main
	@test -n "$(MSG)" || { echo 'Usage: make release-major MSG="reason, e.g. DR1 P1D paper"'; exit 1; }
	@latest=$$($(VERSION_TAGS) | head -n 1); \
	test -n "$$latest" || { echo "No version tag yet: run make release-start first."; exit 1; }; \
	major=$${latest#v}; major=$${major%%.*}; next="v$$((major + 1)).0.0"; \
	echo "Tagging $$next (after $$latest): $(MSG)"; \
	git tag -a "$$next" -m "$$next: $(MSG)" && git push origin "$$next"
