# Agent gate for ModelBlaster branches (see docs/CONTRIBUTING_AGENTS.md). Host only: no board, no vendor SDK.
#   make check        flag registry, coverage matrix, x86 dry-run builds, tooling + host golden tests, quick fuzz,
#                     the pytest suite without the host_timing tests
#   make check-fast   the same without the full pytest suite
#   make check-full   check + the full fuzz set + the coverage probes (Spike / qemu when present)
#   make manifest     this host's toolchains against tools/MANIFEST.yaml
# Generated reports go to $(OUT) (MB_TOOLING_OUT), never into the repo.
PY  ?= python3
OUT ?= $(or $(MB_TOOLING_OUT),/tmp/mb_tooling_out)
export MB_TOOLING_OUT := $(OUT)
export PYTHONPATH := $(CURDIR)/src$(if $(PYTHONPATH),:$(PYTHONPATH))
# the KernelBlaster tests need the submodule (git submodule update --init); without it they are deselected here
KB_DESELECT := $(if $(wildcard third_party/KernelBlaster/scripts),,--ignore=pipeline/tests/test_kb_halfway.py \
               --ignore=pipeline/tests/test_kb_global_a5.py --ignore=pipeline/tests/test_kb_efficiency.py)

.PHONY: check check-fast check-full check-flags check-coverage check-dryrun check-tools check-fuzz check-pytest \
        check-probes check-fuzz-full manifest
check: check-fast check-pytest
check-fast: check-flags check-coverage check-dryrun check-tools check-fuzz
check-full: check check-fuzz-full check-probes

check-flags:
	$(PY) tools/flags_registry.py check
check-coverage:
	mkdir -p $(OUT) && $(PY) tools/coverage_matrix.py extract --json $(OUT)/coverage.json --md $(OUT)/COVERAGE.md
check-dryrun:
	$(MAKE) -C tools/dryrun
check-tools:
	$(PY) -m pytest -q -p no:cacheprovider tests/test_agent_tooling.py
check-fuzz:
	$(PY) tools/fuzz_kernels.py --n 1 --jobs $(or $(JOBS),4)
check-fuzz-full:
	$(PY) tools/fuzz_kernels.py --full --jobs $(or $(JOBS),6)
check-probes:
	$(PY) tools/coverage_matrix.py probe --jobs $(or $(JOBS),6) --md $(OUT)/COVERAGE.md
check-pytest:
	$(PY) -m pytest -q -p no:cacheprovider -m "not host_timing" $(KB_DESELECT)
manifest:
	$(PY) tools/manifest_check.py
