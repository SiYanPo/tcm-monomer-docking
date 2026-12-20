# 复现 Makefile（v5.50.0）
PY ?= C:/Users/DELL/miniconda3/envs/chem/python.exe

all: tables figures

tables:
	$(PY) scripts/holdout_validation.py
	$(PY) scripts/benchmark_blind_test.py
	$(PY) scripts/tcm_dude_style_pool.py
	$(PY) scripts/ceiling_reverse_test.py --merge
	$(PY) scripts/decoy_similarity_gradient.py
	$(PY) scripts/decoy_similarity_gradient.py --binning absolute

cross:
	$(PY) scripts/cross_scorer_gradient.py
	$(PY) scripts/prospective_equivalence.py
	$(PY) scripts/scaffold_vs_sidechain.py

figures:
	$(PY) scripts/make_paper_figures.py

audit:
	$(PY) scripts/audit_selfmatch_all.py
	$(PY) scripts/legacy_caliber_scan.py --roots .
	$(PY) scripts/enrichment_report_check.py --build

.PHONY: all tables cross figures audit
