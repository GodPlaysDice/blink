.PHONY: setup-cpu setup-gpu doctor test smoke verify qualify plan compare download-val inspect run sweep
BLINK = .venv/bin/blink
CONFIG ?= configs/reference.yaml
DATA ?= data/visdrone/val

setup-cpu:
	bash scripts/setup.sh cpu
setup-gpu:
	bash scripts/setup.sh gpu
doctor:
	$(BLINK) doctor
test:
	.venv/bin/python -m pytest -q
verify:
	bash scripts/quickstart.sh
smoke: verify
qualify:
	$(BLINK) qualify --config "$(CONFIG)" --data "$(DATA)"
plan:
	$(BLINK) compare --config "$(CONFIG)" --dry-run
compare:
	$(BLINK) compare --config "$(CONFIG)" --data "$(DATA)"
download-val:
	$(BLINK) download --split val
inspect:
	$(BLINK) inspect --data "$(DATA)"
run: qualify
sweep:
	$(BLINK) sweep --config "$(CONFIG)" --data "$(DATA)" --out runs/sweep
