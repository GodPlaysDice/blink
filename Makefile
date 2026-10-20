.PHONY: setup-cpu setup-gpu doctor test smoke download-val inspect run sweep
setup-cpu:
	bash scripts/setup.sh cpu
setup-gpu:
	bash scripts/setup.sh gpu
doctor:
	.venv/bin/blink doctor
test:
	.venv/bin/python -m pytest -q
smoke:
	bash scripts/quickstart.sh
download-val:
	.venv/bin/blink download --split val
inspect:
	.venv/bin/blink inspect --data data/visdrone/val
run:
	bash scripts/real_gpu_first_run.sh
sweep:
	.venv/bin/blink sweep --data data/visdrone/val --out runs/sweep \
		--device cuda --limit-sequences 1 --limit-frames 80
