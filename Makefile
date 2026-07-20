PYTHON ?= python3
SCALEUP_PYTHON ?= .venv/bin/python

.PHONY: test reproduce algebraic modeling scaleup-test scaleup clean

test:
	cd experiments && $(PYTHON) -m unittest -v test_modeling_benchmarks.py

reproduce: test algebraic modeling

algebraic:
	$(PYTHON) experiments/algebraic_checks.py > results/algebraic_checks.json

modeling:
	$(PYTHON) experiments/modeling_benchmarks.py \
		--dimension 24 \
		--samples 2048 \
		--steps 250 \
		--seeds 5 \
		--output results/modeling_benchmark.json

scaleup-test:
	PYTHONPATH=experiments $(SCALEUP_PYTHON) -m unittest -v \
		experiments/test_tutorial_fft_image_flow.py

scaleup: scaleup-test
	$(SCALEUP_PYTHON) experiments/tutorial_fft_image_flow.py \
		--channels 4 \
		--image-size 16 \
		--training-samples 512 \
		--test-samples 512 \
		--seeds 3 \
		--steps 200 \
		--output results/fft_image_flow.json

clean:
	rm -f results/algebraic_checks.json
