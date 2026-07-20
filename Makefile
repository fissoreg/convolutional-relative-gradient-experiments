.PHONY: test reproduce algebraic modeling clean

test:
	cd experiments && python3 -m unittest -v test_modeling_benchmarks.py

reproduce: test algebraic modeling

algebraic:
	python3 experiments/algebraic_checks.py > results/algebraic_checks.json

modeling:
	python3 experiments/modeling_benchmarks.py \
		--dimension 24 \
		--samples 2048 \
		--steps 250 \
		--seeds 5 \
		--output results/modeling_benchmark.json

clean:
	rm -f results/algebraic_checks.json
