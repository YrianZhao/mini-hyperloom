PYTHON ?= python3
CPU = $(PYTHON) -B -S
.DEFAULT_GOAL := check
.PHONY: check verify test replay reports demo audit quick examples

check: verify test audit examples

quick:
	$(CPU) -m mini_hyperloom.prefix replay --sizes 3 7 --out artifacts/rtx4090-prefix
	$(CPU) -m unittest discover -s tests -p 'test_prefix*.py'

audit:
	$(CPU) audit/review.py
	$(CPU) audit/test_audit.py

examples:
	$(CPU) examples/early-studies/replay.py

verify:
	$(CPU) -m mini_hyperloom.verify --checksums

test:
	$(CPU) -m unittest discover -s tests -v

replay:
	$(CPU) -m mini_hyperloom.verify

reports:
	$(CPU) -m mini_hyperloom replay artifacts/rtx4090 --html
	$(CPU) -m mini_hyperloom.serving replay artifacts/rtx4090-http --html
	$(CPU) -m mini_hyperloom.graphs replay artifacts/rtx4090-graphs --html
	$(CPU) -m mini_hyperloom.curve_report
	$(CPU) -m mini_hyperloom.scale.report --write
	$(CPU) -m mini_hyperloom.goodput.report
	$(CPU) -m mini_hyperloom.prefix.report
	$(CPU) -m mini_hyperloom.concurrency.report
	$(CPU) -m mini_hyperloom.quant.report --write
	$(CPU) -m mini_hyperloom.ledger
	$(CPU) -m mini_hyperloom.showcase
	$(CPU) tools/plot_prefix.py

demo:
	$(CPU) -m mini_hyperloom.demo
