CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -Wpedantic -ffp-contract=off
LEGACY_CONDITIONS = D1 D2 S1 S2 C1 C2 P N F G H J
SEEDS = $(shell seq 0 29)
JOBS = $(foreach name,$(LEGACY_CONDITIONS),$(foreach seed,$(SEEDS),$(name)-$(seed)))

.PHONY: test run legacy $(JOBS)
build/experiment: experiment.cpp model.hpp rnn.hpp tests.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) experiment.cpp -o $@

test: build/experiment
	./build/experiment --test

run: build/experiment
	./build/experiment H 0

legacy: $(JOBS)
	./build/experiment --diagnose > raw/bounds.csv
	python3 summarize.py --confirm
$(JOBS): build/experiment
	./build/experiment --legacy $(subst -, ,$@)

.PHONY: summarize summarize-legacy
summarize:
	python3 summarize.py

summarize-legacy: build/experiment
	./build/experiment --diagnose > raw/bounds.csv
	python3 summarize.py --legacy
