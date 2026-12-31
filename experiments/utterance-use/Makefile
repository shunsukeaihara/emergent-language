CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -Wpedantic -ffp-contract=off
CONDITIONS = D1 D2 S1 S2 C1 C2
SEEDS = $(shell seq 0 29)
JOBS = $(foreach name,$(CONDITIONS),$(foreach seed,$(SEEDS),$(name)-$(seed)))

.PHONY: test run $(JOBS)
build/experiment: experiment.cpp rnn.hpp tests.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) experiment.cpp -o $@

test: build/experiment
	./build/experiment --test

run: $(JOBS)
$(JOBS): build/experiment
	./build/experiment $(subst -, ,$@)

.PHONY: summarize
summarize: build/experiment
	./build/experiment --diagnose > raw/bounds.csv
	python3 summarize.py
