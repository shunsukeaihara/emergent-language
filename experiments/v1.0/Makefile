CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -Wpedantic -ffp-contract=off

build/experiment: experiment.cpp model.hpp rnn.hpp tests.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) experiment.cpp -o $@

.PHONY: test run compare summarize report
test: build/experiment
	./build/experiment --test
	bash -n run.sh

run:
	./run.sh 0

compare:
	./run.sh --compare

summarize:
	python3 summarize.py --seed 0

report:
	./run.sh --report
