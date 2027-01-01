CXXFLAGS = -std=c++17 -O3 -Wall -Wextra -Wpedantic -ffp-contract=off
headers = ../v2.0/pool.hpp ../v2.0/simulation.hpp ../v2.0/model.hpp ../v2.0/math.hpp ../v1.0/model.hpp ../v1.0/rnn.hpp frozen.hpp stopping.hpp

build/evaluate: evaluate.cpp $(headers)
	mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@

build/test: test.cpp $(headers)
	mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@

test: build/test build/evaluate
	build/test
	bash -n run.sh
	python3 test.py
