CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -Wpedantic -ffp-contract=off

build/experiment: experiment.cpp ../self-grounding/model.hpp ../utterance-use/rnn.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) experiment.cpp -o $@

.PHONY: run
run: build/experiment
	./build/experiment
