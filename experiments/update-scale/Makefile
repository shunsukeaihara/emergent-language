CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -Wpedantic -ffp-contract=off

build/experiment: experiment.cpp ../self-grounding/model.hpp ../utterance-use/rnn.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) experiment.cpp -o $@

JOBS = $(foreach c,H J,$(foreach seed,$(shell seq 0 29),$(c)-$(seed)))
.PHONY: run $(JOBS)
run: $(JOBS)
$(JOBS): build/experiment
	./build/experiment $(subst -, ,$@)
