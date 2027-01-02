CXXFLAGS = -std=c++17 -O3 -Wall -Wextra -Wpedantic -ffp-contract=off
build/experiment: experiment.cpp stability.hpp association.hpp association_tests.hpp math.hpp model.hpp simulation.hpp pool.hpp responses.hpp partners.hpp partner_tests.hpp initiation.hpp initiation_tests.hpp tests.hpp instruction_tests.hpp ../v1.0/model.hpp ../v1.0/rnn.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) experiment.cpp -o $@
test: build/experiment
	./build/experiment test
	bash -n run.sh
