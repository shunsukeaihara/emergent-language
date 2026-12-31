#include "../self-grounding/model.hpp"

int main(int argc,char** argv) {
    filesystem::create_directories("raw");
    for (int s=0;s<(argc==2 ? stoi(argv[1]) : 30);++s)
        for (bool negative:{false,true}) run(s,negative,true);
}
