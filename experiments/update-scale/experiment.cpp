#include "../self-grounding/model.hpp"

int main(int argc,char** argv) {
    if (argc!=3) return 1;
    string c=argv[1];
    int seed=stoi(argv[2]);
    if ((c!="G" && c!="H" && c!="J") || seed<0 || seed>=60) return 1;
    filesystem::create_directories("raw");
    run(seed,true,true,c=="G" ? 1 : c=="H" ? 3 : 32);
}
