// Reproduce the interval with identical random streams. No training output is written.
#include "../v2.0/simulation.hpp"
int number(string s) { return stoi(s); }
#include "../v2.0/association.hpp"
using namespace assoc;
int main(int argc,char**argv){
  check(argc==3);
  string dir=string("raw/")+argv[1]+"/";
  int end=stoi(argv[2]);
  auto load=[&](int n){
    ifstream in(dir+to_string(n)+".bin",ios::binary);
    string header,v;
    getline(in,header);
    istringstream s(header);
    Options o;
    int step;
    s>>v>>o.seed>>o.pg>>o.rule>>o.reward>>o.average>>o.role>>o.generator
     >>o.solo>>o.action>>o.speech>>o.ts>>o.ta>>o.stage>>o.aux>>o.separate>>step;
    check(s.good()||s.eof());
    check(!s.fail()&&step==n);
    o.validate();
    Run r(o);
    for(auto &net:r.pop) in.read((char*)&net.w,sizeof(Params));
    check(in.good());
    return r;
  };
  Run ref=load(end), run=end==5000?Run(ref.o):load(end-5000);
  Population saved;
  array<array<long,4>,5000> log{};
  auto observe=[&](){
    return array<long,4>{run.successes,long(run.groups[0][0]),long(run.groups[2][0]),run.completed};
  };
  int round=-1,id=-1;
  double peak=-1;
  for(int n=end-5000;n<end;n++){
    auto old=run.pop;
    auto first=observe();
    run.round(n);
    auto last=observe();
    for(int k=0;k<4;k++) log[n-end+5000][k]=last[k]-first[k];
    for(int i=0;i<3;i++){
      Params d=run.pop[i].w;
      add(d,old[i].w,-1);
      if(norm(d)>peak){
        peak=norm(d);round=n;id=i;saved=old;
      }
    }
  }
  for(int i=0;i<3;i++) check(ref.pop[i].w==run.pop[i].w);
  cout<<setprecision(12);
  int at=round-end+5000;
  if(at>=256&&at+256<5000){
    for(int start:{at-256,at+1}){
      cerr<<argv[1]<<" "<<round+1<<" "<<start+end-4999;
      for(int k=0;k<4;k++){
        long total=0;
        for(int n=start;n<start+256;n++) total+=log[n][k];
        cerr<<" "<<total;
      }
      cerr<<"\n";
    }
  }
  run.pop=saved;
  for(int solo=0;solo<=run.o.solo;solo++){
    vector<Episode> batch(48);
    auto tasks=schedule(run.o.grid(),round);
    double sum=0;
    vector<string> logs(48);
    for(int t=0;t<48;t++){
      auto tr=tasks[t];
      ostringstream log;
      run.play(tr,Random(run.key(solo,48L*round+t)),&batch[t],&log,solo);
      logs[t]=log.str();
      if(id==tr.i||(!solo&&id==tr.j)) sum+=batch[t].reward;
    }
    for(int t=0;t<48;t++){
      auto [i,j,x,g]=tasks[t];
      if(id!=i&&(solo||id!=j)) continue;
      auto &e=batch[t];
      auto &grad=solo||id==j?e.listener:e.speaker;
      int count=solo?16:32;
      double b=(sum-e.reward)/(count-1);
      double motor=sqrt(inner_product(grad.begin()+Q,grad.begin()+W,grad.begin()+Q,0.));
      cout<<round+1<<" "<<id<<" "<<peak<<" "<<solo<<" "<<i<<" "<<j<<" "<<x<<" "<<g<<" "
          <<e.reward<<" "<<b<<" "<<norm(grad)<<" "<<motor<<" "
          <<norm(grad)*abs(e.reward-b)/(60*count)<<" "<<e.pairs<<" "<<logs[t];
    }
  }
}
