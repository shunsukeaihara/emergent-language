// Reproduce one training interval and inspect the largest realized update.
// This separate executable never writes training data or modifies a checkpoint.
#include "../v2.0/simulation.hpp"
int number(string s) {return stoi(s);}
#include "../v2.0/stability.hpp"
#include <cstring>
using namespace assoc;

struct Peak {
  double size=-1;
  int step=-1,id=-1;
  vector<Net> before,after;
  vector<Learner> learners;
};
int main(int argc,char **argv) {
  check(argc==3);
  string dir=string("raw/")+argv[1]+"/";
  int end=stoi(argv[2]);
  auto file=[&](int t){return dir+to_string(t)+".bin";};
  ifstream final(file(end),ios::binary);
  string header,k,v;
  getline(final,header);
  istringstream args(header);
  args>>k;
  check(k=="stability-v1");
  map<string,string> a;
  while(args>>k>>v) a[k]=v;
  Options o{stoi(a.at("--seed")),2,4,5,2,stoi(a.at("--role")),1,0,2,1,1,1,0,0,1};
  Design d{stoi(a.at("--people")),stoi(a.at("--critic")),stoi(a.at("--clip")),
           stoi(a.at("--explore")),stoi(a.at("--period")),stod(a.at("--cap")),
           stod(a.at("--low")),stod(a.at("--high")),stod(a.at("--smoothing")),stod(a.at("--rate"))};
  Stability run(o,d);
  if(end>5000){
    ifstream in(file(end-5000),ios::binary);
    string h;
    getline(in,h);
    check(h==header.substr(0,header.rfind(' ')+1)+to_string(end-5000));
    for(auto &n:run.agents) in.read((char*)&n.w,sizeof(n.w));
    for(auto &l:run.learners) in.read((char*)&l,sizeof(l));
    check(in.good());
  }
  Peak peak;
  for(int t=end-5000;t<end;t++){
    auto old=run.agents;
    auto learners=run.learners;
    run.round8(t);
    for(int i=0;i<d.n;i++){
      Params diff=run.agents[i].w;
      add(diff,old[i].w,-1);
      double size=norm(diff);
      if(size>peak.size) peak={size,t,i,old,run.agents,learners};
    }
  }
  for(auto &net:run.agents){
    Params w;
    final.read((char*)&w,sizeof(w));
    check(net.w==w);
  }
  for(auto &l:run.learners){
    Learner expected;
    final.read((char*)&expected,sizeof(expected));
    check(!memcmp(&l,&expected,sizeof(l)));
  }
  check(final.good());
  cout<<setprecision(17)<<"peak "<<peak.step+1<<" "<<peak.id<<" "<<peak.size<<"\n";
  run.agents=peak.before;
  run.learners=peak.learners;
  run.round8(peak.step);
  auto plan=run.tasks(peak.step);
  for(int id=0;id<d.n;id++){
    double sum=0;
    for(int k=0;k<16*d.n;k++) if(plan[k].i==id || plan[k].j==id) sum+=run.batch[k].reward;
    Params parts[5]{};
    for(int k=0;k<16*d.n;k++){
      auto [i,j,x,g]=plan[k];
      if(i!=id && j!=id) continue;
      int r=id==j;
      auto &e=run.batch[k];
      double adv=d.critic?1:e.reward-(sum-e.reward)/31;
      auto &pg=r?e.listener:e.speaker;
      double length=norm(pg)*abs(adv);
      add(parts[0],pg,adv*d.scale(length)/1920);
      if(e.pairs){
        if(o.role==3 || o.role==(r?1:2))
          add(parts[1],r?e.localL:e.localS,max(0.,e.reward)/((o.role==3?19200:9600)*e.pairs));
        if(r){
          add(parts[2],e.motor,1./(9600*e.pairs));
          add(parts[3],e.language,1./(9600*e.pairs));
        }
      }
      Transcript rec;
      rec.critic=true;
      rec.temperature[0]=d.temperature(peak.step,peak.learners[i].u);
      rec.temperature[1]=d.temperature(peak.step,peak.learners[j].u);
      Episode dummy;
      ostringstream trace;
      run.play(plan[k],Random(run.key(0,long(peak.step)*16*d.n+k)),&dummy,&trace,false,&rec,peak.before.data());
      check(e.reward==dummy.reward);
      cout<<"trial "<<id<<" "<<k<<" "<<i<<" "<<j<<" "<<x<<" "<<g<<" "<<length<<" "<<d.scale(length)<<trace.str();
      auto &log=rec.decisions[r];
      Feature dv{};
      temporal(log,peak.learners[id].value[r],e.reward,dv);
      int at=0;
      for(auto &turn:rec.turns){
        string &seq=r?turn.response:turn.message;
        if(seq.empty()) continue;
        // The difference of successive prefix log probabilities gives the
        // probability of the observed choice under each frozen network.
        double last[2]{};
        for(int z=0;z<int(seq.size());z++){
          cout<<"choice "<<id<<" "<<k<<" "<<at<<" "<<(d.critic?log.weights.at(at):adv);
          for(int u:{0,1}){
            auto &net=(u?peak.after:peak.before)[id];
            string m=r?turn.message:seq.substr(0,z+1),b=r?seq.substr(0,z+1):"";
            int time=0;
            double p=r?net.sequence<false>(turn.start,0,m,b,time,nullptr,nullptr,rec.temperature[r])
                      :net.sequence<true>(turn.start,g,m,b,time,nullptr,nullptr,rec.temperature[r]);
            cout<<" "<<exp(p-last[u]);
            last[u]=p;
          }
          cout<<"\n";
          at++;
        }
      }
      check(at==int(log.features.size()));
    }
    parts[4]=peak.after[id].w;
    add(parts[4],peak.before[id].w,-1);
    Params err=parts[4];
    for(int s=0;s<4;s++) add(err,parts[s],-1);
    check(norm(err)<1e-10*(1+norm(peak.before[id].w)));
    for(auto [lo,hi]:vector<pair<int,int>>{{F,H},{H,R},{R,Q},{Q,W},{W,D},{D,WH},{B,B+16},{LR,LR+32},{0,Size}}){
      cout<<"circuit "<<id<<" "<<lo<<" "<<hi;
      for(int s=0;s<5;s++) for(int t=s;t<5;t++)
        cout<<" "<<inner_product(parts[s].begin()+lo,parts[s].begin()+hi,parts[t].begin()+lo,0.);
      cout<<"\n";
    }
  }
}
