#pragma once
#include "association.hpp"
namespace assoc {
struct Design {
  int n, critic, clip, explore, period;
  double cap, low, high, smoothing, rate;
  double temperature(int t, double u) const {
    double a = !explore ? 0 : explore == 1 ? max(0., 1.-double(t)/period) : 1-u;
    return low + (high-low)*a;
  }
  double adapt(double old, double score) const {
    return (1-smoothing)*old + smoothing*score;
  }
  double scale(double size) const {
    check(isfinite(size));
    return clip && size > cap ? cap/size : 1;
  }
};

struct Learner {
  Feature value[2]{};
  double u = 0;
};
struct Change {
  Params signal[4]{};
  Feature dv[2]{};
  long count[2]{};
  double score = 0, total = 0;
};
template<class A> double dot8(const A &a, const A &b) {
  return inner_product(a.begin(),a.end(),b.begin(),0.);
}
// Compute all targets from the frozen critic. Only the scalar errors are
// replayed through the policy, including across successive instructions.
void temporal(DecisionLog &log, const Feature &v, double reward, Feature &dv) {
  double next = reward;
  log.weights.resize(log.features.size());
  for (int k=int(log.features.size())-1;k>=0;--k) {
    auto &f=log.features[k];
    double now=dot8(f,v), error=next-now;
    check(isfinite(error));
    log.weights[k]=error;
    for(int j=0;j<9;j++) dv[j]+=error*f[j];
    next=now;
  }
}
struct Summary {
  long choices=0, stops=0, zero=0, clipped=0, initial=0, words=0;
  double entropy=0, confidence=0, peak=0, absolute=0, grad=0;
};
struct Stability : Run {
  Design d;
  vector<Net> agents;
  vector<Learner> learners;
  vector<Episode> batch;
  map<tuple<int,int,int,int,string,int>,int> first;
  Summary sums[9][2]{};
  double tau[9]{}, sizes[9][5]{}, largest[9]{};
  Stability(Options o, Design design): Run(o), d(design), learners(d.n), batch(16*d.n) {
    Simulation sim(o.grid());
    Engine init(sim.key(6));
    for(int i=0;i<d.n;i++) agents.push_back({Model(o.grid(),init).weights,1});
  }
  vector<Trial> tasks(int t) const {
    auto base=schedule(o.grid(),t);
    if(d.n==3) return base;
    Engine rng(key(3,t));
    array<int,16> offsets;
    for(int k=0;k<16;k++) offsets[k]=1+k%(d.n-1);
    shuffle(offsets.begin(),offsets.end(),rng);
    vector<Trial> result;
    for(int k=0;k<16;k++)
      for(int i=0;i<d.n;i++)
        result.push_back({i,(i+offsets[k])%d.n,base[3*k].x,base[3*k].g});
    return result;
  }
  void round8(int t) {
    auto plan=tasks(t);
    Change change[9]{};
    double temp[9];
    for(int i=0;i<d.n;i++) {
      temp[i]=d.temperature(t,learners[i].u);
      tau[i]+=temp[i];
    }
    for(int k=0;k<16*d.n;k++){
      auto [i,j,x,g]=plan[k];
      auto &e=batch[k];
      e=Episode{};
      Transcript rec;
      rec.critic=d.critic;
      rec.temperature[0]=temp[i];
      rec.temperature[1]=temp[j];
      play(plan[k],Random(key(0,long(t)*16*d.n+k)),&e,nullptr,false,&rec,agents.data());
      auto &a=rec.turns.front();
      int y=-1;
      if(!a.response.empty() && a.response.back()=='4') y=rec.turns.at(1).start;
      first[{i,j,x,g,a.message,y}]++;
      for(int r:{0,1}){
        int id=r?j:i;
        auto &c=change[id];
        c.total+=e.reward;
        c.score+=d.explore==2 ? double(e.reward>0) : max(0.,e.reward);
        auto &log=rec.decisions[r];
        auto &s=sums[id][r];
        auto &stats=rec.stats[r];
        s.choices+=stats.n;
        s.stops+=stats.stop;
        s.initial+=log.initial;
        s.words+=log.words;
        s.confidence+=stats.confidence;
        s.entropy+=log.entropy;
        if(!d.critic) continue;
        temporal(log,learners[id].value[r],e.reward,c.dv[r]);
        c.count[r]+=stats.n;
        for(double error:log.weights) s.absolute+=abs(error);
        for(auto &turn:rec.turns){
          int time=0;
          auto &m=turn.message,&b=turn.response;
          if(!r) agents[id].sequence<true>(turn.start,g,m,b,time,nullptr,&e.speaker,temp[id],false,false,nullptr,&log);
          else if(!b.empty()) agents[id].sequence<false>(turn.start,0,m,b,time,nullptr,&e.listener,temp[id],false,false,nullptr,&log);
        }
        check(log.cursor==log.weights.size());
      }
    }
    for(int k=0;k<16*d.n;k++){
      auto &e=batch[k];
      for(int r:{0,1}){
        int id=r?plan[k].j:plan[k].i;
        auto &c=change[id];
        auto &s=sums[id][r];
        auto &pg=r?e.listener:e.speaker;
        double adv=d.critic?1:e.reward-(c.total-e.reward)/31;
        if(!d.critic) {
          s.zero+=adv==0 && e.reward<0;
          s.absolute+=abs(adv);
        }
        double length=norm(pg)*abs(adv);
        double scale=d.scale(length);
        s.peak=max(s.peak,length);
        s.grad+=length;
        s.clipped+=scale<1;
        add(c.signal[0],pg,adv*scale/1920);
        if(!e.pairs) continue;
        if(o.role==3 || o.role==(r?1:2))
          add(c.signal[1],r?e.localL:e.localS,max(0.,e.reward)/((o.role==3?19200:9600)*e.pairs));
        if(r){
          add(c.signal[2],e.motor,1./(9600*e.pairs));
          add(c.signal[3],e.language,1./(9600*e.pairs));
        }
      }
    }
    for(int i=0;i<d.n;i++){
      auto &c=change[i];
      auto &l=learners[i];
      if(d.explore>=2) l.u=d.adapt(l.u,c.score/32);
      for(int r:{0,1}) if(c.count[r]){
        for(int j=0;j<9;j++) l.value[r][j]+=d.rate*c.dv[r][j]/c.count[r];
        check(isfinite(dot8(l.value[r],l.value[r])));
      }
      Params total{};
      for(int k=0;k<4;k++){
        sizes[i][k]+=norm(c.signal[k]);
        add(total,c.signal[k],1);
        add(agents[i].w,c.signal[k],1);
      }
      sizes[i][4]+=norm(total);
      largest[i]=max(largest[i],norm(total));
      check(isfinite(norm(agents[i].w)) && isfinite(sizes[i][4]));
    }
  }
  void evaluate8(int bank,ostream &out) {
    for(int i=0;i<d.n;i++) for(int j=0;j<d.n;j++) if(i!=j){
      long counts[2][8]{};
      for(int x=0;x<16;x++) for(int g=0;g<16;g++) for(int k=0;k<5;k++){
        long index=((((bank*9L+i)*9+j)*16+x)*16+g)*5+k;
        out<<i<<" "<<j<<" "<<x<<" "<<g<<" "<<k;
        int code=play({i,j,x,g},Random(key(2,index)),nullptr,&out,false,nullptr,agents.data());
        counts[x==g][code]++;
      }
      for(int match:{0,1}){
        cout<<"eval "<<i<<" "<<j<<" "<<match;
        for(long n:counts[match]) cout<<" "<<n;
        cout<<"\n";
      }
    }
  }
};
int main8(int argc,char **argv){
  map<string,string> args;
  for(int i=2;i<argc;i+=2) check(i+1<argc && args.emplace(argv[i],argv[i+1]).second);
  auto get=[&](string k){
    auto value=args.at("--"+k);
    args.erase("--"+k);
    return value;
  };
  auto integer=[&](string k){return number(get(k));};
  auto real=[&](string k){
    string v=get(k);
    size_t used;
    double a=stod(v,&used);
    check(used==v.size() && isfinite(a));
    return a;
  };
  int start=integer("start"),end=integer("end"),bank=integer("bank");
  string prefix=get("output"),resume=get("resume");
  ostringstream config;
  config<<"stability-v1";
  for(auto &[k,v]:args) config<<" "<<k<<" "<<v;
  auto header=[&](int t){return config.str()+" "+to_string(t);};
  Options o{integer("seed"),2,4,5,2,integer("role"),1,0,2,1,1,1,0,0,1};
  o.validate();
  Design d{integer("people"),integer("critic"),integer("clip"),integer("explore"),
           integer("period"),real("cap"),real("low"),real("high"),real("smoothing"),real("rate")};
  check(args.empty() && start>=0 && end>=start && end<=10000000 && bank>=0 && bank<1000000);
  check(d.n>=2 && d.n<=9 && 16%(d.n-1)==0 && d.period>0 && d.cap>0 &&
        d.low>0 && d.high>=d.low && d.rate>0 && d.smoothing>0 && d.smoothing<=1 &&
        d.explore>=0 && d.explore<=3 && (d.clip==0 || d.clip==1) && (d.critic==0 || d.critic==1));
  Stability run(o,d);
  if(start){
    ifstream in(resume,ios::binary);
    string h;
    getline(in,h);
    check(h==header(start));
    for(auto &n:run.agents){
      in.read((char*)&n.w,sizeof(Params));
      check(isfinite(norm(n.w)));
    }
    for(auto &l:run.learners){
      in.read((char*)&l,sizeof(l));
      check(l.u>=0 && l.u<=1);
      for(auto &v:l.value) check(isfinite(dot8(v,v)));
    }
    check(in.good() && in.peek()==EOF);
  } else check(resume=="-");
  cout<<setprecision(17)<<header(end)<<" "<<bank<<endl;
  auto save=[&](string path,int step){
    ofstream out(path,ios::binary);
    out<<header(step)<<"\n";
    for(auto &n:run.agents) out.write((char*)&n.w,sizeof(Params));
    for(auto &l:run.learners) out.write((char*)&l,sizeof(l));
    out.close();
    check(out.good());
  };
  for(int t=start;t<end;t++){
    auto old=run.agents;
    auto learners=run.learners;
    try {run.round8(t);}
    catch(...){
      run.agents=old;
      run.learners=learners;
      save(prefix+".failed",t);
      throw;
    }
  }
  if(end>start){
    save(prefix+".bin",end);
    cout<<"train "<<run.successes<<" "<<run.completed<<" "<<double(clock())/CLOCKS_PER_SEC<<"\n";
    for(int i=0;i<d.n;i++){
      cout<<"agent "<<i<<" "<<run.tau[i]<<" "<<run.learners[i].u<<" "<<run.largest[i];
      for(double v:run.sizes[i]) cout<<" "<<v;
      cout<<"\n";
      for(int r:{0,1}){
        auto &s=run.sums[i][r];
        cout<<"signal "<<i<<" "<<r<<" "<<s.choices<<" "<<s.stops<<" "<<s.initial<<" "<<s.words
            <<" "<<s.entropy<<" "<<s.confidence<<" "<<s.absolute<<" "<<s.zero<<" "<<s.grad
            <<" "<<s.peak<<" "<<s.clipped<<"\n";
      }
    }
    ofstream f(prefix+".first");
    long total=0;
    for(auto &[key,n]:run.first){
      auto [i,j,x,g,m,y]=key;
      f<<i<<" "<<j<<" "<<x<<" "<<g<<" "<<m<<" "<<y<<" "<<n<<"\n";
      total+=n;
    }
    f.close();
    check(f.good() && total==16L*d.n*(end-start));
  }
  if(bank){
    ofstream f(prefix+".trace");
    f<<setprecision(17)<<header(end)<<" "<<bank<<"\n";
    run.evaluate8(bank,f);
    f.close();
    check(f.good());
  }
  cout<<"done "<<double(clock())/CLOCKS_PER_SEC<<endl;
  return 0;
}
} // namespace assoc
