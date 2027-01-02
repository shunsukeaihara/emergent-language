#define main simulator_main
#include "../v2.0/experiment.cpp"
#undef main
int main(){
  using namespace assoc;
  Design d{3,1,1,1,20000,100,1,2,.01,1./60};
  check(d.scale(0)==1 && d.scale(99)==1 && d.scale(100)==1 && d.scale(101)==100./101);
  check(d.temperature(0,0)==2 && d.temperature(20000,0)==1 && d.temperature(30000,0)==1);
  d.explore=2;
  check(d.temperature(1,d.adapt(.8,0))>d.temperature(0,.8));
  DecisionLog log;
  Feature v{},dv{},f{};
  temporal(log,v,1,dv);
  check(dot8(dv,dv)==0 && log.weights.empty());
  v[0]=2;
  f[0]=1;f[8]=1;
  log.features.push_back(f);
  f[0]=3;
  log.features.push_back(f);
  temporal(log,v,-1,dv);
  check(log.weights==vector<double>({4,-7}) && dv[0]==-17 && dv[8]==-3);
  Options o{1798,2,4,5,2,1,1,0,2,1,1,1};
  Run base(o);
  for(int n:{2,3,5,9}){
    d.n=n;
    Stability sim(o,d);
    for(int t=0;t<32;t++){
      auto plan=sim.tasks(t), old=schedule(o.grid(),t);
      int count[9][9]{};
      for(int k=0;k<16*n;k++){
        auto [i,j,x,g]=plan[k];
        check(i==k%n && j!=i && x==old[k/n*3].x && g==old[k/n*3].g);
        count[i][j]++;
      }
      for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(i!=j) check(count[i][j]==16/(n-1));
    }
  }
  for(int role:{1,2,3}){
    o.role=role;
    d={3,0,0,0,20000,100,1,2,.01,1./60};
    Stability sim(o,d);
    Run old(o);
    old.round(0);
    sim.round8(0);
    for(int i=0;i<3;i++) check(sim.agents[i].w==old.pop[i].w);
  }
  auto &net=base.pop[0];
  for(bool speaker:{true,false}){
    string m="02", a="14";
    auto loss=[&](Params *p){
      int time=0;
      log.cursor=0;
      return speaker ? net.sequence<true>(4,3,m,a,time,nullptr,p,1.7,false,false,nullptr,&log)
                     : net.sequence<false>(4,0,m,a,time,nullptr,p,1.7,false,false,nullptr,&log);
    };
    Params grad{};
    loss(&grad);
    for(int k=0;k<Size;k++){
      double b=net.w[k];
      net.w[k]=b+1e-6;
      double up=loss(nullptr);
      net.w[k]=b-1e-6;
      double down=loss(nullptr);
      net.w[k]=b;
      check(abs((up-down)/2e-6-grad[k])<1e-7);
    }
  }
}
