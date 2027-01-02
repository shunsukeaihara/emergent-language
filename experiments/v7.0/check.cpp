#define main simulator_main
#include "../v2.0/experiment.cpp"
#undef main
int main(){
  using namespace assoc;
  for(int stage=0;stage<=3;stage++){
    Options o{1799,2,4,5,2,1,1,1,3,1,1,1,stage,1,1};
    Run r(o);
    auto &n=r.pop[0];
    X target=n.cell(F,coords(5,10));
    for(int mode=0;mode<4;mode++){
      auto eval=[&](Params &d){
        string m="012",a="134";
        int t=0;
        if(mode==0) return n.sequence<true>(5,10,m,a,t,nullptr,&d,1);
        if(mode==1) return n.sequence<false>(5,10,m,a,t,nullptr,&d,1,true);
        return -n.auxiliary(d,mode-1,5,13,10,target);
      };
      Params d{};
      eval(d);
      for(int k=0;k<Size;k++){
        double u=n.w[k];
        Params tmp{};
        n.w[k]=u+1e-6;
        double p=eval(tmp);
        n.w[k]=u-1e-6;
        double q=eval(tmp);
        n.w[k]=u;
        check(abs(d[k]-(p-q)/2e-6)<1e-7);
      }
    }
    Run base(o);
    o.solo=o.aux=o.stage=0;o.action=2;
    Run other(o);
    if(!stage){
      base.round(0);other.round(0);
      for(int i=0;i<4;i++) check(base.updates[i]==other.updates[i]);
      check(base.updates[5]>0);
    }
  }
}
