from paths import *
from audit import replay
from self_eval import endpoint

key,turns,t,r,s=replay('0 1 0 4 0 02:4;0,1 02:4;0,2 02:14,4;4,4 2 | 4 0 1 '+str(.99**4))
data={key:(turns,t,r,s)}
solo={(0,0,4):([0,.8,0,0,.2],Counter({4:8,0:1,None:1}),['14']*8+['4','1'*129],[])}
assert partition(pathrow(key,data[key]))=='cycle_response'
rows=alignment(data,solo)
assert len(rows)==3 and rows[-1]['first']==rows[-1]['stop']==rows[-1]['exact']==.8
assert rows[0]['stop']==.1 and summary(rows)['dialogs']==1
assert endpoint(0,'0'*129)==None and endpoint(0,'134')==5
assert partition(pathrow(key,([(0,None,None,(),None)],0,0,0)))=='no_delivery'
assert partition(pathrow(key,([(0,'a','1',(4,),4),(4,None,None,(),None)],2,0,1)))=='short_one'

from compare import outcome
def failure(turns,reason=0):
    return outcome(pathrow(key,(turns,0,reason,0)))

eos=(0,None,None,(),None)
assert failure([eos])=='earlyEOS'
assert failure([eos],1)=='noWordLimit'
assert failure([(0,'a','3',(1,),None)],3)=='noContact'
assert failure([(0,'a','10',(4,0),0),eos])=='passedOnly'
assert failure([(0,'a','1',(4,),4),(4,'b','0',(0,),0),eos])=='stoppedThenFailed'
