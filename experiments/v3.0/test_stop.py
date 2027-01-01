from subprocess import check_output,run
from stop_summary import MODES, args, parse, validate, require

for key in [('2D','rnn_map_none',100),('3S','flow_inverse_multi',100)]:
    group = {}
    for mode in MODES:
        cmd = ['build/evaluate',*args(key,mode)]
        lines = check_output(cmd,text=True).splitlines()
        group[mode],_ = parse(lines,key,mode)
    validate(group)
    require(group['a']!=group['b'] and group['initial']!=group['neutral'],key)
    print(key,'OK')
for flag in ['--signal','--stop','--observe']:
    cmd = ['build/evaluate',*args(key,'neutral')]
    cmd[cmd.index(flag)+1] = 'unknown'
    require(run(cmd,capture_output=True).returncode!=0,flag)
