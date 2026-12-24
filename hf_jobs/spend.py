import json,subprocess
r={'rtx-pro-6000':2.75,'h200':5.0,'l40sx1':1.8,'t4-small':.4,'l4x1':.8,'a10g-small':1.0,'a100-large':2.5,'cpu-upgrade':.03,'cpu-basic':.01}
L=json.loads(subprocess.run(['hf','jobs','ps','-a','--format','json'],capture_output=True,text=True).stdout)
if not isinstance(L[0].get('durations'),dict): print({k:str(v)[:80] for k,v in L[0].items()})
ids=[j['id'] for j in L if str(j.get('id') or j.get('job_id'))>='6b2a4']if 'id' in L[0] else [j['job_id'] for j in L if j['job_id']>='6b2a4']
D=json.loads(subprocess.run(['hf','jobs','inspect',*ids,'--format','json'],capture_output=True,text=True).stdout)
t=0
for j in sorted(D,key=lambda j:j['created_at']):
    s=(j.get('durations') or {}).get('running_secs') or {'6b2bf5041ba84414f28cba87':2650}.get(j['id'],0); c=s/3600*r[j['flavor']]; t+=c
    print(j['name'],j['id'],j['flavor'],j['status']['stage'],s,round(c,3))
print('spent since 22 Dec ~$',round(t,2))
