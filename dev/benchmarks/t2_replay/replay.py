"""Replay a score floor without looking at retained rows until after the decision.
Measure the cost per active row only on fixed eight-row grids with different floors.
Use repeat zero to fit the cost slope/select a floor; repeat one evaluates it.
"""
from pathlib import Path
from collections import defaultdict,Counter
import json,math,statistics,struct
import sys

W=Path(sys.argv[1])
prompts=Path(__file__).resolve().parent/'prompts'
kinds=list(json.loads((prompts/'prompts.json').read_text()))

def f32(value):
    return struct.unpack('f',struct.pack('f',value))[0]

data=defaultdict(list)
ends={}
pending=None
for line in (W/'cycles.log').read_text().splitlines():
    cols=line.split()
    if not cols: continue
    if cols[0]=='T2TREE':
        assert pending is None
        n,v,mask=map(int,cols[1:4])
        scores=[f32(float(score)) for score in cols[4:4+n]]
        src=list(map(int,cols[4+n:4+n+v]))
        rank=list(map(int,cols[4+n+v:]))
        assert 1 <= v <= n and sorted(src)==list(range(v)) and len(rank)==mask.bit_count()
        assert mask & 1 and mask < (1<<v) and src[0]==0 and all(math.isfinite(x) for x in scores)
        pending=(scores,src,mask,rank)
    if cols[0]=='T2CYCLE':
        rep,k,n=int(cols[1]),int(cols[2]),int(cols[3])
        floor=round(float(cols[4]),4); i,outputs=int(cols[5]),int(cols[6])
        wall,gpu=map(float,cols[7:])
        arm=data[rep,k,n,floor]
        assert pending is not None and len(arm)==i and wall>0
        sc,src,mask,rank=pending
        assert min(n,1+sum(v>=f32(float(cols[4])) for v in sc[1:]))==len(src)
        arm.append(dict(scores=sc,src=src,mask=mask,rank=rank,outputs=outputs,wall=wall,gpu=gpu))
        pending=None
    if cols[0]=='T2END':
        rep,k,n=int(cols[1]),int(cols[2]),int(cols[3]);f=round(float(cols[4]),4)
        assert int(cols[7])==1 and sum(x['outputs'] for x in data[rep,k,n,f])==int(cols[5])
        ends[rep,k,n,f]=(int(cols[5]),cols[6])
floors=sorted({key[-1] for key in data if key[-2]==8})
assert floors[0]==0 and len(ends)==2*len(kinds)*(len(floors)+3) and not pending
# Within-kind OLS on calibration request means. The intercept cancels when
# applying the difference to the baseline cycle's measured time.
def cost_slope(k):
    samples=[]
    for f in floors:
        xs=data[0,k,8,f]
        samples.append((statistics.mean(len(x['src']) for x in xs),statistics.mean(x['wall'] for x in xs)))
    mx,my=map(statistics.mean,zip(*samples))
    den=sum((x-mx)**2 for x,y in samples)
    assert den>0
    return sum((x-mx)*(y-my) for x,y in samples)/den
slopes=[cost_slope(k) for k in range(len(kinds))]
def replay(rep,f):
    totals=[]
    actual=[]
    for k in range(len(kinds)):
        rows=data[rep,k,8,0]
        num=den=oldtime=oldout=0.
        for x in rows:
            v=len(x['src'])
            kept=min(8, 1+sum(s>=f32(f) for s in x['scores'][1:]))
            assert kept<=v
            counted=sum(1 for p,source in enumerate(x['src']) if x['mask']&(1<<p) and source<kept)
            assert 1<=counted<=x['mask'].bit_count()
            # Retained tokens can omit terminal stop or include a final bonus.
            # Preserve that correction only when the floor keeps the original full walk.
            num+=counted+(x['outputs']-x['mask'].bit_count() if counted==x['mask'].bit_count() else 0)
            den+=x['wall']+slopes[k]*(kept-v)
            oldtime+=x['wall']; oldout+=x['outputs']
        assert den>0
        totals.append((oldout,oldtime,num,den))
        observed=data[rep,k,8,f]
        actual.append((oldout,oldtime,sum(x['outputs'] for x in observed),sum(x['wall'] for x in observed)))
    def show(rows):
        def gain(p):
            a,b,c,d=p
            return 100*(b*c/(a*d)-1)
        # Fix prompt mix by assigning each kind its baseline token volume.
        # Each kind needs baseline_tokens / replay_tps time to produce it.
        pooled=100*(sum(b for a,b,c,d in rows)/sum(a*d/c for a,b,c,d in rows)-1)
        values={kind:gain(row) for kind,row in zip(kinds,rows)}
        return dict(pooled_pct=pooled,worst_pct=min(values.values()),kinds=values)
    return dict(replay=show(totals),observed=show(actual),
                same_outputs={kind:ends[rep,k,8,0]==ends[rep,k,8,f] for k,kind in enumerate(kinds)})
cal={f:replay(0,f) for f in floors}
eligible=[f for f in floors if f and cal[f]['replay']['worst_pct']>=-1]
best=max(eligible,key=lambda f:cal[f]['replay']['pooled_pct']) if eligible else 0.

def pruning(rep, floor):
    cycles = [cycle for k in range(len(kinds)) for cycle in data[rep,k,8,floor]]
    live_without_floor = [min(8, len(cycle['scores'])) for cycle in cycles]
    live = [len(cycle['src']) for cycle in cycles]
    cuts = [before - after for before, after in zip(live_without_floor, live)]
    return dict(cycles=len(cycles), pruned_cycles=sum(cut > 0 for cut in cuts),
                pruned_rows=sum(cuts), live_rows=sum(live), baseline_live_rows_same_tree=sum(live_without_floor))

out=dict(floors=floors,calibration=cal,best_floor=best,heldout=replay(1,best),
         slopes_ms_per_live_row=dict(zip(kinds,slopes)),
         cost_ms={kind:{str(n):statistics.mean(x['wall'] for rep in (0,1) for x in data[rep,k,n,0]) for n in (1,2,3,8)} for k,kind in enumerate(kinds)},
         rank_hist_by_kind={kind:dict(Counter(r for x in data[1,k,8,0] for r in x['rank'])) for k,kind in enumerate(kinds)},
         actual_pruning={rep:{f:pruning(rep,f) for f in floors} for rep in (0,1)},
         cycle_count=sum(len(xs) for xs in data.values()))
out['passes_replay_gate']=(all(v>=0 for v in slopes) and out['heldout']['replay']['pooled_pct']>=5
                           and out['heldout']['replay']['worst_pct']>=-1
                           and all(out['heldout']['same_outputs'].values()))
with (W/'replay.json').open('x') as output:
    output.write(json.dumps(out,indent=2,allow_nan=False)+'\n')
print(json.dumps({key:out[key] for key in ('best_floor','cycle_count','heldout','passes_replay_gate')},indent=2))
