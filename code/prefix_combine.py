"""Merge completed ONE and DELTA records. Run from this directory with python3 -IB."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import io
import itertools
from pathlib import Path
import runpy

assert __debug__
parser = argparse.ArgumentParser()
parser.add_argument('files', type=Path, nargs='*')
parser.add_argument('--witness', type=Path)
parser.add_argument('--table', type=Path)
parser.add_argument('--todo', type=Path)
a = parser.parse_args()
ref = Path(__file__).resolve().parent
cert = runpy.run_path(str(ref/'count_cert.py'))
logs = [(ref/'logs'/f'count_part{i}.log').read_text() for i in range(3)]
with redirect_stdout(io.StringIO()):
    base = cert['combine'](logs)
old = {}
for log in logs:
    old.update(cert['check'](log)[2])
assert len(old) == 154
active, one = {}, {}
pieces = defaultdict(dict)

def register(m, v, size):
    assert m in old and old[m].full == v and size > 0
    assert active.setdefault(m, size) == size

if not a.files:
    a.files = [ref/'logs'/('prefix_'+x+'.log') for x in ('local','exact')]
def check_point(mask, events, multiplicity):
    """Re-enumerate the group in event coordinates without using gap systems."""
    assert len(set(events))==11 and min(events)>=0 and max(events)<113
    tags=sorted(events[i] for i in (0,3,5))
    roots=sorted(set(events)-set(tags))
    assert sum(1<<sorted(events).index(t) for t in tags)==mask

    def systems():
        # At step nine just the last two roots remain among selected values.
        # After fixing them the first join can be checked before ordering
        # the six intervening events.
        rank9_base={x:x-sorted(events).index(x) for x in roots}
        for t in tags:
            for b,c,h,j in itertools.permutations(roots,4):
                a1=b-(t<b)
                a2=c-(t<c)-(b<c)
                if t != a1-a2+rank9_base[h]+(j<h)-2:
                    continue
                mid=set(roots)-{b,c,h,j}
                for v,w in itertools.permutations(set(tags)-{t}):
                    for e,f,g,k in itertools.permutations(mid):
                        seq=(t,b,c,v,e,w,f,g,k,h,j)
                        def rank(i):
                            return seq[i]-sum(seq[o]<seq[i] for o in range(i))
                        db=rank(8)-rank(4)-1
                        dc=rank(7)-rank(6)-1
                        if rank(3)!=abs(db)-3 or rank(5)!=abs(dc)-4:
                            continue
                        signs=(1 if db>0 else -1,1 if dc>0 else -1)
                        rows={t:{b:1,c:-1,h:1}, v:{k:signs[0],e:-signs[0]},
                              w:{g:signs[1],f:-signs[1]}}
                        yield seq, [tuple(rows[tag].get(x,0) for x in roots) for tag in tags]
    valid=dict(systems())
    assert len(valid)==multiplicity>=2
    a=valid.pop(events)
    for b in valid.values():
        diff=[[x-y for x,y in zip(lhs,rhs)] for lhs,rhs in zip(a,b)]
        assert any(r[i]*s[j]!=r[j]*s[i] for r,s in itertools.combinations(diff,2)
                   for i,j in itertools.combinations(range(8),2))

strict = set()
for line in (a.witness or ref/'logs'/'prefix_witness.log').read_text().splitlines():
    if line.startswith('WITNESS '):
        _,m,trial,mult,*events = line.split()
        assert int(m) not in strict and int(mult)>=2 and len(events)==11
        check_point(int(m),tuple(map(int,events)),int(mult))
        strict.add(int(m))
assert strict==old.keys()
print("All 154 strictness witnesses checked by direct event enumeration.")
for f in a.files:
    current = None
    with f.open() as stream:
        for line in stream:
            if not line.endswith('\n'):
                raise ValueError(f'incomplete line in {f}')
            w = line.split()
            if not w:
                continue
            if w[0]=='ONE':
                assert len(w)==13 and w[1]=='113' and w[-1].startswith('sec=')
                m, size, v, k, tests, edges, deg, save, corr, upper = map(int, w[2:-1])
                register(m,v,size)
                assert old[m].kept==k and 0<=edges<=tests and 0<=deg<size
                assert 0<=save<=v-k and 0<=corr<=2*old[m].pairs and 0<=upper<=v
                item=(save,corr,upper,tests,edges)
                assert one.setdefault(m,item)==item
            elif w[0]=='EXACT':
                assert len(w)==6 and w[1]=='n=113'
                m, v, size = [int(x.split('=')[1]) for x in w[2:5]]
                register(m,v,size)
                lo,hi=map(int,w[5].removeprefix('range=[').removesuffix(')').split(','))
                assert 0<=lo<=hi<=size
                current=m
            elif w[0]=='DELTA':
                assert len(w)==10 and w[1]=='113' and w[-1].startswith('seconds=')
                m,l,h,vol,z,u,delta=map(int,w[2:-1])
                assert m==current and lo<=l<h<=hi
                assert 0<=z and 0<=u and z+u<=vol and z-u==delta
                assert pieces[m].setdefault((l,h),(vol,z,u))==(vol,z,u)

assert one.keys()==old.keys()
rows, todo = [], []
for m in range(2048):
    if m.bit_count()!=3:
        continue
    if m not in old:
        rows.append((m,0,0,0,0,0,0,0,0,0,0,0,0,0,'empty'))
        continue
    refrow=old[m]
    v,k=refrow.full,refrow.kept
    save,corr,upper,tests,edges = one.get(m,(0,0,v,0,0))
    lower = max(refrow.exclusive,k-2*refrow.pairs+corr) - (v-k-save)
    assert refrow.lower<=lower<=upper
    end,vol,z,u=0,0,0,0
    for (l,h),(weight,plus,minus) in sorted(pieces[m].items()):
        assert end<=l, ('overlap',m,end,l)
        if end<l:
            todo.append((m,end,l))
        end=h
        vol+=weight
        z+=plus
        u+=minus
    assert vol<=v
    if m not in active or end<active[m]:
        todo.append((m,end,active.get(m,0)))
    delta=z-u
    L=max(lower,delta-(v-vol))
    assert vol==0 or vol==v
    H=delta if vol==v else upper-1
    assert H<upper
    assert L<=H and refrow.lower<=L<=H<=v
    if vol==v:
        assert end==active[m] and not any(b[0]==m for b in todo)
        assert 0<=u<=z and L==H==delta
    status='exact' if vol==v else 'partial' if vol else 'bounded' if m in one else 'legacy'
    rows.append((m,active.get(m,-1),v,refrow.lower,save,corr,lower,upper,vol,z,u,delta,L,H,status))

def total(i,sub=rows):
    return sum(x[i] for x in sub)

assert len(rows)==165 and total(2)==base.full and total(3)==base.lower
print('rank_one_masks',len(one),'of',len(old),'positive_systems',sum(active.values()),
      'tests',sum(x[3] for x in one.values()),'edges',sum(x[4] for x in one.values()))
print('saved_omitted',total(4),'correction',total(5),'clipped_gain',total(6)-total(3)-total(4))
for key,sub in itertools.groupby(sorted(rows,key=lambda x:x[-1]),key=lambda x:x[-1]):
    sub=list(sub)
    print(key,len(sub),'V',total(2,sub),'old_L',total(3,sub),'L',total(12,sub),'H',total(13,sub))
print('legacy',base.lower,base.full,'width',base.full-base.lower)
print('local',total(6),total(7))
print('combined',total(12),total(13),'width',total(13)-total(12))
print('gain_lower',total(12)-base.lower,'gain_upper',base.full-total(13),'remaining_ranges',len(todo))
assert sum(row[-1]=='exact' for row in rows)==18
assert (total(12),total(13))==(4317713923266704,8818189987340123)
if a.table:
    with a.table.open('x') as out:
        print('mask systems V old_L save corr local_L local_H covered plus minus delta L H status'.replace(' ','\t'),file=out)
        for row in rows:
            print(*row,sep='\t',file=out)
if a.todo:
    with a.todo.open('x') as out:
        for task in sorted(todo,key=lambda x:(x[2]-x[1],x[0])):
            print(*task,file=out)
