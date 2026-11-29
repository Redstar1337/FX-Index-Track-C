"""Finite clause bank and support-relation optimization."""

from dataclasses import dataclass
from itertools import combinations, permutations, product
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

WEIGHT_LEVELS=np.array([0.,.45,.90])
GRID=np.array(list(product(range(3),repeat=6)),dtype=np.int8)
USED=GRID>0
N_ACTIVE=USED.sum(axis=1)
MASK_EXP=2**np.arange(6)


@dataclass(frozen=True)
class Clause:
    kind:str
    axes:tuple
    rhs:tuple

    def apply(self,bits):
        data=bits[:,self.axes]
        valid=(data<2).all(axis=1)
        consistent=(data==self.rhs).all(axis=1) if self.kind=="and" else (data.sum(axis=1)%2==self.rhs[0])
        return valid&consistent,valid


def grammar(k=10):
    terms=[]
    for n in (2,3):
        for idx in combinations(range(k),n):
            terms.extend(Clause("and",idx,assignment) for assignment in product((0,1),repeat=n))
            terms.extend(Clause("xor",idx,(v,)) for v in (0,1))
    return terms


def make_patterns(bits,weights,label=None,frame=None):
    weight3=3**np.arange(bits.shape[1])
    value=bits@weight3
    code,inverse=np.unique(value,return_inverse=True)
    patterns=((code[:,None]//weight3)%3).astype("int8")
    if label is not None:
        table=np.bincount(3*inverse+label,weights=weights,minlength=3*len(patterns)).reshape(-1,3)
    else:
        table=np.bincount(2*inverse+frame,weights=weights,minlength=2*len(patterns)).reshape(-1,2)
    return patterns,table


def class_law(amount):
    smooth=amount+1
    return smooth/smooth.sum()


def screen(bits0,y0,w0,bits1,y1,w1,bits2,frame2):
    started=perf_counter()
    t0,a0=make_patterns(bits0,w0,y0)
    t1,a1=make_patterns(bits1,w1,y1)
    t2,a2=make_patterns(bits2,np.ones(len(bits2)),frame=frame2)
    full0,full1=a0.sum(axis=0),a1.sum(axis=0)
    baseline=-full1@np.log(class_law(full0))/full1.sum()
    results=[]
    valid_sets={}
    for idx,clause in enumerate(grammar()):
        x0,_=clause.apply(t0)
        use=a0[x0].sum(axis=0)
        if not x0.any() or not (full0.sum()>use.sum()>0):
            continue
        x1,_=clause.apply(t1)
        held=a1[x1].sum(axis=0)
        positive,negative=class_law(use),class_law(full0-use)
        loss=-(held@np.log(positive)+(full1-held)@np.log(negative))/full1.sum()
        x2,k2=clause.apply(t2)
        profile=np.r_[a2[x2].sum(axis=0)/a2.sum(axis=0),a2[k2].sum(axis=0)/a2.sum(axis=0)]
        valid_sets[idx]=np.packbits(x2).tobytes()
        results.append({"id":idx,"clause":clause,"promote":int(np.argmax(positive/negative)),
                        "discovery_gain":float(baseline-loss),"old_frequency":float(use.sum()/full0.sum()),
                        "profile":profile})
    selected=[]
    signatures=set()
    for arity,native in product((2,3),("and","xor")):
        n=2 if native=="and" else 1
        pool=[row for row in results if row["clause"].kind==native and len(row["clause"].axes)==arity]
        pool.sort(key=lambda row:(-row["discovery_gain"],row["id"]))
        for row in pool:
            if valid_sets[row["id"]] in signatures:
                continue
            selected.append(row)
            signatures.add(valid_sets[row["id"]])
            n-=1
            if n==0:
                break
        assert n==0,(arity,native)
    return results,selected,valid_sets,perf_counter()-started


def alternate_banks(all_candidates,selected,signatures,seed):
    start=perf_counter()
    rng=np.random.default_rng(seed)
    reject={x["id"] for x in selected}
    controls=[]
    matching=[]
    for iteration in range(4):
        used=set()
        bank=[]
        for old in selected:
            choices=[a for a in all_candidates
                     if a["id"] not in reject and signatures[a["id"]] not in used
                     and a["clause"].kind==old["clause"].kind and len(a["clause"].axes)==len(old["clause"].axes)]
            same=[row for row in choices if row["promote"]==old["promote"]]
            if len(same)>=8:
                choices=same
            scored=[]
            for s in choices:
                gap=np.abs(s["profile"]-old["profile"])
                scored.append((gap[:2].max()+.25*gap[2:].max(),s["id"],s,gap))
            scored.sort(key=lambda x:(x[0],x[1]))
            good=[x for x in scored if x[3][:2].max()<=.03 and x[3][2:].max()<=.08]
            nearest=(good if good else scored)[:8]
            _,_,new,gap=nearest[int(rng.integers(len(nearest)))]
            used.add(signatures[new["id"]])
            bank.append(new)
            matching.append({"draw":iteration,"original":old["id"],"scramble":new["id"],
                             "delta_max_activation":float(gap[:2].max()),
                             "delta_max_availability":float(gap[2:].max()),
                             "same_promoted_class":bool(old["promote"]==new["promote"])})
        controls.append(bank)
    return controls,matching,perf_counter()-start


def activations(bits,bank):
    return np.column_stack([r["clause"].apply(bits)[0] for r in bank])


def prior_class(group,y,w):
    aggregate=np.bincount(group*3+y,weights=w,minlength=12).reshape(4,3)+1
    return aggregate/aggregate.sum(axis=1,keepdims=True)


def probabilities(active, group, initial, picks, assignment):
    log_base=np.log(initial[group])
    effect=(active*WEIGHT_LEVELS[np.asarray(assignment)])@np.eye(3)[picks]
    raw=log_base+effect
    return np.exp(raw-logsumexp(raw,axis=-1,keepdims=True))


def grouped_inputs(active, group, y, w):
    idx=(active@MASK_EXP)*4+group
    keys, inverse=np.unique(idx,return_inverse=True)
    hit=((keys[:,None]//4)&MASK_EXP)>0
    counts=np.bincount(inverse*3+y,weights=w,minlength=len(keys)*3).reshape(-1,3)
    return hit,keys%4,counts


def exact(hist, initial, picks):
    started=perf_counter()
    active,group,counts=hist
    log_base=np.log(initial[group])
    one_hot=np.eye(3)[picks]
    contributions=np.einsum("ij,gj,jc->igc",WEIGHT_LEVELS[GRID],active,one_hot,optimize=True)
    raw=log_base+contributions
    losses=logsumexp(raw,axis=2,keepdims=True)-raw
    score=np.einsum("igc,gc->i",losses,counts)/counts.sum()
    return score,perf_counter()-started


def mask_rank(rows):
    base={}
    for r in rows:
        x=sum(1<<i for i in r)
        while x:
            j=x.bit_length()-1
            if j in base:
                x^=base[j]
            else:
                base[j]=x
                break
    return len(base)


def violation(assigned,relations):
    return sum(((assigned[:,indices].sum(axis=1)%2)!=parity).astype("int32") for indices,parity in relations
               ) if relations else np.zeros(len(assigned),dtype=int)


def discover(loss):
    start=perf_counter()
    best=np.lexsort((np.arange(len(GRID)),loss+.001*N_ACTIVE))[:128]
    low=USED[best]
    rate=low.mean(axis=0)
    possible=[]
    for items in (2,3):
        for idx in combinations(range(6),items):
            if np.any((rate[list(idx)]<.10)|(rate[list(idx)]>.90)):
                continue
            rhs=float((low[:,idx].sum(axis=1)%2).mean())
            agreement=max(rhs,1-rhs)
            if agreement>=.60:
                possible.append((items,-agreement,idx,int(rhs>.50)))
    chosen=[]
    for items,_,idx,rhs in sorted(possible):
        if sum(len(t)==items for t,_ in chosen)>=(2 if items==2 else 1):
            continue
        if mask_rank([t for t,_ in chosen]+[idx])==len(chosen)+1:
            chosen.append((idx,rhs))
    return chosen,best,perf_counter()-start


def graph_controls(relation, low, bank):
    start=perf_counter()
    if not relation:
        return [],[],perf_counter()-start
    original=tuple(sorted(relation))
    old=(violation(low,relation)==0).mean()
    profiles=np.array([b["profile"] for b in bank])
    unique={}
    for order in permutations(range(6)):
        alt=tuple(sorted((tuple(sorted(order[i] for i in axes)),rhs) for axes,rhs in relation))
        if alt==original:
            continue
        gap=np.abs(profiles[list(order)]-profiles)
        match=float((violation(low,alt)==0).mean())
        metric=float(gap[:,:2].mean()+.25*gap[:,2:].mean()+.25*abs(match-old))
        result={"permutation":order,"graph_joint_discovery_match":match,"original_joint_discovery_match":float(old),
                "max_activation_gap":float(gap[:,:2].max()),"max_availability_gap":float(gap[:,2:].max()),
                "mean_activation_gap":float(gap[:,:2].mean()),"complexity_rank":mask_rank([r[0] for r in alt])}
        if alt not in unique or metric<unique[alt][0]:
            unique[alt]=(metric,result)
    controls=sorted(unique.items(),key=lambda pair:(pair[1][0],pair[0]))[:4]
    assert all(val[1]["complexity_rank"]==len(relation) for _,val in controls)
    return [list(a) for a,_ in controls],[v[1] for _,v in controls],perf_counter()-start


def regional(hist,initial,picks,relations,warm):
    started=perf_counter()
    active,group,counts=hist
    base=np.log(initial[group])
    choice=np.eye(3)[picks]
    cache={}
    total=counts.sum()

    def own(i):
        if i not in cache:
            current=np.asarray(i)
            logits=base+(active*WEIGHT_LEVELS[current])@choice
            nll=(counts*(logsumexp(logits,axis=1,keepdims=True)-logits)).sum()/total
            v=violation(current[None,:]>0,relations).item()
            cache[i]=float(nll+.001*np.count_nonzero(current)+.002*v)
        return cache[i]

    def neighborhood(x, coords):
        slots=[]
        for values in product(range(3),repeat=len(coords)):
            y=list(x)
            for index,value in zip(coords,values,strict=True):
                y[index]=value
            slots.append(tuple(y))
        return slots

    starts=[(0,)*6,tuple(int(x) for x in warm)]
    for state in starts:
        own(state)
    answers=[]
    for state,cap in zip(starts,(90,180),strict=True):
        while len(cache)<cap:
            base_loss=own(state)
            found=False
            for arity in (1,2):
                best=(base_loss,state)
                for axes in combinations(range(6),arity):
                    proposals=neighborhood(state,axes)
                    extra=sum(k not in cache for k in proposals)
                    if len(cache)+extra>cap:
                        continue
                    for cell in proposals:
                        best=min(best,(own(cell),cell))
                if best[0]<base_loss-1e-12:
                    found=True
                    state=best[1]
                    break
            if not found:
                break
        answers.append((own(state),state))
    best=min(answers)
    return np.array(best[1],dtype="int8"),best[0],len(cache),perf_counter()-started
