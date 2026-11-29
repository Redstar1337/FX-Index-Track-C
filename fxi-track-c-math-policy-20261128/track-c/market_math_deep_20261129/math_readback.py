"""Numerical checks independent of the named-mathematics fit and scoring routines."""
from pathlib import Path
from collections import Counter
from math import isqrt
import json
import numpy as np
from scipy.special import zeta
ROOT=Path(__file__).resolve().parent

def eta_zeta(s,N):
    # Euler transformation of the alternating eta series, valid for this half-plane.
    v=np.exp(-s*np.log(np.arange(1,N+1,dtype=float)))
    total=0j;weight=.5
    for _ in range(N):
        total+=weight*v[0]
        v=v[:-1]-v[1:]
        weight*=.5
    return total/(1-np.exp((1-s)*np.log(2.)))

def main():
    d=json.loads((ROOT/"13_primes"/"SEQUENCES.json").read_bytes())
    prime=tuple(n for n in range(2,64) if all(n%i for i in range(2,isqrt(n)+1)))
    assert list(prime)==d["prime"]
    bank=[tuple(x["anchors"]) for x in d["selected"].values()]
    assert len(set(bank))==len(bank)==49 and prime not in bank
    def properties(z):
        a=np.array(z)
        bands=[a[(a>=lo)&(a<=hi)] for lo,hi in d["bands"]]
        return [(len(b),int(b[0]),int(b[-1]),int((b%3==0).sum())) for b in bands],Counter(np.diff(a).tolist()),Counter(a%2),set(z)&set(d["fibonacci"])
    for x in bank:assert properties(x)==properties(prime),x
    ages=[0,1,2,3,5,11,17,34,55,63,240]
    errs=[]
    for age in ages:
        s=.5+1j*(12+4*np.log1p(age));standard=zeta(s)
        a=eta_zeta(s,140);b=eta_zeta(s,200)
        errs.append(dict(age=age,real=float(standard.real),imag=float(standard.imag),independent_error=float(abs(b-standard)),truncation_difference=float(abs(a-b))))
    assert max(x["independent_error"] for x in errs)<1e-9
    out=dict(distinct_prime_controls=len(bank),matched_properties=["band sizes and first/last anchors","gap multiset","parity","counts divisible by three in each band","Fibonacci overlap"],
           complex_zeta_checks=errs,method="Euler-transformed alternating Dirichlet eta versus direct analytic continuation")
    data=(json.dumps(out,sort_keys=True,indent=2)+"\n").encode();f=ROOT/"reviews"/"MATH_NUMERIC.json"
    if f.exists():assert f.read_bytes()==data
    else:
        with f.open("xb") as o:o.write(data)
    print(len(bank),max(x["independent_error"] for x in errs))
if __name__=="__main__":main()
