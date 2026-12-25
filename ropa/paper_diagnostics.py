"""Recompute phase-fitting/locality plots and exact-reference radius experiments on CPU."""
import argparse
import itertools
import os
from pathlib import Path
import platform
import time
import mpmath as mp
import numpy as np
from .experiment_utils import read, write, sha256
from .solver import solve_local
from .experiment import code_record

CASES=[(3,4),(3,5),(4,5),(4,6),(4,7),(5,7),(5,8),(6,8),(6,9),(7,10),(8,12)]
RADII=[0.5,1,1.5,2,3,4]
WINDOWS=[4,8,16,32,64,128,256,512,1024]


def locality_groups(ft=112):
    """Exact sampled groups, shared with the completeness checker."""
    for size in range(1,6):
        templates=[tuple(range(size))]
        if size>1:
            templates += [tuple(range(0,2*size,2)),tuple(range(size-1))+(size,),
                          (0,)+tuple(range(2,size+1)),tuple(range(size-1))+(size+2,)]
        seen=set()
        for template in templates:
            for shift in range(ft-max(template)):
                group=tuple(j+shift for j in template)
                if group not in seen:
                    seen.add(group)
                    yield group


def fit_group(fs,ft,base,length,i,group,alpha):
    """80-digit fitting avoids mistaking double-precision cancellation for a small residual."""
    with mp.workdps(80):
        a=mp.matrix([[mp.sqrt(length-d)*mp.exp(-mp.j*d*mp.power(base,-mp.mpf(j)/ft))
                      for j in group] for d in range(length)])
        b=mp.matrix([mp.sqrt(mp.mpf(ft)/fs)*mp.sqrt(length-d)*mp.exp(-mp.j*d*mp.power(base,-mp.mpf(i)/fs))
                     for d in range(length)])
        lam=mp.mpf(str(alpha))*length*(length+1)/2
        if lam:
            c=mp.lu_solve(a.H*a+lam*mp.eye(len(group)),a.H*b)
        else:
            c,_=mp.qr_solve(a,b)
        e=a*c-b
        raw=mp.re((e.H*e)[0]); norm=mp.re((c.H*c)[0])
        return dict(raw_residual=float(raw),coefficient_norm=float(mp.sqrt(norm)),
                    objective=float(raw+lam*norm),
                    coefficients=[dict(real=float(mp.re(x)),imag=float(mp.im(x))) for x in c])


def cached(path, fn):
    if path.exists():
        return read(path)
    result=fn()
    write(path,result)
    return result


def run(output):
    output.mkdir(parents=True,exist_ok=True)
    protocol=dict(Fs=32,Ft=112,bases=[10000,1000000],L=8,alpha=.001,
         small_cases=CASES,small_radii=RADII,repetitions=3,precision_digits=80,
         full_radii=[.75,1,1.5,2],full_max_band_width=16,
         reason='Full-size r=4 would exceed the safety bound at 3.5x; not silently attempted.',
         timing='Setup, fitting, DP and backtracking; excludes final 80-digit verification.',
         platform=platform.platform(),cpu=platform.processor(),code_hash=code_record()['code_hash'],
         threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')})
    path=output/'protocol.json'
    if path.exists() and read(path)!=protocol:
        raise ValueError('Diagnostic code/hardware/thread protocol changed; do not reuse cached timings.')
    if any(v!='1' for v in protocol['threads'].values()):
        raise ValueError('Set OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1 before starting Python.')
    write(path,protocol)
    references={}
    for fs,ft in CASES:
        for base in (10000,1000000):
            references[fs,ft,base]=cached(output/'exact'/f'{fs}_{ft}_{base}.json',
                lambda:solve_local(fs,ft,base,8,.001,fs+1))
    solve_local(3,4,10000,8,.001,1)  # warm up outside reported times
    jobs=list(itertools.product(range(3),CASES,(10000,1000000),RADII))
    np.random.default_rng(2026).shuffle(jobs)
    rows=[]
    for repeat,(fs,ft),base,r in jobs:
        result=cached(output/'small'/f'{fs}_{ft}_{base}_r{r}_repeat{repeat}.json',
                      lambda:solve_local(fs,ft,base,8,.001,r))
        exact=references[fs,ft,base]['audited_objective']
        value=result['audited_objective']
        rows.append(dict(repeat=repeat,Fs=fs,Ft=ft,base=base,radius=r,
                         recovered=abs(value-exact)<=1e-9*max(abs(exact),1e-30),
                         exact_objective=exact,objective=value,raw_residual=result['raw_residual'],
                         search_seconds=result['search_seconds'],transitions=result['transitions']))
    write(output/'radius_small.json',rows)
    full=[]
    for base,r in itertools.product((10000,1000000),(.75,1,1.5,2)):
        width=max(sum(abs(j*32-i*112)<=r*112+1e-10 for j in range(112)) for i in range(32))
        if width>16:
            raise ValueError('Unsafe full-size band')
        for repeat in range(3):
            def solve():
                try:
                    return solve_local(32,112,base,8,.001,r)
                except ValueError as e:
                    if 'Infeasible' not in str(e):
                        raise
                    return dict(status='infeasible',reason=str(e))
            result=cached(output/'full'/f'32_112_{base}_r{r}_repeat{repeat}.json',solve)
            full.append(dict(base=base,radius=r,repeat=repeat,max_band_width=width,**result))
    write(output/'radius_full.json',full)
    for base in (10000,1000000):
        def window():
            return [dict(L=length,alpha=alpha,group=[1,2,3],
                         **fit_group(32,112,base,length,1,[1,2,3],alpha))
                    for length in WINDOWS for alpha in (0,.001)]
        cached(output/f'short_window_{base}.json',window)
        def locality():
            rows=[]
            for group in locality_groups():
                size=len(group)
                distance=sum(abs(j*32-112) for j in group)/(112*size)
                for alpha in (0,.001):
                    rows.append(dict(size=size,group=group,alpha=alpha,mean_distance=distance,
                        contiguous=max(group)-min(group)+1==size,
                        **fit_group(32,112,base,8,1,group,alpha)))
            return rows
        cached(output/f'locality_{base}.json',locality)
    files={str(p.relative_to(output)):sha256(p) for p in output.rglob('*.json') if p.name!='complete.json'}
    write(output/'complete.json',dict(status='complete',small_instances=22,files=files,
         comment='Finite tests; no unrestricted optimality claim for 32->112.'))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    run(args.output)


if __name__=='__main__':
    main()
