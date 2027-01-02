"""Frozen test run. argv: quarter, ms|x168, seed, output directory. Same functions, settings and random streams as tl_size.py; only the list of arms differs."""
from tl_size import *
FIX=dict(ms=(1,8,20),x168=(20,)); INF=dict(ms=(("both",1),("both",8),("both",20),("corr",20),("graph",20)),x168=(("both",20),))
if __name__=="__main__":
    q,kind,seed,out=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]; PS=1500; t0=time.time(); o=load(q); B=Bank(o); ns,n,nf,NN=o["ns"],o["n"],o["nf"],o["N"]; ks=torch.where(o["keep"])[0]; K=len(ks); nm=[o["names"][int(j)] for j in ks]; pos={s:i for i,s in enumerate(nm)}; rows=lambda j,a,b:torch.where(o["ok"][j,a:b])[0]+a; M0=MS(SCALES[kind]).to(D)
    r_=[]; [(torch.manual_seed(seed),r_.append(MS(SCALES[kind]).to(D))) for _ in range(K)]; P0={a:v.detach() for a,v in stack_module_state(r_)[0].items()}; code=[int(j)*NN+rows(j,168,nf-5) for j in ks]; cv=[int(j)*NN+rows(j,nf-1,ns-5)[::5] for j in ks]; e=pd.read_csv(C3/f"edges_{q}.csv"); c_=e[e.source.isin(pos)&e.target.isin(pos)&e.keep]; rng=np.random.default_rng(seed); te=[rows(j,ns-1,n-5) for j in ks]
    uniq=lambda l,j,k:list(dict.fromkeys(x for x in l if x!=j))[:k]; sub=lambda l,x:torch.cat([l[i][::max(1,len(x)//8)] for i in x]); pre=lambda s:fitp(B,M0,P0,[sub(code,x) for x in s],[sub(cv,x) for x in s],PS,2e-3,seed)[0]
    perm=[rng.permutation(np.delete(np.arange(K),j)).tolist() for j in range(K)]; fixed={f"rand{k}":pre([p[:k] for p in perm]) for k in FIX[kind]}; fixed["all"]=pre(perm); R=[]; log=[]
    for H_ in (336,720,2160,7000):
        gr,co,ed=discover(o,ks,H_,nm,c_,pos); S=dict(both=[[x for p in zip(gr[j]+[j]*K,co[j]) for x in p] for j in range(K)],corr=co,graph=gr); SP=dict(fixed); SP.update({f"{r}{k}":pre([uniq(S[r][j],j,k) for j in range(K)]) for r,k in INF[kind]})
        tr=[rows(j,max(168,ns-H_),ns-H_//4-5) for j in ks]; va=[rows(j,ns-H_//4,ns-5) for j in ks]; good=[k for k in range(K) if len(tr[k])>=60 and len(va[k])>=40 and float(B.X[tr[k],ks[k]].std())>.05 and float(B.X[va[k],ks[k]].std())>0]; gi=torch.tensor(good,device=D); c=(1/B.X[max(0,ns-H_):ns,ks[gi]].std(0).clamp(min=.05)).clamp(.2,20); pick=lambda l:[l[k] for k in good]; site=ks[gi]; a=(site,pick(tr),pick(va))
        d=dict(ridge=ridge(B,*a,pick(te),c)); d["scratch"]=score(B,M0,fit(B,M0,{k:v[gi] for k,v in P0.items()},*a,c,PS,2e-3,seed+1)[0],site,pick(te),c)
        for r,P in SP.items(): d["cf_"+r]=adapt(B,M0,{k:v[gi] for k,v in P.items()},*a,pick(te),c)
        R.append(pd.DataFrame({k:v.double().cpu().numpy() for k,v in d.items()}).assign(q=q,H=H_,site=pick(nm),seed=seed,kind=kind,linked=[k in set(ed.j) for k in good])); print(q,kind,seed,H_,"reservoirs",K,"targets",len(good),"linked in budget",ed.j.nunique(),round(time.time()-t0,1),"s",flush=True)
    pd.concat(R).to_csv(f"{out}/net_{q}_{kind}_{seed}.csv",index=False)
