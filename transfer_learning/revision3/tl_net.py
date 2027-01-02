"""Informed transfer, volume only. Pretrain one multiscale network per reservoir; fine-tune on every target from a mother chosen by graph, correlation or chance; compare with scratch.
All reservoirs are trained at once with stacked parameters (independent models, optimiser states and batches)."""
import sys,time,pandas as pd; from probe import *; from torch.func import functional_call,vmap,grad,stack_module_state
SCALES={"ms":((1,24),(2,24),(4,18),(8,15),(24,7)),"x24":((1,24),)*5,"x168":((1,168),)*5}
class MS(nn.Module):
    def __init__(s,sc,d=48):
        super().__init__(); s.sc=sc; N=len(sc); s.lin=nn.Linear(49,5); nn.init.zeros_(s.lin.weight); nn.init.zeros_(s.lin.bias); s.p=nn.ModuleList(nn.Linear(k,d) for _,k in sc); s.f=nn.ModuleList(nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Linear(d,d)) for _ in sc); s.sel=nn.Linear(N*d,N); s.h=nn.ModuleList(nn.Sequential(nn.LayerNorm(d),nn.Linear(d,5)) for _ in sc); [(nn.init.zeros_(h[1].weight),nn.init.zeros_(h[1].bias)) for h in s.h]; nn.init.zeros_(s.sel.weight); nn.init.zeros_(s.sel.bias)
    def forward(s,x,z,keep): # x b,168 increments; z b,49 centred levels; keep b,N scale mask
        e=[]
        for (r,k),p,f in zip(s.sc,s.p,s.f): u=p(x[:,-r*k:].reshape(x.shape[0],k,r).mean(2)*r**.5); e.append(u+f(u))
        e=torch.stack(e,1); w=len(s.sc)*torch.softmax(s.sel((e*keep[...,None]).flatten(1)),1)*keep; return s.lin(z)+sum(w[:,j:j+1]*h(e[:,j]) for j,h in enumerate(s.h))
class Bank:
    def __init__(b,o): b.o=o; b.L=o["level"]; b.X=o["X"][...,0]; b.sd=o["sd"].float(); b.Y=o["Y"]; b.W=torch.arange(-167,1,device=D); b.V=torch.arange(-49,0,device=D)
    def get(b,i,t,c): # c: per-row factor from the stored scale to the scale of the permitted data
        x=b.X[(t[...,None]+b.W).clamp(min=0),i[...,None]]*c[...,None]; z=((b.L[t[...,None]+b.V,i[...,None]]-b.L[t,i][...,None])/b.sd[i][...,None]).float().clamp(-30,30)*c[...,None]; return x,z,b.Y[i,t].float()*c[...,None]
def table(rows): # list of 1-D index tensors -> padded, lengths
    n=torch.tensor([len(r) for r in rows],device=D); T=torch.zeros(len(rows),int(n.max()),dtype=torch.long,device=D)
    for k,r in enumerate(rows): T[k,:len(r)]=r
    return T,n
def fit(B,M0,P,site,tr,va,c,steps,lr,seed,bs=128,wd=.05,every=25,sdrop=.2):
    """P: stacked parameters (K,...). Returns the parameters with the lowest validation error, including step 0."""
    P={k:v.detach().clone() for k,v in P.items()}; K=len(site); T,n=table(tr); V,nv=table([v[:: max(1,len(v)//400)] for v in va]); g=torch.Generator(device=D).manual_seed(seed); N=len(M0.sc); iV=site[:,None].expand_as(V); xv,zv,yv=B.get(iV,V,c[:,None].expand_as(V).float()); mv=(torch.arange(V.shape[1],device=D)[None]<nv[:,None]).float(); one=torch.ones(K,V.shape[1],N,device=D)
    f=lambda p,x,z,k:functional_call(M0,p,(x,z,k)); pv=torch.stack([(B.get(site[j:j+1].expand(len(tr[j][::7])),tr[j][::7],c[j:j+1].expand(len(tr[j][::7])).float())[2]**2).mean() for j in range(K)]).clamp(min=1e-6)
    def loss(p,x,z,y,k,w): r=((f(p,x,z,k)-y)**2).mean(1)/w; return torch.where(r<25,r,10*r.clamp(min=1e-9).sqrt()-25).mean()
    G=vmap(grad(loss)); ev=lambda p:((((vmap(f)(p,xv,zv,one)-yv)**2).mean(2)*mv).sum(1)/mv.sum(1))
    m1={k:torch.zeros_like(v) for k,v in P.items()}; m2={k:torch.zeros_like(v) for k,v in P.items()}; av={k:v.clone() for k,v in P.items()}; best=ev(P); bp={k:v.clone() for k,v in P.items()}; bs_=torch.zeros(K,device=D); sh=lambda a,v:a.view(-1,*[1]*(v.ndim-1))
    for st in range(1,steps+1):
        j=(torch.rand(K,bs,device=D,generator=g)*n[:,None]).long(); t=T.gather(1,j); i=site[:,None].expand_as(t); x,z,y=B.get(i,t,c[:,None].expand_as(t).float()); k=(torch.rand(K,bs,N,device=D,generator=g)>sdrop).float()/(1-sdrop)
        gr=G(P,x,z,y,k,pv); nr=torch.sqrt(sum(v.flatten(1).pow(2).sum(1) for v in gr.values())); s=(1/nr.clamp(min=1e-9)).clamp(max=1); l=lr*min(1,st/(.1*steps))*(.5*(1+np.cos(np.pi*max(0,st/steps-.1)/.9))); a=min(.99,(1+st)/(10+st))
        for q,v in P.items(): u=gr[q]*sh(s,v); m1[q].lerp_(u,.1); m2[q].lerp_(u*u,.001); v.mul_(1-l*wd).sub_(l*(m1[q]/(1-.9**st))/((m2[q]/(1-.999**st)).sqrt()+1e-8)); av[q].lerp_(v,1-a)
        if st%every==0 or st==steps:
            e=ev(av); b=e<best; best=torch.where(b,e,best); bs_=torch.where(b,torch.full_like(bs_,st),bs_); [bp[q].copy_(torch.where(sh(b,v),v,bp[q])) for q,v in av.items()]
    return bp,best,bs_
@torch.no_grad()
def score(B,M0,P,site,te,c):
    out=[]
    for k in range(len(site)):
        t=te[k]; i=site[k].expand(len(t)); x,z,y=B.get(i,t,c[k].expand(len(t)).float()); out.append((((functional_call(M0,{q:v[k] for q,v in P.items()},(x,z,torch.ones(len(t),len(M0.sc),device=D)))-y)/c[k].float())**2).mean())
    return torch.stack(out)
def ridge(B,site,tr,va,te,c):
    R=[]
    for k in range(len(site)):
        g=lambda t:[a.double() for a in B.get(site[k].expand(len(t)),t,c[k].expand(len(t)).float())[1:]]; (F,y),(V,yv),(T_,yt)=g(tr[k]),g(va[k]),g(te[k]); G=F.T@F; s=G.diagonal().mean(); W=[torch.linalg.solve(G+l*s*torch.eye(49,device=D,dtype=torch.float64),F.T@y) for l in (1e-4,1e-3,1e-2,1e-1,1.,10.)]; w=min(W,key=lambda w:float(((V@w-yv)**2).mean())); R.append((((T_@w-yt)/c[k])**2).mean())
    return torch.stack(R)
@torch.no_grad()
def adapt(B,M0,P,site,tr,va,te,c):
    """Closed-form adaptation: mother forecast + ridge correction on the target's centred levels, shrunk to zero (pure mother). Validation picks the penalty and whether the mother is used at all is NOT decided here."""
    R=[]; LAM=(1e-4,1e-3,1e-2,1e-1,1.,10.,100.,1e4); I=torch.eye(49,device=D,dtype=torch.float64)
    for k in range(len(site)):
        p={q:v[k] for q,v in P.items()}
        def g(t): x,z,y=B.get(site[k].expand(len(t)),t,c[k].expand(len(t)).float()); return z.double(),y.double()-functional_call(M0,p,(x,z,torch.ones(len(t),len(M0.sc),device=D))).double()
        (F,y),(V,yv),(T_,yt)=g(tr[k]),g(va[k]),g(te[k]); G=F.T@F; s=G.diagonal().mean()+1e-9; W=[torch.linalg.solve(G+l*s*I,F.T@y) for l in LAM]; w=min(W,key=lambda w:float(((V@w-yv)**2).mean())); R.append((((T_@w-yt)/c[k])**2).mean())
    return torch.stack(R)
if __name__=="__main__":
    q,kind,seed=sys.argv[1],sys.argv[2],int(sys.argv[3]); PS,FS=int(sys.argv[4]),int(sys.argv[5]); t0=time.time(); o=load(q); B=Bank(o); ns,n,nf=o["ns"],o["n"],o["nf"]; ks=torch.where(o["keep"])[0]; K=len(ks); nm=[o["names"][int(j)] for j in ks]; pos={s:i for i,s in enumerate(nm)}; rows=lambda j,a,b:torch.where(o["ok"][j,a:b])[0]+a; M0=MS(SCALES[kind]).to(D); one=torch.ones(K,device=D)
    def init(sd): r=[]; [(torch.manual_seed(sd),r.append(MS(SCALES[kind]).to(D))) for _ in range(K)]; return {k:v.detach() for k,v in stack_module_state(r)[0].items()}
    P0=init(seed); src,sv,_=fit(B,M0,P0,ks,[rows(j,168,nf-5) for j in ks],[rows(j,nf-1,ns-5) for j in ks],one,PS,2e-3,seed); print(q,kind,seed,"mothers trained",round(time.time()-t0,1),"s",flush=True)
    # source rules, all from the ten fit months: hub = largest out-strength; parent = strongest confirmed edge; zero-lag Pearson correlation of levels (original paper); chance
    e=pd.read_csv(C3/f"edges_{q}.csv"); e=e[e.keep&e.source.isin(pos)&e.target.isin(pos)]; out=e.groupby("source").weight.sum().sort_values(ascending=False); hubs=[pos[s] for s in out.index]; lv=pd.DataFrame(torch.where(o["ok"][:,:nf].T,o["level"][:nf].double(),torch.nan).cpu().numpy()[:,ks.cpu().numpy()]); C=lv.corr(min_periods=1000).abs().fillna(0).to_numpy().copy(); np.fill_diagonal(C,-1); rng=np.random.default_rng(seed)
    S=dict(hub=[next(h for h in hubs if h!=j) for j in range(K)],corr=list(C.argmax(0))); par=[next((pos[s] for s in e[e.target==nm[j]].sort_values("weight",ascending=False).source),-1) for j in range(K)]; S["parent"]=[p if p>=0 else S["hub"][j] for j,p in enumerate(par)]; [S.update({f"rand{r}":[int(rng.choice(np.delete(np.arange(K),j))) for j in range(K)]}) for r in range(3)]
    te=[rows(j,ns-1,n-5) for j in ks]; R=[]
    for H_ in (336,720,2160,7000):
        tr=[rows(j,max(168,ns-H_),ns-H_//4-5) for j in ks]; va=[rows(j,ns-H_//4,ns-5) for j in ks]; good=[k for k in range(K) if len(tr[k])>=60 and len(va[k])>=40 and float(B.X[tr[k],ks[k]].std())>.05 and float(B.X[va[k],ks[k]].std())>0]; gi=torch.tensor(good,device=D); inc=B.X[max(0,ns-H_):ns,ks[gi]]; c=(1/inc.std(0).clamp(min=.05)).clamp(.2,20); pick=lambda l:[l[k] for k in good]; site=ks[gi]; a=(site,pick(tr),pick(va))
        d=dict(ridge=ridge(B,*a,pick(te),c)); best={}
        bp,bv,_=fit(B,M0,{k:v[gi] for k,v in P0.items()},*a,c,PS,2e-3,seed+1); d["scratch"]=score(B,M0,bp,site,pick(te),c)
        for r,s in S.items(): d["cf_"+r]=adapt(B,M0,{k:v[torch.tensor([s[k2] for k2 in good],device=D)] for k,v in src.items()},*a,pick(te),c); bp,bv,stp=fit(B,M0,{k:v[torch.tensor([s[k2] for k2 in good],device=D)] for k,v in src.items()},*a,c,FS,5e-4,seed+1); d[r]=score(B,M0,bp,site,pick(te),c)
        R.append(pd.DataFrame({k:v.double().cpu().numpy() for k,v in d.items()}).assign(q=q,H=H_,site=pick(nm),linked=[par[k]>=0 for k in good],seed=seed,kind=kind)); print(q,H_,"targets",len(good),"excluded",K-len(good),round(time.time()-t0,1),"s",flush=True)
    pd.concat(R).to_csv(f"log/tlnet_{q}_{kind}_{seed}.csv",index=False)
