"""All-pairs incremental forecast value. Training hours only for selection (fit 0:3500, check 3500:5832)."""
import numpy as np, pandas as pd, torch
from pathlib import Path
HERE=Path(__file__).resolve().parent
torch.set_default_dtype(torch.float64)
L,H,K=50,5,24
TR=5832; DISC=3500
D="cuda"

def guard(v, tau, hold=3):
    """Causal plausibility guard: a jump beyond tau is held at the last accepted level until it persists `hold` hours."""
    out=v.copy(); last=np.nan; run=0
    for t,x in enumerate(v):
        if not np.isfinite(x): continue
        if np.isfinite(last) and abs(x-last)>tau:
            run+=1
            if run<hold: out[t]=last; continue
        last=x; run=0
    return out

def prepare(d, train=TR):
    v=d["panel"]["vol"]; q=d["panel"]["outflow"].reindex(columns=v.columns); a=d["panel"]["inflow"].reindex(columns=v.columns)
    f=v.iloc[:DISC]
    names=list(v.columns[(f.count()>=.95*DISC)&(f.diff().std()>1e-6)])
    raw=v[names].to_numpy(); clean=np.empty_like(raw); tau=[]
    for j in range(len(names)):
        inc=np.abs(np.diff(raw[:train,j])); inc=inc[np.isfinite(inc)]
        t=max(1.0,5*np.quantile(inc,.999)); tau.append(t); clean[:,j]=guard(raw[:,j],t)
    return names,raw,clean,q[names].to_numpy(),a[names].to_numpy(),np.array(tau)

def lagged(x,k):  # rows: issuance time t; columns t, t-1, ..., t-k+1
    w=np.full((len(x),k),np.nan); 
    for i in range(k): w[i:,i]=x[:len(x)-i]
    return w

def blocks(raw,clean,q,a,train=TR):
    n,m=raw.shape
    sd=np.nanstd(np.diff(clean[:train],axis=0),axis=0)+1e-12
    own=np.stack([lagged(clean[:,j],L) for j in range(m)])            # m,n,L
    ok=np.isfinite(own).all(2)
    Z=(own-own[:,:,:1])[:,:,1:]/sd[:,None,None]
    Y=np.stack([np.stack([np.r_[raw[h:,j],np.full(h,np.nan)] for h in range(1,H+1)],1) for j in range(m)])
    ok&=np.isfinite(Y).all(2)
    dY=(Y-own[:,:,:1])/sd[:,None,None]
    inc=np.vstack([np.full((1,m),np.nan),np.diff(clean,axis=0)])/sd
    def flow(x):
        s=np.nanstd(x[:train],axis=0)+1e-9; mu=np.nanmean(x[:train],axis=0)
        return (np.clip(np.nan_to_num((x-mu)/s),-8,8))
    S_v=np.stack([lagged(np.clip(np.nan_to_num(inc),-10,10)[:,j],K) for j in range(m)])
    S_q=np.stack([lagged(flow(q)[:,j],K) for j in range(m)]); S_a=np.stack([lagged(flow(a)[:,j],K) for j in range(m)])
    return dict(Z=Z,dY=dY,ok=ok,Sv=np.nan_to_num(S_v),Sq=np.nan_to_num(S_q),Sa=np.nan_to_num(S_a),sd=sd)

def fit(X,Y,lam):
    G=X.transpose(-1,-2)@X; s=G.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True)[...,None]
    I=torch.eye(X.shape[-1],device=X.device)
    return torch.linalg.solve(G+lam*len(X if X.ndim==2 else X[0])*I,X.transpose(-1,-2)@Y)

if __name__=="__main__":
    d=pd.read_pickle(HERE/"dev_panel.pkl"); names,raw,clean,q,a,tau=prepare(d)
    b=blocks(raw,clean,q,a); m=len(names); n=raw.shape[0]
    print(m,"sites; guard changed",int((np.nan_to_num(raw)!=np.nan_to_num(clean)).sum()))
    t=lambda x: torch.tensor(x,device=D)
    hours=np.arange(n)
    per=dict(val=(5832,7296),dev=(7296,8760),h1=(8760,n))
    rows=[]; pair=np.full((2,m,m),np.nan); pt=np.full((2,m,m),np.nan)
    Sv,Sq,Sa=t(b["Sv"]),t(b["Sq"]),t(b["Sa"])
    for j in range(m):
        ok=b["ok"][j]; Z=t(np.nan_to_num(b["Z"][j])); Y=t(np.nan_to_num(b["dY"][j]))
        i1=t(np.where(ok&(hours>=L)&(hours<DISC-H))[0]); i2=t(np.where(ok&(hours>=DISC)&(hours<TR-H))[0])
        if len(i1)<1000 or len(i2)<500: continue
        for lam in (1e-3,):
            base=Z; w=fit(base[i1],Y[i1],lam); e0=((Y[i2]-base[i2]@w)**2).mean(1)
            own=torch.cat([Z,Sq[j],Sa[j]],1); wo=fit(own[i1],Y[i1],lam); eo=((Y[i2]-own[i2]@wo)**2).mean(1)
        for c,(B,e) in enumerate([(base,e0),(own,eo)]):
            for s in torch.arange(m,device=D).split(50):
                X=torch.cat([B[i1].expand(len(s),-1,-1),Sv[s][:,i1],Sq[s][:,i1]],2)
                W=fit(X,Y[i1].expand(len(s),-1,-1),1e-2)
                X2=torch.cat([B[i2].expand(len(s),-1,-1),Sv[s][:,i2],Sq[s][:,i2]],2)
                dlt=e-((Y[i2]-X2@W)**2).mean(2)          # positive = source helps
                pair[c,s.cpu(),j]=(dlt.mean(1)/e.mean()).cpu()
                # HAC t over daily block means
                k=len(i2)//24; bm=dlt[:,:k*24].reshape(len(s),k,24).mean(2); pt[c,s.cpu(),j]=(bm.mean(1)/(bm.std(1)/k**.5)).cpu()
            pair[c,j,j]=pt[c,j,j]=np.nan
        r=dict(site=names[j],conf_own=1-float(eo.mean()/e0.mean()),p0=float((Y[i2]**2).mean()/e0.mean()))
        rows.append(r)
    np.savez(HERE/"links.npz",pair=pair,t=pt,names=names)
    f=pd.DataFrame(rows).set_index("site"); print(f.describe().round(3).to_string())
    for c,l in enumerate(["vol-only base","own hydraulics base"]):
        p=pair[c]; best=np.nanmax(np.where(np.isnan(p),-9,p),0)
        print(l,"median best gain",np.median(best).round(4),"targets w/ gain>2%",(best>.02).sum(),">5%",(best>.05).sum(),"links t>3.5:",int((pt[c]>3.5).sum()))
    from evaluate import TARGETS
    meta=d["meta"]
    for s in TARGETS+["PNUHSF"]:
        j=names.index(s)
        for c in (0,1):
            o=np.argsort(-np.nan_to_num(pair[c,:,j],nan=-9))[:5]
            print(s,meta.nom_reservatorio[s],c,f.loc[s].round(3).to_dict() if c==0 else "",[(meta.nom_reservatorio[names[i]],meta.nom_bacia[names[i]],round(pair[c,i,j],3),round(pt[c,i,j],1)) for i in o])
