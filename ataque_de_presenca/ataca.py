"""Mede utilidade e ataca as copias. uso: python ataca.py adult.csv pasta saida.json [niveis]"""
from base import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
csv,pasta,saida=sys.argv[1:4]
QUERO=sys.argv[4].split(',') if len(sys.argv)>4 else ['0.5','1','5','100','copia']
X=carregar(csv);P=separar(X);A=X[P["alvos"]];T=X[P["teste"]];REF=X[P["ref"]];RARO=P["raro"]
FULL=X[np.r_[P["fundo"],P["alvos"]]]
arq={}
for f in sorted(os.listdir(pasta)):
    if f.endswith(".npz") and "tmp" not in f:
        r,e=f[1:4],f[6:-4]; arq.setdefault(e,{})[int(r)]=f"{pasta}/{f}"
eps=[e for e in QUERO if e in arq]
rodadas=sorted(set.intersection(*[set(arq[e]) for e in eps])); K=len(rodadas); print(K,"rodadas completas")
rng=np.random.default_rng(1)
cod=lambda M:M@np.r_[1,np.cumprod(CARD[:-1])].astype(np.int64)   # um numero unico por linha
def identicas(S,A):
    u,n=np.unique(cod(S),return_counts=True); d=dict(zip(u.tolist(),n.tolist())); return np.array([d.get(k,0) for k in cod(A).tolist()],float)
def simples(s,y):
    """LiRA: para cada alvo, compara a nota com as notas das OUTRAS rodadas em que ele entrou e nao entrou."""
    out=np.empty_like(s)
    for r in range(K):
        m=np.arange(K)!=r; yi=y[m]; si=s[m]
        n1=np.maximum(yi.sum(0),1); n0=np.maximum((~yi).sum(0),1); a=(si*yi).sum(0)/n1; b=(si*~yi).sum(0)/n0
        v=(((si-np.where(yi,a,b))**2).sum(0))/(K-3)+1e-9
        out[r]=((s[r]-b)**2-(s[r]-a)**2)/(2*v)
    return out
def aprendido(C,E,y,dobras=8):
    """Ataque aprendido: descobre em outras rodadas quais pares de colunas entregam mais; um por grupo."""
    out=np.empty(y.shape); fd=np.arange(K)%dobras
    for d in range(dobras):
        tr,te=fd!=d,fd==d; yt=y[tr]
        mu=((C[tr]*~yt[...,None]).sum(0)+E)/((~yt).sum(0)[:,None]+1)
        F=(C-mu)/np.sqrt(mu+1)
        for g in (RARO,~RARO):
            Z=F[tr][:,g].reshape(-1,C.shape[2]); sd=Z.std(0)+1e-9
            m=LogisticRegression(C=.01,max_iter=300).fit(Z/sd,yt[:,g].ravel())
            q=m.decision_function(F[te][:,g].reshape(-1,C.shape[2])/sd).reshape(te.sum(),-1)
            i=np.ix_(te,g); out[i]=q
    return out
def resumo(z,y,g,B=300):
    """AUC juntando rodadas e alvos; intervalo sorteando de novo rodadas E alvos."""
    zz,yy=z[:,g],y[:,g]; f=lambda a,b:roc_auc_score(b.ravel(),a.ravel()); h=[]
    for _ in range(B):
        i=rng.integers(0,K,K); j=rng.integers(0,g.sum(),g.sum()); h.append(f(zz[np.ix_(i,j)],yy[np.ix_(i,j)]))
    lim=np.quantile(zz[~yy],.99)
    return dict(auc=f(zz,yy),ic=np.percentile(h,[2.5,97.5]).tolist(),tpr1=float((zz[yy]>lim).mean()),boot=h)
R={"K":K,"auc_real":utilidade(FULL,T),"dist_raro":float(P["dist"][RARO].mean()),"dist_comum":float(P["dist"][~RARO].mean()),"eps":{}}
for e in eps:
    S=[];Y=[]
    for r in rodadas:
        q=np.load(arq[e][r]); S.append(q["S"].astype(np.int64)); Y.append(q["dentro"])
    Y=np.array(Y); C=np.array([contagens(s,A) for s in S]); E=contagens(REF,A)
    nt=np.array([((C[k]-E*len(S[k])/len(REF))/(E*len(S[k])/len(REF)+1)).sum(1) for k in range(K)])
    o={"utilidade":[utilidade(s,T) for s in S[:20]],"tvd":[tvd2(s,FULL) for s in S[:20]]}
    # pessoas-alvo que aparecem identicas na copia; entra tambem como pista do ataque aprendido
    I=np.array([identicas(s,A) for s in S]); ig=I>0
    C=np.concatenate([C,I[...,None]],2); E=np.c_[E,identicas(REF,A)]
    o["igual_dentro"]={g:float(ig[:,m][Y[:,m]].mean()) for g,m in (("raro",RARO),("comum",~RARO))}
    o["igual_fora"]={g:float(ig[:,m][~Y[:,m]].mean()) for g,m in (("raro",RARO),("comum",~RARO))}
    for nome,z in (("simples",simples(nt,Y)),("aprendido",aprendido(C,E*len(FULL)/len(REF)*.95,Y))):
        if nome=="aprendido": np.savez_compressed(f"{pasta}/../notas_{e}.npz",z=z,Y=Y)
        a=resumo(z,Y,RARO); b=resumo(z,Y,~RARO); dif=np.array(a.pop("boot"))-np.array(b.pop("boot"))
        o[nome]=dict(raro=a,comum=b,dif=a["auc"]-b["auc"],dif_ic=np.percentile(dif,[2.5,97.5]).tolist())
        print(e,nome,"raro %.3f [%.3f %.3f] tpr1 %.3f | comum %.3f [%.3f %.3f] tpr1 %.3f | dif %.3f [%.3f %.3f]"%(a["auc"],*a["ic"],a["tpr1"],b["auc"],*b["ic"],b["tpr1"],o[nome]["dif"],*o[nome]["dif_ic"]),flush=True)
    print(e,"utilidade %.3f dp %.3f tvd %.3f"%(np.mean(o["utilidade"]),np.std(o["utilidade"],ddof=1),np.mean(o["tvd"])),o["igual_dentro"],o["igual_fora"],flush=True)
    R["eps"][e]=o
json.dump(R,open(saida,"w"),indent=1)
