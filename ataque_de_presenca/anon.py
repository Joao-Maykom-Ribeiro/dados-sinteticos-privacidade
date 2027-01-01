"""Tres ataques do Anonymeter em algumas copias. uso: python anon.py adult.csv pasta saida.json rodadas"""
from base import *
import logging; logging.disable(logging.WARNING)
from anonymeter.evaluators import InferenceEvaluator, LinkabilityEvaluator, SinglingOutEvaluator
csv,pasta,saida,n=sys.argv[1:5]
X=carregar(csv);P=separar(X)
def tab(M,i0=0):
    d=pd.DataFrame(M,columns=[c.replace(".","_") for c in COLS],index=np.arange(i0,i0+len(M)))
    for c in COLS:
        if c not in ORD: c=c.replace(".","_"); d[c]="v"+d[c].astype(str)
    return d
NC=[c.replace(".","_") for c in COLS]
L=[]
def guarda(e,r,atq,g,ev):
    q=ev.results(); L.append(dict(eps=e,r=r,ataque=atq,grupo=g,n=q.n_attacks_ori,nc=q.n_attacks_control,ok=int(q.n_success),okc=int(q.n_control),base=int(q.n_baseline),nb=q.n_attacks_baseline))
for e in ("0.5","1","5","100","copia"):
    for r in range(int(n)):
        f=f"{pasta}/r{r:03d}_e{e}.npz"
        if not os.path.exists(f): continue
        q=np.load(f); syn=tab(q["S"].astype(int)); y=q["dentro"]
        for g,m in (("raro",P["raro"]),("comum",~P["raro"])):
            ori=tab(X[P["alvos"][y&m]]); ctl=tab(X[P["alvos"][~y&m]],10**6)
            for sec in ("occupation","marital_status","income"):
                guarda(e,r,"adivinhar "+sec,g,InferenceEvaluator(ori=ori,syn=syn,control=ctl,aux_cols=[c for c in NC if c!=sec],secret=sec,n_attacks=10**6).evaluate(n_jobs=1))
            aux=(["age","sex","race","native_country","marital_status","relationship"],["workclass","education_num","occupation","capital_gain","capital_loss","hours_per_week","income"])
            k=min(len(ori),len(ctl))
            guarda(e,r,"ligar",g,LinkabilityEvaluator(ori=ori,syn=syn,control=ctl,aux_cols=aux,n_attacks=k,n_neighbors=1).evaluate(n_jobs=1))
        np.random.seed(r)
        ori=tab(X[np.r_[P["fundo"],P["alvos"][y]]])
        try: guarda(e,r,"isolar","todos",SinglingOutEvaluator(ori=ori,syn=syn,control=tab(X[P["ref"]],10**6),n_attacks=500,n_cols=4).evaluate("multivariate"))
        except Exception as x: print("isolar",e,r,type(x).__name__,x)
    print(e,flush=True)
d=pd.DataFrame(L); d.to_json(saida,orient="records")
t=d.groupby(["ataque","grupo","eps"],sort=False)[["n","nc","ok","okc","base","nb"]].sum()
t["acerto_dentro"]=t.ok/t.n; t["acerto_fora"]=t.okc/t.nc; t["diferenca"]=t.acerto_dentro-t.acerto_fora
print(t[["n","acerto_dentro","acerto_fora","diferenca"]].round(3).to_string())
