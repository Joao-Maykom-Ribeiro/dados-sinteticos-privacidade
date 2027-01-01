"""AIM do smartnoise-synth, com um ajuste de velocidade.
O ajuste so mexe em contas feitas DEPOIS do ruido (menos passos por ajuste, partindo do modelo anterior) e no tamanho maximo do modelo. Isso nao gasta privacidade."""
from base import *
def projeta(modelo,attrs):
    """Mesma conta do model.project da biblioteca (eliminacao de variaveis), em NumPy, sem recompilar a cada formato."""
    from mbi import Factor
    dom=modelo.domain; ix={a:i for i,a in enumerate(dom.attrs)}; K=dom.shape; fs=[]
    for c in modelo.potentials.cliques:
        f=modelo.potentials[c]; v=np.asarray(f.values,dtype=np.float64); fs.append((tuple(ix[a] for a in f.domain.attrs),np.exp(v-v.max())))
    quer=tuple(ix[a] for a in attrs); fs+=[((i,),np.ones(K[i])) for i in quer]
    def junta(gr,sai):
        todos=sorted(set().union(*[set(c) for c,_ in gr])); r=1.
        for c,v in gr:
            o=np.argsort(c); r=r*v.transpose(o).reshape([K[i] if i in c else 1 for i in todos])
        if sai is not None:
            r=r.sum(todos.index(sai)); todos.remove(sai)
        return tuple(todos),r/r.max()
    falta=set(range(len(K)))-set(quer)
    while falta:   # elimina sempre a coluna que cria a menor tabela intermediaria
        def custo(i): return np.prod([float(K[j]) for j in set().union(*[set(c) for c,_ in fs if i in c]) or {i}])
        i=min(falta,key=custo); gr=[f for f in fs if i in f[0]]; falta.discard(i)
        if gr: fs=[f for f in fs if i not in f[0]]+[junta(gr,i)]
    c,r=junta(fs,None); r=r.transpose([c.index(i) for i in quer]); t=r.sum()
    if not (np.isfinite(t) and t>0): raise FloatingPointError
    return Factor(dom.project(attrs),r*(float(modelo.total)/t))
def aim(X,eps,delta=1e-6,tam=4,passos=200,rodadas=40,final=3000,quente=True,info=None,confere=False):
    import jax, contextlib, io, types, sorteio; sorteio.corrigir()   # conserta o sorteio das linhas (ver sorteio.py)
    import snsynth.aim.aim as A
    from snsynth.utils import cdp_rho; from mbi import Dataset,Domain,estimation as est0
    ult={}; n=[0,0,0]
    def md(dom,med,iters=1000,marginal_oracle=None,potentials=None):
        cl=list(dict.fromkeys(m.clique for m in med))
        if quente and "p" in ult: potentials=ult["p"].expand(list(dict.fromkeys(list(ult["p"].cliques)+cl)))
        n[0]+=1; m=est0.mirror_descent(dom,med,iters=final if len(med)==ult.get('n') else passos,marginal_oracle=marginal_oracle,potentials=potentials)
        bom=lambda m: all(np.isfinite(np.asarray(m.marginals[c].values)).all() for c in m.marginals.cliques)
        if not bom(m):   # o ajuste divergiu: recomeca do zero, com as mesmas medidas ruidosas
            n[2]+=1; m=est0.mirror_descent(dom,med,iters=1000,marginal_oracle=marginal_oracle)
            if not bom(m): raise FloatingPointError("ajuste divergiu duas vezes")
        ult["p"]=m.potentials; ult["n"]=len(med)
        if confere and n[0] in (3,12):
            for c in (("col0","col5"),("col12",),("col4","col12")): print("maior diferenca",float(np.abs(np.asarray(m.project(c).datavector())-np.asarray(projeta(m,c).datavector())).max()),file=sys.stderr)
        antigo=m.project
        def pr(c,m=m,antigo=antigo):
            try: return projeta(m,c if isinstance(c,(tuple,list)) else (c,))
            except FloatingPointError: n[1]+=1; return antigo(c)
        object.__setattr__(m,"project",pr)
        if n[0]%15==0: jax.clear_caches()
        return m
    A.estimation=types.SimpleNamespace(mirror_descent=md)
    nomes=[f"col{i}" for i in range(len(COLS))]
    s=A.AIMSynthesizer(epsilon=float(eps),delta=delta,max_model_size=tam,rounds=rodadas); s.rho=cdp_rho(float(eps),delta)
    d=Dataset(pd.DataFrame(X,columns=nomes),Domain(nomes,CARD))
    with contextlib.redirect_stdout(io.StringIO()): s.AIM(d,s.get_workload(d,2,10000))
    S=s.synthesizer.synthetic_data(rows=len(X)).df[nomes].to_numpy().astype(np.int64); jax.clear_caches()
    if info is not None: info.update(ajustes=n[0],proj_antiga=n[1],recomecos=n[2],cliques=len(s.synthesizer.cliques))
    return S
if __name__=="__main__":
    X=carregar(sys.argv[1]);P=separar(X);FULL=X[np.r_[P["fundo"],P["alvos"]]]; e=sys.argv[2]; tam=float(sys.argv[3]); passos=int(sys.argv[4])
    for r in range(int(sys.argv[5])):
        d=np.random.default_rng(10000+r).random(1000)<.5; D=X[np.r_[P["fundo"],P["alvos"][d]]]; i={}
        t=time.time(); S=aim(D,e,tam=tam,passos=passos,info=i,confere=r==0,rodadas=int(sys.argv[6]),final=int(sys.argv[7])); print("AIM eps",e,"tam",tam,"passos",sys.argv[4:],"seg",round(time.time()-t),"utilidade",round(utilidade(S,X[P["teste"]]),3),"tvd",round(tvd2(S,FULL),3),i,flush=True)
