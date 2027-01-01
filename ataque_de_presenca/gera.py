"""Gera as copias sinteticas. Cada uma sorteia, com cara ou coroa, quais alvos entram.
uso: python gera.py adult.csv pasta n_rodadas eps1,eps2,aim1,... processos minutos_maximos"""
from base import *
import multiprocessing as mp
def uma(a):
    csv,pasta,r,eps=a; f=f"{pasta}/r{r:03d}_e{eps}.npz"
    if os.path.exists(f) or time.time()>FIM: return None
    X,P=DADOS
    dentro=np.random.default_rng(10_000+r).random(len(P["alvos"]))<.5
    D=X[np.r_[P["fundo"],P["alvos"][dentro]]]; t=time.time()
    
    if eps.startswith("aim"):
        from aim import aim; np.random.seed(r); S=aim(D,float(eps[3:]),tam=2,passos=500,rodadas=40,final=3000)
    else: S=gerar(D,"copia" if eps=="copia" else "mst",None if eps=="copia" else float(eps),r)
    np.savez_compressed(f+".tmp.npz",S=S.astype(np.uint8),dentro=dentro,seg=time.time()-t); os.replace(f+".tmp.npz",f)
    return r,eps,round(time.time()-t,1)
def prepara(csv,fim):
    global DADOS,FIM; X=carregar(csv); DADOS=(X,separar(X)); FIM=fim
if __name__=="__main__":
    csv,pasta,n,eps,proc,mins=sys.argv[1:7]; os.makedirs(pasta,exist_ok=True)
    fila=[(csv,pasta,r,e) for r in range(int(n)) for e in eps.split(",")]
    ini=time.time()
    with mp.get_context("spawn").Pool(int(proc),prepara,(csv,ini+60*float(mins)),maxtasksperchild=4) as p:
        for k,x in enumerate(p.imap_unordered(uma,fila,chunksize=1)):
            if x and k%4==0: print(k+1,"de",len(fila),x,round((time.time()-ini)/60,1),"min",flush=True)
    print("fim",len([f for f in os.listdir(pasta) if f.endswith(".npz")]),"copias",flush=True)
