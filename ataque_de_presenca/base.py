"""Base do estudo: dados sinteticos com privacidade diferencial (MST) e ataques."""
import os, sys, time, json, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # sorteio.py fica na raiz do repositorio
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(v,"1")
os.environ.setdefault("XLA_FLAGS","--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("JAX_PLATFORMS","cpu")
warnings.filterwarnings("ignore")
import itertools, numpy as np, pandas as pd

# Faixas e categorias definidas ANTES, pelo dicionario publico do censo.
# Se saissem dos dados reais, gastariam privacidade sem entrar na conta.
FAIXAS = {
 "age": [0,20,25,30,35,40,45,50,55,60,65,70,200],
 "capital.gain": [-1,0,2500,5000,7500,10000,20000,10**9],
 "capital.loss": [-1,0,1000,1500,2000,2500,10**9],
 "hours.per.week": [-1,14,24,34,39,40,49,59,200],
}
CATS = {
 "workclass": ["Private","Self-emp-not-inc","Self-emp-inc","Federal-gov","Local-gov","State-gov","Without-pay","Never-worked","?"],
 "marital.status": ["Married-civ-spouse","Divorced","Never-married","Separated","Widowed","Married-spouse-absent","Married-AF-spouse"],
 "occupation": ["Tech-support","Craft-repair","Other-service","Sales","Exec-managerial","Prof-specialty","Handlers-cleaners","Machine-op-inspct","Adm-clerical","Farming-fishing","Transport-moving","Priv-house-serv","Protective-serv","Armed-Forces","?"],
 "relationship": ["Wife","Own-child","Husband","Not-in-family","Other-relative","Unmarried"],
 "race": ["White","Asian-Pac-Islander","Amer-Indian-Eskimo","Other","Black"],
 "sex": ["Female","Male"],
 "native.country": ["United-States","Cambodia","England","Puerto-Rico","Canada","Germany","Outlying-US(Guam-USVI-etc)","India","Japan","Greece","South","China","Cuba","Iran","Honduras","Philippines","Italy","Poland","Jamaica","Vietnam","Mexico","Portugal","Ireland","France","Dominican-Republic","Laos","Ecuador","Taiwan","Haiti","Columbia","Hungary","Guatemala","Nicaragua","Scotland","Thailand","Yugoslavia","El-Salvador","Trinadad&Tobago","Peru","Hong","Holand-Netherlands","?"],
 "income": ["<=50K",">50K"],
}
COLS = ["age","workclass","education.num","marital.status","occupation","relationship","race","sex","capital.gain","capital.loss","hours.per.week","native.country","income"]
CARD = [len(FAIXAS[c])-1 if c in FAIXAS else 16 if c=="education.num" else len(CATS[c]) for c in COLS]
ORD = {"age","education.num","capital.gain","capital.loss","hours.per.week"}
PARES = list(itertools.combinations(range(len(COLS)),2))

def carregar(csv):
    d = pd.read_csv(csv, skipinitialspace=True)
    X = np.empty((len(d),len(COLS)),dtype=np.int64)
    for j,c in enumerate(COLS):
        if c in FAIXAS: X[:,j] = np.digitize(d[c],FAIXAS[c][1:],right=True)
        elif c=="education.num": X[:,j] = d[c]-1
        else: X[:,j] = d[c].map({k:i for i,k in enumerate(CATS[c])}).astype(int)
        assert X[:,j].min()>=0 and X[:,j].max()<CARD[j], c
    return X

def distancia_knn(X, k=5, bloco=400):
    """Media da distancia aos k vizinhos: categorias contam 0/1, faixas contam |a-b|/(K-1)."""
    o=np.array([c in ORD for c in COLS]); K=np.array(CARD)-1; out=np.empty(len(X))
    for i in range(0,len(X),bloco):
        A=X[i:i+bloco]; D=np.zeros((len(A),len(X)),np.float32)
        for j in range(X.shape[1]):
            D += (np.abs(A[:,j][:,None]-X[:,j])/K[j]).astype(np.float32) if o[j] else (A[:,j][:,None]!=X[:,j])
        D[np.arange(len(A)),np.arange(i,i+len(A))]=np.inf
        out[i:i+bloco]=np.sort(np.partition(D,k,axis=1)[:,:k],axis=1).mean(1)
    return out

def separar(X, n_alvos=500, semente=2026):
    """Teste de utilidade, referencia do atacante, fundo fixo e alvos raros/comuns, sem pessoa repetida."""
    rng=np.random.default_rng(semente); p=rng.permutation(len(X))
    teste,ref,pool=p[:8000],p[8000:16000],p[16000:]
    d=distancia_knn(X[pool]); ordem=np.argsort(-d,kind="stable")
    raros=pool[ordem[:n_alvos]]
    comuns=pool[rng.choice(ordem[len(pool)//10:],n_alvos,replace=False)]
    alvos=np.r_[raros,comuns]; fundo=np.setdiff1d(pool,alvos)
    fundo=rng.permutation(fundo)[:9000]
    dist=dict(zip(pool,d))
    return dict(teste=teste,ref=ref,fundo=fundo,alvos=alvos,raro=np.r_[np.ones(n_alvos,bool),np.zeros(n_alvos,bool)],dist=np.array([dist[a] for a in alvos]))

def _leitura_escalada(escala, mu): return mu.datavector()*escala
def mst(X, eps, delta, semente):
    """MST do smartnoise-synth, direto no metodo que recebe dados ja discretos, com dois consertos.
    1. sorteio.py: a mbi 1.1.0 nao embaralha as linhas e cria ligacoes falsas entre colunas.
    2. compress_domain: a contagem do grupo de categorias raras e reduzida, e o estimador precisa saber disso.
    Os dois so usam o que ja saiu com ruido, entao nao gastam mais privacidade."""
    import jax, functools, sorteio; sorteio.corrigir()
    from snsynth.mst import MSTSynthesizer as Original
    from mbi import Dataset, Domain, LinearMeasurement
    class MSTSynthesizer(Original):
        def compress_domain(self, data, medidas):
            dados,novas,desfazer=super().compress_domain(data,medidas); antes={m.clique:m for m in medidas}; saida=[]
            for m in novas:
                v=antes[m.clique]
                if m is not v:   # esta coluna ganhou o grupo "outros"
                    k=np.asarray(m.noisy_measurement).size; e=np.ones(k); e[-1]=1/np.sqrt(np.asarray(v.noisy_measurement).size-(k-1)+1.)
                    m=LinearMeasurement(m.noisy_measurement,m.clique,m.stddev,query=functools.partial(_leitura_escalada,e))
                saida.append(m)
            return dados,saida,desfazer
    np.random.seed(semente)
    nomes=[f"col{i}" for i in range(len(COLS))]
    s=MSTSynthesizer(epsilon=float(eps),delta=delta)
    s.MST(Dataset(X.copy() if not isinstance(X,pd.DataFrame) else X,Domain(nomes,CARD)),float(eps),delta)
    S=s.undo_compress_fn(s.synthesizer.synthetic_data(rows=len(X))).df[nomes].to_numpy().astype(np.int64)
    jax.clear_caches()   # sem isto a memoria cresce a cada rodada
    return S

def gerar(X, metodo, eps, semente):
    if metodo=="copia":   # controle positivo: sorteia linhas reais com repeticao
        return X[np.random.default_rng(semente).integers(0,len(X),len(X))]
    return mst(X,eps,1e-6,semente)

def contagens(S, A):
    """Para cada alvo e cada par de colunas, quantas linhas de S tem os mesmos dois valores."""
    out=np.empty((len(A),len(PARES)))
    for q,(a,b) in enumerate(PARES):
        h=np.bincount(S[:,a]*CARD[b]+S[:,b],minlength=CARD[a]*CARD[b])
        out[:,q]=h[A[:,a]*CARD[b]+A[:,b]]
    return out
def nota(S, A, ref):
    """Nota do ataque: excesso relativo de linhas parecidas com o alvo, contra a populacao de referencia."""
    e=contagens(ref,A)*len(S)/len(ref); return ((contagens(S,A)-e)/(e+1)).sum(1)
def tvd2(S,R):
    r=[]
    for a,b in PARES:
        m=CARD[a]*CARD[b]
        r.append(.5*np.abs(np.bincount(S[:,a]*CARD[b]+S[:,b],minlength=m)/len(S)-np.bincount(R[:,a]*CARD[b]+R[:,b],minlength=m)/len(R)).sum())
    return float(np.mean(r))
def utilidade(S, T):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import roc_auc_score
    if len(np.unique(S[:,-1]))<2: return .5
    m=make_pipeline(OneHotEncoder(categories=[np.arange(k) for k in CARD[:-1]]),LogisticRegression(max_iter=500)).fit(S[:,:-1],S[:,-1])
    return float(roc_auc_score(T[:,-1],m.predict_proba(T[:,:-1])[:,1]))
