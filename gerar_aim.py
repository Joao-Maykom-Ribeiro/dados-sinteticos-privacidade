"""Gera as cópias sintéticas com o AIM (smartnoise-synth 1.0.8) para o censo e o hospital.

Uso: python gerar_aim.py            (leva umas 4 horas em 4 núcleos; pode parar e retomar)
Usa o sorteio de linhas corrigido de sorteio.py, que fica na mesma pasta.
Precisa das pastas copias/ e copias_hospital/ com real_treino.csv.gz e dominio.json.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

RODADAS_POR_COLUNA = 3      # o padrão da biblioteca é 16, inviável aqui: mais de uma hora por cópia
CASOS = [(b, e, r) for r in range(3) for b, e in
         [("copias", 5), ("copias_hospital", 5), ("copias", 1), ("copias_hospital", 20),
          ("copias", 0.5), ("copias_hospital", 1), ("copias_hospital", 0.5)]
         if b == "copias" or r < (1 if e == 20 else 2)]      # no hospital cada cópia leva de 30 min a quase 2 h

def nome(pasta, eps, rep):
    return f"{pasta}/{'adult' if pasta == 'copias' else 'hospital'}_aim_eps{eps}_rep{rep}.csv.gz"

def gerar(pasta, eps, rep):
    import builtins, contextlib, io, warnings; warnings.filterwarnings("ignore")
    import numpy as np, pandas as pd
    from snsynth.aim.aim import AIMSynthesizer
    from snsynth.transform.table import TableTransformer
    trava = nome(pasta, eps, rep) + ".fazendo"      # permite rodar o script duas vezes ao mesmo tempo
    if os.path.exists(nome(pasta, eps, rep)) or os.path.exists(trava): return nome(pasta, eps, rep), 0, "pulada"
    open(trava, "w").close()
    import sorteio; sorteio.corrigir()
    t = time.time(); np.random.seed(None)
    treino = pd.read_csv(f"{pasta}/real_treino.csv.gz", dtype=str, keep_default_na=False)
    dominio = json.load(open(f"{pasta}/dominio.json")); cols = list(treino.columns)
    m = max(len(v) for v in dominio.values())
    publica = pd.DataFrame({c: [dominio[c][i % len(dominio[c])] for i in range(m)] for c in cols})
    conversor = TableTransformer.create(publica, style="cube", categorical_columns=cols); conversor.fit(publica)
    s = AIMSynthesizer(epsilon=float(eps), delta=1e-7, rounds=RODADAS_POR_COLUNA * len(cols), verbose=True)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        s.fit(treino, transformer=conversor)
    pares = {l.split("Selected ")[1].split(" Size")[0] for l in log.getvalue().splitlines() if "Selected" in l}
    pares = sum(1 for p in pares if p.count("col") == 2)
    falso = pd.DataFrame(s.sample(len(treino)), columns=cols).astype(str)
    arq = nome(pasta, eps, rep); falso.to_csv(arq + ".tmp", index=False, compression="gzip"); os.replace(arq + ".tmp", arq)
    json.dump({"segundos": time.time() - t, "pares": pares}, open(arq.replace(".csv.gz", ".json"), "w"))
    os.remove(trava)
    return arq, round(time.time() - t), pares

if __name__ == "__main__":
    if os.environ.get("BASE"): CASOS = [c for c in CASOS if c[0] == os.environ["BASE"]]
    falta = [c for c in CASOS if not os.path.exists(nome(*c))]
    print(len(falta), "cópias a gerar", flush=True); t = time.time()
    with ProcessPoolExecutor(int(os.environ.get("PROCESSOS", min(3, os.cpu_count()))), mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
        for f in as_completed([ex.submit(gerar, *c) for c in falta]):
            print(round(time.time() - t), *f.result(), flush=True)
