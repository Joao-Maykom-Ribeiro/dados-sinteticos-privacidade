"""Desenha o resultado. uso: python grafico.py resultado.json figura.png"""
import json, sys, math
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=json.load(open(sys.argv[1])); E=list(R["eps"]); TEM_AIM=any(e.startswith("aim") for e in E); x=np.arange(len(E))
nome=lambda e:"cópia\ndireta" if e=="copia" else "AIM\nε = "+e[3:] if e.startswith("aim") else ("MST\n" if TEM_AIM else "")+"ε = "+e.replace(".",",")
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.titlesize":11,"axes.titlelocation":"left","xtick.labelsize":9,"ytick.labelsize":9,"legend.frameon":False,"legend.fontsize":9})
fig,(a,b)=plt.subplots(2,1,figsize=(6.4,7),layout="constrained")
for g,c,m,d,r in (("raro","#B3401F","o",-.12,"pessoas raras"),("comum","#2F5D8A","s",.12,"pessoas comuns")):
    v=[R["eps"][e]["aprendido"][g] for e in E]; y=np.array([k["auc"] for k in v]); ic=np.array([k["ic"] for k in v]).T
    a.errorbar(x+d,y,yerr=[np.maximum(y-ic[0],0),np.maximum(ic[1]-y,0)],fmt=m,color=c,ms=7,capsize=3,label=r)
t=[(i,1/(1+math.exp(-float(e.replace("aim",""))))) for i,e in enumerate(E) if e!="copia"]
for k,(i,q) in enumerate(t): a.plot([i-.32,i+.32],[q,q],color="#6B6B6B",lw=1.6,ls="--",label="teto garantido pela matemática" if k==0 else None)
a.axhline(.5,color="#999",lw=1,zorder=0,label="chute (0,5)"); a.set_ylim(.46,1.04); a.set_ylabel("Acerto do ataque (AUC)")
a.set_title("O atacante descobre quem estava na tabela real?"); a.set_xticks(x,[nome(e) for e in E]); a.grid(axis="y",color="#e6e6e6",lw=.7); a.set_axisbelow(True)
a.legend(loc="lower center",bbox_to_anchor=(.5,-.36),ncols=2)
for i,e in enumerate(E):
    u=np.array(R["eps"][e]["utilidade"]); b.plot(i+np.linspace(-.16,.16,len(u)),np.sort(u),"o",ms=3.5,color="#8a8a8a",label="cada cópia falsa" if i==0 else None); b.plot([i-.27,i+.27],[u.mean()]*2,color="black",lw=2.2,label="média" if i==0 else None)
b.axhline(R["auc_real"],color="#2E7D5B",ls="--",lw=1.6,label="treinado nos dados reais")
b.set_ylim(.5,1); b.set_ylabel("Acerto do modelo (AUC)"); b.set_title("A cópia falsa ainda serve para treinar um modelo?")
b.set_xticks(x,[nome(e) for e in E]); b.grid(axis="y",color="#e6e6e6",lw=.7); b.set_axisbelow(True); b.legend(loc="lower center",bbox_to_anchor=(.5,-.36),ncols=3)
fig.savefig(sys.argv[2],dpi=200)
