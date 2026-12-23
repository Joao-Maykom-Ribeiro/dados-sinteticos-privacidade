"""Sorteio corrigido das linhas sintéticas para o mbi 1.1.0 (usado pelo MST e pelo AIM).

O sorteio original preenche cada coluna seguindo a ordem das linhas dentro de cada grupo, sem
embaralhar. Duas colunas que dependem da mesma terceira saem então ligadas entre si, mesmo quando o
modelo diz que não têm relação. Aqui a ordem é embaralhada em cada grupo e cada coluna depende de
todas as vizinhas na árvore de junção. Só usa o modelo já pronto, então não gasta privacidade.
"""
def sortear(self, rows=None, method="round"):
    import numpy as np
    from mbi import Dataset, junction_tree, marginal_oracles
    n = max(1, int(rows or self.total))
    arvore, ordem = junction_tree.make_junction_tree(self.domain, [set(c) for c in self.cliques])
    marginais = marginal_oracles.message_passing_stable(self.potentials.expand(list(arvore.nodes)))
    dados, prontas = {}, []
    for col in ordem[::-1]:
        vizinhas = set().union(*[c for c in arvore.nodes if col in c])
        pais = tuple(c for c in prontas if c in vizinhas)
        p = np.clip(np.asarray(marginais.project(pais + (col,)).datavector(flatten=False), float), 0, None)
        p = p.reshape(-1, p.shape[-1])
        grupo = np.ravel_multi_index([dados[c] for c in pais], [self.domain[c] for c in pais]) if pais else np.zeros(n, int)
        valores, sorteio = np.empty(n, int), np.random.permutation(n)      # embaralha antes de agrupar
        sorteio = sorteio[np.argsort(grupo[sorteio], kind="stable")]
        inicio = 0
        for g, k in zip(*np.unique(grupo, return_counts=True)):
            quem = sorteio[inicio:inicio + k]; inicio += k
            acum = p[g].cumsum()
            u = (np.arange(k) + np.random.rand(k)) / k * acum[-1]
            valores[quem] = np.minimum(np.searchsorted(acum, u, side="right"), len(acum) - 1)
        dados[col] = valores; prontas.append(col)
    return Dataset(dados, self.domain)

def corrigir():
    import mbi
    mbi.MarkovRandomField.synthetic_data = sortear
