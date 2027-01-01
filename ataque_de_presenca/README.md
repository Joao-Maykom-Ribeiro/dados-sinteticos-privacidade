# Dá para descobrir quem estava na tabela?

Os passos 1 a 4 usam ataques genéricos. Aqui o ataque é mais forte e faz outra pergunta: olhando a cópia falsa, o atacante consegue dizer se uma pessoa estava na tabela original (*membership inference*)? E as pessoas raras correm mais risco que as comuns?

O estudo usa a base Adult, 64 rodadas por caso com o MST e 32 com o AIM. Em cada rodada, uma moeda decide se cada uma de 1.000 pessoas-alvo entra na tabela de cerca de 9.500 pessoas. Metade dos alvos são as 500 pessoas mais distantes dos seus 5 vizinhos mais parecidos (as *raras*). A outra metade foi sorteada entre as demais (as *comuns*).

Os dois geradores rodam com os consertos descritos na página principal: o sorteio das linhas, nos dois, e a contagem do grupo de categorias raras, no MST.

## Resultados

AUC do ataque: 0,5 é chute e 1,0 é acerto total. Utilidade: AUC em pessoas reais de um modelo treinado na cópia. Treinado nos dados reais, ele chega a 0,916.

### MST, 64 cópias por caso

| Cópia | Ataque nas raras | Ataque nas comuns | Diferença (intervalo de 95%) | Utilidade |
|---|---|---|---|---|
| ε = 0,5 | 0,515 | 0,517 | -0,002 (-0,016 a 0,013) | 0,786 |
| ε = 1 | 0,532 | 0,527 | 0,006 (-0,010 a 0,021) | 0,811 |
| ε = 5 | 0,613 | 0,595 | 0,019 (0,005 a 0,032) | 0,829 |
| ε = 100, quase sem proteção | 0,801 | 0,712 | 0,089 (0,076 a 0,102) | 0,829 |
| linhas reais copiadas, sem proteção | 0,819 | 0,776 | 0,043 (0,030 a 0,058) | 0,914 |

![Ataque e utilidade do MST](figuras/mst.png)

### MST contra AIM, 32 cópias de cada, com as mesmas pessoas sorteadas

| Cópia | Ataque nas raras | Ataque nas comuns | Diferença (intervalo de 95%) | Utilidade |
|---|---|---|---|---|
| MST, ε = 1 | 0,528 | 0,520 | 0,007 (-0,012 a 0,027) | 0,811 |
| AIM, ε = 1 | 0,536 | 0,529 | 0,007 (-0,013 a 0,029) | 0,891 |
| MST, ε = 5 | 0,612 | 0,584 | 0,028 (0,005 a 0,047) | 0,829 |
| AIM, ε = 5 | 0,621 | 0,587 | 0,033 (0,012 a 0,052) | 0,909 |

![Ataque e utilidade do MST e do AIM](figuras/aim_mst.png)

- **Com ε até 1, o ataque quase não passa do chute**, e não apareceu diferença clara entre raras e comuns.
- **Com ε = 5 o ataque já funciona um pouco**, e as raras correm um risco ligeiramente maior nos dois geradores.
- **O AIM foi bem mais útil, sem vazamento claramente maior.** A diferença entre os ataques aos dois ficou dentro do erro.
- **Os três ataques prontos do Anonymeter viram pouco do risco em ε = 100.** A maior vantagem foi de 5 pontos percentuais, ao isolar pessoas. O ataque daqui chegou a uma AUC de 0,80 nas mesmas cópias. São medidas diferentes, mas mostram que passar no Anonymeter, sozinho, não prova que a cópia é segura.

## Limites

- É uma base só, com dois geradores. O ataque pode não ser o mais forte possível.
- O ataque é forte de propósito: conhece as outras rodadas e quem entrou nelas, coisa que um atacante real não teria.
- As diferenças em ε = 5 são pequenas e vêm de um conjunto só de 1.000 alvos.
- O AIM roda com 40 rodadas, modelo de até 2 MB e contas mais rápidas (`aim.py`). Os números não valem para a configuração padrão da biblioteca.
- A utilidade é a média das 20 primeiras cópias de cada caso.
- δ = 1e-6. O número de linhas é usado sem ruído e fica fora da conta da privacidade, como explica a página principal.
- O ruído não aceita semente, então os números mudam um pouco a cada execução.
- A pergunta não é nova. Veja [registros vulneráveis em dados sintéticos](https://arxiv.org/abs/2306.10308) e [risco de outliers com privacidade diferencial](https://arxiv.org/abs/2602.10232).

## Como rodar

Use o ambiente da página principal. Estes números saíram com Python 3.12 e scikit-learn 1.10.0. Rode dentro desta pasta, em CPU:

```
curl -L -o adult.csv https://huggingface.co/datasets/scikit-learn/adult-census-income/resolve/main/adult.csv
python gera.py adult.csv copias 64 copia,0.5,1,5,100 4 600
python gera.py adult.csv copias 32 aim1,aim5 3 600
python ataca.py adult.csv copias resultado.json
python ataca.py adult.csv copias resultado_aim.json 1,aim1,5,aim5
python anon.py adult.csv copias anonymeter.json 8
python grafico.py resultado.json mst.png
```

Em 4 núcleos, as cópias do MST levam perto de 1 h e as do AIM, 1 h 30 min. Se parar no meio, rode de novo: as cópias prontas são aproveitadas. As tabelas da execução publicada estão em `resultados/`.
