# Dados sintéticos que não entregam ninguém

[![DOI: 10.5281/zenodo.25580950](https://zenodo.org/badge/DOI/10.5281/zenodo.25580950.svg)](https://doi.org/10.5281/zenodo.25580950)

*English summary: differentially private synthetic data (MST and AIM) on two public datasets, attacked with singling-out, linkability and inference attacks, comparing people with rare and common attributes. CPU only. Also documents two library defects we had to work around. Results and limitations below.*

Dá para trocar uma tabela com dados de pessoas por uma cópia falsa que ainda sirva para treinar um modelo, sem expor quem está nela? E as pessoas raras, correm mais risco?

Este projeto cria cópias com privacidade diferencial usando dois geradores, **MST** e **AIM**, e depois ataca essas cópias. Usa duas bases públicas e roda em CPU, sem GPU.

![Utilidade e risco do MST e do AIM](figuras/passo4_aim.png)

## Resultados

Utilidade é quanto do ganho do modelo treinado nos dados reais a cópia preserva: 0% é chute, 100% é igual ao real. As faixas mostram as médias de cada caso, com ε de 0,5 a 5 no censo e de 0,5 a 20 no hospital.

| Base | MST | AIM |
|---|---|---|
| Censo (Adult) | 75 a 82% | 96 a 98% |
| Hospital (Diabetes 130-US) | 70 a 74% | 78 a 87% |

**Risco:** nas 56 comparações entre ataques e cópias, nenhum ataque teve vantagem clara contra pessoas raras nem comuns. Na tabela real, sem proteção, os mesmos ataques têm vantagem média de 37 pontos (censo) e 55 pontos (hospital) contra os raros.

*Raro* é quem tem ao menos uma categoria presente em menos de 1% das pessoas do treino. *Vantagem* é o acerto do ataque em quem entrou no gerador menos o acerto em quem ficou de fora.

## Limites

- Isso não prova que as cópias são seguras. Os ataques são genéricos, e nenhum foi feito sob medida para o MST ou o AIM. Um [ataque mais forte](ataque_de_presenca/) já acerta acima do chute com ε = 5.
- Uma vantagem pequena, de até uns 2 pontos contra os raros, passaria sem ser vista.
- São 3 cópias por caso, menos no AIM do hospital: 2 por caso, e 1 com ε 20.
- O AIM rodou com 3 rodadas por coluna. O padrão da biblioteca é 16, mas levaria mais de uma hora por cópia.
- As faixas de valores da base do hospital foram escolhidas depois de olhar os dados. Em um uso real, isso também gastaria privacidade.
- O MST do smartnoise-synth 1.0.8 usa o número exato de pessoas da base, sem ruído, e as cópias daqui têm esse mesmo número de linhas. Por isso a garantia real é mais fraca do que o ε indica quando o total de pessoas também é segredo ([issue 654](https://github.com/opendp/smartnoise-sdk/issues/654), ainda sem resposta dos autores).

## Dois defeitos encontrados nas bibliotecas

1. **mbi 1.1.0** (usado pelos dois geradores): o sorteio padrão das linhas não embaralha dentro de cada grupo e cria ligações falsas entre colunas. Em um exemplo pequeno, 70% das linhas saíram na combinação errada; com a correção de [`sorteio.py`](sorteio.py), 0,5%. Todos os resultados daqui usam a correção. O autor já [consertou isso](https://github.com/ryan112358/mbi/commit/a987d84) na mbi 2.0.0, mas o smartnoise-synth 1.0.8 só aceita versões anteriores à 2. Avisamos o SmartNoise na [issue 655](https://github.com/opendp/smartnoise-sdk/issues/655).
2. **smartnoise-synth 1.0.8** (só o MST): a contagem do grupo de categorias raras é reduzida sem avisar o passo seguinte. Os passos 1 a 3 comparam as versões "original" e "corrigida". A comparação com o AIM usa a "original". Outra pessoa também encontrou e relatou esse erro: [issue 654](https://github.com/opendp/smartnoise-sdk/issues/654).

As duas correções só usam o que já saiu com ruído, então não gastam mais privacidade.

## Como rodar

Python 3.11, em um ambiente separado. A instalação ocupa uns 7 GB no Linux.

```
pip install -r requirements.txt
jupyter lab
```

Rode nesta ordem, na mesma pasta:

| Arquivo | O que faz | Tempo em 4 núcleos |
|---|---|---|
| `passo1_mst_adult.ipynb` | cópias do censo com o MST e utilidade | uns 4 min |
| `passo2_ataques_adult.ipynb` | ataques no censo | uns 25 min |
| `passo3_hospital.ipynb` | o mesmo com a base de hospital | uns 45 min |
| `gerar_aim.py` | cópias com o AIM nas duas bases | umas 4 h |
| `passo4_aim.ipynb` | AIM contra MST | uns 20 min |

A pasta [`ataque_de_presenca/`](ataque_de_presenca/) tem um estudo à parte: um ataque mais forte, que tenta descobrir quem estava na tabela original.

O passo 3 e o AIM usam até uns 4 GB de memória por processo. Se faltar, defina `NUCLEOS=2` (passo 3) ou `PROCESSOS=1` (AIM).

As cópias não estão no repositório: os notebooks as geram. O ruído não aceita semente, então os números mudam um pouco a cada execução. As tabelas da execução publicada estão em `resultados/`.

## Dados e ferramentas

- **Adult:** Becker e Kohavi (1996), UCI, [doi.org/10.24432/C5XW20](https://doi.org/10.24432/C5XW20).
- **Diabetes 130-US Hospitals:** Clore, Cios, DeShazo e Strack (2014), UCI, [doi.org/10.24432/C5230J](https://doi.org/10.24432/C5230J), CC BY 4.0.
- [SmartNoise](https://github.com/opendp/smartnoise-sdk), [private-pgm](https://github.com/ryan112358/private-pgm) e [Anonymeter](https://github.com/statice/anonymeter).

As bases são públicas e já vêm sem identificação. Os ataques só contam acertos. Não use este código para tentar identificar ninguém.

## Como citar

> Ribeiro, João Maykom (2026). *Dados sintéticos com privacidade: MST e AIM contra ataques, em duas bases públicas* (v1.0.0). Zenodo. [doi.org/10.5281/zenodo.25580950](https://doi.org/10.5281/zenodo.25580950)

Esse DOI é o da versão 1.0.0. Para citar o projeto em qualquer versão, use [10.5281/zenodo.25580949](https://doi.org/10.5281/zenodo.25580949).

## Licença

O código e os textos deste repositório estão sob a [licença MIT](LICENSE). As bases de dados seguem as licenças de quem as publicou.
