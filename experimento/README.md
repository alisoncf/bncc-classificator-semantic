# Experimento: e5 × STS × TF-IDF

Compara três métodos de recomendação de habilidades da BNCC para os mesmos
documentos sobre o Cerrado. Só as 209 habilidades do Ensino Médio (prefixo EM)
são consideradas, como na versão do artigo.

| Método | Descrição |
|---|---|
| e5 | Pipeline atual (`scripts/classificar_documento.py`, multilingual-e5-base), restrito à etapa EM |
| STS | Reprodução do pipeline do commit `6753f9b` (rufimelo/bert-large-portuguese-cased-sts, chunks de 400 tokens com sobreposição de 50, média dos vetores dos chunks, combinação 0,5/0,5 com título+resumo, cosseno) |
| TF-IDF | Baseline léxico: TF-IDF + cosseno sobre título + resumo + texto |

## Documentos

`documentos/metadados.json` lista os 11 documentos usados, com título e resumo
oficiais (quando existem) e o intervalo de páginas do PDF considerado (texto
principal, da Introdução à Conclusão, sem pré-textuais, referências e anexos).
`documentos/metadados_excluidos.json` lista os documentos descartados e o motivo.
Os PDFs não são versionados; o `resultados/manifesto.json` registra o SHA-256 de
cada arquivo.

## Avaliação

Não há gabarito. Um avaliador marca a coluna `relevante` da planilha cega
(`resultados/top5_cego.csv`), que não traz método, posição nem similaridade, tem
as linhas embaralhadas e lista cada par (documento, habilidade) uma única vez.

Critério de relevância:

- **1**: a habilidade pode ser desenvolvida a partir do conteúdo do documento,
  independentemente do ano ou da etapa a que o documento se destina.
- **0**: o conteúdo do documento não sustenta o trabalho com essa habilidade.

Limitação: avaliação cega, porém por um único avaliador (sem medida de
concordância entre avaliadores).

## Reprodução

A partir da raiz do repositório:

```bash
python experimento/rodar_experimento.py --pasta experimento/documentos --metadados experimento/documentos/metadados.json
# após marcar resultados/top5_cego.csv:
python experimento/calcular_metricas.py
```

`calcular_metricas.py` gera `metricas.csv` (P@1, P@3, P@5 por método),
`metricas_por_documento.csv` e `exemplos_candidatos.csv` (acertos dos métodos
semânticos sem termos em comum com o documento, em documentos onde o TF-IDF
errou).
