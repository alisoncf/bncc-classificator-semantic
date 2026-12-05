"""
Calcula P@1, P@3 e P@5 por método a partir da avaliação manual (coluna
"relevante" com 1 ou 0) e lista candidatos a exemplo para o artigo.

Aceita a planilha cega (top5_cego.csv, recomendada) ou a completa (top5.csv).
Na cega, cada par (documento, habilidade) é julgado uma vez e o julgamento vale
para todos os métodos que o recomendaram, via chave_cego.csv.

Uso (a partir da raiz do repositório):
    python experimento/calcular_metricas.py
    python experimento/calcular_metricas.py --planilha experimento/resultados/top5.csv

Saídas em experimento/resultados/:
    metricas.csv               P@k por método (média sobre os documentos)
    metricas_por_documento.csv P@k por documento e método
    exemplos_candidatos.csv    habilidade relevante recomendada por e5/STS, sem
                               termos em comum com o texto (cosseno TF-IDF = 0 ou
                               poucos termos), em documentos onde o TF-IDF errou
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

PASTA = Path(__file__).resolve().parent / "resultados"
METODOS = ["e5", "STS", "TF-IDF"]
KS = [1, 3, 5]


def ler_csv(caminho: Path) -> list[dict]:
    with open(caminho, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def escrever_csv(caminho: Path, cabecalho, linhas):
    with open(caminho, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(cabecalho)
        w.writerows(linhas)


def valor(r: str, onde: str) -> int:
    r = (r or "").strip()
    if r not in ("0", "1"):
        raise SystemExit(f"Valor de 'relevante' inválido ou vazio ({r!r}) em {onde}. Use 1 ou 0.")
    return int(r)


def fmt(x: float) -> str:
    return f"{x:.3f}".replace(".", ",")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    global PASTA
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", type=Path, default=PASTA, help="Pasta dos resultados")
    ap.add_argument("--planilha", type=Path, help="Planilha avaliada (padrão: <pasta>/top5_cego.csv)")
    args = ap.parse_args()
    PASTA = args.pasta
    args.planilha = args.planilha or PASTA / "top5_cego.csv"

    completa = ler_csv(PASTA / "top5.csv")
    avaliada = ler_csv(args.planilha)

    # julgamento por (documento, código)
    rel = {}
    if "método" in avaliada[0]:
        for r in avaliada:
            chave = (r["documento"], r["código"])
            v = valor(r["relevante"], f"{r['documento']} / {r['método']} / {r['código']}")
            if chave in rel and rel[chave] != v:
                print(f"⚠ Julgamento inconsistente para {chave}; usando o primeiro.")
            rel.setdefault(chave, v)
    else:
        for r in avaliada:
            rel[(r["documento"], r["código"])] = valor(r["relevante"], f"id {r['id']}")

    # listas ordenadas por documento e método
    listas = defaultdict(list)
    for r in completa:
        listas[(r["documento"], r["método"])].append((int(r["posição"]), r["código"]))
    docs = sorted({r["documento"] for r in completa})

    por_doc, soma = [], defaultdict(float)
    julg = {}
    for d in docs:
        for m in METODOS:
            codigos = [c for _, c in sorted(listas[(d, m)])]
            j = [rel[(d, c)] for c in codigos]
            julg[(d, m)] = list(zip(codigos, j))
            pk = [sum(j[:k]) / k for k in KS]
            por_doc.append([d, m] + [fmt(p) for p in pk])
            for k, p in zip(KS, pk):
                soma[(m, k)] += p

    tabela = [[m] + [fmt(soma[(m, k)] / len(docs)) for k in KS] for m in METODOS]
    escrever_csv(PASTA / "metricas.csv", ["método"] + [f"P@{k}" for k in KS], tabela)
    escrever_csv(PASTA / "metricas_por_documento.csv", ["documento", "método"] + [f"P@{k}" for k in KS], por_doc)

    print(f"\nP@k médio sobre {len(docs)} documento(s)\n")
    print(f"{'método':<8}" + "".join(f"{'P@' + str(k):>8}" for k in KS))
    for linha in tabela:
        print(f"{linha[0]:<8}" + "".join(f"{v:>8}" for v in linha[1:]))

    # ── Candidatos a exemplo ────────────────────────────────────────────────
    sobre = {(r["documento"], r["código"]): r for r in ler_csv(PASTA / "sobreposicao_lexica.csv")}
    candidatos = []
    for d in docs:
        tf = julg[(d, "TF-IDF")]
        tf_p5 = sum(v for _, v in tf) / 5
        tf_codigos = {c for c, _ in tf}
        for m in ("e5", "STS"):
            for pos, (cod, v) in enumerate(julg[(d, m)], 1):
                if not v or cod in tf_codigos:
                    continue      # só acertos semânticos que o TF-IDF não trouxe
                s = sobre[(d, cod)]
                candidatos.append([d, m, pos, cod, int(s["n_termos_em_comum"]), s["termos_em_comum"],
                                   "sim" if tf[0][1] == 0 else "não", fmt(tf_p5)])
    candidatos.sort(key=lambda c: (c[4], float(c[7].replace(",", ".")), c[2]))
    escrever_csv(PASTA / "exemplos_candidatos.csv",
                 ["documento", "método", "posição", "código", "n_termos_em_comum", "termos_em_comum",
                  "tfidf_errou_top1", "tfidf_P@5"], candidatos)

    print(f"\n{len(candidatos)} candidato(s) a exemplo em exemplos_candidatos.csv "
          "(por nº de termos em comum, depois pelo P@5 do TF-IDF). Os primeiros:")
    for c in candidatos[:5]:
        print(f"  {c[0]} · {c[1]} #{c[2]} {c[3]} · {c[4]} termo(s) em comum: {c[5] or '—'} "
              f"· TF-IDF errou o 1º: {c[6]}, P@5 {c[7]}")


if __name__ == "__main__":
    main()
