"""
Experimento do artigo: compara três métodos de recomendação de habilidades da
BNCC (só Ensino Médio, prefixo EM, 209 habilidades) para os mesmos documentos.

  e5     pipeline atual (scripts/classificar_documento.py, multilingual-e5-base),
         importado sem alterações e restrito à etapa EM.
  STS    reprodução do pipeline do commit 6753f9b (versão descrita no artigo):
         rufimelo/bert-large-portuguese-cased-sts, mean pooling com máscara,
         chunks de 400 tokens com sobreposição de 50, média dos vetores dos
         chunks, combinação com o vetor de título+resumo por média ponderada
         0,5/0,5 e cosseno contra os vetores das habilidades.
  TF-IDF baseline léxico: TF-IDF + cosseno sobre o mesmo texto de entrada
         (título + resumo + texto).

Uso (a partir da raiz do repositório):
    python experimento/rodar_experimento.py --pasta CAMINHO/DOCS
    python experimento/rodar_experimento.py --pasta CAMINHO/DOCS --metadados CAMINHO/metadados.json

metadados.json (opcional): uma entrada por documento.
    [{"documento": "nome curto", "arquivo": "doc1.pdf", "titulo": "...",
      "resumo": "...", "paginas": [17, 63]}, ...]
"paginas" (opcional, só PDF) limita o texto a um intervalo, ou a uma lista de
intervalos ([[3, 13], [16, 27]]), de páginas do arquivo (numeração do leitor de
PDF, 1 = primeira folha), para excluir pré-textuais, referências e anexos. Um
mesmo arquivo pode aparecer em várias entradas (p. ex. um por capítulo).
Sem metadados, cada arquivo é um documento, sem título e resumo.

Saídas em experimento/resultados/:
    top5.csv                 planilha completa (documento, método, posição, ...)
    top5_cego.csv            versão para avaliação cega (sem método, embaralhada)
    chave_cego.csv           correspondência id → método/posição/similaridade
    sobreposicao_lexica.csv  termos em comum entre documento e cada habilidade
    manifesto.json           commit, modelos (revisões), parâmetros, documentos
"""

import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoTokenizer

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "scripts"))
import classificar_documento as e5  # noqa: E402  (pipeline atual, sem alterações)

ARQUIVO_BNCC = RAIZ / "data" / "bncc.json"
ARQUIVO_EMB_E5 = RAIZ / "data" / "bncc_embeddings.npz"
PASTA_SAIDA = Path(__file__).resolve().parent / "resultados"

ETAPA = "EM"
TOP_N = 5
SEMENTE = 20261205          # embaralhamento da planilha cega
EXTENSOES = (".pdf", ".docx", ".txt")

# ── Parâmetros do pipeline STS (commit 6753f9b) ──────────────────────────────
STS_MODELO = "rufimelo/bert-large-portuguese-cased-sts"
STS_CHUNK_SIZE = 400
STS_CHUNK_OVERLAP = 50
STS_MAX_TOKENS = 512
STS_PESO_CHUNKS = 0.5
STS_PESO_RESUMO = 0.5
STS_BATCH = 16

# ── Stopwords do português (lista curta, sem acentos: o TF-IDF remove acentos
#    antes de comparar com a lista) ───────────────────────────────────────────
STOPWORDS_PT = sorted(set("""
a ao aos aquela aquelas aquele aqueles aquilo as ate com como da das de dela delas
dele deles depois do dos e ela elas ele eles em entre era eram essa essas esse esses
esta estao estas estava estavam este estes eu foi foram ha isso isto ja la lhe lhes
mais mas me mesmo meu meus minha minhas muito na nao nas nem no nos nossa nossas
nosso nossos num numa o os ou para pela pelas pelo pelos por qual quando que quem
se sem ser sera seu seus so sua suas tambem te tem tinha to tu tua tuas um uma umas
uns voce voces vos sao seja sejam sobre ainda cada onde outro outra outros outras
pode podem poder todo toda todos todas tal tais assim bem ter etc via sendo forma
""".split()))


# ── Utilidades ───────────────────────────────────────────────────────────────

def commit_atual() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=RAIZ, text=True).strip()
        sujo = subprocess.check_output(["git", "status", "--porcelain"], cwd=RAIZ, text=True).strip()
        return sha + ("-dirty" if sujo else "")
    except Exception:
        return "desconhecido"


def fmt(x: float) -> str:
    """Decimal com vírgula, para abrir direto no Excel/LibreOffice em pt-BR."""
    return f"{x:.4f}".replace(".", ",")


def escrever_csv(caminho: Path, cabecalho: list[str], linhas: list[list]):
    # utf-8-sig: o Excel reconhece os acentos ao abrir com duplo clique
    with open(caminho, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(cabecalho)
        w.writerows(linhas)


def sem_acentos(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def termos(s: str) -> set[str]:
    """Mesma tokenização do TF-IDF: minúsculas, sem acentos, sem stopwords."""
    toks = re.findall(r"(?u)\b\w\w+\b", sem_acentos(s.lower()))
    return {t for t in toks if t not in STOPWORDS_PT and not t.isdigit()}


# ── Entrada ──────────────────────────────────────────────────────────────────

def _intervalos(paginas) -> list[list[int]]:
    """[17, 63] ou [[3, 13], [16, 27]] → lista de intervalos [início, fim]."""
    if not paginas:
        return []
    return [paginas] if isinstance(paginas[0], int) else paginas


def _texto(caminho: Path, paginas) -> str:
    intervalos = _intervalos(paginas)
    if not intervalos or caminho.suffix.lower() != ".pdf":
        return e5.extrair_texto(str(caminho))
    pdf = e5.pymupdf.open(str(caminho))
    texto = "".join(pdf[i].get_text() for a, b in intervalos for i in range(a - 1, b))
    pdf.close()
    return texto.strip()


def carregar_documentos(pasta: Path, metadados: Path | None) -> list[dict]:
    """
    Com metadados: um documento por entrada (um arquivo pode gerar vários
    documentos, p. ex. capítulos); arquivos da pasta sem entrada são ignorados.
    Sem metadados: um documento por arquivo, sem título e resumo.
    """
    arquivos = sorted(p for p in pasta.rglob("*")
                      if p.suffix.lower() in EXTENSOES and not p.name.startswith("~$"))
    if not arquivos:
        raise SystemExit(f"Nenhum documento ({', '.join(EXTENSOES)}) em {pasta}")
    por_nome = {p.relative_to(pasta).as_posix(): p for p in arquivos}

    entradas = (json.loads(metadados.read_text(encoding="utf-8")) if metadados
                else [{"arquivo": n} for n in por_nome])

    docs, usados = [], set()
    for m in entradas:
        p = por_nome.get(m["arquivo"])
        if p is None:
            raise SystemExit(f"Arquivo dos metadados não encontrado em {pasta}: {m['arquivo']}")
        usados.add(m["arquivo"])
        docs.append({
            "documento": m.get("documento") or m["arquivo"],
            "arquivo": m["arquivo"],
            "texto": _texto(p, m.get("paginas")),
            "paginas": _intervalos(m.get("paginas")) or None,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "titulo": (m.get("titulo") or "").strip() or None,
            "resumo": (m.get("resumo") or "").strip() or None,
        })

    nomes = [d["documento"] for d in docs]
    if len(set(nomes)) != len(nomes):
        raise SystemExit("Nomes de documento repetidos nos metadados; use o campo 'documento'.")
    fora = sorted(set(por_nome) - usados)
    if fora:
        print(f"⚠ Arquivos na pasta sem entrada nos metadados (ignorados): {fora}")
    return docs


def carregar_habilidades_em() -> list[dict]:
    dados = json.loads(ARQUIVO_BNCC.read_text(encoding="utf-8"))
    habs = [h for h in dados["habilidades"] if h["codigo"].startswith(ETAPA)]
    assert len(habs) == 209, f"Esperadas 209 habilidades EM, encontradas {len(habs)}"
    return habs


# ── Método 1: e5 (pipeline atual) ────────────────────────────────────────────

def metodo_e5(docs: list[dict]) -> tuple[dict, dict]:
    e5.ARQUIVO_EMBEDDINGS = str(ARQUIVO_EMB_E5)
    tokenizer, model, device = e5.carregar_modelo()
    bncc = e5.carregar_embeddings_bncc()
    saida = {}
    for d in docs:
        print(f"\n── e5 · {d['documento']}")
        r = e5.pipeline(texto=d["texto"], titulo=d["titulo"], resumo=d["resumo"],
                        tokenizer=tokenizer, model=model, device=device,
                        bncc=bncc, etapas=[ETAPA])
        saida[d["documento"]] = [(str(h["codigo"]), float(h["confianca"]))
                                 for h in r["habilidades"][:TOP_N]]
    info = {"modelo": e5.MODELO, "revisao": getattr(model.config, "_commit_hash", None),
            "chunk_size": e5.CHUNK_SIZE, "chunk_overlap": e5.CHUNK_OVERLAP,
            "top_chunks": e5.TOP_CHUNKS, "peso_chunks": e5.PESO_CHUNKS,
            "peso_resumo": e5.PESO_RESUMO, "vetores_habilidades": str(ARQUIVO_EMB_E5.name)}
    del model
    return saida, info


# ── Método 2: STS (reprodução do commit 6753f9b) ─────────────────────────────

def _mean_pooling(output, mask):
    m = mask.unsqueeze(-1).float()
    return (output.last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1e-9)


def _sts_embeddings(textos, tok, model, device) -> np.ndarray:
    vets = []
    for i in range(0, len(textos), STS_BATCH):
        enc = tok(textos[i:i + STS_BATCH], padding=True, truncation=True,
                  max_length=STS_MAX_TOKENS, return_tensors="pt").to(device)
        with torch.no_grad():
            vets.append(_mean_pooling(model(**enc), enc["attention_mask"]).cpu().numpy())
    return np.vstack(vets)


def _sts_chunks(texto, tok) -> list[str]:
    tokens = tok.encode(texto, add_special_tokens=False)
    chunks, inicio = [], 0
    while inicio < len(tokens):
        fim = min(inicio + STS_CHUNK_SIZE, len(tokens))
        chunks.append(tok.decode(tokens[inicio:fim], skip_special_tokens=True))
        if fim == len(tokens):
            break
        inicio += STS_CHUNK_SIZE - STS_CHUNK_OVERLAP
    return chunks


def _cosseno(v1, v2) -> float:
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    return 0.0 if n1 == 0 or n2 == 0 else float(np.dot(v1, v2) / (n1 * n2))


def metodo_sts(docs: list[dict], habs: list[dict]) -> tuple[dict, dict]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nCarregando {STS_MODELO} em {device} ...")
    tok = AutoTokenizer.from_pretrained(STS_MODELO)
    model = AutoModel.from_pretrained(STS_MODELO).to(device).eval()

    print("Vetorizando as 209 habilidades EM (texto_embedding, sem prefixo) ...")
    emb_hab = _sts_embeddings([h["texto_embedding"] for h in habs], tok, model, device)
    codigos = [h["codigo"] for h in habs]

    saida = {}
    for d in docs:
        print(f"── STS · {d['documento']}")
        vetores, pesos = [], []
        chunks = _sts_chunks(d["texto"], tok)
        if chunks:   # representação 1: média dos vetores dos chunks
            vetores.append(np.mean([_sts_embeddings([c], tok, model, device)[0] for c in chunks], axis=0))
            pesos.append(STS_PESO_CHUNKS)
        resumo = " ".join(filter(None, [d["titulo"], d["resumo"]])).strip()
        if resumo:   # representação 2: título + resumo num único vetor (truncado em 512)
            vetores.append(_sts_embeddings([resumo], tok, model, device)[0])
            pesos.append(STS_PESO_RESUMO)
        pesos = np.array(pesos) / sum(pesos)
        vetor = sum(p * v for p, v in zip(pesos, vetores))   # média ponderada dos vetores
        scores = [(_cosseno(vetor, e), i) for i, e in enumerate(emb_hab)]
        scores.sort(reverse=True)
        saida[d["documento"]] = [(codigos[i], s) for s, i in scores[:TOP_N]]

    info = {"modelo": STS_MODELO, "revisao": getattr(model.config, "_commit_hash", None),
            "chunk_size": STS_CHUNK_SIZE, "chunk_overlap": STS_CHUNK_OVERLAP,
            "max_tokens": STS_MAX_TOKENS, "peso_chunks": STS_PESO_CHUNKS,
            "peso_resumo": STS_PESO_RESUMO,
            "referencia": "scripts/classificar_documento.py e gerar_embeddings_bncc.py no commit 6753f9b"}
    del model
    return saida, info


# ── Método 3: TF-IDF ─────────────────────────────────────────────────────────

def texto_entrada(d: dict) -> str:
    return " ".join(filter(None, [d["titulo"], d["resumo"], d["texto"]]))


def metodo_tfidf(docs: list[dict], habs: list[dict]) -> tuple[dict, dict]:
    textos_hab = [h["texto_embedding"] for h in habs]
    textos_doc = [texto_entrada(d) for d in docs]
    vec = TfidfVectorizer(lowercase=True, strip_accents="unicode", stop_words=STOPWORDS_PT,
                          token_pattern=r"(?u)\b[^\W\d_]{2,}\b", sublinear_tf=True, norm="l2")
    vec.fit(textos_hab + textos_doc)        # IDF sobre habilidades EM + documentos
    H = vec.transform(textos_hab)
    D = vec.transform(textos_doc)
    S = (D @ H.T).toarray()                 # vetores já normalizados → cosseno
    codigos = [h["codigo"] for h in habs]
    saida = {}
    for d, s in zip(docs, S):
        ordem = np.argsort(-s, kind="stable")[:TOP_N]
        saida[d["documento"]] = [(codigos[i], float(s[i])) for i in ordem]
    info = {"vetorizador": "sklearn TfidfVectorizer", "lowercase": True,
            "strip_accents": "unicode", "stopwords": f"lista própria ({len(STOPWORDS_PT)} palavras)",
            "token_pattern": r"(?u)\b[^\W\d_]{2,}\b", "sublinear_tf": True, "norm": "l2",
            "idf_ajustado_em": "209 habilidades EM + documentos",
            "texto_habilidade": "texto_embedding", "texto_documento": "título + resumo + texto",
            "vocabulario": len(vec.vocabulary_)}
    return saida, info


# ── Saídas ───────────────────────────────────────────────────────────────────

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pasta", required=True, type=Path, help="Pasta com os documentos (PDF, DOCX, TXT)")
    ap.add_argument("--metadados", type=Path, help="JSON com título e resumo por arquivo")
    ap.add_argument("--saida", type=Path, default=PASTA_SAIDA, help="Pasta de saída")
    args = ap.parse_args()
    saida = args.saida

    habs = carregar_habilidades_em()
    hab_por_cod = {h["codigo"]: h for h in habs}
    docs = carregar_documentos(args.pasta, args.metadados)
    print(f"{len(docs)} documento(s); {sum(bool(d['titulo'] or d['resumo']) for d in docs)} com título/resumo.")
    vazios = [d["documento"] for d in docs if not d["texto"].strip()]
    if vazios:
        print(f"⚠ Sem texto extraído (PDF escaneado?): {vazios}")

    resultados, info = {}, {}
    resultados["TF-IDF"], info["TF-IDF"] = metodo_tfidf(docs, habs)
    resultados["STS"], info["STS"] = metodo_sts(docs, habs)
    resultados["e5"], info["e5"] = metodo_e5(docs)
    metodos = ["e5", "STS", "TF-IDF"]

    saida.mkdir(parents=True, exist_ok=True)

    # Planilha completa
    linhas = []
    for d in docs:
        for m in metodos:
            for pos, (cod, sim) in enumerate(resultados[m][d["documento"]], 1):
                h = hab_por_cod[cod]
                linhas.append([d["documento"], m, pos, cod, fmt(sim), h["area"], h["descricao"], ""])
    escrever_csv(saida / "top5.csv",
                 ["documento", "método", "posição", "código", "similaridade", "área", "descrição", "relevante"],
                 linhas)

    # Planilha cega: um par (documento, habilidade) por linha, mesmo que mais de um
    # método o tenha recomendado; sem método, posição e similaridade (as escalas de
    # similaridade de cada método são diferentes e revelariam a origem).
    pares = sorted({(l[0], l[3]) for l in linhas})
    random.Random(SEMENTE).shuffle(pares)
    id_par = {p: f"A{i:03d}" for i, p in enumerate(pares, 1)}
    escrever_csv(saida / "top5_cego.csv",
                 ["id", "documento", "código", "área", "descrição", "relevante"],
                 [[id_par[p], p[0], p[1], hab_por_cod[p[1]]["area"], hab_por_cod[p[1]]["descricao"], ""]
                  for p in pares])
    escrever_csv(saida / "chave_cego.csv",
                 ["id", "documento", "código", "método", "posição", "similaridade"],
                 sorted([[id_par[(l[0], l[3])], l[0], l[3], l[1], l[2], l[4]] for l in linhas]))

    # Sobreposição léxica (para escolher exemplos sem palavras em comum)
    termos_doc = {d["documento"]: termos(texto_entrada(d)) for d in docs}
    escrever_csv(saida / "sobreposicao_lexica.csv",
                 ["documento", "código", "n_termos_em_comum", "termos_em_comum"],
                 [[doc, cod, len(c := sorted(termos_doc[doc] & termos(hab_por_cod[cod]["descricao"]))),
                   " ".join(c)] for doc, cod in sorted(pares)])

    manifesto = {
        "commit_codigo": commit_atual(),
        "etapa": ETAPA, "n_habilidades": len(habs), "top_n": TOP_N, "semente_embaralhamento": SEMENTE,
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
        "sklearn": __import__("sklearn").__version__,
        "metodos": info,
        "documentos": [{"documento": d["documento"], "arquivo": d["arquivo"], "sha256": d["sha256"], "paginas": d["paginas"],
                        "caracteres": len(d["texto"]),
                        "tem_titulo": bool(d["titulo"]), "tem_resumo": bool(d["resumo"])} for d in docs],
        "pares_unicos_avaliacao": len(pares), "linhas_planilha": len(linhas),
    }
    (saida / "manifesto.json").write_text(json.dumps(manifesto, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    print(f"\n{len(linhas)} linhas em top5.csv; {len(pares)} pares únicos em top5_cego.csv.")
    print(f"Saídas em {saida}")


if __name__ == "__main__":
    main()
