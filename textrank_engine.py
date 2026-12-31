"""
textrank_engine.py
Mesin TextRank (Peringkasan Dokumen Ekstraktif Berbasis Graf & PageRank)
Mengikuti alur Meringkas Dokumen dengan PageRank (TextRank / LexRank):
1. Pecah teks menjadi kalimat (node)
2. Vektorisasi TF-IDF (opsional: pembuangan kata hubung / stopword)
3. Hitung matriks Cosine Similarity dengan diagonal = 0 (tanpa self-loop)
4. Terapkan ambang batas similarity (misal 0.2) & opsional hapus node terisolasi
5. Hitung PageRank berbobot (alpha = 0.85)
6. Ambil Top-K kalimat dan susun kembali sesuai urutan asli dalam teks
"""

import re
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SLIDE_EXAMPLE_TEXT = (
    "Banjir Jakarta dipicu curah hujan tinggi dan drainase buruk. "
    "Curah hujan tinggi membuat sungai melampaui kapasitasnya. "
    "Drainase yang buruk dan tersumbat sampah memperparah banjir. "
    "Pemerintah menyiapkan pompa untuk mengatasi banjir Jakarta. "
    "Akhir pekan lalu warga mengadakan lomba memasak."
)

STOPWORDS_ID = sorted({
    "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "adalah",
    "ini", "itu", "atau", "juga", "akan", "dalam", "sebagai", "oleh", "tersebut",
    "karena", "agar", "bila", "bisa", "dapat", "telah", "sudah", "saat",
    "secara", "lebih", "namun", "tetapi", "serta", "hingga", "masih", "ada",
    "hanya", "mereka", "kami", "kita", "ia", "dia", "tak", "tidak", "lagi",
    "setelah", "sebelum", "antara", "seperti", "para", "semua", "bagi",
})


def find_dataset_csv(base_dir: Path) -> Path | None:
    candidates = [
        base_dir / "dataset_berita_detik.csv",
        base_dir.parent / "dataset_berita_detik.csv",
        base_dir.parent / "data" / "dataset_berita_detik.csv",
    ]
    return next((p for p in candidates if p.exists()), None)


def load_news_dataset(base_dir: Path) -> pd.DataFrame:
    csv_path = find_dataset_csv(base_dir)
    if csv_path is None:
        return pd.DataFrame(columns=["ID", "Isi berita", "label"])
    df = pd.read_csv(csv_path).fillna("")
    return df


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return []
    parts = re.split(r'(?<=[.!?])\s+|(?<=[.!?]["”\'])\s+', cleaned)
    return [p.strip() for p in parts if len(p.strip()) >= 10]


def _score_color(score: float, max_score: float, selected: bool) -> str:
    if selected:
        return "#dc2626"  # merah menonjol untuk kalimat terpilih (Top-K)
    ratio = (score / max_score) if max_score > 0 else 0.0
    if ratio >= 0.7:
        return "#f97316"
    if ratio >= 0.4:
        return "#f59e0b"
    return "#3b82f6"


def summarize_document(
    text: str,
    top_k: int = 3,
    threshold: float = 0.2,
    remove_isolates: bool = True,
    use_stopwords: bool = False,
    alpha: float = 0.85,
) -> dict[str, Any]:
    sentences = split_sentences(text)
    total_sentences = len(sentences)

    if total_sentences == 0:
        return {
            "total_sentences": 0,
            "connected_nodes": 0,
            "removed_isolates": [],
            "edge_count": 0,
            "vocab_size": 0,
            "top_k": top_k,
            "threshold": threshold,
            "remove_isolates": remove_isolates,
            "use_stopwords": use_stopwords,
            "sentences_original": [],
            "ranking": [],
            "summary_sentences": [],
            "summary_text": "",
            "summary_order": "-",
            "graph": {"nodes": [], "edges": []},
            "matrix": {"labels": [], "rows": []},
            "top_edges": [],
        }

    node_labels = [f"K{i + 1}" for i in range(total_sentences)]

    try:
        vec = TfidfVectorizer(stop_words=STOPWORDS_ID if use_stopwords else None)
        tfidf_mat = vec.fit_transform(sentences)
    except ValueError:
        vec = TfidfVectorizer()
        tfidf_mat = vec.fit_transform(sentences)

    vocab_size = len(vec.get_feature_names_out())
    cos_sim = cosine_similarity(tfidf_mat)
    np.fill_diagonal(cos_sim, 0.0)  # Slide 5 & 13: tidak ada sisi ke diri sendiri

    G = nx.Graph()
    for idx, (nid, kal) in enumerate(zip(node_labels, sentences), start=1):
        G.add_node(nid, urutan=idx, kalimat=kal)

    edge_records = []
    for i in range(total_sentences):
        for j in range(i + 1, total_sentences):
            sim = float(cos_sim[i, j])
            if sim >= threshold:
                G.add_edge(node_labels[i], node_labels[j], weight=sim)
                edge_records.append({
                    "from": node_labels[i],
                    "to": node_labels[j],
                    "weight": round(sim, 4),
                    "from_text": sentences[i],
                    "to_text": sentences[j],
                })

    isolated_nodes = list(nx.isolates(G))
    if remove_isolates and isolated_nodes:
        G.remove_nodes_from(isolated_nodes)

    if G.number_of_nodes() > 0:
        if G.number_of_edges() > 0:
            pr_scores = nx.pagerank(G, alpha=alpha, weight="weight")
        else:
            uniform = 1.0 / G.number_of_nodes()
            pr_scores = {n: uniform for n in G.nodes()}
    else:
        pr_scores = {}

    ranking = []
    for nid in G.nodes():
        ranking.append({
            "urutan": int(G.nodes[nid]["urutan"]),
            "node": nid,
            "kalimat": G.nodes[nid]["kalimat"],
            "pagerank": round(float(pr_scores.get(nid, 0.0)), 4),
            "degree": int(G.degree(nid)),
        })

    ranking.sort(key=lambda r: (-r["pagerank"], -r["degree"], r["urutan"]))
    eff_k = max(1, min(int(top_k), len(ranking))) if ranking else 0
    selected_nodes = set()
    for rank_idx, row in enumerate(ranking, start=1):
        row["rank"] = rank_idx
        is_sel = rank_idx <= eff_k
        row["selected"] = is_sel
        row["decision"] = "Dipilih" if is_sel else "Tidak dipilih"
        if is_sel:
            selected_nodes.add(row["node"])

    # Susun Top-K sesuai urutan asli kalimat dalam teks (Slide 4 & 13)
    summary_sentences = sorted(
        [r for r in ranking if r["selected"]],
        key=lambda r: r["urutan"],
    )
    summary_text = " ".join(r["kalimat"] for r in summary_sentences)
    summary_order = " -> ".join(r["node"] for r in summary_sentences) if summary_sentences else "-"

    sentences_original = [
        {
            "urutan": idx + 1,
            "node": node_labels[idx],
            "kalimat": sentences[idx],
            "selected": node_labels[idx] in selected_nodes,
            "removed": remove_isolates and (node_labels[idx] in isolated_nodes),
            "pagerank": round(float(pr_scores.get(node_labels[idx], 0.0)), 4),
        }
        for idx in range(total_sentences)
    ]

    max_pr = max((r["pagerank"] for r in ranking), default=1.0)
    vis_nodes = []
    for r in ranking:
        nid = r["node"]
        is_sel = r["selected"]
        vis_nodes.append({
            "id": nid,
            "label": nid,
            "urutan": r["urutan"],
            "rank": r["rank"],
            "sentence": r["kalimat"],
            "pagerank": r["pagerank"],
            "degree": r["degree"],
            "selected": is_sel,
            "value": 14 + (26 * (r["pagerank"] / max_pr) if max_pr > 0 else 10),
            "color": {
                "background": _score_color(r["pagerank"], max_pr, is_sel),
                "border": "#7f1d1d" if is_sel else "#ffffff",
            },
            "borderWidth": 3 if is_sel else 1.5,
            "title": f"{nid} (Rank #{r['rank']}, PR={r['pagerank']})\n{r['kalimat'][:120]}",
        })

    edge_records.sort(key=lambda e: e["weight"], reverse=True)
    vis_edges = [
        {
            "from": e["from"],
            "to": e["to"],
            "weight": e["weight"],
            "value": max(1.0, e["weight"] * 8.0),
            "color": {"color": "#94a3b8", "highlight": "#dc2626"},
            "title": f"{e['from']} ↔ {e['to']} | Cosine Similarity = {e['weight']}",
        }
        for e in edge_records
    ]

    # Matriks Cosine Similarity (maks 35x35 agar tabel UI ringan)
    mat_limit = min(total_sentences, 35)
    matrix_labels = node_labels[:mat_limit]
    matrix_rows = [
        [round(float(cos_sim[i, j]), 3) for j in range(mat_limit)]
        for i in range(mat_limit)
    ]

    return {
        "total_sentences": total_sentences,
        "connected_nodes": G.number_of_nodes(),
        "removed_isolates": isolated_nodes,
        "edge_count": G.number_of_edges(),
        "vocab_size": vocab_size,
        "top_k": eff_k,
        "threshold": round(float(threshold), 2),
        "remove_isolates": remove_isolates,
        "use_stopwords": use_stopwords,
        "sentences_original": sentences_original,
        "ranking": ranking,
        "summary_sentences": summary_sentences,
        "summary_text": summary_text,
        "summary_order": summary_order,
        "graph": {"nodes": vis_nodes, "edges": vis_edges},
        "matrix": {
            "labels": matrix_labels,
            "rows": matrix_rows,
            "truncated": total_sentences > mat_limit,
        },
        "top_edges": edge_records[:50],
    }


def analyze_full_corpus(
    df: pd.DataFrame,
    threshold: float = 0.2,
    top_n: int = 15,
    graph_limit: int = 100,
) -> dict[str, Any]:
    if df.empty:
        return {
            "total_docs": 0,
            "total_sentences": 0,
            "connected_nodes": 0,
            "removed_isolates": 0,
            "edge_count": 0,
            "top_sentences": [],
            "graph": {"nodes": [], "edges": []},
        }

    rows = []
    for _, r in df.iterrows():
        sents = split_sentences(r["Isi berita"])
        for k, s in enumerate(sents, start=1):
            rows.append({
                "doc_id": int(r["ID"]),
                "label": str(r["label"]),
                "node_id": f"D{r['ID']}_K{k}",
                "kalimat": s,
            })

    df_s = pd.DataFrame(rows)
    X = TfidfVectorizer().fit_transform(df_s["kalimat"])
    sim = cosine_similarity(X)

    G = nx.Graph()
    nids = df_s["node_id"].tolist()
    G.add_nodes_from(nids)
    ii, jj = np.where(np.triu(sim, k=1) >= threshold)
    G.add_weighted_edges_from((nids[i], nids[j], float(sim[i, j])) for i, j in zip(ii, jj))

    isolates = list(nx.isolates(G))
    G.remove_nodes_from(isolates)

    pr = nx.pagerank(G, alpha=0.85, weight="weight") if G.number_of_nodes() > 0 else {}
    deg = dict(G.degree())
    df_conn = df_s[df_s["node_id"].isin(G.nodes())].copy()
    df_conn["pagerank"] = df_conn["node_id"].map(pr).round(6)
    df_conn["degree"] = df_conn["node_id"].map(deg)
    sorted_conn = df_conn.sort_values("pagerank", ascending=False)
    top_df = sorted_conn.head(top_n)

    # Subgraf interaktif maksimal graph_limit (100) node ber-PageRank tertinggi
    top_graph_df = sorted_conn.head(graph_limit)
    sub_ids = top_graph_df["node_id"].tolist()
    sub_G = G.subgraph(sub_ids).copy()
    sub_G.remove_nodes_from(list(nx.isolates(sub_G)))

    row_map = top_graph_df.set_index("node_id").to_dict(orient="index")
    max_sub_pr = max((row_map[nid]["pagerank"] for nid in sub_G.nodes()), default=1e-6)
    sub_nodes = []
    for nid in sub_G.nodes():
        info = row_map[nid]
        is_sport = str(info["label"]).lower() == "sport"
        sub_nodes.append({
            "id": nid,
            "label": nid,
            "doc_id": int(info["doc_id"]),
            "category": str(info["label"]),
            "sentence": str(info["kalimat"]),
            "pagerank": float(info["pagerank"]),
            "degree": int(info["degree"]),
            "sub_degree": int(sub_G.degree(nid)),
            "value": 10 + 24 * (info["pagerank"] / max_sub_pr if max_sub_pr > 0 else 0),
            "color": {
                "background": "#0284c7" if is_sport else "#06b6d4",
                "border": "#0c4a6e" if is_sport else "#155e75",
            },
            "title": f"{nid} [{info['label']}] PR={info['pagerank']}\n{str(info['kalimat'])[:110]}",
        })

    sub_edges = [
        {
            "from": u,
            "to": v,
            "weight": round(float(d["weight"]), 4),
            "value": max(1.0, float(d["weight"]) * 6.0),
            "color": {"color": "#bae6fd", "highlight": "#0284c7"},
            "title": f"{u} ↔ {v} | Cosine = {round(float(d['weight']), 4)}",
        }
        for u, v, d in sub_G.edges(data=True)
    ]

    return {
        "total_docs": int(len(df)),
        "total_sentences": int(len(df_s)),
        "connected_nodes": int(G.number_of_nodes()),
        "removed_isolates": int(len(isolates)),
        "edge_count": int(G.number_of_edges()),
        "top_sentences": top_df.to_dict(orient="records"),
        "graph": {"nodes": sub_nodes, "edges": sub_edges},
    }
