"""
app.py
Aplikasi Streamlit (Bento Grid Dashboard, palet biru-cyan halus & putih)
untuk Meringkas Dokumen dengan PageRank (TextRank).
Siap dideploy ke Streamlit Cloud dari repo textrank-PPW.
"""

import html as html_lib
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from textrank_engine import (
    SLIDE_EXAMPLE_TEXT,
    analyze_full_corpus,
    load_news_dataset,
    summarize_document,
)

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="TextRank Bento Dashboard — PageRank",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =============================================================================
# CUSTOM CSS: BENTO GRID + SOFT BLUE / CYAN-BLUE & WHITE
# =============================================================================
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(145deg, #f4faff 0%, #e0f2fe 52%, #ecfeff 100%);
        color: #0c2d48;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }
    .bento-header {
        background: rgba(255, 255, 255, 0.94);
        border: 1px solid #bae6fd;
        border-radius: 20px;
        padding: 18px 22px;
        box-shadow: 0 10px 28px -12px rgba(2, 132, 199, 0.16);
        margin-bottom: 16px;
    }
    .brand-pill {
        display: inline-block;
        background: linear-gradient(90deg, #e0f2fe, #cffafe);
        color: #0369a1;
        border: 1px solid #bae6fd;
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    .bento-card {
        background: rgba(255, 255, 255, 0.95);
        border: 1px solid #dbeafe;
        border-radius: 20px;
        padding: 18px 20px;
        box-shadow: 0 10px 26px -12px rgba(2, 132, 199, 0.14);
        margin-bottom: 14px;
    }
    .bento-hero {
        background: linear-gradient(135deg, #ffffff 0%, #f0f9ff 100%);
        border: 1px solid #bae6fd;
        border-radius: 20px;
        padding: 18px 20px;
        box-shadow: 0 10px 26px -12px rgba(2, 132, 199, 0.16);
        margin-bottom: 14px;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 12px;
        margin-bottom: 14px;
    }
    .kpi-tile {
        background: rgba(255, 255, 255, 0.95);
        border: 1px solid #dbeafe;
        border-top: 3px solid #06b6d4;
        border-radius: 16px;
        padding: 12px 14px;
        box-shadow: 0 8px 20px -12px rgba(2, 132, 199, 0.16);
    }
    .kpi-val {
        font-size: 24px;
        font-weight: 800;
        color: #0369a1;
        line-height: 1.15;
    }
    .kpi-lbl {
        font-size: 12px;
        color: #4b6b88;
        margin-top: 4px;
    }
    .summary-box {
        background: #ffffff;
        border: 1px solid #bae6fd;
        border-left: 5px solid #06b6d4;
        border-radius: 14px;
        padding: 14px 16px;
        line-height: 1.7;
        font-size: 14.5px;
        color: #0c2d48;
    }
    .badge-cyan {
        display: inline-block;
        background: linear-gradient(135deg, #0284c7, #06b6d4);
        color: #ffffff;
        font-weight: 600;
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 12px;
    }
    .sent-chip {
        display: inline;
        padding: 2px 5px;
        border-radius: 6px;
    }
    .sent-selected {
        background: #e0f2fe;
        border-bottom: 2px solid #0284c7;
        color: #075985;
        font-weight: 600;
    }
    .sent-removed {
        opacity: 0.5;
        text-decoration: line-through dotted;
    }
    /* Soft Bento look on native Streamlit bordered containers */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.94);
        border: 1px solid #dbeafe !important;
        border-radius: 20px !important;
        box-shadow: 0 10px 26px -12px rgba(2, 132, 199, 0.14);
        padding: 4px 6px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255, 255, 255, 0.85);
        padding: 6px;
        border-radius: 14px;
        border: 1px solid #dbeafe;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 8px 16px;
        font-weight: 600;
        color: #4b6b88;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #0284c7, #06b6d4) !important;
        color: #ffffff !important;
    }
    @media (max-width: 900px) {
        .kpi-grid { grid-template-columns: repeat(2, 1fr); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    return load_news_dataset(BASE_DIR)


@st.cache_data(show_spinner="Menghitung graf kalimat seluruh 200 berita...")
def get_corpus_analysis(threshold: float) -> dict:
    df = get_dataset()
    return analyze_full_corpus(df, threshold=threshold, top_n=15, graph_limit=100)


def _node_palette(score: float, max_score: float, selected: bool) -> dict:
    if selected:
        return {"background": "#0284c7", "border": "#0c4a6e"}
    ratio = (score / max_score) if max_score > 0 else 0.0
    if ratio >= 0.7:
        return {"background": "#22d3ee", "border": "#0e7490"}
    if ratio >= 0.4:
        return {"background": "#67e8f9", "border": "#0891b2"}
    return {"background": "#bae6fd", "border": "#38bdf8"}


def render_vis_graph_html(
    nodes: list[dict],
    edges: list[dict],
    show_labels: bool = True,
    height: int = 470,
    corpus_mode: bool = False,
) -> str:
    """Merender graf Vis.js + inspektor klik simpul langsung di dalam frame."""
    vis_nodes = []
    if corpus_mode:
        for n in nodes:
            vis_nodes.append({
                "id": n["id"],
                "label": n["label"] if show_labels else "",
                "value": n["value"],
                "color": n["color"],
                "font": {"color": "#0c2d48", "size": 11},
                "title": n.get("title", ""),
                "_meta": {
                    "title": f"{n['id']} (Doc ID={n['doc_id']})",
                    "badge": n["category"],
                    "pagerank": f"{n['pagerank']:.6f}",
                    "degree": n["degree"],
                    "sentence": n["sentence"],
                },
            })
    else:
        max_pr = max((n["pagerank"] for n in nodes), default=1.0)
        for n in nodes:
            vis_nodes.append({
                "id": n["id"],
                "label": n["label"] if show_labels else "",
                "value": n["value"],
                "color": _node_palette(n["pagerank"], max_pr, n["selected"]),
                "borderWidth": 3 if n["selected"] else 1.5,
                "font": {"color": "#0c2d48", "size": 13, "bold": bool(n["selected"])},
                "title": n.get("title", ""),
                "_meta": {
                    "title": f"{n['id']} (Rank #{n['rank']})",
                    "badge": "Dipilih" if n["selected"] else "Pendukung",
                    "pagerank": f"{n['pagerank']:.4f}",
                    "degree": n["degree"],
                    "sentence": n["sentence"],
                },
            })

    vis_edges = [
        {
            "from": e["from"],
            "to": e["to"],
            "value": e.get("value", 2),
            "weight": e.get("weight", 0),
            "color": {"color": "#bae6fd", "highlight": "#0284c7", "hover": "#06b6d4"},
            "title": e.get("title", ""),
        }
        for e in edges
    ]

    nodes_json = json.dumps(vis_nodes, ensure_ascii=False)
    edges_json = json.dumps(vis_edges, ensure_ascii=False)

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
      <style>
        body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; color:#0c2d48; background:transparent; }}
        .wrap {{ display:grid; grid-template-columns: 1fr 290px; gap:12px; }}
        #net {{ height:{height}px; background:linear-gradient(180deg,#ffffff 0%,#f8fcff 100%); border:1px solid #dbeafe; border-radius:16px; }}
        .panel {{ height:{height}px; overflow-y:auto; background:linear-gradient(135deg,#f0f9ff 0%,#e0f2fe 100%); border:1px solid #bae6fd; border-radius:16px; padding:14px; font-size:12.5px; }}
        .badge {{ display:inline-block; background:#0284c7; color:#fff; border-radius:999px; padding:2px 9px; font-size:11px; font-weight:600; }}
        .sent {{ background:#ffffff; border:1px solid #dbeafe; border-radius:10px; padding:9px; margin:8px 0; line-height:1.5; }}
        .conn {{ border-top:1px solid #bae6fd; padding:7px 0; }}
        .sim {{ float:right; background:#cffafe; color:#0e7490; border-radius:6px; padding:1px 6px; font-weight:700; font-size:11px; }}
        @media (max-width: 780px) {{
          .wrap {{ grid-template-columns: 1fr; }}
          .panel {{ height:auto; max-height:260px; }}
        }}
      </style>
    </head>
    <body>
      <div class="wrap">
        <div id="net"></div>
        <div class="panel" id="info">
          <b>Detail Node Kalimat</b>
          <p style="color:#4b6b88;margin-top:6px;">Menampilkan <b>{len(vis_nodes)}</b> node dan <b>{len(vis_edges)}</b> sisi. Klik salah satu titik di graf untuk melihat isi kalimat dan kemiripan pasangannya.</p>
        </div>
      </div>
      <script>
        const rawNodes = {nodes_json};
        const rawEdges = {edges_json};
        const nodeMap = Object.fromEntries(rawNodes.map(n => [n.id, n]));
        const container = document.getElementById("net");
        const net = new vis.Network(
          container,
          {{ nodes: new vis.DataSet(rawNodes), edges: new vis.DataSet(rawEdges) }},
          {{
            interaction: {{ hover: true, tooltipDelay: 120 }},
            physics: {{
              barnesHut: {{ gravitationalConstant: -3600, centralGravity: 0.35, springLength: 120, springConstant: 0.05 }},
              stabilization: {{ iterations: 120 }}
            }},
            nodes: {{ shape: "dot" }},
            edges: {{ smooth: {{ type: "continuous" }} }}
          }}
        );
        function esc(s) {{
          return String(s||"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
        }}
        net.on("click", params => {{
          if (!params.nodes.length) return;
          const n = nodeMap[params.nodes[0]];
          const conns = rawEdges.filter(e => e.from === n.id || e.to === n.id).sort((a,b) => b.weight - a.weight).slice(0, 15);
          const connHtml = conns.map(e => {{
            const oid = e.from === n.id ? e.to : e.from;
            const onode = nodeMap[oid];
            return `<div class="conn"><span class="sim">sim ${{Number(e.weight).toFixed(4)}}</span><b>${{esc(oid)}}</b><div style="color:#47627d;margin-top:3px;">${{esc(onode ? onode._meta.sentence : "")}}</div></div>`;
          }}).join("");
          document.getElementById("info").innerHTML = `
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <b>${{esc(n._meta.title)}}</b>
              <span class="badge">${{esc(n._meta.badge)}}</span>
            </div>
            <div style="margin-top:6px;color:#4b6b88;">PageRank: <b>${{n._meta.pagerank}}</b> &middot; Degree: <b>${{n._meta.degree}}</b></div>
            <div class="sent">${{esc(n._meta.sentence)}}</div>
            <div style="font-weight:700;margin-bottom:4px;">Terhubung (${{conns.length}}):</div>
            ${{connHtml || '<div style="color:#4b6b88;">Tidak ada koneksi.</div>'}}
          `;
        }});
      </script>
    </body>
    </html>
    """


# =============================================================================
# LOAD DATASET & HEADER BENTO
# =============================================================================
df_news = get_dataset()

st.markdown(
    """
    <div class="bento-header">
      <span class="brand-pill">Week 15–16 &middot; TextRank Bento</span>
      <h2 style="margin:6px 0 2px;font-weight:800;color:#0c2d48;">Peringkasan Dokumen dengan PageRank</h2>
      <div style="font-size:13px;color:#4b6b88;">Pecah Kalimat &rarr; TF-IDF &rarr; Cosine Similarity (diagonal=0) &rarr; PageRank (d=0.85) &rarr; Ringkasan Terurut</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# ROW 1: KONTROL BENTO (KIRI) + KPI & RINGKASAN (KANAN)
# =============================================================================
col_ctrl, col_main = st.columns([4, 8], gap="medium")

with col_ctrl:
    with st.container(border=True):
        st.markdown("#### Kontrol Analisis")
        mode = st.radio(
            "Sumber Dokumen",
            options=["200 Berita", "Contoh PPT", "Teks Bebas"],
            horizontal=True,
        )

        selected_label = "Contoh PPT (5 Kalimat)"
        selected_id_label = "Slide 7"
        raw_text = SLIDE_EXAMPLE_TEXT

        if mode == "200 Berita":
            if df_news.empty:
                st.warning("File dataset_berita_detik.csv tidak ditemukan; beralih ke Contoh PPT.")
            else:
                cat = st.selectbox("Filter Kategori", ["Semua", "Sport", "Finance"])
                df_sub = df_news if cat == "Semua" else df_news[df_news["label"] == cat]
                options_ids = df_sub["ID"].astype(int).tolist()
                default_idx = options_ids.index(9) if 9 in options_ids else 0
                id_map = {
                    int(r["ID"]): f"ID={int(r['ID'])} [{r['label']}] — {str(r['Isi berita'])[:42].replace(chr(10), ' ')}..."
                    for _, r in df_sub.iterrows()
                }
                chosen_id = st.selectbox(
                    "Pilih Berita (dataset_berita_detik.csv)",
                    options=options_ids,
                    index=default_idx,
                    format_func=lambda x: id_map.get(x, str(x)),
                )
                row_sel = df_sub[df_sub["ID"].astype(int) == chosen_id].iloc[0]
                raw_text = str(row_sel["Isi berita"])
                selected_id_label = f"ID={int(chosen_id)}"
                selected_label = str(row_sel["label"])
        elif mode == "Teks Bebas":
            raw_text = st.text_area(
                "Tempel / Ketik Paragraf Berita",
                value=SLIDE_EXAMPLE_TEXT,
                height=150,
            )
            selected_id_label = "Custom"
            selected_label = "Teks Bebas"

        top_k = st.slider("Jumlah Kalimat Ringkasan (Top-K)", min_value=1, max_value=8, value=3)
        threshold = st.slider("Ambang Cosine Similarity", min_value=0.0, max_value=0.50, value=0.20, step=0.05)
        remove_isolates = st.checkbox("Hapus node sendirian (tanpa garis)", value=True)
        use_stopwords = st.checkbox("Buang kata hubung (stopword)", value=False)
        show_labels = st.checkbox("Tampilkan label node (K1, K2, ...)", value=True)

res = summarize_document(
    text=raw_text,
    top_k=top_k,
    threshold=threshold,
    remove_isolates=remove_isolates,
    use_stopwords=use_stopwords,
)

with col_main:
    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-tile"><div class="kpi-val">{res['total_sentences']}</div><div class="kpi-lbl">Total Kalimat</div></div>
          <div class="kpi-tile"><div class="kpi-val">{res['connected_nodes']}</div><div class="kpi-lbl">Node Aktif</div></div>
          <div class="kpi-tile"><div class="kpi-val">{len(res['removed_isolates']) if remove_isolates else 0}</div><div class="kpi-lbl">Node Dihapus</div></div>
          <div class="kpi-tile"><div class="kpi-val">{res['edge_count']}</div><div class="kpi-lbl">Sisi (Edge)</div></div>
          <div class="kpi-tile"><div class="kpi-val">{res['vocab_size']}</div><div class="kpi-lbl">Kosakata</div></div>
        </div>
        <div class="bento-hero">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
            <div style="font-size:16px;font-weight:700;">Ringkasan Ekstraktif Terurut &mdash; {html_lib.escape(selected_id_label)} ({html_lib.escape(selected_label)})</div>
            <span class="badge-cyan">{html_lib.escape(res['summary_order'])}</span>
          </div>
          <div style="font-size:12.5px;color:#4b6b88;margin-bottom:10px;">Kalimat ber-PageRank tertinggi dipilih otomatis lalu disusun ulang mengikuti urutan asli dalam teks.</div>
          <div class="summary-box">{html_lib.escape(res['summary_text'] or 'Tidak ada kalimat terhubung pada ambang batas ini. Turunkan Ambang Cosine Similarity.')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# =============================================================================
# TABS: 1) GRAF & TEKS HIGHLIGHT  2) TABEL & MATRIKS  3) KORPUS 200 BERITA
# =============================================================================
tab_graf, tab_tabel, tab_korpus = st.tabs([
    "Ringkasan & Graf Kalimat",
    "Tabel PageRank & Matriks Cosine",
    "Korpus 200 Berita",
])

with tab_graf:
    with st.container(border=True):
        st.markdown("#### Graf Kemiripan Kalimat")
        st.caption("Biru tua = Dipilih (Top-K) · Biru muda/cyan = Pendukung · Ukuran titik mengikuti skor PageRank.")
        if res["graph"]["nodes"]:
            graph_html = render_vis_graph_html(
                res["graph"]["nodes"],
                res["graph"]["edges"],
                show_labels=show_labels,
                height=470,
                corpus_mode=False,
            )
            components.html(graph_html, height=495)
        else:
            st.info("Tidak ada node terhubung pada ambang similarity saat ini. Coba turunkan slider Ambang Cosine Similarity.")

    chips = []
    for s in res["sentences_original"]:
        cls = "sent-chip sent-selected" if s["selected"] else ("sent-chip sent-removed" if s["removed"] else "sent-chip")
        chips.append(
            f'<span class="{cls}" title="{html_lib.escape(s["node"])} (PR={s["pagerank"]})">'
            f'<b>[{html_lib.escape(s["node"])}]</b> {html_lib.escape(s["kalimat"])}</span>'
        )
    st.markdown(
        f"""
        <div class="bento-card">
          <div style="font-size:15.5px;font-weight:700;margin-bottom:3px;">Teks Asli Berita (Kalimat Ringkasan Ditandai Biru Cyan)</div>
          <div style="font-size:12.5px;color:#4b6b88;margin-bottom:10px;">Teks biru bergaris bawah adalah kalimat terpilih; teks redup bercoret adalah node sendirian yang terhapus.</div>
          <div style="line-height:1.9;">{' '.join(chips)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab_tabel:
    with st.container(border=True):
        st.markdown("#### Peringkat PageRank Kalimat (Slide 12)")
        if res["ranking"]:
            df_rank = pd.DataFrame(res["ranking"])[["rank", "node", "kalimat", "pagerank", "degree", "decision"]]
            df_rank.columns = ["Peringkat", "Kode", "Kalimat", "Skor PageRank", "Degree", "Keputusan"]
            st.dataframe(df_rank, use_container_width=True, hide_index=True)
        else:
            st.info("Tidak ada kalimat pada ambang batas saat ini.")

    with st.container(border=True):
        st.markdown("#### Matriks Cosine Similarity (Diagonal = 0)")
        st.caption("Sel biru menandakan pasangan kalimat dengan kemiripan >= ambang batas.")
        mat = res["matrix"]
        if mat["labels"]:
            df_mat = pd.DataFrame(mat["rows"], index=mat["labels"], columns=mat["labels"])

            def _hl_matrix(val):
                if isinstance(val, (int, float)) and val >= threshold and val > 0:
                    return "background-color: #cffafe; color: #0369a1; font-weight: bold;"
                return ""

            st.dataframe(df_mat.style.format("{:.2f}").map(_hl_matrix), use_container_width=True)
        else:
            st.info("Matriks kosong.")

with tab_korpus:
    if df_news.empty:
        st.warning("Dataset 200 berita belum tersedia.")
    else:
        thr_corp = max(0.05, float(threshold))
        corp = get_corpus_analysis(thr_corp)
        st.markdown(
            f"""
            <div class="bento-card">
              <div style="font-size:15.5px;font-weight:700;margin-bottom:4px;">Graf Kalimat Lintas 200 Berita (Maks 100 Node Tertinggi)</div>
              <div style="font-size:13px;color:#4b6b88;">
                Total dokumen: <b>{corp['total_docs']}</b> &middot; Total kalimat: <b>{corp['total_sentences']}</b> &middot;
                Node aktif: <b>{corp['connected_nodes']}</b> (isolasi dihapus: {corp['removed_isolates']}) &middot;
                Total edge (sim &ge; {thr_corp:.2f}): <b>{corp['edge_count']}</b><br/>
                <span style="color:#0284c7;font-weight:700;">● Biru Tua = Sport</span> &nbsp;&nbsp;
                <span style="color:#06b6d4;font-weight:700;">● Cyan = Finance</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if corp["graph"]["nodes"]:
            corp_html = render_vis_graph_html(
                corp["graph"]["nodes"],
                corp["graph"]["edges"],
                show_labels=show_labels,
                height=470,
                corpus_mode=True,
            )
            components.html(corp_html, height=495)

        with st.container(border=True):
            st.markdown("#### Top-15 Kalimat PageRank Tertinggi (Seluruh 200 Berita)")
            df_top_c = pd.DataFrame(corp["top_sentences"])
            if not df_top_c.empty:
                df_top_c = df_top_c[["node_id", "doc_id", "label", "pagerank", "degree", "kalimat"]]
                df_top_c.columns = ["Node", "Doc ID", "Kategori", "PageRank", "Degree", "Kalimat"]
                st.dataframe(df_top_c, use_container_width=True, hide_index=True)
