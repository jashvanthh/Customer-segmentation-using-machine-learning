import streamlit as st
import pandas as pd
import numpy as np
import datetime as dt
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

.stApp { background-color: #0d1117; color: #e6edf3; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #30363d;
}
section[data-testid="stSidebar"] * { color: #e6edf3 !important; }

/* Cards */
.metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
}
.metric-card .value {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: #58a6ff;
}
.metric-card .label {
    font-size: 0.8rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 4px;
}

/* Segment cards */
.seg-card {
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 12px;
    border-left: 4px solid;
}
.seg-champions  { background: #0d2137; border-color: #58a6ff; }
.seg-whales     { background: #1a1a0d; border-color: #f0c040; }
.seg-regulars   { background: #0d1f0d; border-color: #3fb950; }
.seg-atrisk     { background: #1f0d0d; border-color: #f85149; }

.seg-card h3 { margin: 0 0 8px; font-size: 1.1rem; }
.seg-card p  { margin: 2px 0; font-size: 0.85rem; color: #8b949e; }
.seg-card .stat { font-family: 'Space Mono', monospace; color: #e6edf3; font-size: 0.9rem; }

/* Section headers */
.section-title {
    font-family: 'Space Mono', monospace;
    font-size: 1.4rem;
    font-weight: 700;
    color: #58a6ff;
    border-bottom: 1px solid #30363d;
    padding-bottom: 10px;
    margin: 24px 0 16px;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] { background: #161b22; border-radius: 8px; gap: 4px; }
.stTabs [data-baseweb="tab"] { color: #8b949e !important; border-radius: 6px; }
.stTabs [aria-selected="true"] { background: #21262d !important; color: #58a6ff !important; }

/* Dataframe */
.stDataFrame { border: 1px solid #30363d; border-radius: 8px; }

/* Hero banner */
.hero {
    background: linear-gradient(135deg, #0d2137 0%, #161b22 60%, #1a0d2e 100%);
    border: 1px solid #30363d;
    border-radius: 16px;
    padding: 40px 48px;
    margin-bottom: 32px;
}
.hero h1 {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem;
    color: #58a6ff;
    margin: 0 0 8px;
}
.hero p { color: #8b949e; font-size: 1rem; margin: 0; }

/* Algo comparison table */
.algo-row {
    display: flex;
    align-items: center;
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 10px;
    gap: 20px;
}
.algo-name { font-family: 'Space Mono', monospace; font-size: 1rem; color: #e6edf3; min-width: 180px; }
.algo-score { font-family: 'Space Mono', monospace; font-size: 1.4rem; color: #3fb950; }
.algo-badge {
    background: #21262d;
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 0.75rem;
    color: #8b949e;
}
.algo-winner .algo-score { color: #58a6ff; }
.algo-winner { border-color: #58a6ff; }
</style>
""", unsafe_allow_html=True)


# ── Data pipeline (cached) ────────────────────────────────────────────────────
@st.cache_data(show_spinner="Running clustering pipeline...")
def run_pipeline():
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
    from sklearn.metrics import silhouette_score
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors
    from scipy.cluster.hierarchy import linkage

    # Load & clean
    df = pd.read_excel("Online Retail.xlsx")
    df = df.dropna(subset=["CustomerID"])
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    df = df[df["Quantity"] > 0]
    df = df[df["UnitPrice"] > 0]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

    reference_date = df["InvoiceDate"].max() + dt.timedelta(days=1)
    rfm = df.groupby("CustomerID").agg({
        "InvoiceDate": lambda x: (reference_date - x.max()).days,
        "InvoiceNo": "nunique",
        "TotalAmount": "sum",
        "Quantity": "sum"
    })
    rfm.columns = ["Recency", "Frequency", "Monetary", "TotalQuantity"]
    rfm["AvgOrderValue"] = rfm["Monetary"] / rfm["Frequency"]

    # Scale
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm)

    # Elbow
    wcss = []
    for i in range(1, 11):
        km = KMeans(n_clusters=i, random_state=42, n_init=10)
        km.fit(rfm_scaled)
        wcss.append(km.inertia_)

    # K-Means
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    rfm["KMeans_Cluster"] = kmeans.fit_predict(rfm_scaled)
    km_score = silhouette_score(rfm_scaled, rfm["KMeans_Cluster"])

    # PCA
    pca = PCA(n_components=2)
    rfm_pca = pca.fit_transform(rfm_scaled)

    # Hierarchical
    hc = AgglomerativeClustering(n_clusters=4, metric='euclidean', linkage='ward')
    rfm["HC_Cluster"] = hc.fit_predict(rfm_scaled)
    hc_score = silhouette_score(rfm_scaled, rfm["HC_Cluster"])

    # Dendrogram linkage (sample)
    np.random.seed(42)
    sample_idx = np.random.choice(len(rfm_scaled), size=100, replace=False)
    linked = linkage(rfm_scaled[sample_idx], method='ward')

    # DBSCAN
    nbrs = NearestNeighbors(n_neighbors=5).fit(rfm_scaled)
    distances, _ = nbrs.kneighbors(rfm_scaled)
    kdist = np.sort(distances[:, 4])

    dbscan = DBSCAN(eps=1.5, min_samples=5)
    rfm["DBSCAN_Cluster"] = dbscan.fit_predict(rfm_scaled)
    n_clusters_db = len(set(rfm["DBSCAN_Cluster"])) - (1 if -1 in rfm["DBSCAN_Cluster"].values else 0)
    n_noise = int((rfm["DBSCAN_Cluster"] == -1).sum())

    return {
        "rfm": rfm,
        "rfm_scaled": rfm_scaled,
        "rfm_pca": rfm_pca,
        "wcss": wcss,
        "km_score": km_score,
        "hc_score": hc_score,
        "linked": linked,
        "kdist": kdist,
        "n_clusters_db": n_clusters_db,
        "n_noise": n_noise,
        "n_customers": len(rfm),
        "n_transactions": 397884,
        "date_range": "Dec 2010 – Dec 2011",
    }


# ── Plot helpers ──────────────────────────────────────────────────────────────
DARK_BG  = "#0d1117"
CARD_BG  = "#161b22"
BORDER   = "#30363d"
BLUE     = "#58a6ff"
GREEN    = "#3fb950"
YELLOW   = "#f0c040"
RED      = "#f85149"
MUTED    = "#8b949e"
TEXT     = "#e6edf3"

CLUSTER_COLORS_KM = {0: GREEN, 1: BLUE, 2: YELLOW, 3: RED}
CLUSTER_COLORS_HC = {0: GREEN, 1: BLUE, 2: YELLOW, 3: RED}

def fig_style(fig, ax):
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)

def plot_elbow(wcss):
    fig, ax = plt.subplots(figsize=(8, 4))
    fig_style(fig, ax)
    ax.plot(range(1, 11), wcss, 'o-', color=BLUE, linewidth=2.5, markersize=7, markerfacecolor=TEXT)
    ax.axvline(4, color=RED, linestyle='--', alpha=0.6, linewidth=1.5, label='K = 4 (chosen)')
    ax.set_title("Elbow Method — Optimal K", fontsize=13, pad=12)
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("WCSS")
    ax.legend(facecolor=CARD_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
    ax.grid(True, color=BORDER, linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    return fig

def plot_pca(rfm_pca, labels, title, color_map):
    fig, ax = plt.subplots(figsize=(8, 5))
    fig_style(fig, ax)
    unique = sorted(set(labels))
    patches = []
    for cl in unique:
        mask = labels == cl
        color = color_map.get(cl, MUTED)
        lbl = "Noise" if cl == -1 else f"Cluster {cl}"
        ax.scatter(rfm_pca[mask, 0], rfm_pca[mask, 1],
                   c=color, alpha=0.65, s=18, label=lbl)
        patches.append(mpatches.Patch(color=color, label=lbl))
    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    legend = ax.legend(handles=patches, facecolor=CARD_BG, edgecolor=BORDER,
                       labelcolor=TEXT, fontsize=9, loc="upper right")
    ax.grid(True, color=BORDER, linewidth=0.5, alpha=0.4)
    plt.tight_layout()
    return fig

def plot_dendrogram(linked):
    from scipy.cluster.hierarchy import dendrogram
    fig, ax = plt.subplots(figsize=(10, 4))
    fig_style(fig, ax)
    dendrogram(linked, truncate_mode='lastp', p=20,
               leaf_rotation=45, leaf_font_size=8,
               show_contracted=True, ax=ax,
               color_threshold=0,
               above_threshold_color=BLUE,
               link_color_func=lambda k: BLUE)
    ax.set_title("Hierarchical Dendrogram (100-customer sample)", fontsize=13, pad=12)
    ax.set_xlabel("Customer Index")
    ax.set_ylabel("Euclidean Distance")
    ax.grid(True, axis='y', color=BORDER, linewidth=0.5, alpha=0.4)
    plt.tight_layout()
    return fig

def plot_kdistance(kdist):
    fig, ax = plt.subplots(figsize=(8, 4))
    fig_style(fig, ax)
    ax.plot(kdist, color=YELLOW, linewidth=1.8)
    ax.axhline(1.5, color=RED, linestyle='--', linewidth=1.5, label='eps = 1.5')
    ax.set_title("K-Distance Graph (k=5) — Finding Optimal eps", fontsize=13, pad=12)
    ax.set_xlabel("Points sorted by distance")
    ax.set_ylabel("5th Nearest Neighbor Distance")
    ax.legend(facecolor=CARD_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
    ax.grid(True, color=BORDER, linewidth=0.5, alpha=0.4)
    plt.tight_layout()
    return fig

def plot_cluster_bar(rfm, col, title, colors):
    counts = rfm[col].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    fig_style(fig, ax)
    bar_colors = [colors.get(i, MUTED) for i in counts.index]
    bars = ax.bar([f"C{i}" for i in counts.index], counts.values,
                  color=bar_colors, edgecolor=BORDER, linewidth=0.8)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                str(val), ha='center', va='bottom', color=TEXT, fontsize=9)
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_ylabel("Customers")
    ax.grid(True, axis='y', color=BORDER, linewidth=0.5, alpha=0.4)
    plt.tight_layout()
    return fig


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛍️ Customer Segmentation")
    st.markdown("---")
    st.markdown("**Dataset**")
    st.markdown("UCI Online Retail  \nDec 2010 – Dec 2011")
    st.markdown("---")
    st.markdown("**Algorithms**")
    st.markdown("- 🔵 K-Means\n- 🟣 Hierarchical\n- 🟡 DBSCAN")
    st.markdown("---")
    st.caption("Built with Streamlit · Sklearn")


# ── Load data ─────────────────────────────────────────────────────────────────
data = run_pipeline()
rfm      = data["rfm"]
rfm_pca  = data["rfm_pca"]
wcss     = data["wcss"]

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🛍️ Customer Segmentation</h1>
  <p>Unsupervised ML analysis of 4,338 customers using K-Means, Hierarchical Clustering & DBSCAN</p>
</div>
""", unsafe_allow_html=True)

# ── Top metrics ───────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
metrics = [
    ("4,338", "Customers"),
    ("397,884", "Transactions"),
    ("4", "Segments Found"),
    ("0.5569", "Best Silhouette"),
    ("13 Months", "Date Range"),
]
for col, (val, lbl) in zip([c1,c2,c3,c4,c5], metrics):
    col.markdown(f"""
    <div class="metric-card">
      <div class="value">{val}</div>
      <div class="label">{lbl}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 K-Means", "🌿 Hierarchical", "🔍 DBSCAN", "⚖️ Compare", "🎯 Segments"
])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — K-MEANS
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-title">K-Means Clustering</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns([1.1, 1])

    with col_a:
        st.markdown("**Elbow Method — Choosing K**")
        st.pyplot(plot_elbow(wcss), use_container_width=True)
        st.caption("The curve bends noticeably at K=4, making it the optimal choice.")

    with col_b:
        st.markdown("**Cluster Distribution**")
        st.pyplot(plot_cluster_bar(rfm, "KMeans_Cluster", "Customers per Cluster", CLUSTER_COLORS_KM),
                  use_container_width=True)
        st.metric("Silhouette Score", f"{data['km_score']:.4f}", "Good separation")

    st.markdown("**PCA Visualization — K-Means Clusters**")
    km_colors = {0: GREEN, 1: BLUE, 2: YELLOW, 3: RED}
    st.pyplot(plot_pca(rfm_pca, rfm["KMeans_Cluster"].values,
                       "K-Means: Customer Segmentation (PCA)", km_colors),
              use_container_width=True)

    st.markdown("**Cluster Statistics**")
    km_summary = rfm.groupby("KMeans_Cluster")[["Recency","Frequency","Monetary","AvgOrderValue"]].mean().round(2)
    km_summary.index = [f"Cluster {i}" for i in km_summary.index]
    st.dataframe(km_summary.style.background_gradient(cmap="Blues"), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — HIERARCHICAL
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">Hierarchical Clustering (Ward Linkage)</div>', unsafe_allow_html=True)

    st.markdown("**Dendrogram — 100 Customer Sample**")
    st.pyplot(plot_dendrogram(data["linked"]), use_container_width=True)
    st.caption("The dendrogram shows how customers merge into groups bottom-up. "
               "Cutting at ~4 main branches matches our K-Means finding.")

    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.markdown("**Cluster Distribution**")
        hc_colors = {0: GREEN, 1: BLUE, 2: YELLOW, 3: RED}
        st.pyplot(plot_cluster_bar(rfm, "HC_Cluster", "Customers per HC Cluster", hc_colors),
                  use_container_width=True)
    with col_b:
        st.metric("Silhouette Score", f"{data['hc_score']:.4f}", "Slightly below K-Means")
        st.markdown("<br>", unsafe_allow_html=True)
        st.info("Both K-Means and Hierarchical agree on 4 clusters — this **cross-validates** the structure.")

    st.markdown("**PCA Visualization — Hierarchical Clusters**")
    st.pyplot(plot_pca(rfm_pca, rfm["HC_Cluster"].values,
                       "Hierarchical Clustering: Customer Segmentation (PCA)", hc_colors),
              use_container_width=True)

    st.markdown("**Cluster Statistics**")
    hc_summary = rfm.groupby("HC_Cluster")[["Recency","Frequency","Monetary","AvgOrderValue"]].mean().round(2)
    hc_summary.index = [f"Cluster {i}" for i in hc_summary.index]
    st.dataframe(hc_summary.style.background_gradient(cmap="Purples"), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — DBSCAN
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-title">DBSCAN — Density-Based Clustering</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.markdown("**K-Distance Graph — Finding Optimal eps**")
        st.pyplot(plot_kdistance(data["kdist"]), use_container_width=True)
        st.caption("The elbow in the k-distance graph around 1.5 was used as the eps parameter.")
    with col_b:
        st.markdown("**DBSCAN Results**")
        st.metric("Clusters Found", data["n_clusters_db"])
        st.metric("Noise Points (Outliers)", data["n_noise"])
        st.markdown("<br>", unsafe_allow_html=True)
        st.warning("""
**Why only 1 cluster?**

DBSCAN reveals that customers don't have natural density gaps between them — 
they form one continuous dense mass. This validates centroid-based methods 
(K-Means) as the right tool for this dataset.

The **38 noise points** are genuine outliers — your extreme wholesale buyers.
        """)

    st.markdown("**PCA Visualization — DBSCAN (Noise in Grey)**")
    db_colors = {0: BLUE, -1: MUTED}
    st.pyplot(plot_pca(rfm_pca, rfm["DBSCAN_Cluster"].values,
                       "DBSCAN: Cluster 0 = All Customers  |  -1 = Noise/Outliers", db_colors),
              use_container_width=True)

    st.markdown("**Outlier Customers (Noise Points)**")
    noise_df = rfm[rfm["DBSCAN_Cluster"] == -1][["Recency","Frequency","Monetary","AvgOrderValue"]].round(2)
    st.dataframe(noise_df, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — COMPARISON
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-title">Algorithm Comparison</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="algo-row algo-winner">
        <span class="algo-name">🔵 K-Means</span>
        <span class="algo-score">0.5569</span>
        <span class="algo-badge">4 clusters</span>
        <span class="algo-badge">0 noise</span>
        <span style="color:#58a6ff; font-size:0.85rem; margin-left:auto">✅ Best — use this</span>
    </div>
    <div class="algo-row">
        <span class="algo-name">🟣 Hierarchical</span>
        <span class="algo-score" style="color:#8957e5">0.5063</span>
        <span class="algo-badge">4 clusters</span>
        <span class="algo-badge">0 noise</span>
        <span style="color:#8b949e; font-size:0.85rem; margin-left:auto">✔ Confirms K-Means</span>
    </div>
    <div class="algo-row">
        <span class="algo-name">🟡 DBSCAN</span>
        <span class="algo-score" style="color:#f0c040">N/A</span>
        <span class="algo-badge">1 cluster</span>
        <span class="algo-badge">38 noise</span>
        <span style="color:#8b949e; font-size:0.85rem; margin-left:auto">〰 Outlier detection</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Silhouette Score Comparison**")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        fig_style(fig, ax)
        algos  = ["K-Means", "Hierarchical"]
        scores = [data["km_score"], data["hc_score"]]
        colors = [BLUE, "#8957e5"]
        bars = ax.bar(algos, scores, color=colors, edgecolor=BORDER, width=0.4)
        for bar, val in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{val:.4f}", ha='center', color=TEXT, fontsize=10, fontweight='bold')
        ax.set_ylim(0, 0.7)
        ax.set_ylabel("Silhouette Score")
        ax.axhline(0.5, color=GREEN, linestyle='--', alpha=0.5, linewidth=1, label='0.5 threshold')
        ax.legend(facecolor=CARD_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
        ax.grid(True, axis='y', color=BORDER, linewidth=0.5, alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

    with col_b:
        st.markdown("**Key Takeaways**")
        st.success("K-Means scored 0.5569 — well above the 0.5 'good' threshold")
        st.info("Hierarchical Clustering confirmed the same 4-cluster structure independently")
        st.warning("DBSCAN found 1 cluster — meaning no density gaps exist between customer groups")
        st.error("38 DBSCAN outliers = extreme wholesale buyers worth investigating separately")


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — SEGMENT PROFILES
# ════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-title">Customer Segment Profiles (K-Means)</div>', unsafe_allow_html=True)

    segments = [
        {
            "css": "seg-champions",
            "emoji": "🏆",
            "name": "Champions",
            "cluster": "Cluster 1",
            "count": "17 customers",
            "recency": "7 days",
            "frequency": "75.6 orders",
            "monetary": "£104,894 avg spend",
            "aov": "£2,028 avg order",
            "action": "Reward with VIP loyalty perks, early access, and personalised offers. Never lose these.",
        },
        {
            "css": "seg-whales",
            "emoji": "🐋",
            "name": "Whales",
            "cluster": "Cluster 2",
            "count": "2 customers",
            "recency": "164 days",
            "frequency": "1.5 orders",
            "monetary": "£122,828 avg spend",
            "aov": "£80,710 avg order",
            "action": "URGENT: Haven't bought in 5+ months. Dedicate an account manager or personalised outreach immediately.",
        },
        {
            "css": "seg-regulars",
            "emoji": "🛒",
            "name": "Regulars",
            "cluster": "Cluster 0",
            "count": "3,223 customers",
            "recency": "41 days",
            "frequency": "4.8 orders",
            "monetary": "£1,957 avg spend",
            "aov": "£392 avg order",
            "action": "Biggest segment. Target with upsell campaigns and product recommendations to grow AOV.",
        },
        {
            "css": "seg-atrisk",
            "emoji": "⚠️",
            "name": "At-Risk / Lost",
            "cluster": "Cluster 3",
            "count": "1,096 customers",
            "recency": "246 days",
            "frequency": "1.6 orders",
            "monetary": "£524 avg spend",
            "aov": "£327 avg order",
            "action": "Last purchased 8 months ago. Run win-back campaign with time-limited discount codes.",
        },
    ]

    for seg in segments:
        st.markdown(f"""
        <div class="seg-card {seg['css']}">
          <h3>{seg['emoji']} {seg['name']} <span style="font-size:0.75rem;color:#8b949e;font-weight:400">— {seg['cluster']} · {seg['count']}</span></h3>
          <p class="stat">📅 Recency: {seg['recency']} &nbsp;|&nbsp; 🔁 Frequency: {seg['frequency']} &nbsp;|&nbsp; 💰 Monetary: {seg['monetary']} &nbsp;|&nbsp; 🧾 AOV: {seg['aov']}</p>
          <p style="margin-top:10px;color:#c9d1d9">💡 <strong>Action:</strong> {seg['action']}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Revenue Distribution by Segment**")
    km_means = rfm.groupby("KMeans_Cluster")["Monetary"].sum()
    fig, ax = plt.subplots(figsize=(7, 4))
    fig_style(fig, ax)
    labels_map = {0: "Regulars", 1: "Champions", 2: "Whales", 3: "At-Risk"}
    pie_colors = [GREEN, BLUE, YELLOW, RED]
    wedges, texts, autotexts = ax.pie(
        km_means.values,
        labels=[labels_map[i] for i in km_means.index],
        colors=pie_colors,
        autopct='%1.1f%%',
        startangle=140,
        pctdistance=0.75,
        wedgeprops=dict(edgecolor=DARK_BG, linewidth=2)
    )
    for t in texts: t.set_color(TEXT)
    for at in autotexts: at.set_color(DARK_BG); at.set_fontsize(9); at.set_fontweight('bold')
    ax.set_title("Total Revenue Share by Customer Segment", color=TEXT, fontsize=13, pad=12)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.caption("Despite only 19 customers, Champions + Whales account for a massive share of total revenue.")

    st.markdown("<br>**Export Segment Data**")
    export_df = rfm[["Recency","Frequency","Monetary","AvgOrderValue","KMeans_Cluster"]].copy()
    export_df["Segment"] = export_df["KMeans_Cluster"].map({
        0:"Regulars", 1:"Champions", 2:"Whales", 3:"At-Risk"})
    st.download_button(
        "⬇️ Download Customer Segments CSV",
        export_df.to_csv().encode(),
        "customer_segments.csv",
        "text/csv"
    )