"""
Task 6: SNA Results Integration & Validation
Usage:
    python sna_integration.py edges.txt [--tool_csv other_tool_results.csv] [--directed]

edges.txt     : edge list, two columns (u v), '#' lines ignored (SNAP format)
--tool_csv    : optional export from Cytoscape/UCINET/igraph/Gephi with columns:
                node, degree, betweenness, closeness, pagerank, clustering
                (only the columns you have; used to cross-check our numbers)

Outputs:
    node_features.csv   -> hand this to the ML team (one row per node)
    validation_report.txt
    sna_summary.md      -> the SNA findings summary for the report
"""
import argparse
import sys
import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms import community as nxc

ap = argparse.ArgumentParser()
IN_NOTEBOOK = "ipykernel" in sys.modules

import os, glob
def find_file(pattern):
    """Search current folder, parents and sub-folders for a file matching pattern."""
    here = os.getcwd()
    roots = [here, os.path.dirname(here), os.path.dirname(os.path.dirname(here))]
    for r in roots:
        hits = glob.glob(os.path.join(r, "**", pattern), recursive=True)
        hits = [h for h in hits if ".git" + os.sep not in h]
        if hits:
            return sorted(hits, key=len)[0]
    return None

# In Jupyter: leave as None to auto-find, or put your own path e.g. r"C:\...\edges.csv"
NOTEBOOK_EDGES = None
NOTEBOOK_TOOL_CSV = None
NOTEBOOK_DIRECTED = True
NODES_CSV = None

if IN_NOTEBOOK:
    NOTEBOOK_EDGES = NOTEBOOK_EDGES or find_file("*edges*.csv")
    NODES_CSV = NODES_CSV or find_file("*nodes*.csv")
    print("edges file:", NOTEBOOK_EDGES)
    print("nodes file:", NODES_CSV)

ap.add_argument("edges", nargs="?", default=NOTEBOOK_EDGES)
ap.add_argument("--tool_csv", default=NOTEBOOK_TOOL_CSV)
ap.add_argument("--directed", action="store_true", default=NOTEBOOK_DIRECTED)
ap.add_argument("--nodes_csv", default=None)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args([] if IN_NOTEBOOK else sys.argv[1:])
NODES_CSV = args.nodes_csv or NODES_CSV

# ---------------------------------------------------------------- load
def load_graph(path, directed):
    cls = nx.DiGraph if directed else nx.Graph
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path)
        df = df.rename(columns={df.columns[0]: "source", df.columns[1]: "target"})
        return nx.from_pandas_edgelist(df, "source", "target", create_using=cls)
    return nx.read_edgelist(path, comments="#", create_using=cls, nodetype=int)

G = load_graph(args.edges, args.directed)
if NODES_CSV:   # add isolated nodes + keep node attributes (e.g. department)
    _nd = pd.read_csv(NODES_CSV)
    G.add_nodes_from(_nd.iloc[:, 0].tolist())
G.remove_edges_from(nx.selfloop_edges(G))
n, m = G.number_of_nodes(), G.number_of_edges()
U = G.to_undirected() if args.directed else G   # undirected view for most metrics

report = []
def log(s=""):
    print(s)
    report.append(s)

checks = []
def check(name, ok, detail=""):
    checks.append(ok)
    log(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

# ---------------------------------------------------------------- basic metrics
degs = np.array([d for _, d in U.degree()])
avg_deg = degs.mean()
density = nx.density(U)
comps = list(nx.connected_components(U))
lcc_nodes = max(comps, key=len)
L = U.subgraph(lcc_nodes)

log("=== BASIC METRICS ===")
log(f"Nodes={n}  Edges={m}  Directed={args.directed}")
log(f"Avg degree={avg_deg:.4f}  Max={degs.max()}  Min={degs.min()}  Density={density:.6f}")
log(f"Components={len(comps)}  LCC size={len(L)} ({len(L)/n:.1%})")

# diameter / avg path on the LCC (sampled when large)
if len(L) <= 2000:
    diam = nx.diameter(L)
    avg_path = nx.average_shortest_path_length(L)
else:
    rng = np.random.default_rng(args.seed)
    src = rng.choice(list(L.nodes), 200, replace=False)
    ecc, tot, cnt = [], 0, 0
    for s in src:
        d = nx.single_source_shortest_path_length(L, s)
        ecc.append(max(d.values())); tot += sum(d.values()); cnt += len(d) - 1
    diam, avg_path = max(ecc), tot / cnt   # diameter is a lower bound when sampled
log(f"Diameter(LCC)={diam}  AvgPathLength(LCC)={avg_path:.4f}")
log(f"Global clustering (transitivity)={nx.transitivity(U):.4f}  "
    f"Avg local clustering={nx.average_clustering(U):.4f}")
log(f"Degree assortativity={nx.degree_assortativity_coefficient(U):.4f}")

# ---------------------------------------------------------------- centralities
k = None if n <= 3000 else 500   # approximate betweenness for big graphs
bet = nx.betweenness_centrality(U, k=k, seed=args.seed)
clo = nx.closeness_centrality(U)
pr = nx.pagerank(G, alpha=0.85)
clu = nx.clustering(U)
deg_c = nx.degree_centrality(U)

# ---------------------------------------------------------------- communities
comms = nxc.louvain_communities(U, seed=args.seed)
Q = nxc.modularity(U, comms)
cid = {v: i for i, c in enumerate(comms) for v in c}
sizes = sorted((len(c) for c in comms), reverse=True)
log(f"\n=== COMMUNITIES (Louvain) ===\nCount={len(comms)}  Modularity={Q:.4f}  Top sizes={sizes[:8]}")

# ---------------------------------------------------------------- validation
log("\n=== VALIDATION ===")
check("Handshake lemma: sum(deg) == 2m", int(degs.sum()) == 2 * U.number_of_edges())
check("Avg degree == 2m/n", abs(avg_deg - 2 * U.number_of_edges() / n) < 1e-9)
check("Density == 2m/(n(n-1))", abs(density - 2 * U.number_of_edges() / (n * (n - 1))) < 1e-9)
check("Component sizes sum to n", sum(len(c) for c in comps) == n)

if n <= 5000:   # adjacency matrix cross-check
    A = nx.to_scipy_sparse_array(U, nodelist=list(U.nodes))
    check("Adjacency matrix symmetric", (A != A.T).nnz == 0)
    check("Adjacency row sums == degree",
          np.array_equal(np.asarray(A.sum(axis=1)).ravel().astype(int),
                         np.array([U.degree(v) for v in U.nodes])))
    check("trace(A^3)/6 == triangle count",
          int((A @ A @ A).diagonal().sum() // 6) == sum(nx.triangles(U).values()) // 3)

check("Degree centrality * (n-1) == degree",
      all(abs(deg_c[v] * (n - 1) - U.degree(v)) < 1e-6 for v in U))
check("PageRank sums to 1", abs(sum(pr.values()) - 1) < 1e-6)
check("All centralities in [0,1]",
      all(0 <= x <= 1 for d in (bet, clo, clu) for x in d.values()))
check("Communities partition all nodes (no overlap/missing)",
      sum(len(c) for c in comms) == n and set().union(*comms) == set(U.nodes))
check("Modularity in [-0.5, 1]", -0.5 <= Q <= 1)
if k is not None:
    log("NOTE: betweenness is approximate (k=500); state this in the report.")

# ---------------------------------------------------------------- cross-check other tool
if args.tool_csv:
    log("\n=== CROSS-CHECK vs EXTERNAL TOOL ===")
    ext = pd.read_csv(args.tool_csv).set_index("node")
    ours = {"degree": dict(U.degree()), "betweenness": bet, "closeness": clo,
            "pagerank": pr, "clustering": clu}
    for col, d in ours.items():
        if col in ext.columns:
            a = ext[col].reindex(list(d.keys())).astype(float).values
            b = np.array(list(d.values()), dtype=float)
            mask = ~np.isnan(a)
            err = np.abs(a[mask] - b[mask]).max()
            corr = np.corrcoef(a[mask], b[mask])[0, 1]
            check(f"{col}: max abs diff={err:.2e}, corr={corr:.4f}", corr > 0.999,
                  "(if betweenness differs, check normalization)" if col == "betweenness" else "")

# ---------------------------------------------------------------- export for ML team
feat = pd.DataFrame({
    "node": list(U.nodes),
    "degree": [U.degree(v) for v in U.nodes],
    "betweenness": [bet[v] for v in U.nodes],
    "closeness": [clo[v] for v in U.nodes],
    "pagerank": [pr[v] for v in U.nodes],
    "clustering": [clu[v] for v in U.nodes],
    "community_id": [cid[v] for v in U.nodes],
})
if NODES_CSV:
    feat = feat.merge(_nd.rename(columns={_nd.columns[0]: "node"}), on="node", how="left")
feat.to_csv("node_features.csv", index=False)
log(f"\nExported node_features.csv ({len(feat)} rows). "
    "Pair features (common neighbors, Jaccard, Adamic-Adar, pref. attachment) "
    "must be computed by the ML team AFTER removing test edges (avoid leakage).")

top = lambda d, t=5: ", ".join(f"{v}({d[v]:.3f})" for v in sorted(d, key=d.get, reverse=True)[:t])
log("\nTop nodes -> degree: " + top(deg_c) + "\nbetweenness: " + top(bet) + "\npagerank: " + top(pr))

# ---------------------------------------------------------------- summary
small_world = avg_path < 2 * np.log(len(L)) and nx.average_clustering(U) > 10 * density
summary = f"""# SNA Findings Summary

**Network:** {n} nodes, {m} edges ({'directed' if args.directed else 'undirected'}). \
Average degree {avg_deg:.2f}, density {density:.4f}.

**Connectivity:** {len(comps)} component(s); the largest holds {len(L)/n:.1%} of nodes. \
Diameter {diam}, average path length {avg_path:.2f}.

**Structure:** average clustering {nx.average_clustering(U):.3f} vs density {density:.4f} \
-> {'high clustering with short paths: small-world behaviour' if small_world else 'no strong small-world signature'}. \
Degree assortativity {nx.degree_assortativity_coefficient(U):.3f} \
({'hubs link to hubs' if nx.degree_assortativity_coefficient(U) > 0.1 else 'hubs link to low-degree nodes' if nx.degree_assortativity_coefficient(U) < -0.1 else 'no strong degree mixing'}).

**Hubs / influence:** top degree nodes: {top(deg_c)}. Top betweenness (bridges): {top(bet)}. Top PageRank: {top(pr)}.

**Communities:** Louvain found {len(comms)} communities, modularity {Q:.3f} \
({'strong' if Q > 0.5 else 'moderate' if Q > 0.3 else 'weak'} community structure). Largest sizes: {sizes[:5]}.

**Validation:** {sum(checks)}/{len(checks)} automated checks passed.

**Handoff to ML team:** `node_features.csv` (degree, betweenness, closeness, PageRank, \
clustering, community_id). Pair features must be computed after removing test edges.
"""
open("sna_summary.md", "w", encoding="utf-8").write(summary)
open("validation_report.txt", "w", encoding="utf-8").write("\n".join(report))
print("\nSaved: node_features.csv, validation_report.txt, sna_summary.md")
if not IN_NOTEBOOK:
    sys.exit(0 if all(checks) else 1)
