# Social Networks Analysis — Email-Eu-core Project

## Project Overview

This project applies Social Network Analysis (SNA) and Machine Learning (ML) techniques to a real-world institutional email communication network.

The main objective is to analyze the network structure, identify important nodes and communities, and investigate whether network-related features improve machine learning performance.

The project is divided into two main parts:

- **Part A – Social Network Analysis:** Explore the network structure, graph representations, degree distributions, connectivity, centrality measures, and community detection.
- **Part B – Machine Learning:** Apply a supervised/unsupervised ML task and compare models using non-network features versus network-based features.

---

## Dataset

We use the **Email-Eu-core Network** dataset from the Stanford Network Analysis Project (SNAP).

### Dataset Source

- [Official Dataset Page – Stanford SNAP](https://snap.stanford.edu/data/email-Eu-core.html)
- [Email Network Edge List](https://snap.stanford.edu/data/email-Eu-core.txt.gz)
- [Department Labels](https://snap.stanford.edu/data/email-Eu-core-department-labels.txt.gz)

### Dataset Description

The dataset represents email communication between members of a large European research institution. Each node represents a person in the institution, and each directed edge represents an email communication from one person to another (e.g., `12 25` means person `12` sent at least one email to person `25`). Each person is assigned to one of 42 departments (`0`–`41`).

| Property | Description |
|---|---|
| Dataset | Email-Eu-core |
| Source | Stanford SNAP |
| Network Type | Directed |
| Edge Type | Unweighted (simple graph) |
| Nodes | People (1,005 labeled; 986 connected) |
| Edges | Email communications (24,929 cleaned directed edges) |
| Node Labels | Department IDs |
| Number of Departments | 42 |

---

## Repository Structure

```text
social-networks-project/
│
├── cytoscape/
│   ├── email_eu_core_network.cx2
│   ├── email_network_graph_visualization.png
│   ├── indegree_frequency_distribution.png
│   ├── indegree_vs_betweenness_centrality.png
│   ├── outdegree_frequency_distribution.png
│   ├── outdegree_vs_betweenness_centrality.png
│   └── analyzer_01_number_of_nodes.png ... analyzer_10_multi_edge_node_pairs.png
│
├── data/
│   ├── raw/
│   │   ├── email-Eu-core.txt.gz
│   │   └── email-Eu-core-department-labels.txt.gz
│   │
│   └── processed/
│       ├── adjacency_list.json
│       ├── adjacency_matrix.csv
│       ├── cytoscape_edges.csv
│       ├── edges.csv
│       ├── email_network.png
│       └── nodes.csv
│
├── notebooks/
│   └── data_preprocessing.ipynb
│
├── project/
│   └── Project Introduction to Social Networks.pdf
│
└── readme.md
```

### Data Files

| File | Description |
|---|---|
| [`email-Eu-core.txt.gz`](data/raw/email-Eu-core.txt.gz) | Original raw edge list containing email communications |
| [`email-Eu-core-department-labels.txt.gz`](data/raw/email-Eu-core-department-labels.txt.gz) | Node IDs and their corresponding department labels |
| [`edges.csv`](data/processed/edges.csv) | Cleaned directed edge list |
| [`nodes.csv`](data/processed/nodes.csv) | Node information, department labels, and degree features (all 1,005 nodes) |
| [`cytoscape_edges.csv`](data/processed/cytoscape_edges.csv) | Edge list formatted with node attributes for Cytoscape import |
| [`adjacency_list.json`](data/processed/adjacency_list.json) | Directed outgoing-neighbor adjacency list representation |
| [`adjacency_matrix.csv`](data/processed/adjacency_matrix.csv) | Square binary adjacency matrix representation |
| [`email_network.png`](data/processed/email_network.png) | NetworkX / Matplotlib spring-layout visualization |

---

## Data Preprocessing

The preprocessing stage was completed using Python, Pandas, and NetworkX in [`notebooks/data_preprocessing.ipynb`](notebooks/data_preprocessing.ipynb):

1. Loaded the original edge list and department labels, inspected structure, and checked for missing values.
2. Converted node IDs to integer values.
3. Checked for and removed duplicate edges and self-loops (`642` self-loops removed).
4. Compared the nodes appearing in the edge list with the labeled nodes and identified `19` isolated nodes.
5. Constructed a simple directed graph using NetworkX and added all labeled nodes to preserve the 19 isolated nodes.
6. Calculated basic graph statistics and node degrees (`in_degree`, `out_degree`).
7. Exported cleaned edge/node tables, graph representations, and a Cytoscape-ready edge file.

### Cleaning & Reconciliation Results

| Stage / Source | Nodes | Edges | Notes |
|---|---:|---:|---|
| Raw SNAP dataset (`data/raw/`) | 1,005 | 25,571 | Includes 642 self-loops |
| Preprocessed CSVs (`nodes.csv` & `edges.csv`) | 1,005 | 24,929 | Self-loops & duplicates removed; 19 isolated nodes retained |
| **Cytoscape Analyzer ([`email_eu_core_network.cx2`](cytoscape/email_eu_core_network.cx2))** | **986** | **24,929** | Edge-list import excludes the **19 isolated nodes** (`1,005 − 19 = 986`) |

> [!NOTE]
> The 19 isolated nodes have department labels but do not appear in any remaining edge. They are retained in `nodes.csv` for node-level ML modeling, while Cytoscape analyzes the 986 active nodes present in `cytoscape_edges.csv`. All 986 active nodes in Cytoscape retain their `department` attribute across all 42 departments (`0`–`41`).

---

## Graph Representation & NetworkX Visualization

The email communication dataset was represented as a **simple directed, unweighted graph** using NetworkX, where each node represents an individual and each directed edge represents an email sent from a sender to a receiver. Duplicate edges and self-loops were removed during preprocessing.

Three standard graph representations were generated and exported to `data/processed/`:

1. **Edge List ([`edges.csv`](data/processed/edges.csv)):** Stores connections as `(source, target)` node pairs, providing a compact representation of all 24,929 directed communication links.
2. **Adjacency List ([`adjacency_list.json`](data/processed/adjacency_list.json)):** Maps each node to its list of outgoing neighbors, enabling fast traversal of direct email recipients.
3. **Adjacency Matrix ([`adjacency_matrix.csv`](data/processed/adjacency_matrix.csv)):** A square matrix where rows and columns represent nodes; an entry of `1` indicates an existing directed edge and `0` indicates its absence.

The network was first visualized using NetworkX and Matplotlib with a spring layout ([`email_network.png`](data/processed/email_network.png)), illustrating the dense central core and clusters of connected individuals, before conducting full interactive layout and statistical analysis in Cytoscape.

---

## Part A: Social Network Analysis (Cytoscape Report)

Using **Cytoscape Web (Analyzer)** on the cleaned directed edge list (saved as [`email_eu_core_network.cx2`](cytoscape/email_eu_core_network.cx2)), the active network comprises **986 nodes** and **24,929 directed edges** across **42 departments**, forming **1 weakly connected component**.

### 1. Global Network Metrics (Cytoscape Analyzer)

Captured from the Cytoscape Analyzer panel ([`analyzer_01_number_of_nodes.png`](cytoscape/analyzer_01_number_of_nodes.png) through [`analyzer_10_multi_edge_node_pairs.png`](cytoscape/analyzer_10_multi_edge_node_pairs.png), analysis runtime: **0.074 s**):

| Metric | Value | Analytical Interpretation | Screenshot |
|---|---:|---|---|
| **Number of nodes** | **986** | Connected individuals present in the edge list (excluding 19 isolates) | [`analyzer_01_number_of_nodes.png`](cytoscape/analyzer_01_number_of_nodes.png) |
| **Number of edges** | **24,929** | Simple directed email relationships (sender → receiver) | [`analyzer_02_number_of_edges.png`](cytoscape/analyzer_02_number_of_edges.png) |
| **Avg. number of neighbors** | **32.584** | Average undirected degree across all 986 nodes (`16,064 × 2 / 986`) | [`analyzer_03_avg_number_of_neighbors.png`](cytoscape/analyzer_03_avg_number_of_neighbors.png) |
| **Network diameter** | **7** | Longest directed shortest path between any reachable pair of nodes | [`analyzer_04_network_diameter.png`](cytoscape/analyzer_04_network_diameter.png) |
| **Network radius** | **1** | Smallest non-zero directed eccentricity (driven by boundary nodes `846` and `995` with `Outdegree = 1`) | [`analyzer_05_network_radius.png`](cytoscape/analyzer_05_network_radius.png) |
| **Characteristic path length** | **2.653** | Average directed shortest-path length across all reachable ordered node pairs | [`analyzer_06_characteristic_path_length.png`](cytoscape/analyzer_06_characteristic_path_length.png) |
| **Clustering coefficient** | **0.352** | High local transitivity relative to density (`0.026`), indicating tight local/departmental cliques | [`analyzer_07_clustering_coefficient.png`](cytoscape/analyzer_07_clustering_coefficient.png) |
| **Network density** | **0.026** | Sparse global connectivity: `24,929 / (986 × 985) = 0.0257` (~2.6% of possible directed ties) | [`analyzer_08_network_density.png`](cytoscape/analyzer_08_network_density.png) |
| **Connected components** | **1** | All 986 active nodes form a single weakly connected component | [`analyzer_09_connected_components.png`](cytoscape/analyzer_09_connected_components.png) |
| **Multi-edge node pairs** | **8,865** | Unordered node pairs connected in **both** directions (reciprocal email ties) | [`analyzer_10_multi_edge_node_pairs.png`](cytoscape/analyzer_10_multi_edge_node_pairs.png) |
| **Number of self-loops** | **0** | Confirms clean removal of all 642 self-loops prior to Cytoscape import | [`analyzer_10_multi_edge_node_pairs.png`](cytoscape/analyzer_10_multi_edge_node_pairs.png) |

#### Key Structural Takeaways
- **High Reciprocity:** Because duplicate directed edges were removed during preprocessing, every one of Cytoscape's **8,865** multi-edge node pairs represents a **bidirectional (reciprocal)** relationship (`u ↔ v`). Out of **16,064** unique unordered pairs, **8,865 (55.19%)** are reciprocal (`17,730` directed edges, or **71.12%** of all edges) and **7,199 (44.81%)** are one-way.
- **Small-World Structure:** A random directed graph with $N = 986$ and density $p = 0.026$ would have an expected clustering coefficient near $0.026$. The observed clustering coefficient of **0.352** (>13× higher) alongside a short characteristic path length (**2.653**) confirms strong small-world organization.
- **Why Network Radius Equals 1:** In directed mode, eccentricity is the longest shortest path from a node along outgoing edges. Nodes `846` (Dept 1) and `995` (Dept 6) each have `Indegree = 0` and `Outdegree = 1` pointing to a sink (`Outdegree = 0`), yielding a directed eccentricity of `1` and `ClosenessCentrality = 1.0`. Core nodes typically exhibit directed eccentricities of `4` or `5`.

### 2. Cytoscape Network Visualization

![Cytoscape Email Network Visualization](cytoscape/email_network_graph_visualization.png)

*Figure 1: Force-directed Cytoscape visualization of the 986-node Email-Eu-core network ([`email_network_graph_visualization.png`](cytoscape/email_network_graph_visualization.png)).*

- **Visual Encoding (from `email_eu_core_network.cx2`):**
  - **Node Color:** Discrete mapping by `department` (42 colors).
  - **Node Size (`NODE_WIDTH` & `NODE_HEIGHT`) & Font Size:** Continuous linear mapping by `in_degree` (node size 1–100 across `in_degree` 0–211).
  - **Node Label:** Passthrough label of node ID (`name`).
  - **Edges:** Solid grey lines (`#848484`, opacity `0.2`, width `2`).
- **Visual Observations:** The graph exhibits a pronounced **core–periphery** structure. Large dark-maroon hubs from **Department 36** (`160`, `62`, `107`, `121`, `86`) anchor the core alongside prominent hubs from Departments 34 (`434`), 4 (`183`, `129`), 25 (`5`, `64`), and 5 (`128`), surrounded by sparser peripheral nodes.

### 3. Node-Level Metric & Degree Distributions

Summary statistics across all **986** connected nodes in [`email_eu_core_network.cx2`](cytoscape/email_eu_core_network.cx2):

| Node Metric | Min | Median | Mean | Max |
|---|---:|---:|---:|---:|
| **Indegree** | 0 | 18 | 25.28 | 211 |
| **Outdegree** | 0 | 15 | 25.28 | 333 |
| **Total Degree** | 1 | 33 | 50.57 | 544 |
| **Betweenness Centrality** | 0.000000 | 0.000155 | 0.001370 | 0.074931 |
| **Closeness Centrality** | 0.000000 | 0.371484 | 0.322693 | 1.000000 |
| **Clustering Coefficient** | 0.000000 | 0.321212 | 0.352247 | 1.000000 |
| **Neighborhood Connectivity** | 4.00 | 72.22 | 75.00 | 260.00 |
| **Average Shortest Path Length** | 0.000000 | 2.503112 | 2.213598 | 4.288382 |
| **Stress** | 0 | 3,815 | 27,975.69 | 1,188,634 |
| **Partner of Multi-Edged Node Pairs** | 0 | 10 | 17.98 | 199 |

| Indegree Frequency Distribution | Outdegree Frequency Distribution |
|---|---|
| ![Indegree Frequency Distribution](cytoscape/indegree_frequency_distribution.png) | ![Outdegree Frequency Distribution](cytoscape/outdegree_frequency_distribution.png) |
| [`indegree_frequency_distribution.png`](cytoscape/indegree_frequency_distribution.png) | [`outdegree_frequency_distribution.png`](cytoscape/outdegree_frequency_distribution.png) |

- **Heavy-Tailed Skew:** **198 nodes (20.08%)** have a total degree of 5 or fewer, whereas only **38 hubs (3.85%)** reach a total degree of `200` or more. Outdegree (`max = 333`) has a longer tail than Indegree (`max = 211`), reflecting institution-wide senders.
- **Role Asymmetry:** **21 nodes** have `Indegree = 0` (send-only initiators), while **162 nodes (16.43%)** have `Outdegree = 0` (receive-only sinks, which receive `0` for directed closeness and average shortest path length).

### 4. Centrality & Brokerage Analysis

| Indegree vs. Betweenness Centrality | Outdegree vs. Betweenness Centrality |
|---|---|
| ![Indegree vs Betweenness](cytoscape/indegree_vs_betweenness_centrality.png) | ![Outdegree vs Betweenness](cytoscape/outdegree_vs_betweenness_centrality.png) |
| [`indegree_vs_betweenness_centrality.png`](cytoscape/indegree_vs_betweenness_centrality.png) | [`outdegree_vs_betweenness_centrality.png`](cytoscape/outdegree_vs_betweenness_centrality.png) |

Both scatter plots show a **positive, super-linear (convex)** relationship: low-degree nodes (`< 50`) remain near zero betweenness (`< 0.005`), whereas hubs above `100` exhibit rapidly increasing brokerage importance, with **Node 160** standing out as the top outlier. Vertical spread at similar degrees (e.g., Node `86` with `Outdegree = 201`, `Betweenness = 0.03889` vs. Node `82` with `Outdegree = 226`, `Betweenness = 0.01894`) highlights that cross-group bridging position matters beyond raw email count.

#### Top 10 Nodes by Total Degree

| Rank | Node ID | Dept | Total Degree | Indegree | Outdegree | Betweenness | Closeness | Stress | Clustering Coeff. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **160** | 36 | 544 | 211 | 333 | 0.074931 | 0.5807 | 1,188,634 | 0.0764 |
| 2 | **121** | 36 | 377 | 156 | 221 | 0.025488 | 0.5359 | 493,910 | 0.1367 |
| 3 | **107** | 36 | 371 | 168 | 203 | 0.022710 | 0.5242 | 492,258 | 0.1396 |
| 4 | **62** | 36 | 367 | 178 | 189 | 0.025466 | 0.5211 | 544,480 | 0.1233 |
| 5 | **86** | 36 | 354 | 153 | 201 | 0.038892 | 0.5233 | 628,155 | 0.0984 |
| 6 | **82** | 36 | 346 | 120 | 226 | 0.018940 | 0.5422 | 380,334 | 0.1338 |
| 7 | **434** | 34 | 306 | 150 | 156 | 0.015351 | 0.5111 | 355,803 | 0.1633 |
| 8 | **183** | 4 | 300 | 142 | 158 | 0.015538 | 0.5055 | 327,075 | 0.1670 |
| 9 | **5** | 25 | 278 | 123 | 155 | 0.028036 | 0.5037 | 430,725 | 0.0918 |
| 10 | **129** | 4 | 273 | 138 | 135 | 0.016176 | 0.4982 | 307,655 | 0.1766 |

#### Top 10 Nodes by Betweenness Centrality (Information Brokers)

| Rank | Node ID | Dept | Betweenness | Stress | Total Degree | Indegree | Outdegree |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **160** | 36 | 0.074931 | 1,188,634 | 544 | 211 | 333 |
| 2 | **86** | 36 | 0.038892 | 628,155 | 354 | 153 | 201 |
| 3 | **5** | 25 | 0.028036 | 430,725 | 278 | 123 | 155 |
| 4 | **121** | 36 | 0.025488 | 493,910 | 377 | 156 | 221 |
| 5 | **62** | 36 | 0.025466 | 544,480 | 367 | 178 | 189 |
| 6 | **107** | 36 | 0.022710 | 492,258 | 371 | 168 | 203 |
| 7 | **64** | 25 | 0.019393 | 335,112 | 247 | 135 | 112 |
| 8 | **82** | 36 | 0.018940 | 380,334 | 346 | 120 | 226 |
| 9 | **377** | 7 | 0.016853 | 285,274 | 217 | 87 | 130 |
| 10 | **129** | 4 | 0.016176 | 307,655 | 273 | 138 | 135 |

- **Inverse Hub–Clustering Pattern:** Top brokers exhibit low clustering coefficients (`160`: `0.0764`; `5`: `0.0918`; `86`: `0.0984`) relative to the network mean (`0.3522`), confirming they connect otherwise separate communities rather than sitting inside dense local cliques.
- **Closeness Centrality Leaders:** Excluding boundary nodes `995` and `846` (`Closeness = 1.0` due to `Outdegree = 1`), the fastest-reaching nodes are **`160`** (`0.5807`, avg path `1.722`), **`82`** (`0.5422`, `1.844`), **`121`** (`0.5359`, `1.866`), **`107`** (`0.5242`, `1.908`), and **`86`** (`0.5233`, `1.911`).
- **Top Bridging Edges (by Edge Betweenness):** `443 → 414` (`2854.40`), `415 → 86` (`2011.44`), `843 → 290` (`1927.00`), `825 → 306` (`1926.00`), and `160 → 435` (`1856.88`).

### 5. Department-Level Structural Patterns

| Largest Departments (Connected Nodes) | Nodes | Avg. Degree | Max Degree | Most Active Departments (≥5 Nodes) | Nodes | Avg. Degree | Avg. Betweenness |
|---|---:|---:|---:|---|---:|---:|---:|
| **Dept 4** | 107 | 48.75 | 300 | **Dept 36** | 22 | **191.23** | **0.01199** |
| **Dept 14** | 91 | 46.82 | 270 | **Dept 25** | 6 | **137.17** | **0.01020** |
| **Dept 1** | 62 | 38.69 | 165 | **Dept 34** | 12 | **128.25** | **0.00372** |
| **Dept 21** | 56 | 47.70 | 216 | **Dept 26** | 9 | **96.22** | **0.00401** |
| **Dept 15** | 54 | 39.74 | 179 | **Dept 35** | 13 | **83.38** | **0.00251** |

**Department 36** comprises only **2.23%** of connected nodes (22 of 986) yet supplies **all 6** of the top 6 nodes by total degree and **6 of the top 8** nodes by betweenness centrality, indicating a central administrative or institution-wide coordination hub.

### 6. Cytoscape Artifact Inventory

| File in `cytoscape/` | Description |
|---|---|
| [`email_eu_core_network.cx2`](cytoscape/email_eu_core_network.cx2) | Cytoscape CX2 network with layout coordinates, node/edge attributes, and visual mappings |
| [`email_network_graph_visualization.png`](cytoscape/email_network_graph_visualization.png) | Exported network graph colored by department and sized by indegree |
| [`indegree_frequency_distribution.png`](cytoscape/indegree_frequency_distribution.png) | Histogram of node Indegree distribution |
| [`indegree_vs_betweenness_centrality.png`](cytoscape/indegree_vs_betweenness_centrality.png) | Scatter plot of Indegree vs. Betweenness Centrality |
| [`outdegree_frequency_distribution.png`](cytoscape/outdegree_frequency_distribution.png) | Histogram of node Outdegree distribution |
| [`outdegree_vs_betweenness_centrality.png`](cytoscape/outdegree_vs_betweenness_centrality.png) | Scatter plot of Outdegree vs. Betweenness Centrality |
| [`analyzer_01_number_of_nodes.png`](cytoscape/analyzer_01_number_of_nodes.png) | Cytoscape Analyzer summary highlighting Number of nodes (`986`) |
| [`analyzer_02_number_of_edges.png`](cytoscape/analyzer_02_number_of_edges.png) | Cytoscape Analyzer summary highlighting Number of edges (`24,929`) |
| [`analyzer_03_avg_number_of_neighbors.png`](cytoscape/analyzer_03_avg_number_of_neighbors.png) | Cytoscape Analyzer summary highlighting Avg. number of neighbors (`32.584`) |
| [`analyzer_04_network_diameter.png`](cytoscape/analyzer_04_network_diameter.png) | Cytoscape Analyzer summary highlighting Network diameter (`7`) |
| [`analyzer_05_network_radius.png`](cytoscape/analyzer_05_network_radius.png) | Cytoscape Analyzer summary highlighting Network radius (`1`) |
| [`analyzer_06_characteristic_path_length.png`](cytoscape/analyzer_06_characteristic_path_length.png) | Cytoscape Analyzer summary highlighting Characteristic path length (`2.653`) |
| [`analyzer_07_clustering_coefficient.png`](cytoscape/analyzer_07_clustering_coefficient.png) | Cytoscape Analyzer summary highlighting Clustering coefficient (`0.352`) |
| [`analyzer_08_network_density.png`](cytoscape/analyzer_08_network_density.png) | Cytoscape Analyzer summary highlighting Network density (`0.026`) |
| [`analyzer_09_connected_components.png`](cytoscape/analyzer_09_connected_components.png) | Cytoscape Analyzer summary highlighting Connected components (`1`) |
| [`analyzer_10_multi_edge_node_pairs.png`](cytoscape/analyzer_10_multi_edge_node_pairs.png) | Cytoscape Analyzer summary highlighting Multi-edge node pairs (`8,865`) |

---

## Current Progress

### Completed

- [x] Dataset selection and download.
- [x] Understanding the dataset structure, node labels, directionality, and edge type.
- [x] Data inspection, cleaning, duplicate check, and self-loop removal (`642` removed).
- [x] Identifying isolated nodes (`19` preserved in `nodes.csv`).
- [x] Directed graph construction and export of Edge List, Adjacency List, and Adjacency Matrix.
- [x] NetworkX and Cytoscape visualizations.
- [x] Degree distribution analysis (Indegree & Outdegree histograms) and connectivity analysis (density, clustering, path length, diameter, reciprocity).
- [x] Centrality measures in Cytoscape (Indegree, Outdegree, Total Degree, Betweenness Centrality, Closeness Centrality, Stress).

### Remaining Work

- [ ] PageRank calculation (NetworkX).
- [ ] Community detection and modularity analysis (e.g., Louvain / Leiden vs. the 42 ground-truth departments).
- [ ] Part B Machine Learning task selection and implementation (before vs. after adding SNA features, keeping the 19 isolated nodes consistent in node-level tasks and avoiding modifying `data/raw/`).
- [ ] Results analysis and final PDF report (`Project Report + Email-Eu-core`).

---

## Technologies

- Python (Pandas, NumPy, NetworkX, Matplotlib, Scikit-learn)
- Jupyter Notebook
- Cytoscape Web (Analyzer & Visualization)
