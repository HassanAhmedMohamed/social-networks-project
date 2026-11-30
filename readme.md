# Social Networks Analysis & Machine Learning

## Project Overview

This project applies Social Network Analysis (SNA) and Machine Learning techniques to a real-world network dataset.

The main objective is to analyze the network structure, identify important nodes and communities, and investigate whether network-related features can improve machine learning performance.

The project is divided into two main parts:

- **Part A – Social Network Analysis:** Explore the network structure, calculate centrality measures, analyze connectivity, and detect communities.
- **Part B – Machine Learning:** Apply a machine learning task and compare models using traditional features versus network-based features.

---

## Dataset

We use the **Email-Eu-core Network** dataset from the Stanford Network Analysis Project (SNAP).

### Dataset Source

- [Official Dataset Page – Stanford SNAP](https://snap.stanford.edu/data/email-Eu-core.html)
- [Email Network Edge List](https://snap.stanford.edu/data/email-Eu-core.txt.gz)
- [Department Labels](https://snap.stanford.edu/data/email-Eu-core-department-labels.txt.gz)

### Dataset Description

The dataset represents email communication between members of a large European research institution.

Each node represents a person in the institution, and each directed edge represents an email communication from one person to another.

For example:

`12 25`

means that person `12` sent at least one email to person `25`.

The dataset also provides department labels, assigning each person to one of 42 departments. These labels can be useful for node classification and community analysis.

### Dataset Characteristics

| Property | Description |
|---|---|
| Dataset | Email-Eu-core |
| Source | Stanford SNAP |
| Network Type | Directed |
| Edge Type | Unweighted |
| Nodes | People |
| Edges | Email communications |
| Node Labels | Department IDs |
| Number of Departments | 42 |

---

## Repository Structure

```text
social-networks-project/
│
├── data/
│   ├── raw/
│   │   ├── email-Eu-core.txt.gz
│   │   └── email-Eu-core-department-labels.txt.gz
│   │
│   └── processed/
│       ├── edges.csv
│       └── nodes.csv
│
├── notebooks/
│   └── data_preprocessing.ipynb
│
└── README.md
```

### Data Files

| File | Description |
|---|---|
| `email-Eu-core.txt.gz` | Original edge list containing email communications |
| `email-Eu-core-department-labels.txt.gz` | Node IDs and their corresponding department labels |
| `edges.csv` | Cleaned edge list |
| `nodes.csv` | Node information, department labels, and degree features |

---

## Data Preprocessing

The preprocessing stage was completed using Python, Pandas, and NetworkX.

Notebook: `notebooks/data_preprocessing.ipynb`

### Steps Performed

1. Loaded the original edge list and department labels.
2. Inspected the dataset structure and checked for missing values.
3. Converted node IDs to integer values.
4. Checked for duplicate edges and self-loops.
5. Removed duplicate edges and self-loops.
6. Compared the nodes in the edge list with the labeled nodes.
7. Identified isolated nodes.
8. Constructed a directed graph using NetworkX.
9. Added all labeled nodes to the graph to preserve isolated nodes.
10. Calculated basic graph statistics and node degrees.
11. Exported the cleaned edges and node information into CSV files.

### Cleaning Results

| Metric | Result |
|---|---:|
| Original Edges | 25,571 |
| Processed Edges | 24,929 |
| Removed Self-loops | 642 |
| Total Labeled Nodes | 1,005 |
| Isolated Nodes | 19 |

**Important:** The 19 isolated nodes have department labels but do not appear in any remaining edge. They are retained in the graph rather than being discarded.

Self-loops were removed because the analysis focuses on communication relationships between different individuals.

---

## Current Progress

### Completed

- [x] Dataset selection and download.
- [x] Understanding the dataset structure.
- [x] Identifying nodes and edges.
- [x] Determining network direction and edge type.
- [x] Data inspection and cleaning.
- [x] Missing-value and duplicate checks.
- [x] Self-loop removal.
- [x] Identifying isolated nodes.
- [x] Directed graph construction.
- [x] Basic graph statistics.
- [x] Exporting processed CSV files.

### Remaining Work

The following tasks are ready for the next project stages:

- [ ] Degree distribution analysis and visualization.
- [ ] Graph representation and connectivity analysis.
- [ ] Centrality measures:
  - Degree Centrality
  - Betweenness Centrality
  - Closeness Centrality
  - PageRank
- [ ] Community detection and modularity analysis.
- [ ] Machine Learning task selection and implementation.
- [ ] Comparing models with and without network-based features.
- [ ] Results analysis and final report.

---

## Notes for the Next Contributor

Before starting the next stage:

1. Read `notebooks/data_preprocessing.ipynb` to understand the preprocessing workflow.
2. Use `data/processed/edges.csv` as the cleaned edge list.
3. Use `data/processed/nodes.csv` for node information and department labels.
4. Preserve the directed nature of the network unless there is a specific reason to create an undirected representation.
5. Keep the 19 isolated nodes when performing node-level analysis.
6. Avoid modifying the original files inside `data/raw/`.

**Important dataset note:** The official SNAP page reports 1,005 nodes and 25,571 edges. The numbers in this README represent the results obtained from our preprocessing notebook. Keep the raw dataset unchanged and document any differences between raw and processed statistics.

---

## Technologies

- Python
- Pandas
- NumPy
- NetworkX
- Matplotlib
- Jupyter Notebook
- Scikit-learn (Machine Learning stage)