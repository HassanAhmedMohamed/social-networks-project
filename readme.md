### Dataset: Email-Eu-core Network

**Source:** Stanford Large Network Dataset Collection (SNAP).

**Description:**

The Email-Eu-core dataset represents email communication between members of a large European research institution.

**Network Structure:**
- Nodes represent individual members of the institution.
- Edges represent email communication between two members.
- An edge from node U to node V indicates that U sent at least one email to V.

**Graph Properties:**
- Directed Graph.
- Unweighted Network.
- Node-level ground-truth labels are available.
- Each node belongs to one of 42 departments.

**Dataset Statistics:**
- Number of Nodes: 1,005.
- Number of Edges: 25,571.
- Number of Departments: 42.

**Preprocessing:**

The dataset was loaded and inspected using Pandas. Data quality checks were performed to identify missing values, duplicate edges, self-loops, and inconsistencies in node identifiers.

The processed edge list and node attributes were exported as CSV files for subsequent Social Network Analysis and Machine Learning tasks.