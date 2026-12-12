# Beyond Churn Prediction: Knowledge Graphs (Neo4j) & Causal Retention

**INFO 5810 — Data Analysis & Knowledge Discovery Final Project**

An end-to-end Knowledge Discovery (KDD) project combining **predictive modeling**, a **Neo4j Knowledge Graph + GraphRAG context layer**, and **causal inference (Pearl's Ladder & DoWhy / IPW)** on the IBM Telco Customer Churn benchmark schema (7,043 subscribers).

## Project Architecture

```text
INFO5810-Causal-Churn-Neo4j/
├── docker-compose.yml                # One-command local Neo4j 5 + APOC database
├── requirements.txt                  # Python dependencies
├── .env.example                      # Neo4j connection template (Local or AuraDB)
├── data/
│   ├── generate_telco_sample.py      # Generates calibrated 7,043-row Telco CSV (or drop in Kaggle CSV)
│   └── telco_churn.csv               # Ready-to-run dataset
├── cypher/
│   ├── 01_schema_and_load.cypher     # Neo4j constraints, indexes, and LOAD CSV graph build
│   └── 02_graph_queries.cypher       # Multi-hop churn clusters & GraphRAG context queries
├── src/
│   ├── neo4j_loader.py               # Python Neo4j driver loader + GraphRAG neighborhood retriever
│   ├── predictive_model.py           # Logistic Regression & Decision Tree churn benchmarks
│   └── causal_analysis.py            # Simpson's Paradox demo: Naive vs. DoWhy / IPW causal effect
└── notebooks/
    └── INFO5810_End_to_End_Demo.ipynb # Runnable Jupyter / Google Colab walkthrough
```

## Quick Start

### 1. Start Neo4j (Docker or AuraDB)
```bash
docker compose up -d
```
- Neo4j Browser UI: `http://localhost:7474`
- Bolt URI: `bolt://localhost:7687`
- Default credentials: `neo4j` / `info5810_password`

*(Using **Neo4j AuraDB Free** instead? Copy `.env.example` to `.env` and paste your AuraDB `neo4j+s://...` URI and password.)*

### 2. Install Python Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the Full Pipeline
```bash
# (Optional) Regenerate the 7,043-row calibrated dataset
python3 data/generate_telco_sample.py

# 1. Load the Knowledge Graph into Neo4j & run GraphRAG context queries
python3 src/neo4j_loader.py

# 2. Train & evaluate predictive ML classifiers (Logistic Regression vs. Decision Tree)
python3 src/predictive_model.py

# 3. Run causal inference (Naive Association vs. IPW / DoWhy Adjusted ATE)
python3 src/causal_analysis.py
```

## Push This Repo to Your GitHub Account

```bash
cd INFO5810-Causal-Churn-Neo4j
git init
git add .
git commit -m "Initial commit: INFO 5810 Causal Churn & Neo4j Knowledge Graph project"
git branch -M main
git remote add origin https://github.com/<your-username>/INFO5810-Causal-Churn-Neo4j.git
git push -u origin main
```
## Demo Output
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/623082f0-579e-4c12-8342-6f85daeaea5d" />

