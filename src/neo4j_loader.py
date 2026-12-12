"""
Load the Telco Churn CSV into Neo4j and run GraphRAG-style multi-hop
context retrieval queries using the official neo4j Python driver.
"""
import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "info5810_password")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "telco_churn.csv"


SCHEMA_STATEMENTS = [
    "CREATE CONSTRAINT customer_id IF NOT EXISTS FOR (c:Customer) REQUIRE c.id IS UNIQUE",
    "CREATE CONSTRAINT contract_name IF NOT EXISTS FOR (ct:Contract) REQUIRE ct.type IS UNIQUE",
    "CREATE CONSTRAINT service_name IF NOT EXISTS FOR (s:InternetService) REQUIRE s.type IS UNIQUE",
    "CREATE CONSTRAINT payment_name IF NOT EXISTS FOR (p:PaymentMethod) REQUIRE p.type IS UNIQUE",
    "CREATE CONSTRAINT reason_name IF NOT EXISTS FOR (r:ChurnReason) REQUIRE r.name IS UNIQUE",
]

BATCH_UPSERT = """
UNWIND $rows AS row
MERGE (c:Customer {id: row.CustomerID})
SET c.tenureMonths = toInteger(row.TenureMonths),
    c.monthlyCharges = toFloat(row.MonthlyCharges),
    c.totalCharges = toFloat(row.TotalCharges),
    c.satisfactionScore = toInteger(row.SatisfactionScore),
    c.retentionOffer = toInteger(row.RetentionOffer),
    c.churned = (toInteger(row.ChurnValue) = 1)
MERGE (ct:Contract {type: row.Contract})
MERGE (c)-[:HAS_CONTRACT]->(ct)
MERGE (s:InternetService {type: row.InternetService})
MERGE (c)-[:USES_SERVICE]->(s)
MERGE (p:PaymentMethod {type: row.PaymentMethod})
MERGE (c)-[:PAYS_VIA]->(p)
FOREACH (_ IN CASE WHEN row.ChurnReason <> 'None' THEN [1] ELSE [] END |
  MERGE (r:ChurnReason {name: row.ChurnReason})
  MERGE (c)-[:CHURNED_DUE_TO]->(r)
)
"""

GRAPHRAG_QUERY = """
MATCH (s:InternetService)<-[:USES_SERVICE]-(c:Customer)-[:CHURNED_DUE_TO]->(r:ChurnReason)
RETURN s.type AS service, r.name AS reason, count(c) AS accounts,
       round(avg(c.satisfactionScore), 2) AS avgSatisfaction
ORDER BY accounts DESC
LIMIT 8
"""


def main():
    df = pd.read_csv(DATA_PATH)
    records = df.to_dict(orient="records")

    with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)) as driver:
        driver.verify_connectivity()
        print(f"Connected to Neo4j at {NEO4J_URI}")

        with driver.session(database=NEO4J_DATABASE) as session:
            for stmt in SCHEMA_STATEMENTS:
                session.run(stmt)

            batch_size = 500
            for i in range(0, len(records), batch_size):
                session.run(BATCH_UPSERT, rows=records[i : i + batch_size])
            print(f"Loaded {len(records):,} subscribers into the Neo4j Knowledge Graph.")

            print("\nTop Multi-Hop Churn Clusters (GraphRAG Evidence Context):")
            result = session.run(GRAPHRAG_QUERY)
            for rec in result:
                print(
                    f"  - {rec['service']} -> {rec['reason']}: "
                    f"{rec['accounts']} accounts (avg satisfaction {rec['avgSatisfaction']})"
                )


if __name__ == "__main__":
    main()
