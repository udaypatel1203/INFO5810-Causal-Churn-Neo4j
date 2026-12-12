// =====================================================================
// INFO 5810 — Neo4j Knowledge Graph Schema & CSV Ingestion
// Run in Neo4j Browser (http://localhost:7474) after docker compose up
// =====================================================================

CREATE CONSTRAINT customer_id IF NOT EXISTS
FOR (c:Customer) REQUIRE c.id IS UNIQUE;

CREATE CONSTRAINT contract_name IF NOT EXISTS
FOR (ct:Contract) REQUIRE ct.type IS UNIQUE;

CREATE CONSTRAINT service_name IF NOT EXISTS
FOR (s:InternetService) REQUIRE s.type IS UNIQUE;

CREATE CONSTRAINT payment_name IF NOT EXISTS
FOR (p:PaymentMethod) REQUIRE p.type IS UNIQUE;

CREATE CONSTRAINT reason_name IF NOT EXISTS
FOR (r:ChurnReason) REQUIRE r.name IS UNIQUE;

LOAD CSV WITH HEADERS FROM 'file:///telco_churn.csv' AS row
CALL {
  WITH row
  MERGE (c:Customer {id: row.CustomerID})
  SET c.tenureMonths = toInteger(row.TenureMonths),
      c.monthlyCharges = toFloat(row.MonthlyCharges),
      c.totalCharges = toFloat(row.TotalCharges),
      c.satisfactionScore = toInteger(row.SatisfactionScore),
      c.retentionOffer = toInteger(row.RetentionOffer),
      c.churned = (row.ChurnValue = '1')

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
} IN TRANSACTIONS OF 500 ROWS;
