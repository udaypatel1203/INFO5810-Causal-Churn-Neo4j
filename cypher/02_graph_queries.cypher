// =====================================================================
// INFO 5810 — Multi-Hop Graph Discovery & GraphRAG Context Queries
// =====================================================================

// 1. Compound High-Risk Segment (Month-to-month + Fiber optic + Electronic check)
MATCH (c:Customer)-[:HAS_CONTRACT]->(ct:Contract {type: 'Month-to-month'}),
      (c)-[:USES_SERVICE]->(s:InternetService {type: 'Fiber optic'}),
      (c)-[:PAYS_VIA]->(p:PaymentMethod {type: 'Electronic check'})
RETURN count(c) AS cohortSize,
       round(100.0 * sum(CASE WHEN c.churned THEN 1 ELSE 0 END) / count(c), 1) AS churnPct,
       round(avg(c.monthlyCharges), 2) AS avgMonthlyCharge;

// 2. Multi-Hop Root Cause Clusters (Service -> Churned Customers -> Exit Reason)
MATCH (s:InternetService)<-[:USES_SERVICE]-(c:Customer)-[:CHURNED_DUE_TO]->(r:ChurnReason)
RETURN s.type AS internetService,
       r.name AS churnReason,
       count(c) AS churnedCustomers,
       round(avg(c.satisfactionScore), 2) AS avgSatisfaction
ORDER BY churnedCustomers DESC
LIMIT 10;

// 3. GraphRAG Community Summary Context for a Priority Segment
MATCH (ct:Contract {type: 'Month-to-month'})<-[:HAS_CONTRACT]-(c:Customer)-[:USES_SERVICE]->(s:InternetService {type: 'Fiber optic'})
OPTIONAL MATCH (c)-[:CHURNED_DUE_TO]->(r:ChurnReason)
WITH ct.type AS contract, s.type AS service, r.name AS reason, count(c) AS accounts, avg(c.tenureMonths) AS avgTenure
WHERE reason IS NOT NULL
RETURN contract, service, reason, accounts, round(avgTenure, 1) AS avgTenureMonths
ORDER BY accounts DESC;
