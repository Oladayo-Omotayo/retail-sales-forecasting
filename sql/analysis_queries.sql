-- Retail sales analysis queries (SQLite dialect).
-- Executed by src/run_sql.py against a `transactions` table built from the
-- cleaned/flagged UCI Online Retail II data:
--   invoice, stock_code, description, quantity, invoice_date, price,
--   customer_id, country, revenue, is_cancellation, is_valid_sale
-- "Valid sales" exclude cancellations, non-positive quantity/price,
-- non-merchandise codes, missing descriptions and exact duplicates
-- (see src/analysis.py). Customer IDs are anonymised in the source data;
-- no individual-level rows are reported.

-- name: Revenue by country (top 15, with share of total)
SELECT
    country,
    COUNT(DISTINCT invoice)                       AS invoices,
    SUM(quantity)                                 AS units_sold,
    ROUND(SUM(revenue), 2)                        AS revenue_gbp,
    ROUND(100.0 * SUM(revenue) / SUM(SUM(revenue)) OVER (), 2) AS revenue_share_pct
FROM transactions
WHERE is_valid_sale = 1
GROUP BY country
ORDER BY revenue_gbp DESC
LIMIT 15;

-- name: Monthly revenue trend with month-on-month growth
WITH monthly AS (
    SELECT
        strftime('%Y-%m', invoice_date) AS month,
        COUNT(DISTINCT invoice)         AS invoices,
        SUM(revenue)                    AS revenue_gbp
    FROM transactions
    WHERE is_valid_sale = 1
    GROUP BY month
)
SELECT
    month,
    invoices,
    ROUND(revenue_gbp, 2) AS revenue_gbp,
    ROUND(100.0 * (revenue_gbp - LAG(revenue_gbp) OVER (ORDER BY month))
          / LAG(revenue_gbp) OVER (ORDER BY month), 2) AS mom_growth_pct
FROM monthly
ORDER BY month;

-- name: Top 15 products by revenue
SELECT
    description,
    SUM(quantity)            AS units_sold,
    COUNT(DISTINCT invoice)  AS invoices,
    ROUND(SUM(revenue), 2)   AS revenue_gbp,
    ROUND(AVG(price), 2)     AS avg_unit_price_gbp
FROM transactions
WHERE is_valid_sale = 1
GROUP BY description
ORDER BY revenue_gbp DESC
LIMIT 15;

-- name: Repeat-customer rate (identified customers only)
WITH customer_orders AS (
    SELECT customer_id, COUNT(DISTINCT invoice) AS orders
    FROM transactions
    WHERE is_valid_sale = 1 AND customer_id IS NOT NULL
    GROUP BY customer_id
)
SELECT
    COUNT(*)                                            AS identified_customers,
    SUM(CASE WHEN orders > 1 THEN 1 ELSE 0 END)         AS repeat_customers,
    ROUND(100.0 * SUM(CASE WHEN orders > 1 THEN 1 ELSE 0 END) / COUNT(*), 2)
                                                        AS repeat_customer_rate_pct,
    ROUND(AVG(orders), 2)                               AS avg_orders_per_customer
FROM customer_orders;

-- name: Cancellation rate
SELECT
    COUNT(DISTINCT invoice) AS total_invoices,
    COUNT(DISTINCT CASE WHEN is_cancellation = 1 THEN invoice END)
                            AS cancelled_invoices,
    ROUND(100.0 * COUNT(DISTINCT CASE WHEN is_cancellation = 1 THEN invoice END)
          / COUNT(DISTINCT invoice), 2) AS cancellation_rate_pct,
    SUM(is_cancellation)    AS cancellation_lines,
    ROUND(SUM(CASE WHEN is_cancellation = 1 THEN revenue ELSE 0 END), 2)
                            AS cancelled_value_gbp
FROM transactions;

-- name: Average order value by country (countries with 100+ invoices)
WITH orders AS (
    SELECT country, invoice, SUM(revenue) AS order_value
    FROM transactions
    WHERE is_valid_sale = 1
    GROUP BY country, invoice
)
SELECT
    country,
    COUNT(*)                    AS invoices,
    ROUND(AVG(order_value), 2)  AS avg_order_value_gbp,
    ROUND(SUM(order_value), 2)  AS revenue_gbp
FROM orders
GROUP BY country
HAVING COUNT(*) >= 100
ORDER BY avg_order_value_gbp DESC
LIMIT 15;
