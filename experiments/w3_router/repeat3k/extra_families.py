"""Analytical questions for W3's immutable TPC-H and TPC-DS snapshots.

Each family has its own query; the shared parameter scopes the population.
"""
H = [
    ("How many customers belong to each market segment?", """
    SELECT c_mktsegment, count(*) FROM customer JOIN nation ON c_nationkey=n_nationkey
    WHERE n_name='{nation}' GROUP BY 1 ORDER BY 1"""),
    ("Which five customers have the largest account balance? Return customer key and balance, breaking ties by lowest key.", """
    SELECT c_custkey,c_acctbal FROM customer JOIN nation ON c_nationkey=n_nationkey
    WHERE n_name='{nation}' ORDER BY c_acctbal DESC,c_custkey LIMIT 5"""),
    ("For each market segment, how many customers have a balance above their segment's national average?", """
    WITH x AS (SELECT c_mktsegment,c_acctbal,avg(c_acctbal) OVER(PARTITION BY c_mktsegment) AS a
    FROM customer JOIN nation ON c_nationkey=n_nationkey WHERE n_name='{nation}')
    SELECT c_mktsegment,count(*) FILTER(WHERE c_acctbal>a) FROM x GROUP BY 1 ORDER BY 1"""),
    ("How many suppliers have a negative balance, and what is their combined balance?", """
    SELECT count(*), sum(s_acctbal) FROM supplier JOIN nation ON s_nationkey=n_nationkey
    WHERE n_name='{nation}' AND s_acctbal<0"""),
    ("What are the minimum, median and maximum supplier balances?", """
    SELECT min(s_acctbal),median(s_acctbal),max(s_acctbal) FROM supplier JOIN nation
    ON s_nationkey=n_nationkey WHERE n_name='{nation}'"""),
    ("Compare customer and supplier populations. Return their two counts and the difference, customers minus suppliers.", """
    WITH n AS (SELECT n_nationkey k FROM nation WHERE n_name='{nation}'),
    a AS (SELECT count(*) v FROM customer,n WHERE c_nationkey=k),
    b AS (SELECT count(*) v FROM supplier,n WHERE s_nationkey=k)
    SELECT a.v,b.v,a.v-b.v FROM a,b"""),
    ("Which five suppliers have balances closest to zero? Return supplier key and signed balance, breaking ties by key.", """
    SELECT s_suppkey,s_acctbal FROM supplier JOIN nation ON s_nationkey=n_nationkey
    WHERE n_name='{nation}' ORDER BY abs(s_acctbal),s_suppkey LIMIT 5"""),
    ("Which customer market segments have the largest proportion of negative balances? Return all tied winners and their negative and total counts.", """
    WITH g AS (SELECT c_mktsegment s,count(*) FILTER(WHERE c_acctbal<0) neg,count(*) total
    FROM customer JOIN nation ON c_nationkey=n_nationkey WHERE n_name='{nation}' GROUP BY 1)
    SELECT s,neg,total FROM g QUALIFY dense_rank() OVER(ORDER BY neg::DOUBLE/total DESC)=1 ORDER BY s"""),
    ("For the lowest 100 customer keys, return the customer key and order count, including customers with no orders.", """
    WITH c AS (SELECT c_custkey k FROM customer JOIN nation ON c_nationkey=n_nationkey
    WHERE n_name='{nation}' ORDER BY k LIMIT 100)
    SELECT k,count(o_orderkey) FROM c LEFT JOIN orders ON o_custkey=k GROUP BY k ORDER BY k"""),
    ("For the ten lowest supplier keys, return each key, its part count and the total available units.", """
    WITH s AS (SELECT s_suppkey k FROM supplier JOIN nation ON s_nationkey=n_nationkey
    WHERE n_name='{nation}' ORDER BY k LIMIT 10)
    SELECT k,count(ps_partkey),coalesce(sum(ps_availqty),0) FROM s LEFT JOIN partsupp ON ps_suppkey=k GROUP BY k ORDER BY k"""),
    ("Compare each supplier with the preceding supplier by key. Return the five largest balance increases as key and change, breaking ties by key.", """
    WITH s AS (SELECT s_suppkey k,s_acctbal-lag(s_acctbal) OVER(ORDER BY s_suppkey) delta
    FROM supplier JOIN nation ON s_nationkey=n_nationkey WHERE n_name='{nation}')
    SELECT k,delta FROM s WHERE delta>0 ORDER BY delta DESC,k LIMIT 5"""),
    ("Among customers above the largest supplier balance in this nation, return the count and the highest customer balance.", """
    WITH n AS (SELECT n_nationkey k FROM nation WHERE n_name='{nation}')
    SELECT count(*),max(c_acctbal) FROM customer,n WHERE c_nationkey=k AND c_acctbal>
    (SELECT max(s_acctbal) FROM supplier,n WHERE s_nationkey=k)"""),
]

D = [
    ("Return customer counts by current address state.", """
    SELECT ca_state,count(*) FROM customer JOIN customer_address ON c_current_addr_sk=ca_address_sk
    WHERE c_birth_month={month} GROUP BY 1 ORDER BY 1"""),
    ("Which five birth countries have the most customers? Return country and count; break ties alphabetically and exclude unknown countries.", """
    SELECT c_birth_country,count(*) n FROM customer WHERE c_birth_month={month} AND c_birth_country IS NOT NULL
    GROUP BY 1 ORDER BY n DESC,c_birth_country LIMIT 5"""),
    ("Return the minimum and maximum known birth year and the number of distinct known years.", """
    SELECT min(c_birth_year),max(c_birth_year),count(DISTINCT c_birth_year) FROM customer WHERE c_birth_month={month}"""),
    ("Which current addresses are shared by the most customers? Return the address keys and counts for ties, keeping the lowest 100 keys.", """
    WITH a AS (SELECT c_current_addr_sk k,count(*) n FROM customer WHERE c_birth_month={month}
    AND c_current_addr_sk IS NOT NULL GROUP BY 1) SELECT k,n FROM a QUALIFY rank() OVER(ORDER BY n DESC)=1 ORDER BY k LIMIT 100"""),
    ("For each current marital status, return customer count and the average reported dependent count.", """
    SELECT cd_marital_status,count(*),avg(cd_dep_count) FROM customer JOIN customer_demographics
    ON c_current_cdemo_sk=cd_demo_sk WHERE c_birth_month={month} GROUP BY 1 ORDER BY 1"""),
    ("Return current household income band lower and upper bounds and customer counts for each band.", """
    SELECT ib_lower_bound,ib_upper_bound,count(*) FROM customer JOIN household_demographics ON c_current_hdemo_sk=hd_demo_sk
    JOIN income_band ON hd_income_band_sk=ib_income_band_sk WHERE c_birth_month={month} GROUP BY 1,2 ORDER BY 1,2"""),
    ("For each current address state, how many customers lack a first sales date and how many have one?", """
    SELECT ca_state,count(*) FILTER(WHERE c_first_sales_date_sk IS NULL),count(c_first_sales_date_sk)
    FROM customer JOIN customer_address ON c_current_addr_sk=ca_address_sk WHERE c_birth_month={month} GROUP BY 1 ORDER BY 1"""),
    ("How many customers live at a current address that nobody born in any other known month shares?", """
    SELECT count(*) FROM customer c WHERE c.c_birth_month={month} AND c.c_current_addr_sk IS NOT NULL
    AND NOT EXISTS (SELECT 1 FROM customer o WHERE o.c_current_addr_sk=c.c_current_addr_sk AND o.c_birth_month<>{month})"""),
    ("Return the five most common known first and last name pairs, with counts; break ties alphabetically by first and last name.", """
    SELECT c_first_name,c_last_name,count(*) n FROM customer WHERE c_birth_month={month}
    AND c_first_name IS NOT NULL AND c_last_name IS NOT NULL GROUP BY 1,2 ORDER BY n DESC,1,2 LIMIT 5"""),
    ("For each known birth year, give its customer count and cumulative count through that year.", """
    SELECT c_birth_year,count(*) n,sum(count(*)) OVER(ORDER BY c_birth_year) FROM customer WHERE c_birth_month={month}
    AND c_birth_year IS NOT NULL GROUP BY 1 ORDER BY 1"""),
    ("For the 50 lowest customer keys, return key and distinct store ticket count including zero.", """
    WITH c AS (SELECT c_customer_sk k FROM customer WHERE c_birth_month={month} ORDER BY 1 LIMIT 50)
    SELECT k,count(DISTINCT ss_ticket_number) FROM c LEFT JOIN store_sales ON ss_customer_sk=k GROUP BY k ORDER BY k"""),
    ("Among the 50 lowest customer keys, how many placed a billed web order and how many placed a billed catalog order? Count each customer once per channel.", """
    WITH c AS (SELECT c_customer_sk k FROM customer WHERE c_birth_month={month} ORDER BY 1 LIMIT 50)
    SELECT (SELECT count(DISTINCT ws_bill_customer_sk) FROM web_sales JOIN c ON k=ws_bill_customer_sk),
    (SELECT count(DISTINCT cs_bill_customer_sk) FROM catalog_sales JOIN c ON k=cs_bill_customer_sk)"""),
]
