SELECT w_tax FROM warehouse WHERE w_id = 7;
SELECT c_discount, c_last, c_credit FROM customer
WHERE c_w_id = 7 AND c_d_id = 3 AND c_id = 1024;
UPDATE district SET d_next_o_id = d_next_o_id + 1
WHERE d_w_id = 7 AND d_id = 3
RETURNING d_next_o_id, d_tax;
INSERT INTO orders (o_id, o_d_id, o_w_id, o_c_id, o_entry_d, o_carrier_id, o_ol_cnt, o_all_local)
SELECT d_next_o_id - 1, d_id, d_w_id, 1024, now(), NULL, 5, 1
FROM district WHERE d_w_id = 7 AND d_id = 3;
INSERT INTO new_orders (no_o_id, no_d_id, no_w_id)
SELECT d_next_o_id - 1, d_id, d_w_id
FROM district WHERE d_w_id = 7 AND d_id = 3;
SELECT i_id, i_price, i_name, i_data FROM item
WHERE i_id IN (1501, 23087, 40012, 77123, 98001);
UPDATE stock
SET s_quantity = CASE WHEN s_quantity >= 15 THEN s_quantity - 5 ELSE s_quantity - 5 + 91 END,
    s_ytd = s_ytd + 5,
    s_order_cnt = LEAST(s_order_cnt + 1, 32767)
WHERE s_w_id = 7 AND s_i_id IN (1501, 23087, 40012, 77123, 98001);
INSERT INTO order_line (ol_o_id, ol_d_id, ol_w_id, ol_number, ol_i_id, ol_supply_w_id,
                        ol_delivery_d, ol_quantity, ol_amount, ol_dist_info)
SELECT d.d_next_o_id - 1, d.d_id, d.d_w_id, x.n, x.i, d.d_w_id, NULL, 5,
       5 * it.i_price, 'dist-info-' || x.n
FROM district d,
     (VALUES (1, 1501), (2, 23087), (3, 40012), (4, 77123), (5, 98001)) AS x(n, i)
     JOIN item it ON it.i_id = x.i
WHERE d.d_w_id = 7 AND d.d_id = 3;
