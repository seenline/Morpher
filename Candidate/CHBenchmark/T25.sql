SELECT c_balance, c_first, c_middle, c_last FROM customer
WHERE c_w_id = 21 AND c_d_id = 7 AND c_id = 1888;
SELECT o_id, o_entry_d, o_carrier_id FROM orders
WHERE o_w_id = 21 AND o_d_id = 7 AND o_c_id = 1888
ORDER BY o_id DESC LIMIT 1;
SELECT ol_i_id, ol_supply_w_id, ol_quantity, ol_amount, ol_delivery_d FROM order_line
WHERE ol_w_id = 21 AND ol_d_id = 7
  AND ol_o_id = (SELECT max(o_id) FROM orders
                 WHERE o_w_id = 21 AND o_d_id = 7 AND o_c_id = 1888);
