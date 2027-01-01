SELECT count(DISTINCT s_i_id) AS low_stock
FROM district, order_line, stock
WHERE d_w_id = 45 AND d_id = 2
  AND ol_w_id = d_w_id AND ol_d_id = d_id
  AND ol_o_id < d_next_o_id AND ol_o_id >= d_next_o_id - 20
  AND s_w_id = d_w_id AND s_i_id = ol_i_id
  AND s_quantity < 15;
