WITH oldest AS (
    SELECT no_d_id, min(no_o_id) AS o_id FROM new_orders
    WHERE no_w_id = 33 GROUP BY no_d_id),
deleted AS (
    DELETE FROM new_orders n USING oldest
    WHERE n.no_w_id = 33 AND n.no_d_id = oldest.no_d_id AND n.no_o_id = oldest.o_id
    RETURNING n.no_d_id, n.no_o_id),
delivered AS (
    UPDATE orders SET o_carrier_id = 4 FROM deleted
    WHERE o_w_id = 33 AND o_d_id = deleted.no_d_id AND o_id = deleted.no_o_id
    RETURNING o_d_id, o_id, o_c_id),
lines AS (
    UPDATE order_line SET ol_delivery_d = now() FROM delivered
    WHERE ol_w_id = 33 AND ol_d_id = delivered.o_d_id AND ol_o_id = delivered.o_id
    RETURNING ol_d_id, ol_o_id, ol_amount)
UPDATE customer c
SET c_balance = c_balance + s.amount, c_delivery_cnt = LEAST(c_delivery_cnt + 1, 32767)
FROM (SELECT d.o_d_id, d.o_c_id, sum(l.ol_amount) AS amount
      FROM delivered d JOIN lines l ON l.ol_d_id = d.o_d_id AND l.ol_o_id = d.o_id
      GROUP BY d.o_d_id, d.o_c_id) s
WHERE c.c_w_id = 33 AND c.c_d_id = s.o_d_id AND c.c_id = s.o_c_id;
