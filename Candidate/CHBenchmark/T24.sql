UPDATE warehouse SET w_ytd = w_ytd + 1250.00 WHERE w_id = 12;
SELECT w_name, w_street_1, w_city, w_state, w_zip FROM warehouse WHERE w_id = 12;
UPDATE district SET d_ytd = d_ytd + 1250.00 WHERE d_w_id = 12 AND d_id = 5;
SELECT d_name, d_street_1, d_city, d_state, d_zip FROM district
WHERE d_w_id = 12 AND d_id = 5;
UPDATE customer
SET c_balance = c_balance - 1250.00,
    c_ytd_payment = c_ytd_payment + 1250.00,
    c_payment_cnt = LEAST(c_payment_cnt + 1, 32767)
WHERE c_w_id = 12 AND c_d_id = 5 AND c_id = 2210
RETURNING c_first, c_last, c_balance, c_credit;
INSERT INTO history (h_c_id, h_c_d_id, h_c_w_id, h_d_id, h_w_id, h_date, h_amount, h_data)
VALUES (2210, 5, 12, 5, 12, now(), 1250.00, 'payment');
