CREATE SCHEMA IF NOT EXISTS chbenchmark;

CREATE TABLE IF NOT EXISTS chbenchmark.warehouse (
  w_id INT NOT NULL,
  w_ytd DECIMAL(12, 2) NOT NULL,
  w_tax DECIMAL(4, 4) NOT NULL,
  w_name VARCHAR(10) NOT NULL,
  w_street_1 VARCHAR(20) NOT NULL,
  w_street_2 VARCHAR(20) NOT NULL,
  w_city VARCHAR(20) NOT NULL,
  w_state CHAR(2) NOT NULL,
  w_zip CHAR(9) NOT NULL,
  PRIMARY KEY (w_id)
);

CREATE TABLE IF NOT EXISTS chbenchmark.item (
  i_id INT NOT NULL,
  i_name VARCHAR(24) NOT NULL,
  i_price DECIMAL(5, 2) NOT NULL,
  i_data VARCHAR(50) NOT NULL,
  i_im_id INT NOT NULL,
  PRIMARY KEY (i_id)
);

CREATE TABLE IF NOT EXISTS chbenchmark.stock (
  s_w_id INT NOT NULL,
  s_i_id INT NOT NULL,
  s_quantity INT NOT NULL,
  s_ytd DECIMAL(8, 2) NOT NULL,
  s_order_cnt INT NOT NULL,
  s_remote_cnt INT NOT NULL,
  s_data VARCHAR(50) NOT NULL,
  s_dist_01 CHAR(24) NOT NULL,
  s_dist_02 CHAR(24) NOT NULL,
  s_dist_03 CHAR(24) NOT NULL,
  s_dist_04 CHAR(24) NOT NULL,
  s_dist_05 CHAR(24) NOT NULL,
  s_dist_06 CHAR(24) NOT NULL,
  s_dist_07 CHAR(24) NOT NULL,
  s_dist_08 CHAR(24) NOT NULL,
  s_dist_09 CHAR(24) NOT NULL,
  s_dist_10 CHAR(24) NOT NULL,
  FOREIGN KEY (s_w_id) REFERENCES chbenchmark.warehouse (
    w_id
  ) ON DELETE CASCADE,
  FOREIGN KEY (s_i_id) REFERENCES chbenchmark.item (
    i_id
  ) ON DELETE CASCADE,
  PRIMARY KEY (s_w_id, s_i_id)
);

CREATE TABLE IF NOT EXISTS chbenchmark.district (
  d_w_id INT NOT NULL,
  d_id INT NOT NULL,
  d_ytd DECIMAL(12, 2) NOT NULL,
  d_tax DECIMAL(4, 4) NOT NULL,
  d_next_o_id INT NOT NULL,
  d_name VARCHAR(10) NOT NULL,
  d_street_1 VARCHAR(20) NOT NULL,
  d_street_2 VARCHAR(20) NOT NULL,
  d_city VARCHAR(20) NOT NULL,
  d_state CHAR(2) NOT NULL,
  d_zip CHAR(9) NOT NULL,
  FOREIGN KEY (d_w_id) REFERENCES chbenchmark.warehouse (
    w_id
  ) ON DELETE CASCADE,
  PRIMARY KEY (d_w_id, d_id)
);

CREATE TABLE IF NOT EXISTS chbenchmark.customer (
  c_w_id INT NOT NULL,
  c_d_id INT NOT NULL,
  c_id INT NOT NULL,
  c_discount DECIMAL(4, 4) NOT NULL,
  c_credit CHAR(2) NOT NULL,
  c_last VARCHAR(16) NOT NULL,
  c_first VARCHAR(16) NOT NULL,
  c_credit_lim DECIMAL(12, 2) NOT NULL,
  c_balance DECIMAL(12, 2) NOT NULL,
  c_ytd_payment DOUBLE PRECISION NOT NULL,
  c_payment_cnt INT NOT NULL,
  c_delivery_cnt INT NOT NULL,
  c_street_1 VARCHAR(20) NOT NULL,
  c_street_2 VARCHAR(20) NOT NULL,
  c_city VARCHAR(20) NOT NULL,
  c_state CHAR(2) NOT NULL,
  c_zip CHAR(9) NOT NULL,
  c_phone CHAR(16) NOT NULL,
  c_since TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  c_middle CHAR(2) NOT NULL,
  c_data VARCHAR(500) NOT NULL,
  FOREIGN KEY (c_w_id, c_d_id) REFERENCES chbenchmark.district (
    d_w_id,
    d_id
  ) ON DELETE CASCADE,
  PRIMARY KEY (c_w_id, c_d_id, c_id)
);

CREATE TABLE IF NOT EXISTS chbenchmark.history (
  h_c_id INT NOT NULL,
  h_c_d_id INT NOT NULL,
  h_c_w_id INT NOT NULL,
  h_d_id INT NOT NULL,
  h_w_id INT NOT NULL,
  h_date TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  h_amount DECIMAL(6, 2) NOT NULL,
  h_data VARCHAR(24) NOT NULL,
  FOREIGN KEY (h_c_w_id, h_c_d_id, h_c_id) REFERENCES chbenchmark.customer (
    c_w_id,
    c_d_id,
    c_id
  ) ON DELETE CASCADE,
  FOREIGN KEY (h_w_id, h_d_id) REFERENCES chbenchmark.district (
    d_w_id,
    d_id
  ) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chbenchmark.oorder (
  o_w_id INT NOT NULL,
  o_d_id INT NOT NULL,
  o_id INT NOT NULL,
  o_c_id INT NOT NULL,
  o_carrier_id INT DEFAULT NULL,
  o_ol_cnt INT NOT NULL,
  o_all_local INT NOT NULL,
  o_entry_d TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (o_w_id, o_d_id, o_id),
  FOREIGN KEY (o_w_id, o_d_id, o_c_id) REFERENCES chbenchmark.customer (
    c_w_id,
    c_d_id,
    c_id
  ) ON DELETE CASCADE,
  UNIQUE (
    o_w_id,
    o_d_id,
    o_c_id,
    o_id
  )
);

CREATE TABLE IF NOT EXISTS chbenchmark.new_order (
  no_w_id INT NOT NULL,
  no_d_id INT NOT NULL,
  no_o_id INT NOT NULL,
  FOREIGN KEY (no_w_id, no_d_id, no_o_id) REFERENCES chbenchmark.oorder (
    o_w_id,
    o_d_id,
    o_id
  ) ON DELETE CASCADE,
  PRIMARY KEY (no_w_id, no_d_id, no_o_id)
);

CREATE TABLE IF NOT EXISTS chbenchmark.order_line (
  ol_w_id INT NOT NULL,
  ol_d_id INT NOT NULL,
  ol_o_id INT NOT NULL,
  ol_number INT NOT NULL,
  ol_i_id INT NOT NULL,
  ol_delivery_d TIMESTAMP NULL DEFAULT NULL,
  ol_amount DECIMAL(6, 2) NOT NULL,
  ol_supply_w_id INT NOT NULL,
  ol_quantity DECIMAL(6, 2) NOT NULL,
  ol_dist_info CHAR(24) NOT NULL,
  FOREIGN KEY (ol_w_id, ol_d_id, ol_o_id) REFERENCES chbenchmark.oorder (
    o_w_id,
    o_d_id,
    o_id
  ) ON DELETE CASCADE,
  FOREIGN KEY (ol_supply_w_id, ol_i_id) REFERENCES chbenchmark.stock (
    s_w_id,
    s_i_id
  ) ON DELETE CASCADE,
  PRIMARY KEY (ol_w_id, ol_d_id, ol_o_id, ol_number)
);

CREATE INDEX IF NOT EXISTS idx_customer_name ON chbenchmark.customer(c_w_id, c_d_id, c_last, c_first);

-- Support supply reconciliation for every method at the large native scale.
CREATE INDEX IF NOT EXISTS idx_order_line_supply ON chbenchmark.order_line(ol_supply_w_id, ol_i_id);

CREATE TABLE IF NOT EXISTS chbenchmark.region (
  r_regionkey INT NOT NULL,
  r_name CHAR(55) NOT NULL,
  r_comment CHAR(152) NOT NULL,
  PRIMARY KEY (r_regionkey)
);

CREATE TABLE IF NOT EXISTS chbenchmark.nation (
  n_nationkey INT NOT NULL,
  n_name CHAR(25) NOT NULL,
  n_regionkey INT NOT NULL,
  n_comment CHAR(152) NOT NULL,
  FOREIGN KEY (n_regionkey) REFERENCES chbenchmark.region (
    r_regionkey
  ) ON DELETE CASCADE,
  PRIMARY KEY (n_nationkey)
);

CREATE TABLE IF NOT EXISTS chbenchmark.supplier (
  su_suppkey INT NOT NULL,
  su_name CHAR(25) NOT NULL,
  su_address VARCHAR(40) NOT NULL,
  su_nationkey INT NOT NULL,
  su_phone CHAR(15) NOT NULL,
  su_acctbal DECIMAL(12, 2) NOT NULL,
  su_comment CHAR(101) NOT NULL,
  FOREIGN KEY (su_nationkey) REFERENCES chbenchmark.nation (
    n_nationkey
  ) ON DELETE CASCADE,
  PRIMARY KEY (su_suppkey)
);
