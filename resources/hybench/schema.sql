CREATE SCHEMA IF NOT EXISTS hybench;

CREATE TABLE IF NOT EXISTS hybench.customer (
  custid INT PRIMARY KEY,
  companyid INT,
  gender CHAR(6),
  name CHAR(15),
  age INT,
  phone CHAR(11),
  province CHAR(15),
  city CHAR(15),
  loan_balance REAL,
  saving_credit INT,
  checking_credit INT,
  loan_credit INT,
  isblocked INT,
  created_date DATE,
  last_update_timestamp TIMESTAMP
);

CREATE TABLE IF NOT EXISTS hybench.company (
  companyid INT PRIMARY KEY,
  name VARCHAR,
  category VARCHAR,
  staff_size INT,
  loan_balance REAL,
  phone CHAR(11),
  province CHAR(15),
  city CHAR(15),
  saving_credit INT,
  checking_credit INT,
  loan_credit INT,
  isblocked INT,
  created_date DATE,
  last_update_timestamp TIMESTAMP
);

CREATE TABLE IF NOT EXISTS hybench.savingaccount (
  accountid INT PRIMARY KEY,
  userid INT,
  balance REAL,
  isblocked INT,
  timestamp TIMESTAMP,
  fresh_ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS hybench.checkingaccount (
  accountid INT PRIMARY KEY,
  userid INT,
  balance REAL,
  isblocked INT,
  timestamp TIMESTAMP
);

CREATE TABLE IF NOT EXISTS hybench.transfer (
  id INT PRIMARY KEY,
  sourceid INT,
  targetid INT,
  amount REAL,
  type CHAR(10),
  timestamp TIMESTAMP,
  fresh_ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS hybench.checking (
  id INT PRIMARY KEY,
  sourceid INT,
  targetid INT,
  amount REAL,
  type CHAR(10),
  timestamp TIMESTAMP
);

CREATE TABLE IF NOT EXISTS hybench.loanapps (
  id INT PRIMARY KEY,
  applicantid INT,
  amount REAL,
  duration INT,
  status CHAR(12),
  timestamp TIMESTAMP
);

CREATE TABLE IF NOT EXISTS hybench.loantrans (
  id INT PRIMARY KEY,
  applicantid INT,
  appid INT,
  amount REAL,
  status CHAR(12),
  timestamp TIMESTAMP,
  duration INT,
  contract_timestamp TIMESTAMP,
  delinquency INT
);

CREATE INDEX IF NOT EXISTS idx_loanapps_1 ON hybench.loanapps(applicantid);

CREATE INDEX IF NOT EXISTS idx_loanapps_2 ON hybench.loanapps(timestamp);

CREATE INDEX IF NOT EXISTS idx_loantrans_1 ON hybench.loantrans(applicantid);

CREATE INDEX IF NOT EXISTS idx_loantrans_2 ON hybench.loantrans(timestamp);

CREATE INDEX IF NOT EXISTS idx_transfer_1 ON hybench.transfer(sourceid);

CREATE INDEX IF NOT EXISTS idx_transfer_2 ON hybench.transfer(targetid);

CREATE INDEX IF NOT EXISTS idx_transfer_3 ON hybench.transfer(type);

CREATE INDEX IF NOT EXISTS idx_checking_1 ON hybench.checking(sourceid);

CREATE INDEX IF NOT EXISTS idx_checking_2 ON hybench.checking(targetid);

CREATE INDEX IF NOT EXISTS idx_customer_1 ON hybench.customer(companyid);

CREATE INDEX IF NOT EXISTS idx_company_1 ON hybench.company(category);

CREATE INDEX IF NOT EXISTS idx_sa_1 ON hybench.savingaccount(userid);

CREATE INDEX IF NOT EXISTS idx_ca_1 ON hybench.checkingaccount(userid);
-- MORPHER_LOGICAL_RELATIONS: [{"from": "customer.companyid", "to": "company.companyid"}, {"from": "loantrans.appid", "to": "loanapps.id"}]
