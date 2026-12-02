-- users table
CREATE TABLE users (
  id INTEGER PRIMARY KEY,
  name TEXT
);

CREATE INDEX idx_users_name ON users(name);
