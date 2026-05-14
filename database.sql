-- Run this in phpMyAdmin or WAMP MySQL console

CREATE DATABASE IF NOT EXISTS fishfinal 
    CHARACTER SET utf8mb4 
    COLLATE utf8mb4_general_ci;

USE fishfinal;

CREATE TABLE IF NOT EXISTS fish (
  id          INT AUTO_INCREMENT PRIMARY KEY,
  image_path  VARCHAR(512),
  status      VARCHAR(64),
  disease     VARCHAR(128),
  explanation TEXT,
  feeding     TEXT,
  treatment   TEXT,
  medical     TEXT,
  lifespan    VARCHAR(64),
  timestamp   DATETIME DEFAULT CURRENT_TIMESTAMP
);