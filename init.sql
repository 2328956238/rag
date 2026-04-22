-- 初始化 PostgreSQL 数据库
-- 创建扩展（如果需要）
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS hstore;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- 设置编码和时区
SET client_encoding = 'UTF8';
SET timezone = 'Asia/Shanghai';