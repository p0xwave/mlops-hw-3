CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
 id text PRIMARY KEY, doc text, version int, body text, scope text, tenant text,
 imported boolean, embedding vector(384), revision text
);
CREATE TABLE IF NOT EXISTS memory (
 owner text, name text, value text, version int, PRIMARY KEY(owner,name)
);
CREATE TABLE IF NOT EXISTS mem_index (
 owner text, name text, version int, embedding vector(384), PRIMARY KEY(owner,name)
);
CREATE TABLE IF NOT EXISTS turns (
 id uuid PRIMARY KEY, owner text, session text, key text, question text, answer text,
 status text, config text, trace jsonb, created timestamptz default now(), UNIQUE(owner,key)
);
CREATE TABLE IF NOT EXISTS proposals (
 id uuid PRIMARY KEY REFERENCES turns(id), owner text, session text, body text, active boolean,
 confirm_key text, UNIQUE(owner,confirm_key)
);
CREATE TABLE IF NOT EXISTS tickets (
 proposal uuid PRIMARY KEY, payload jsonb NOT NULL
);
ALTER TABLE memory ADD COLUMN IF NOT EXISTS changed timestamptz DEFAULT now();
