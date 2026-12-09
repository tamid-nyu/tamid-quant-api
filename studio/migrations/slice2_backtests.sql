-- Slice 2: shared dataset catalog and sandboxed backtest runs. Idempotent, applied after schema.sql.

create table if not exists datasets (
  id uuid primary key default gen_random_uuid(),
  name text not null,
  request jsonb not null,
  request_sha text not null unique,
  source text not null,
  symbols text[] not null default '{}',
  fields text[] not null default '{}',
  frequency text not null,
  rows int,
  first_at timestamptz,
  last_at timestamptz,
  bytes int,
  blob_path text,
  status text not null check (status in ('ready', 'pulling', 'failed', 'unavailable')),
  error text,
  pull_ms int,
  pulled_at timestamptz,
  pulled_by uuid references members(id) on delete set null,
  created_at timestamptz not null default now()
);
create index if not exists datasets_pulled on datasets (pulled_at desc);

create table if not exists runs (
  id uuid primary key default gen_random_uuid(),
  strategy_id uuid not null references strategies(id) on delete cascade,
  strategy_version int not null,
  member_id uuid not null references members(id) on delete cascade,
  script text not null,
  params jsonb not null default '{}'::jsonb,
  settings jsonb not null default '{}'::jsonb,
  dataset_ids uuid[] not null default '{}',
  sources jsonb not null default '[]'::jsonb,
  status text not null default 'queued' check (status in ('queued', 'running', 'done', 'failed')),
  stage text,
  error text,
  detail text,
  metrics jsonb,
  equity jsonb,
  trades jsonb,
  positions jsonb,
  period jsonb,
  log text,
  sandbox jsonb,
  created_at timestamptz not null default now(),
  started_at timestamptz,
  finished_at timestamptz,
  ms int
);
create index if not exists runs_strategy on runs (strategy_id, created_at desc);
create index if not exists runs_member on runs (member_id, created_at desc);

-- The sandbox base image: a snapshot with Python and the allowed packages, built once and reused.
create table if not exists sandbox_images (
  name text primary key,
  snapshot_id text not null,
  created_at timestamptz not null default now()
);
