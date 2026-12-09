-- TAMID Quant platform schema (Neon Postgres via the Vercel integration).
-- Idempotent: scripts/migrate.py applies this file as a whole; every statement can run twice.

create extension if not exists pgcrypto;

create table if not exists members (
  id uuid primary key default gen_random_uuid(),
  email text not null unique,
  first_name text,
  last_name text,
  semester text,
  created_at timestamptz not null default now(),
  last_seen_at timestamptz
);

create table if not exists sign_in_codes (
  id bigserial primary key,
  email text not null,
  code_hash text not null,
  expires_at timestamptz not null,
  attempts int not null default 0,
  used_at timestamptz,
  created_at timestamptz not null default now()
);
create index if not exists sign_in_codes_email on sign_in_codes (email, created_at desc);

-- kind 'session' = web sign-in (expires); kind 'mcp' = personal token for MCP clients (revocable).
create table if not exists tokens (
  id uuid primary key default gen_random_uuid(),
  member_id uuid not null references members(id) on delete cascade,
  kind text not null check (kind in ('session', 'mcp')),
  name text,
  token_hash text not null unique,
  created_at timestamptz not null default now(),
  last_used_at timestamptz,
  expires_at timestamptz,
  revoked_at timestamptz
);
create index if not exists tokens_member on tokens (member_id, kind);

create table if not exists strategies (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references members(id) on delete cascade,
  name text not null,
  status text not null default 'draft' check (status in ('draft', 'published', 'archived')),
  summary text not null default '',
  thesis text not null default '',
  at_a_glance jsonb not null default '{}'::jsonb,
  data_spec jsonb not null default '[]'::jsonb,
  params jsonb not null default '{}'::jsonb,
  script text not null,
  interface_version int not null default 1,
  checks jsonb not null default '[]'::jsonb,
  review jsonb not null default '{}'::jsonb,
  source jsonb not null default '{}'::jsonb,
  source_text text not null default '',
  agent_state text not null default 'done' check (agent_state in ('done', 'unavailable', 'failed')),
  model text,
  version int not null default 1,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index if not exists strategies_owner on strategies (owner_id, updated_at desc);

create table if not exists strategy_versions (
  strategy_id uuid not null references strategies(id) on delete cascade,
  version int not null,
  script text not null,
  params jsonb not null,
  data_spec jsonb not null,
  edited_by uuid references members(id) on delete set null,
  origin text not null check (origin in ('agent', 'web', 'mcp', 'template')),
  created_at timestamptz not null default now(),
  primary key (strategy_id, version)
);

create table if not exists agent_runs (
  id bigserial primary key,
  member_id uuid not null references members(id) on delete cascade,
  strategy_id uuid references strategies(id) on delete set null,
  model text not null,
  status text not null check (status in ('ok', 'failed', 'unavailable')),
  input_tokens int,
  output_tokens int,
  ms int,
  error text,
  created_at timestamptz not null default now()
);
create index if not exists agent_runs_member on agent_runs (member_id, created_at desc);
