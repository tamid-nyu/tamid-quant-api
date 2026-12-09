-- Slice 4: published strategies connected to live markets as paper portfolios. Idempotent.
--
-- A deployment pins the published version it was connected with: its script, params and data spec are copied in
-- at connect time and can never change. Editing or republishing the strategy does not touch a running record;
-- reconnecting starts a new deployment (a new record) at the newer version.
--
-- paper_ticks is the live record and is append-only: one row per new bar, holding the target the script output at
-- decision time with the data timestamp it saw, and the equity marked from the previous tick's holdings at prices
-- observed after that decision. Rows are never updated; deletes are refused unless an operator sets
-- quant.purge = 'on' in their own session (test clean-up only; the API never does).

create table if not exists deployments (
  id uuid primary key default gen_random_uuid(),
  strategy_id uuid not null references strategies(id) on delete cascade,
  version int not null,
  member_id uuid not null references members(id) on delete cascade,
  script text not null,
  params jsonb not null default '{}'::jsonb,
  data_spec jsonb not null default '[]'::jsonb,
  settings jsonb not null default '{}'::jsonb,
  capital numeric not null check (capital > 0),
  cadence text not null check (cadence in ('hour', 'day')),
  status text not null default 'active' check (status in ('active', 'stopped')),
  started_at timestamptz not null default now(),
  stopped_at timestamptz,
  last_tick_at timestamptz,
  checked_at timestamptz,
  ticking_since timestamptz,
  last_error text,
  last_error_at timestamptz
);
create unique index if not exists deployments_one_active on deployments (strategy_id) where status = 'active';
create index if not exists deployments_member on deployments (member_id, status);
create index if not exists deployments_strategy on deployments (strategy_id, started_at desc);

create table if not exists paper_ticks (
  deployment_id uuid not null references deployments(id) on delete cascade,
  seq int not null check (seq >= 1),
  decided_at timestamptz not null default now(),
  data_at timestamptz not null,
  prices jsonb not null,
  price_at jsonb not null default '{}'::jsonb,
  filled jsonb not null default '{}'::jsonb,
  fees numeric not null default 0,
  held jsonb not null default '{}'::jsonb,
  target jsonb not null default '{}'::jsonb,
  equity numeric not null,
  benchmark numeric,
  positions jsonb not null,
  primary key (deployment_id, seq),
  unique (deployment_id, data_at)
);

-- Append-only live record.
create or replace function paper_ticks_append_only() returns trigger language plpgsql as $$
begin
  if tg_op = 'DELETE' and coalesce(current_setting('quant.purge', true), '') = 'on' then
    return old;
  end if;
  raise exception 'paper_ticks is append-only: % is not allowed', tg_op;
end $$;
drop trigger if exists paper_ticks_append_only on paper_ticks;
create trigger paper_ticks_append_only before update or delete on paper_ticks
  for each row execute function paper_ticks_append_only();

-- A deployment's pinned version, code and terms never change after connect.
create or replace function deployments_pinned() returns trigger language plpgsql as $$
begin
  if new.strategy_id <> old.strategy_id or new.version <> old.version or new.member_id <> old.member_id
     or new.script <> old.script or new.params <> old.params or new.data_spec <> old.data_spec
     or new.settings <> old.settings or new.capital <> old.capital or new.cadence <> old.cadence
     or new.started_at <> old.started_at then
    raise exception 'a deployment''s pinned version and terms cannot change';
  end if;
  if old.status = 'stopped' and new.status <> 'stopped' then
    raise exception 'a stopped deployment cannot restart; connect again to start a new record';
  end if;
  return new;
end $$;
drop trigger if exists deployments_pinned on deployments;
create trigger deployments_pinned before update on deployments
  for each row execute function deployments_pinned();
