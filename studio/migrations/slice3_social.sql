-- Slice 3: publishing, posts, comments and the feed. Idempotent; applied after schema.sql by db.migrate().

alter table strategies add column if not exists published_at timestamptz;
alter table strategies add column if not exists published_version int;
create index if not exists strategies_published on strategies (published_at desc) where status = 'published';

-- Profile facts from the TAMID board list: headshot thumbnail and the board flag (hide rights).
alter table members add column if not exists photo_url text;
alter table members add column if not exists is_board boolean not null default false;

create table if not exists posts (
  id uuid primary key default gen_random_uuid(),
  member_id uuid not null references members(id) on delete cascade,
  strategy_id uuid references strategies(id) on delete set null,
  body text not null check (char_length(body) between 1 and 4000),
  created_at timestamptz not null default now(),
  edited_at timestamptz,
  deleted_at timestamptz,
  hidden_at timestamptz,
  hidden_by uuid references members(id) on delete set null
);
create index if not exists posts_feed on posts (created_at desc) where deleted_at is null;
create index if not exists posts_member on posts (member_id, created_at desc);

-- A comment belongs to exactly one post or one published strategy.
create table if not exists comments (
  id uuid primary key default gen_random_uuid(),
  post_id uuid references posts(id) on delete cascade,
  strategy_id uuid references strategies(id) on delete cascade,
  member_id uuid not null references members(id) on delete cascade,
  body text not null check (char_length(body) between 1 and 2000),
  created_at timestamptz not null default now(),
  edited_at timestamptz,
  deleted_at timestamptz,
  hidden_at timestamptz,
  hidden_by uuid references members(id) on delete set null,
  check ((post_id is null) <> (strategy_id is null))
);
create index if not exists comments_post on comments (post_id, created_at) where post_id is not null;
create index if not exists comments_strategy on comments (strategy_id, created_at) where strategy_id is not null;
