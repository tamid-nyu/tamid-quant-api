-- Password sign-in beside the emailed code. Only a scrypt hash is stored (scrypt$n$r$p$salt$hash).
-- must_change_password: a temporary password set by a board member; the first sign-in with it may only
-- change the password.
alter table members add column if not exists password_hash text;
alter table members add column if not exists password_set_at timestamptz;
alter table members add column if not exists must_change_password boolean not null default false;

-- Failed password sign-ins per email (members or not, so a lock says nothing about who has a password).
create table if not exists password_failures (
  id bigserial primary key,
  email text not null,
  created_at timestamptz not null default now()
);
create index if not exists password_failures_email on password_failures (email, created_at);

create table if not exists password_locks (
  email text primary key,
  locked_until timestamptz not null
);
