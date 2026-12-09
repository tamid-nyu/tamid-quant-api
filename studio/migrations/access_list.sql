-- People the platform admits who are not on TAMID's member or board list yet
-- (new members, collaborators). Checked before the TAMID site's lists at sign-in.
create table if not exists access_list (
  email text primary key,
  first_name text,
  last_name text,
  label text,
  added_by text,
  created_at timestamptz not null default now()
);
