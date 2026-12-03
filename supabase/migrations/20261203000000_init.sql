-- credits ---------------------------------------------------------------
create table public.credits (
  user_id uuid primary key references auth.users on delete cascade,
  balance int not null default 5,
  updated_at timestamptz not null default now()
);
alter table public.credits enable row level security;
create policy "read own credits" on public.credits for select to authenticated using (auth.uid() = user_id);

-- jobs (the queue) ------------------------------------------------------
create table public.jobs (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users on delete cascade,
  kind text not null default 'auto' check (kind in ('auto','old','vivid')),
  engine text not null default 'ddcolor' check (engine in ('ddcolor','deoldify')),
  status text not null default 'queued' check (status in ('queued','processing','done','failed')),
  input_path text not null,
  result_path text,
  error text,
  worker text,
  attempts int not null default 0,
  refunded boolean not null default false,
  purged boolean not null default false,
  created_at timestamptz not null default now(),
  started_at timestamptz,
  finished_at timestamptz
);
create index jobs_queue_idx on public.jobs (status, engine, created_at);
create index jobs_user_idx on public.jobs (user_id, created_at desc);
alter table public.jobs enable row level security;
create policy "read own jobs" on public.jobs for select to authenticated using (auth.uid() = user_id);

-- credit helpers (service role only) -----------------------------------
create function public.consume_credit(p_user uuid) returns boolean
language plpgsql security definer set search_path = public as $$
declare ok boolean;
begin
  insert into credits(user_id) values (p_user) on conflict do nothing;
  update credits set balance = balance - 1, updated_at = now()
   where user_id = p_user and balance > 0 returning true into ok;
  return coalesce(ok, false);
end $$;

create function public.add_credit(p_user uuid) returns void
language sql security definer set search_path = public as $$
  update credits set balance = balance + 1, updated_at = now() where user_id = p_user;
$$;

-- queue functions (service role only) ----------------------------------
create function public.fail_job(p_id uuid, p_error text) returns void
language plpgsql security definer set search_path = public as $$
declare uid uuid;
begin
  update jobs set status = 'failed', error = p_error, finished_at = now() where id = p_id;
  update jobs set refunded = true where id = p_id and refunded = false returning user_id into uid;
  if uid is not null then perform add_credit(uid); end if;
end $$;

create function public.complete_job(p_id uuid, p_path text) returns void
language sql security definer set search_path = public as $$
  update jobs set status = 'done', result_path = p_path, finished_at = now() where id = p_id;
$$;

create function public.claim_job(p_engines text[], p_worker text) returns setof public.jobs
language plpgsql security definer set search_path = public as $$
declare r record; j public.jobs;
begin
  for r in select id from jobs where status = 'processing' and attempts >= 3
            and started_at < now() - interval '5 minutes' loop
    perform fail_job(r.id, 'timed out');
  end loop;
  update jobs set status = 'processing', started_at = now(), worker = p_worker, attempts = attempts + 1
   where id = (select id from jobs
                where engine = any(p_engines)
                  and (status = 'queued' or (status = 'processing' and started_at < now() - interval '5 minutes'))
                  and attempts < 3
                order by created_at for update skip locked limit 1)
  returning * into j;
  if found then return next j; end if;
  return;
end $$;

revoke all on function public.consume_credit(uuid), public.add_credit(uuid), public.fail_job(uuid, text),
  public.complete_job(uuid, text), public.claim_job(text[], text) from public, anon, authenticated;
grant execute on function public.consume_credit(uuid), public.add_credit(uuid), public.fail_job(uuid, text),
  public.complete_job(uuid, text), public.claim_job(text[], text) to service_role;

-- storage ---------------------------------------------------------------
insert into storage.buckets (id, name, public, file_size_limit)
values ('uploads', 'uploads', false, 12582912), ('results', 'results', false, 52428800)
on conflict do nothing;

create policy "read own results" on storage.objects for select to authenticated
  using (bucket_id = 'results' and (storage.foldername(name))[1] = auth.uid()::text);
