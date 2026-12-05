-- M0: lossless plumbing. Safe to run on a database that already has some of this.
alter table public.jobs add column if not exists ref_path text;
alter table public.jobs add column if not exists mask_path text;
alter table public.jobs add column if not exists options jsonb not null default '{}'::jsonb;

do $$
declare c record;
begin
  for c in select conname from pg_constraint
           where conrelid = 'public.jobs'::regclass and contype = 'c'
             and (pg_get_constraintdef(oid) like '%kind%' or pg_get_constraintdef(oid) like '%engine%')
  loop
    execute format('alter table public.jobs drop constraint %I', c.conname);
  end loop;
end $$;

alter table public.jobs add constraint jobs_kind_check
  check (kind in ('auto','old','vivid','exact','upscale','inpaint','restore'));
alter table public.jobs add constraint jobs_engine_check
  check (engine in ('ddcolor','deoldify','realesrgan','lama','diffbir'));

-- 50 MB is the free-plan ceiling for any single upload; raise the project's global limit too on a paid plan.
update storage.buckets set file_size_limit = 52428800 where id = 'uploads';
update storage.buckets set file_size_limit = 52428800 where id = 'results';
