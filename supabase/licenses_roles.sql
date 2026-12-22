-- 라이선스 키 등급: master(마스터) > admin(어드민) > user(일반)
--   마스터: 모든 키를 다룬다.
--   어드민: 마스터를 뺀 나머지 키(일반·어드민)를 다룬다. 마스터 키는 목록에도 보이지 않는다.
--   일반:   프로그램만 쓴다.
-- 누구도 지금 쓰는 자기 키는 바꾸지 못한다 → 활성 마스터가 하나는 늘 남는다.
--
-- 적용 순서: ① 이 파일 → ② licenses_first_master.sql(첫 마스터 정하기) → ③ 새 프로그램 배포
-- 이미 나가 있는 프로그램(2.0.13 이하)은 옛 함수 이름을 그대로 쓰며 계속 동작한다.

begin;

-- 1. 표 -----------------------------------------------------------------------
alter table public.licenses add column if not exists role text;
alter table public.licenses add column if not exists bind_device boolean;
update public.licenses set role = case when coalesce(is_admin, false) then 'admin' else 'user' end where role is null;
-- 지금 있는 어드민 키는 여러 PC에서 쓰고 있을 수 있어 PC 제한 없이 그대로 둔다
update public.licenses set bind_device = not coalesce(is_admin, false) where bind_device is null;
update public.licenses set is_admin = false where is_admin is null;
alter table public.licenses alter column role set default 'user', alter column role set not null;
alter table public.licenses alter column bind_device set default true, alter column bind_device set not null;
alter table public.licenses alter column is_admin set not null;
alter table public.licenses drop constraint if exists licenses_role_check;
alter table public.licenses add constraint licenses_role_check
  check (role in ('user', 'admin', 'master') and is_admin = (role <> 'user'));   -- 옛 프로그램은 is_admin 을 본다

create table if not exists public.license_log (
  id bigint generated always as identity primary key,
  at timestamptz not null default now(),
  actor_key text not null,
  actor_role text not null,
  actor_memo text not null default '',
  target_key text not null,
  target_role text not null,          -- 바꾸기 전과 뒤 중 높은 등급(마스터가 얽힌 기록은 어드민에게 보이지 않는다)
  target_memo text not null default '',
  action text not null,
  detail jsonb not null default '{}'::jsonb
);
create index if not exists license_log_at on public.license_log (at desc);
alter table public.license_log enable row level security;      -- 정책이 없으므로 직접 접근은 모두 막힌다
revoke all on table public.license_log from public, anon, authenticated;

-- 2. 인증 ---------------------------------------------------------------------
-- 등급을 올린 키도 등록된 PC와 유효 기간을 그대로 지킨다. 돌려주는 값에 role 이 더해졌다.
create or replace function public.verify_license(p_license_key text, p_device_hash text)
returns json language plpgsql security definer set search_path = '' as $$
declare
  v public.licenses%rowtype;
  v_code text := 'VERIFIED';
begin
  select * into v from public.licenses where license_key = p_license_key for update;
  if not found then
    return json_build_object('success', false, 'code', 'INVALID_KEY', 'is_admin', false, 'role', 'user', 'expires_at', null);
  end if;
  if v.status = 'revoked' then
    v_code := 'REVOKED';
  elsif v.expires_at is not null and v.expires_at < now() then
    v_code := 'EXPIRED';
  elsif v.bind_device and v.device_hash is null then
    v_code := 'ACTIVATED';
    update public.licenses set device_hash = p_device_hash, activated_at = now() where license_key = p_license_key;
  elsif v.bind_device and v.device_hash is distinct from p_device_hash then
    v_code := 'DEVICE_MISMATCH';
  end if;
  if v_code in ('VERIFIED', 'ACTIVATED') then
    update public.licenses set last_verified_at = now() where license_key = p_license_key;
  end if;
  return json_build_object('success', v_code in ('VERIFIED', 'ACTIVATED'), 'code', v_code,
    'is_admin', v.is_admin, 'role', v.role, 'expires_at', v.expires_at);
end $$;

-- 3. 관리 ---------------------------------------------------------------------
-- 모든 관리 요청이 지나는 한 곳. 권한 확인과 변경 기록을 여기서만 한다.
create or replace function public.license_admin(p_admin_key text, p_device_hash text, p_action text, p_args jsonb default '{}'::jsonb)
returns json language plpgsql security definer set search_path = '' as $$
declare
  me public.licenses%rowtype;
  t public.licenses%rowtype;
  a jsonb := coalesce(p_args, '{}'::jsonb);
  v_key text := trim(coalesce(a->>'license_key', ''));
  v_role text;
  v_status text;
  v_expires timestamptz;
  v_detail jsonb := '{}'::jsonb;
  v_seen text;
begin
  select * into me from public.licenses where license_key = p_admin_key;
  if not found or me.role not in ('admin', 'master') or me.status = 'revoked'
     or (me.expires_at is not null and me.expires_at < now())
     or (me.bind_device and (me.device_hash is null or me.device_hash is distinct from p_device_hash)) then
    return json_build_object('success', false, 'code', 'NOT_ADMIN');
  end if;

  if p_action = 'list' then
    return json_build_object('success', true, 'role', me.role, 'licenses', coalesce((
      select json_agg(json_build_object(
        'license_key', l.license_key, 'status', l.status, 'is_admin', l.is_admin, 'role', l.role,
        'device_hash', l.device_hash, 'bind_device', l.bind_device, 'expires_at', l.expires_at, 'memo', l.memo,
        'customer_name', l.customer_name,
        'created_at', l.created_at, 'last_verified_at', l.last_verified_at, 'mine', l.license_key = me.license_key
      ) order by l.created_at desc nulls last)
      from public.licenses l where me.role = 'master' or l.role <> 'master'), '[]'::json));   -- 마스터 키 글자가 어드민에게 가면 그 키를 쓸 수 있다
  elsif p_action = 'log' then
    return json_build_object('success', true, 'log', coalesce((
      select json_agg(json_build_object(
        'at', g.at, 'action', g.action, 'detail', g.detail, 'target_key', g.target_key, 'target_memo', g.target_memo,
        'actor_role', g.actor_role, 'actor_memo', g.actor_memo,
        'actor_key', case when g.actor_role = 'master' and me.role <> 'master' then null else g.actor_key end
      ) order by g.id desc)
      from (select * from public.license_log x
            where me.role = 'master' or (x.target_role <> 'master'
              and not exists (select 1 from public.licenses m where m.role = 'master' and m.license_key in (x.target_key)))
            order by x.id desc limit 300) g), '[]'::json));
  end if;

  perform pg_advisory_xact_lock(7203118);      -- 두 마스터가 동시에 서로를 내리는 일을 막는다(한 번에 하나씩)
  select * into me from public.licenses where license_key = p_admin_key;
  if not found or me.role not in ('admin', 'master') or me.status = 'revoked' then
    return json_build_object('success', false, 'code', 'NOT_ADMIN');
  end if;

  if a ? 'expires_at' and a->>'expires_at' is not null then
    begin
      v_expires := (a->>'expires_at')::timestamptz;
    exception when others then
      return json_build_object('success', false, 'code', 'BAD_DATE');
    end;
  end if;

  if p_action = 'create' then
    v_role := coalesce(a->>'role', 'user');
    if v_role not in ('user', 'admin', 'master') then
      return json_build_object('success', false, 'code', 'BAD_ROLE');
    elsif v_role = 'master' and me.role <> 'master' then
      return json_build_object('success', false, 'code', 'NOT_ALLOWED');
    elsif length(v_key) < 8 then
      return json_build_object('success', false, 'code', 'BAD_KEY');
    end if;
    insert into public.licenses (license_key, is_admin, role, bind_device, expires_at, memo, customer_name, status)
    values (v_key, v_role <> 'user', v_role, v_role = 'user', v_expires, coalesce(a->>'memo', ''), nullif(trim(a->>'customer_name'), ''), 'active')
    on conflict (license_key) do nothing;
    if not found then
      return json_build_object('success', false, 'code', 'DUPLICATE');
    end if;
    insert into public.license_log (actor_key, actor_role, actor_memo, target_key, target_role, target_memo, action, detail)
    values (me.license_key, me.role, coalesce(me.memo, ''), v_key, v_role, coalesce(a->>'memo', ''), 'create',
      jsonb_build_object('role', v_role, 'expires_at', v_expires));
    return json_build_object('success', true, 'license_key', v_key);
  end if;

  select * into t from public.licenses where license_key = v_key for update;
  if not found or (t.role = 'master' and me.role <> 'master') then
    return json_build_object('success', false, 'code', 'NOT_FOUND');      -- 어드민에게는 마스터 키가 있다는 것도 알리지 않는다
  elsif t.license_key = me.license_key then
    return json_build_object('success', false, 'code', case when p_action = 'status' then 'SELF_REVOKE' else 'SELF' end);
  end if;
  v_seen := t.role;

  if p_action = 'status' then
    v_status := a->>'status';
    if v_status is null or v_status not in ('active', 'revoked', 'unused') then
      return json_build_object('success', false, 'code', 'BAD_STATUS');
    end if;
    update public.licenses set status = v_status where license_key = v_key;
    v_detail := jsonb_build_object('from', t.status, 'to', v_status);
  elsif p_action = 'role' then
    v_role := a->>'role';
    if v_role is null or v_role not in ('user', 'admin', 'master') then
      return json_build_object('success', false, 'code', 'BAD_ROLE');
    elsif v_role = 'master' and me.role <> 'master' then
      return json_build_object('success', false, 'code', 'NOT_ALLOWED');
    end if;
    -- 올릴 때는 PC 제한과 기간을 그대로 둔다. 일반으로 내리면 PC 한 대 제한이 다시 걸린다
    update public.licenses set role = v_role, is_admin = v_role <> 'user', bind_device = t.bind_device or v_role = 'user' where license_key = v_key;
    v_detail := jsonb_build_object('from', t.role, 'to', v_role);
    if v_role = 'master' then v_seen := 'master'; end if;
  elsif p_action = 'edit' then
    update public.licenses set
      expires_at = case when a ? 'expires_at' then v_expires else t.expires_at end,
      memo = case when a ? 'memo' then coalesce(a->>'memo', '') else t.memo end,
      customer_name = case when a ? 'customer_name' then nullif(trim(a->>'customer_name'), '') else t.customer_name end
    where license_key = v_key;
    if a ? 'expires_at' and v_expires is distinct from t.expires_at then
      v_detail := v_detail || jsonb_build_object('expires_from', t.expires_at, 'expires_to', v_expires);
    end if;
    if a ? 'memo' and coalesce(a->>'memo', '') <> coalesce(t.memo, '') then
      v_detail := v_detail || jsonb_build_object('memo_from', t.memo, 'memo_to', a->>'memo');
    end if;
    if a ? 'customer_name' and coalesce(trim(a->>'customer_name'), '') <> coalesce(t.customer_name, '') then
      v_detail := v_detail || jsonb_build_object('customer_from', t.customer_name, 'customer_to', trim(a->>'customer_name'));
    end if;
    if v_detail = '{}'::jsonb then
      return json_build_object('success', true);
    end if;
  elsif p_action = 'release' then
    update public.licenses set device_hash = null, activated_at = null where license_key = v_key;
  elsif p_action = 'delete' then
    if t.status is distinct from 'revoked' then
      return json_build_object('success', false, 'code', 'NOT_REVOKED');
    end if;
    delete from public.licenses where license_key = v_key;
    v_detail := jsonb_build_object('role', t.role, 'expires_at', t.expires_at, 'created_at', t.created_at);
  else
    return json_build_object('success', false, 'code', 'BAD_ACTION');
  end if;

  insert into public.license_log (actor_key, actor_role, actor_memo, target_key, target_role, target_memo, action, detail)
  values (me.license_key, me.role, coalesce(me.memo, ''), v_key, v_seen, coalesce(t.memo, ''), p_action, v_detail);
  return json_build_object('success', true);
end $$;

-- 4. 이미 나가 있는 프로그램이 부르는 옛 이름: 같은 권한 확인을 거친다 ----------------------
-- (옛 프로그램은 PC 값을 보내지 않으므로, PC 가 묶인 어드민 키는 새 프로그램에서만 관리할 수 있다)
create or replace function public.admin_list_licenses(p_admin_key text)
returns json language sql security definer set search_path = '' as
$$ select public.license_admin(p_admin_key, null, 'list') $$;

create or replace function public.admin_create_license(p_admin_key text, p_license_key text, p_is_admin boolean, p_expires_at timestamptz, p_memo text)
returns json language sql security definer set search_path = '' as
$$ select public.license_admin(p_admin_key, null, 'create', jsonb_build_object('license_key', p_license_key,
     'role', case when p_is_admin then 'admin' else 'user' end, 'expires_at', p_expires_at, 'memo', p_memo)) $$;

create or replace function public.admin_set_license_status(p_admin_key text, p_license_key text, p_status text)
returns json language sql security definer set search_path = '' as
$$ select public.license_admin(p_admin_key, null, 'status', jsonb_build_object('license_key', p_license_key, 'status', p_status)) $$;

create or replace function public.admin_reset_device(p_admin_key text, p_license_key text)
returns json language sql security definer set search_path = '' as
$$ select public.license_admin(p_admin_key, null, 'release', jsonb_build_object('license_key', p_license_key)) $$;

revoke execute on function public.license_admin(text, text, text, jsonb) from public;
grant execute on function public.license_admin(text, text, text, jsonb) to anon, authenticated;

commit;
