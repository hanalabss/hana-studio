-- 첫 마스터 정하기(한 번만). licenses_roles.sql 을 적용한 뒤 서버 관리 화면(SQL Editor)에서 직접 실행한다.
-- 아래 '여기에-관리자-키' 를 마스터로 쓸 어드민 키로 바꾼다. 바꾼 파일은 저장하거나 커밋하지 않는다.
-- 마스터가 이미 있거나 키가 활성 어드민이 아니면 아무것도 바꾸지 않고 멈춘다.
do $$
declare v_key text := '여기에-관리자-키';
begin
  if exists (select 1 from public.licenses where role = 'master') then
    raise exception '마스터 키가 이미 있습니다. 프로그램의 라이선스 관리에서 등급을 바꾸세요.';
  end if;
  update public.licenses set role = 'master' where license_key = v_key and role = 'admin' and status <> 'revoked';
  if not found then
    raise exception '활성 상태의 어드민 키를 찾지 못했습니다.';
  end if;
end $$;
