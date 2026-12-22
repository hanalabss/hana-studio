// 라이선스 등급 서버 코드(supabase/licenses_roles.sql)를 이 PC 안의 Postgres(PGlite)에서 시험한다. 운영 서버에는 닿지 않는다.
// 실행: PGLITE=<@electric-sql/pglite 폴더> node tests/server/licenses_roles.test.mjs
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const { PGlite } = await import(pathToFileURL(path.join(process.env.PGLITE, "dist/index.js")).href);
const db = new PGlite();
const sql = (f) => fs.readFileSync(path.join(root, "supabase", f), "utf8");
// 지금 운영 서버와 같은 모양의 표(값은 모두 가짜)
await db.exec(`create role anon; create role authenticated;
  create table public.licenses (license_key text primary key, device_hash text,
    status text default 'unused' check (status in ('unused','active','revoked')), customer_name text, expires_at timestamptz,
    created_at timestamptz default now(), activated_at timestamptz, last_verified_at timestamptz, is_admin boolean default false, memo text default '');
  alter table public.licenses enable row level security;
  create policy "Deny direct access" on public.licenses for all using (false);
  revoke all on public.licenses from anon, authenticated;
  insert into public.licenses (license_key, status, is_admin, device_hash, expires_at, memo) values
    ('ADMIN-BOSS', 'active', true, null, null, 'boss'), ('ADMIN-SALE', 'active', true, null, null, 'sales'), ('ADMIN-TWO2', 'active', true, null, null, 'two'),
    ('HANA-CUST1', 'active', false, 'pc1', now() + interval '30 days', 'cust1'), ('HANA-CUST2', 'active', false, null, null, 'cust2'), ('HANA-NULL1', 'active', null, 'pcx', null, null);`);
await db.exec(sql("licenses_roles.sql"));
await db.exec(sql("licenses_roles.sql"));                       // 두 번 적용해도 같다
const first = sql("licenses_first_master.sql");
await assert.rejects(db.exec(first), /찾지 못했습니다/);            // 바꾸지 않고 실행하면 아무 일도 없다
await db.exec(first.replaceAll("여기에-관리자-키", "ADMIN-BOSS"));
await assert.rejects(db.exec(first.replaceAll("여기에-관리자-키", "ADMIN-SALE")), /이미 있습니다/);

await db.exec("set role anon");                                 // 여기부터는 프로그램과 같은 권한
const call = async (key, action, args = {}, pc = null) => (await db.query("select public.license_admin($1,$2,$3,$4) r", [key, pc, action, JSON.stringify(args)])).rows[0].r;
const verify = async (key, pc) => (await db.query("select public.verify_license($1,$2) r", [key, pc])).rows[0].r;
const old = async (q, v) => (await db.query(`select public.${q} r`, v)).rows[0].r;
const code = async (p) => { const r = await p; return r.success ? "OK" : r.code; };
const M = "ADMIN-BOSS", A = "ADMIN-SALE", U = "HANA-CUST1";
const row = async (key) => (await call(M, "list")).licenses.find((l) => l.license_key === key);
let n = 0;
const test = async (name, fn) => { await fn(); n++; console.log("통과", name); };

await test("표를 직접 읽거나 쓰지 못한다", async () => {
  for (const q of ["select * from public.licenses", "select * from public.license_log", "update public.licenses set role='master'"]) await assert.rejects(db.query(q), /permission denied/);
});
await test("일반 키·없는 키·빈 키는 아무 관리도 못 한다", async () => {
  for (const k of [U, "NOPE-NOPE", "", null]) for (const act of ["list", "log", "create", "status", "role", "edit", "release", "delete"])
    assert.equal(await code(call(k, act, { license_key: "HANA-CUST2", role: "admin", status: "revoked" }, "pc1")), "NOT_ADMIN");
});
await test("어드민에게는 마스터 키가 어디에도 보이지 않는다", async () => {
  await call(M, "edit", { license_key: "HANA-CUST2", memo: "by master" });
  const l = await call(A, "list");
  assert.equal(l.role, "admin");
  assert.equal(l.licenses.length, 5);
  assert.ok(!JSON.stringify(l).includes(M));
  assert.ok(!JSON.stringify(await old("admin_list_licenses($1)", [A])).includes(M));
  const g = await call(A, "log");
  assert.equal(g.log[0].actor_role, "master");
  assert.ok(!JSON.stringify(g).includes(M));
});
await test("어드민은 마스터 키를 바꾸거나 만들지 못한다", async () => {
  for (const [act, x] of [["status", { status: "revoked" }], ["role", { role: "user" }], ["edit", { memo: "x" }], ["release", {}], ["delete", {}]])
    assert.equal(await code(call(A, act, { license_key: M, ...x })), "NOT_FOUND");
  assert.equal(await code(call(A, "create", { license_key: "ADMIN-NEWM", role: "master" })), "NOT_ALLOWED");
  assert.equal(await code(call(A, "role", { license_key: U, role: "master" })), "NOT_ALLOWED");
  assert.equal(await code(old("admin_set_license_status($1,$2,$3)", [A, M, "revoked"])), "NOT_FOUND");
});
await test("어드민은 일반 키와 다른 어드민 키를 다룬다", async () => {
  assert.equal(await code(call(A, "create", { license_key: "HANA-NEW11", memo: "n" })), "OK");
  assert.equal(await code(call(A, "create", { license_key: "HANA-NEW11" })), "DUPLICATE");
  assert.equal(await code(call(A, "role", { license_key: "HANA-NEW11", role: "admin" })), "OK");
  assert.equal(await code(call(A, "role", { license_key: "ADMIN-TWO2", role: "user" })), "OK");
  assert.equal((await row("ADMIN-TWO2")).bind_device, true);
});
await test("자기 키는 바꾸지 못한다", async () => {
  for (const k of [M, A]) {
    assert.equal(await code(call(k, "status", { license_key: k, status: "revoked" })), "SELF_REVOKE");
    for (const act of ["role", "edit", "release", "delete"]) assert.equal(await code(call(k, act, { license_key: k, role: "user" })), "SELF");
  }
});
await test("등급을 올려도 PC 제한과 기간이 남고, 다른 PC에서는 관리도 안 된다", async () => {
  const before = await row(U);
  assert.equal(await code(call(M, "role", { license_key: U, role: "admin" })), "OK");
  const after = await row(U);
  assert.deepEqual([after.expires_at, after.device_hash, after.bind_device, after.role, after.is_admin], [before.expires_at, "pc1", true, "admin", true]);
  assert.deepEqual([(await verify(U, "pc1")).code, (await verify(U, "pc1")).role, (await verify(U, "pc9")).code], ["VERIFIED", "admin", "DEVICE_MISMATCH"]);
  assert.deepEqual([await code(call(U, "list", {}, "pc1")), await code(call(U, "list", {}, "pc9")), await code(call(U, "list"))], ["OK", "NOT_ADMIN", "NOT_ADMIN"]);
  assert.equal(await code(call(M, "edit", { license_key: U, expires_at: "2020-01-01T00:00:00Z" })), "OK");
  assert.deepEqual([(await verify(U, "pc1")).code, await code(call(U, "list", {}, "pc1"))], ["EXPIRED", "NOT_ADMIN"]);
});
await test("원래 있던 어드민 키는 어느 PC에서나 그대로 된다", async () => {
  for (const pc of ["a", "b"]) assert.deepEqual([(await verify(A, pc)).code, (await verify(A, pc)).is_admin], ["VERIFIED", true]);
});
await test("PC 풀기: 다른 PC에 다시 묶인다", async () => {
  assert.equal((await verify("HANA-CUST2", "pc2")).code, "ACTIVATED");
  assert.equal((await verify("HANA-CUST2", "pc3")).code, "DEVICE_MISMATCH");
  assert.equal(await code(call(A, "release", { license_key: "HANA-CUST2" })), "OK");
  assert.equal((await verify("HANA-CUST2", "pc3")).code, "ACTIVATED");
});
await test("기간·메모 수정: 적은 것만 바뀌고 무제한으로도 된다", async () => {
  await call(A, "edit", { license_key: "HANA-CUST2", expires_at: "2027-03-01T14:59:59Z" });
  assert.equal((await row("HANA-CUST2")).memo, "by master");
  await call(A, "edit", { license_key: "HANA-CUST2", expires_at: null, memo: "m2" });
  assert.deepEqual([(await row("HANA-CUST2")).expires_at, (await row("HANA-CUST2")).memo], [null, "m2"]);
  assert.equal(await code(call(A, "edit", { license_key: "HANA-CUST2", expires_at: "언제" })), "BAD_DATE");
});
await test("고객 이름을 보고, 등록하고, 고치고, 기록에 남긴다", async () => {
  assert.equal(await code(call(A, "create", { license_key: "HANA-CUSTNAME", customer_name: " 가상상사 ", memo: "1층" })), "OK");
  assert.deepEqual([(await row("HANA-CUSTNAME")).customer_name, (await row("HANA-CUSTNAME")).memo], ["가상상사", "1층"]);
  await call(A, "edit", { license_key: "HANA-CUSTNAME", memo: "2층" });
  assert.equal((await row("HANA-CUSTNAME")).customer_name, "가상상사");
  await call(A, "edit", { license_key: "HANA-CUSTNAME", customer_name: "예시전자" });
  assert.deepEqual((await call(A, "log")).log[0].detail, { customer_from: "가상상사", customer_to: "예시전자" });
  await call(A, "edit", { license_key: "HANA-CUSTNAME", customer_name: "" });
  assert.equal((await row("HANA-CUSTNAME")).customer_name, null);
});
await test("삭제는 정지한 키만", async () => {
  assert.equal(await code(call(A, "delete", { license_key: "HANA-CUST2" })), "NOT_REVOKED");
  await call(A, "status", { license_key: "HANA-CUST2", status: "revoked" });
  assert.equal((await verify("HANA-CUST2", "pc3")).code, "REVOKED");
  assert.equal(await code(call(A, "delete", { license_key: "HANA-CUST2" })), "OK");
  assert.equal(await row("HANA-CUST2"), undefined);
  const g = (await call(A, "log")).log[0];
  assert.deepEqual([g.action, g.target_key, g.actor_key], ["delete", "HANA-CUST2", A]);
});
await test("정지된 어드민은 바로 권한을 잃고, 마스터가 된 키의 기록은 어드민에게서 사라진다", async () => {
  await call(M, "role", { license_key: "HANA-NEW11", role: "master" });
  assert.ok(!JSON.stringify(await call(A, "log")).includes("HANA-NEW11"));
  assert.ok(JSON.stringify(await call(M, "log")).includes("HANA-NEW11"));
  await call(M, "status", { license_key: A, status: "revoked" });
  assert.equal(await code(call(A, "list")), "NOT_ADMIN");
});
await test("이미 나가 있는 프로그램의 옛 함수가 그대로 된다", async () => {
  assert.equal(await code(old("admin_create_license($1,$2,$3,$4,$5)", [M, "HANA-OLD11", false, "2027-01-01T00:00:00Z", "old"])), "OK");
  assert.equal(await code(old("admin_create_license($1,$2,$3,$4,$5)", [M, "ADMIN-OLD1", true, null, null])), "OK");
  assert.equal((await row("ADMIN-OLD1")).role, "admin");
  assert.equal(await code(old("admin_set_license_status($1,$2,$3)", [M, "HANA-OLD11", "revoked"])), "OK");
  assert.equal(await code(old("admin_reset_device($1,$2)", [M, "HANA-OLD11"])), "OK");
});
console.log(`서버 시험 ${n}개 모두 통과`);
