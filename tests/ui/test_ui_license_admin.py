"""라이선스 관리 창: 등급에 따라 켜지는 단추와 서버로 보내는 값. 서버에는 묻지 않는다."""
from datetime import datetime, timedelta, timezone

import pytest
from PySide6.QtCore import QDate
from PySide6.QtWidgets import QDialog

import licensing.admin_panel as ap

SOON = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()
ROWS = [
    {"license_key": "ADMIN-AAAA-AAAA-AAAA", "status": "active", "role": "admin", "bind_device": False, "memo": "나", "mine": True},
    {"license_key": "HANA-BBBB-BBBB-BBBB", "status": "active", "role": "user", "bind_device": True, "device_hash": "x", "expires_at": SOON, "memo": "가상상사", "customer_name": "고객전자"},
    {"license_key": "HANA-CCCC-CCCC-CCCC", "status": "revoked", "role": "user", "bind_device": True, "expires_at": "2020-01-01T00:00:00+00:00", "memo": None},
]


@pytest.fixture
def server(monkeypatch):
    sent = []
    reply = {"role": "admin"}

    def fake(action, args=None):
        sent.append((action, args))
        if action in reply.get("fail", {}):
            raise RuntimeError(reply["fail"][action])
        if action == "list":
            return {"success": True, "role": reply["role"], "licenses": ROWS}
        return {"success": True, "license_key": (args or {}).get("license_key"), "log": []}

    monkeypatch.setattr(ap, "admin_call", fake)
    monkeypatch.setattr(ap.ServerCall, "start", lambda self: (self.run(), self.finished.emit()))    # 바로 부른다
    return sent, reply


def enabled(panel):
    return {name for name, button in panel.buttons.items() if button.isEnabled()}


def test_buttons_follow_the_selected_key(qapp, server):
    panel = ap.AdminPanel()
    assert "어드민" in panel.description() and "마스터 키는 보이지 않습니다" in panel.description()
    assert enabled(panel) == set()
    panel.table.selectRow(0)
    assert enabled(panel) == {"copy"}                                    # 내 키는 바꿀 수 없다
    panel.table.selectRow(1)
    assert enabled(panel) == {"copy", "edit", "role", "status", "release"}
    panel.table.selectRow(2)
    assert enabled(panel) == {"copy", "edit", "role", "status", "delete"}  # 정지한 키만 삭제
    assert panel.buttons["status"].text() == "다시 사용"
    assert "(만료)" in panel.table.item(2, 4).text()
    panel.search.setText("가상")
    assert panel.table.rowCount() == 1


def test_only_master_can_give_master(qapp, server):
    assert ap.allowed_roles("master") == ["user", "admin", "master"]
    assert ap.allowed_roles("admin") == ["user", "admin"]
    assert ap.allowed_roles("user") == []
    dialog = ap.CreateLicenseDialog(None, "master")
    dialog.role_box.setCurrentIndex(2)
    values = dialog.values()
    assert values["role"] == "master" and values["license_key"].startswith("ADMIN-")


def test_delete_and_stop_need_a_yes(qapp, server, monkeypatch):
    sent, _ = server
    panel = ap.AdminPanel()
    monkeypatch.setattr(ap, "confirm", lambda *a, **k: False)
    panel.table.selectRow(2)
    panel.buttons["delete"].click()
    panel.table.selectRow(1)
    panel.buttons["status"].click()
    assert [action for action, _ in sent] == ["list"]
    monkeypatch.setattr(ap, "confirm", lambda *a, **k: True)
    panel.buttons["status"].click()
    assert sent[1] == ("status", {"license_key": "HANA-BBBB-BBBB-BBBB", "status": "revoked"})
    assert sent[2][0] == "list"                                          # 바꾼 뒤 목록을 다시 읽는다


def test_upgrade_keeps_the_same_key(qapp, server, monkeypatch):
    sent, _ = server
    panel = ap.AdminPanel()
    panel.table.selectRow(1)

    def choose(dialog):
        assert not dialog.save_button.isEnabled()
        dialog.role_box.setCurrentIndex(1)
        assert dialog.save_button.isEnabled() and "그대로" in dialog.role_help.text()
        return QDialog.Accepted

    monkeypatch.setattr(ap.RoleDialog, "exec", choose)
    panel.buttons["role"].click()
    assert sent[1] == ("role", {"license_key": "HANA-BBBB-BBBB-BBBB", "role": "admin"})


def test_edit_sends_only_what_changed(qapp):
    lic = ap.LicenseInfo.from_row(ROWS[1])
    dialog = ap.EditLicenseDialog(lic)
    assert dialog.values() == {}
    dialog.memo_input.setText("새 메모")
    assert dialog.values() == {"memo": "새 메모"}
    dialog.customer_input.setText("새 고객")
    assert dialog.values() == {"memo": "새 메모", "customer_name": "새 고객"}
    dialog.expiry.date.setDate(QDate(2030, 5, 1))
    moment = datetime.fromisoformat(dialog.values()["expires_at"])
    assert (moment.date().isoformat(), moment.hour) == ("2030-05-01", 23) and moment.tzinfo is not None   # 그 날 밤까지
    dialog.expiry.unlimited.setChecked(True)
    assert dialog.values()["expires_at"] is None


def test_problem_is_told_plainly(qapp, server, monkeypatch):
    _, reply = server
    told = []
    monkeypatch.setattr(ap, "inform", lambda _p, title, message, *a: told.append((title, message)))
    monkeypatch.setattr(ap, "confirm", lambda *a, **k: True)
    panel = ap.AdminPanel()
    reply["fail"] = {"release": ap.ADMIN_ERRORS["NOT_FOUND"]}
    panel.table.selectRow(1)
    panel.buttons["release"].click()
    assert told == [("키를 바꾸지 못했습니다", ap.ADMIN_ERRORS["NOT_FOUND"])]
    reply["fail"] = {"list": ap.SERVER_NOT_READY}
    panel.reload()
    assert ap.SERVER_NOT_READY in panel.description() and panel.table.rowCount() == 0
    assert not panel.create_btn.isEnabled() and panel.refresh_btn.isEnabled()


def test_closing_waits_for_the_server(qapp, monkeypatch):
    import time

    monkeypatch.setattr(ap, "admin_call", lambda *a: time.sleep(0.2) or {"success": True, "role": "admin", "licenses": ROWS})
    panel = ap.AdminPanel()
    call = panel._calls[0]
    panel.reject()
    assert call.isFinished() and panel._calls == []
    qapp.processEvents()
    assert panel.licenses == []


def test_request_carries_this_pc_and_old_server_is_explained(monkeypatch):
    import supabase

    import licensing.device
    import licensing.dialog

    calls = []

    class Client:
        error = None

        def rpc(self, name, params):
            calls.append((name, params))
            return self

        def execute(self):
            if self.error:
                raise self.error
            return type("R", (), {"data": {"success": False, "code": "NOT_REVOKED"}})()

    client = Client()
    monkeypatch.setattr(supabase, "create_client", lambda *a: client)
    monkeypatch.setattr(licensing.device, "get_device_hash", lambda: "this-pc")
    monkeypatch.setattr(licensing.dialog, "load_license_key", lambda: "ADMIN-TEST-TEST-TEST")
    with pytest.raises(RuntimeError, match="정지한 키만"):
        ap.admin_call("delete", {"license_key": "K"})
    assert calls == [("license_admin", {"p_admin_key": "ADMIN-TEST-TEST-TEST", "p_device_hash": "this-pc", "p_action": "delete", "p_args": {"license_key": "K"}})]
    client.error = type("APIError", (Exception,), {"code": "PGRST202"})()
    with pytest.raises(RuntimeError, match="아직 적용되지 않았습니다"):
        ap.admin_call("list")


def test_customer_name_is_shown_searched_and_logged(qapp):
    info = ap.LicenseInfo.from_row(ROWS[1])
    assert info.customer == "고객전자"
    assert ap.log_detail({"action": "edit", "detail": {"customer_from": None, "customer_to": "새 고객"}}) == "고객 「」 → 「새 고객」"
