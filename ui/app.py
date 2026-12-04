"""새 앱 틀에 화면과 서비스를 올려 메인 창을 만든다."""
from __future__ import annotations

import logging

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

log = logging.getLogger(__name__)


def _watch_print_stops(shell, services, prefs):
    """인쇄가 오류로 멈추거나 실패한 카드가 있으면 알림 창을 띄우고, '확인'을 누를 때까지 경고음을 낸다.

    사람이 직접 멈춘 작업(취소)과 모두 성공한 작업은 알리지 않는다. 폴더 자동 인쇄도 같은 신호로 온다.
    """
    from services.print_service import STATE_FAILED, STATE_PARTIAL
    from ui.attention import AttentionAlert
    from ui.pages.printing.text import brief
    from ui.shell import PAGE_PRINT

    alert = AttentionAlert(shell)
    alert.confirmed.connect(lambda: shell.navigate(PAGE_PRINT))

    def on_finished(summary) -> None:
        if summary.state not in (STATE_FAILED, STATE_PARTIAL) or not prefs.alert_sound():
            return
        reason = brief(summary.message) or "프린터를 확인해 주세요."
        left = summary.failed + summary.cancelled
        lines = [reason, f"{summary.total:,}장 중 {summary.success:,}장을 뽑았습니다."]
        if summary.cancelled:
            lines.append(f"문제를 해결한 뒤 인쇄 화면에서 '남은 {left:,}장 이어서 인쇄'를 누르세요.")
        elif summary.failed:
            lines.append(f"문제를 해결한 뒤 인쇄 화면에서 '실패한 {summary.failed:,}장 다시 인쇄'를 누르세요.")
        alert.start(shell, "인쇄가 멈췄습니다", "\n".join(lines))

    services.printing.finished.connect(on_finished)
    services.printing.job_started.connect(lambda _handle: alert.stop())
    return alert


def build_main_window(is_admin: bool = False, *, services=None, start_services: bool = True):
    """메인 창(AppShell)을 만들어 돌려준다. QApplication과 테마 적용은 호출하는 쪽에서 먼저 한다."""
    from ui.pages.design import DesignPage
    from ui.pages.easy import PAGE_EASY, EasyPage
    from ui.pages.history import HistoryPage
    from data.errors import DataError
    from design.storage import StorageError
    from ui.pages.people import PeoplePage
    from ui.pages.people.pairing import PairDialog, pair_document
    from ui.pages.printer import PrinterPage
    from ui.pages.printing import STATE_READY, PrintPage
    from ui.pages.services import AppServices
    from ui.pages.settings import Prefs, SettingsPage
    from ui.pages.workspace import Workspace
    from ui.shell import (PAGE_DESIGN, PAGE_HISTORY, PAGE_LIST, PAGE_PRINT, PAGE_PRINTER,
                          PAGE_SETTINGS, AppShell)

    shell = AppShell(is_admin=is_admin)
    try:
        from ui.theme.brand import app_icon
        icon = app_icon()
        if not icon.isNull():
            shell.setWindowIcon(icon)
            if QApplication.instance() is not None:
                QApplication.instance().setWindowIcon(icon)
    except Exception:
        log.exception("앱 아이콘을 불러오지 못했습니다")
    workspace = Workspace(shell)
    services = services or AppServices()

    def printer_capabilities():
        """지금 고른 프린터가 지원하는 기능. 프린터가 없으면 None(알 수 없음)."""
        return services.printers.capabilities() if services.printers.current() is not None else None

    design = DesignPage(workspace, capabilities=printer_capabilities)
    people = PeoplePage(workspace)
    printing = PrintPage(workspace, services)
    history = HistoryPage(workspace, services)

    def print_another_image() -> None:
        """인쇄가 끝난 뒤 '다른 그림으로 뽑기': 그림을 고르면 그 그림 카드로 바꾸고 인쇄 준비로 돌아간다."""
        if design.start_from_image():
            printing.back_to_ready()
            printing.refresh_now()

    printing.otherImageRequested.connect(print_another_image)

    def pair_pictures(preview=None) -> None:
        """앞뒤 그림 짝지어 인쇄: 짝을 다 맞추면 카드와 목록을 만들고 인쇄 화면으로 간다."""
        if not design.confirm_replace():
            return
        dialog = PairDialog(shell)
        try:
            if preview is not None:
                dialog.load_preview(preview)
            if dialog.exec() != PairDialog.Accepted:
                return
            pairs = dialog.pairs()
            design.start_with_document(pair_document(pairs))      # 새 목록이 앞 카드 파일 옆에 놓이지 않게 카드부터 바꾼다
            people.use_pairs(pairs)
        except (DataError, StorageError, OSError) as exc:
            shell.show_toast(f"카드를 만들지 못했습니다. {exc}", "error")
            return
        finally:
            dialog.deleteLater()
        shell.navigate(PAGE_PRINT)

    design.pairRequested.connect(lambda: pair_pictures())
    people.pairRequested.connect(pair_pictures)

    shell.register_page(PAGE_DESIGN, design, "디자인", "design", step_label="카드 꾸미기")
    shell.register_page(PAGE_LIST, people, "목록", "people", step_label="목록 넣기")
    shell.register_page(PAGE_PRINT, printing, "인쇄", "print", step_label="인쇄하기")
    shell.register_page(PAGE_HISTORY, history, "기록", "history")
    shell.register_page(PAGE_PRINTER, PrinterPage(services), "프린터", "printer")
    shell.register_page(PAGE_SETTINGS, SettingsPage(services=services, is_admin=is_admin), "설정", "settings")

    easy = EasyPage(workspace, people, printing)
    shell.register_page(PAGE_EASY, easy, "쉬운 인쇄", "bolt", shortcut="")
    shell.nav.move_first(PAGE_EASY)

    def simplify(page_id: str) -> None:
        """쉬운 인쇄와 거기서 시작한 인쇄를 보는 동안에는 메뉴와 순서 안내를 치운다."""
        simple = page_id == PAGE_EASY or (page_id == PAGE_PRINT and easy.printing_here)
        shell.nav.setVisible(not simple)
        shell.top_bar.undo_button.setVisible(not simple)
        shell.top_bar.redo_button.setVisible(not simple)
        if simple:
            shell.guide.setVisible(False)

    def back_to_easy(state: str) -> None:
        if state == STATE_READY and easy.printing_here:
            shell.navigate(PAGE_EASY)

    shell.pageChanged.connect(simplify)
    printing.stateChanged.connect(back_to_easy)

    shell.workspace = workspace
    shell.services = services
    shell.attention = _watch_print_stops(shell, services, Prefs.instance())

    done = {"shutdown": False}

    def shutdown() -> None:
        """서비스를 멈추고 명단 파일을 닫는다. 여러 번 불러도 한 번만 한다."""
        if done["shutdown"]:
            return
        done["shutdown"] = True
        try:
            services.shutdown()
        except Exception:
            log.exception("서비스 종료 실패")
        try:
            workspace.close()
        except Exception:
            log.exception("작업 상태 정리 실패")
        app = QApplication.instance()
        if app is not None:
            try:
                app.aboutToQuit.disconnect(shutdown)
            except (RuntimeError, TypeError):
                pass

    shell.shutdown = shutdown       # 창을 직접 없애는 쪽(테스트, 시연)이 부른다

    app = QApplication.instance()
    if app is not None:
        app.aboutToQuit.connect(shutdown)

    if start_services:
        # 창이 뜬 뒤에 프린터를 찾는다(탐지가 창 표시를 늦추지 않게).
        QTimer.singleShot(300, lambda: services.start(Prefs.instance().retention_days()))

    return shell
