"""쉬운 인쇄: 엑셀 열기 → 카드 확인 → 인쇄를 한 화면에서."""
import pytest
from app_helpers import *
from PIL import Image
from PySide6.QtCore import Qt

from ui.shell import PAGE_PRINT


@pytest.fixture
def easy(app_env, app_window, tmp_path):
    for folder, names in (("그림", ("aaa", "bbbb", "ddfewf", "q12")), ("다른곳", ("새그림",))):
        (tmp_path / folder).mkdir()
        for name in names:
            Image.new("RGB", (860, 540), "#3366cc").save(tmp_path / folder / f"{name}.png")
    app_window.navigate("easy")
    page = app_window.page("easy")
    page.said = []
    page.tell = lambda title, text: page.said.append(text)
    page.ask = lambda title, text, yes="": page.said.append(text) or True
    return page


def write(path, rows="첫째,aaa,bbbb\n둘째,ddfewf,q12\n"):
    path.write_text("이름,앞면,뒷면\n" + rows, encoding="utf-8-sig")
    return path


def test_open_check_print_and_come_back(app_env, app_window, easy, tmp_path):
    find_printers(app_env, app_window)
    assert not app_window.nav.isVisible() and not easy.print_button.isEnabled()
    assert easy.open_excel(write(tmp_path / "그림" / "짝.csv"))       # 그림이 엑셀 옆에 있으면 폴더를 안 물어본다
    assert easy.print_button.text() == "2장 인쇄" and not easy._missing
    assert easy.views["front"].isVisible() and easy.views["back"].isVisible()
    easy.list.item(1).setCheckState(Qt.Unchecked)
    assert easy.print_button.text() == "1장 인쇄"
    assert easy.start_print(), easy.said
    assert app_window.current_page_id() == PAGE_PRINT and not app_window.nav.isVisible()
    printing = app_window.page(PAGE_PRINT)
    wait_until(app_env, lambda: printing.state() == "finished")
    printing.back_to_ready()
    assert app_window.current_page_id() == "easy"
    assert [bool(r["_print_count"]) for r in app_window.workspace.store.rows()] == [True, False]


@pytest.mark.parametrize("folder_first", [False, True])
def test_pictures_in_another_folder(app_env, app_window, easy, tmp_path, folder_first):
    path = write(tmp_path / "짝.csv")
    if folder_first:
        easy.choose_folder(tmp_path / "그림")
        easy.open_excel(path)
    else:
        easy.open_excel(path)
        assert "앞면·뒷면 그림 없음" in easy.list.item(0).text()
        easy.choose_folder(tmp_path / "그림")
    assert not easy._missing and easy.folder_note.text() == "그림"


def test_click_a_picture_to_change_it(app_env, easy, tmp_path):
    easy.open_excel(write(tmp_path / "그림" / "짝.csv", "첫째,aaa,없음\n"))
    assert list(easy._missing.values()) == [["뒷면"]]
    easy.ask_image = lambda: str(tmp_path / "다른곳" / "새그림.png")
    click(easy.views["back"])
    assert not easy._missing


def test_cards_without_pictures_are_left_out(app_env, app_window, easy, tmp_path):
    find_printers(app_env, app_window)
    easy.open_excel(write(tmp_path / "그림" / "짝.csv", "첫째,aaa,bbbb\n둘째,없음,없음\n"))
    assert easy.start_print() and "빼고 1장을 인쇄할까요" in easy.said[0]
    wait_until(app_env, lambda: app_window.page(PAGE_PRINT).state() == "finished")
    assert [bool(r["_print_count"]) for r in app_window.workspace.store.rows()] == [True, False]


def test_problems_are_said_in_plain_words(app_env, app_window, easy, tmp_path):
    (tmp_path / "빈.csv").write_text("", encoding="utf-8")
    assert not easy.open_excel(tmp_path / "빈.csv") and easy.said
    easy.said.clear()
    easy.open_excel(write(tmp_path / "그림" / "짝.csv"))
    assert not easy.start_print()                        # 프린터가 없다
    assert "프린터" in easy.said[0] and app_window.current_page_id() == "easy"


def test_another_excel_starts_with_every_card_checked(app_env, easy, tmp_path):
    easy.open_excel(write(tmp_path / "그림" / "짝.csv"))
    easy.list.item(0).setCheckState(Qt.Unchecked)
    easy.open_excel(write(tmp_path / "그림" / "짝2.csv"))
    assert easy.print_button.text() == "2장 인쇄"
