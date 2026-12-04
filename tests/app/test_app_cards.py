"""목록 화면의 카드로 보기: 엑셀을 열면 바로 앞뒤 그림이 보이고, 고른 카드가 인쇄로 이어진다."""
import pytest
from app_helpers import *
from PIL import Image
from PySide6.QtCore import Qt

from ui.shell import PAGE_DESIGN, PAGE_LIST, PAGE_PRINT


@pytest.fixture
def people(app_env, app_window, tmp_path):
    for folder, names in (("그림", ("aaa", "bbbb", "ddfewf", "q12")), ("다른곳", ("새그림",))):
        (tmp_path / folder).mkdir()
        for name in names:
            Image.new("RGB", (860, 540), "#3366cc").save(tmp_path / folder / f"{name}.png")
    assert app_window.current_page_id() == PAGE_DESIGN          # 처음 화면과 메뉴는 원래대로
    app_window.navigate(PAGE_LIST)
    assert app_window.nav.isVisible()
    return app_window.page(PAGE_LIST)


def write(path, rows="첫째,aaa,bbbb\n둘째,ddfewf,q12\n"):
    path.write_text("이름,앞면,뒷면\n" + rows, encoding="utf-8-sig")
    return path


def lines(people):
    return [people.cards.list.item(i).text() for i in range(people.cards.list.count())]


def test_open_pick_and_print(app_env, app_window, people, tmp_path):
    find_printers(app_env, app_window)
    assert people.empty_view.folder_button.isVisible()
    assert people.open_excel(write(tmp_path / "그림" / "짝.csv"))        # 그림이 엑셀 옆에 있으면 폴더를 안 물어본다
    cards = people.cards
    assert lines(people) == ["1.  첫째", "2.  둘째"] and cards.all_check.isChecked()
    assert cards.views["front"].isVisible() and cards.views["back"].isVisible()
    cards.list.item(1).setCheckState(Qt.Unchecked)
    assert not cards.all_check.isChecked()
    app_env.processEvents()
    assert app_window.footer_buttons()[-1].text() == "다음: 1장 인쇄하기"
    click(app_window.footer_buttons()[-1])
    printing = app_window.page(PAGE_PRINT)
    printing.refresh_now()
    assert printing.card_count() == 1
    assert printing.target_ids() == [cards.ids()[0]]


@pytest.mark.parametrize("folder_first", [False, True])
def test_pictures_in_another_folder(people, tmp_path, folder_first):
    path = write(tmp_path / "짝.csv")
    if folder_first:
        people.choose_picture_folder(tmp_path / "그림")
        people.open_excel(path)
    else:
        people.open_excel(path)
        assert "앞면·뒷면 그림 없음" in lines(people)[0]
        people.choose_picture_folder(tmp_path / "그림")
    assert lines(people) == ["1.  첫째", "2.  둘째"]
    assert people.cards.folder_button.text() == "그림 폴더: 그림"


def test_click_a_picture_to_change_it(people, tmp_path, monkeypatch):
    people.open_excel(write(tmp_path / "그림" / "짝.csv", "첫째,aaa,없음\n"))
    assert "뒷면 그림 없음" in lines(people)[0]
    monkeypatch.setattr("ui.pages.people.page.pick_photo_file", lambda *_a: str(tmp_path / "다른곳" / "새그림.png"))
    click(people.cards.views["back"])
    assert lines(people) == ["1.  첫째"]


def test_table_is_one_click_away(people, tmp_path):
    people.open_excel(write(tmp_path / "그림" / "짝.csv"))
    click(people.cards.table_button)
    assert people.table.isVisible() and not people.cards.isVisible()
    people.model.replace_checked([])
    click(people.cards_button)
    assert people.cards.isVisible() and people.cards.list.item(0).checkState() == Qt.Unchecked
    click(people.cards.all_check)
    assert len(people.model.checked_ids()) == 2


def test_empty_file_keeps_the_screen(people, tmp_path):
    (tmp_path / "빈.csv").write_text("", encoding="utf-8")
    assert not people.open_excel(tmp_path / "빈.csv")
    assert people.empty_view.isVisible() and "열지 못했습니다" in people.last_toast().text()
