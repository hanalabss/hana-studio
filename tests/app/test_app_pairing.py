"""앞뒤 그림 짝지어 인쇄: 시작 화면, 목록 화면, 엑셀 가져오기에서 시작해 인쇄 화면까지."""
import pytest
from app_helpers import *
from PIL import Image

from data.store import DataStore
from services.render_job import RenderJob
from ui.pages.people.pairing import PairDialog, natural_key, pair_columns
from ui.shell import PAGE_PRINT

COLORS = {"aaa": (255, 0, 0), "bbbb": (0, 255, 0), "ddfewf": (0, 0, 255), "q12": (255, 255, 0)}
PAIRS = [(COLORS["aaa"], COLORS["bbbb"]), (COLORS["ddfewf"], COLORS["q12"])]


@pytest.fixture
def pictures(tmp_path):
    folder = tmp_path / "그림"
    folder.mkdir()
    for name, color in COLORS.items():
        Image.new("RGB", (860, 540), color).save(folder / f"{name}.png")
    return {name: str(folder / f"{name}.png") for name in COLORS}


@pytest.fixture
def drive(monkeypatch):
    """창이 뜨면 사람 대신 steps(dialog)를 하고 확인을 누른다."""
    def use(steps):
        def run(dialog):
            steps(dialog)
            dialog.print_button.click()
            return dialog.result()
        monkeypatch.setattr(PairDialog, "exec", run)
    return use


def printed(window):
    workspace = window.workspace
    job = RenderJob.for_records(workspace.editor.document, workspace.store, workspace.checked_ids)
    cards = []
    for index in range(job.total):
        card = job.render(index)
        sides = []
        for side in (card.front, card.back):
            with Image.open(side.color_path) as image:
                sides.append(image.convert("RGB").getpixel((image.width // 2, image.height // 2)))
        cards.append(tuple(sides))
    job.close()
    return cards


def page(window, name):
    return window._entries[name].widget


def test_pick_pictures_from_the_start_screen_and_print(app_env, app_window, pictures, drive):
    def steps(dialog):
        dialog.ask_images = lambda title: [pictures["aaa"], pictures["ddfewf"]]
        dialog.rows[0].front.click()                     # 두 장을 고르면 1번, 2번 앞면에 차례로
        assert [row.front.path for row in dialog.rows[:2]] == [pictures["aaa"], pictures["ddfewf"]]
        assert "앞면만 인쇄합니다" in dialog.status.text() and dialog.print_button.isEnabled()
        dialog.put(dialog.rows[0].back, [pictures["q12"]])
        assert "2번 카드의 뒷면 그림을 넣어 주세요." in dialog.status.text()
        assert not dialog.print_button.isEnabled()       # 비운 채로 가면 인쇄 화면에서 막힌다
        dialog.put(dialog.rows[1].back, [pictures["bbbb"]])
        dialog.swap(dialog.rows[0].back, dialog.rows[1].back)
        assert dialog.print_button.text() == "2장 인쇄 준비"
    drive(steps)
    click(page(app_window, "design").start_panel.pair_button)
    assert app_window._current == PAGE_PRINT
    assert printed(app_window) == PAIRS


def test_fronts_only_make_a_single_sided_card(app_env, app_window, pictures, drive):
    drive(lambda dialog: dialog.put(dialog.rows[0].front, [pictures["aaa"]]))
    click(page(app_window, "design").start_panel.pair_button)
    assert app_window.workspace.editor.document.active_side_keys() == ["front"]


def test_an_excel_list_with_front_and_back_opens_the_pairs(app_env, app_window, pictures, drive, tmp_path, monkeypatch,
                                                           people_csv):
    before = page(app_window, "list").start_import(people_csv, run=False)      # 사원 목록을 먼저 열어 봤어도
    assert before.wait_idle()
    before.go_next()
    before.start_import()
    assert before.wait_idle()
    before.accept()
    from ui.pages.people.importing import ImportWizard

    path = tmp_path / "그림" / "짝.csv"
    path.write_text("이름,앞면,뒷면\n첫째,aaa,bbbb\n둘째,ddfewf,q12\n", encoding="utf-8-sig")

    def import_steps(wizard):
        assert wizard.wait_idle()
        wizard.go_next()
        return wizard.result()
    monkeypatch.setattr(ImportWizard, "exec", import_steps)
    seen = []
    drive(lambda dialog: seen.extend(dialog.pairs()))
    page(app_window, "list").start_import(path)
    assert [(p.front, p.back) for p in seen] == [(pictures["aaa"], pictures["bbbb"]), (pictures["ddfewf"], pictures["q12"])]
    assert printed(app_window) == PAIRS
    assert [row["이름"] for row in app_window.workspace.store.rows()] == ["첫째", "둘째"]

    seen.clear()                                         # 한 번 인쇄한 뒤 다음 엑셀을 넣어도 같은 창이 열린다
    page(app_window, "list").start_import(path)
    assert len(seen) == 2 and printed(app_window) == PAIRS


def test_one_back_for_every_card_and_missing_names(app_env, pictures, tmp_path):
    from data.importers import preview_file

    path = tmp_path / "그림" / "짝.csv"
    path.write_text("앞면,뒷면\naaa,\nddfewf,없는그림\n", encoding="utf-8-sig")
    dialog = PairDialog()
    dialog.ask_folder = lambda: ""
    dialog.load_preview(preview_file(path))
    assert "없는그림" in dialog.banner.text()
    dialog.ask_images = lambda title: [pictures["q12"]]
    dialog.same_back_button.click()
    assert [p.back for p in dialog.pairs()] == [pictures["q12"]] * 2
    dialog.deleteLater()


def test_only_picture_columns_count_as_front_and_back():
    assert pair_columns(["이름", "앞면 그림", "뒷면(파일명)"]) == ("앞면 그림", "뒷면(파일명)")
    assert pair_columns(["front", "Back"]) == ("front", "Back")
    assert pair_columns(["앞번호", "뒷번호"]) is None
    assert sorted(["10.png", "2.png", "a.png"], key=natural_key) == ["2.png", "10.png", "a.png"]


def test_a_list_on_a_blank_card_makes_a_visible_card(app_env, app_window, people_csv, photo_folder, tmp_path):
    people = page(app_window, "list")
    wizard = people.start_import(people_csv, run=False)
    assert wizard.wait_idle()
    wizard.set_photo_folder(photo_folder)
    wizard.go_next()
    assert colors(wizard.sample_card.image()) > 1        # 가져오기 전에도 하얀 카드가 아니다
    wizard.start_import()
    assert wizard.wait_idle()
    wizard.accept()
    document = app_window.workspace.editor.document
    assert [item.kind for item in document.side("front").items] == ["image", "text", "text", "text", "text"]
    assert document.side("front").items[1].source.column == "성명"

    path = app_window.workspace.store.path               # 최근 목록에서 다시 열어도 같다
    people.close_list()
    app_window.workspace.editor.new_document()
    assert people.open_list(path)
    assert app_window.workspace.editor.document.side("front").items

    pairs = DataStore(tmp_path / "짝.hsdata")              # 손대지 않은 자동 카드는 다음 목록에 맞춰 바뀐다
    for name, kind in (("이름", "text"), ("앞면", "photo"), ("뒷면", "photo")):
        pairs.add_column(name, kind)
    pairs.close()
    people.open_list(tmp_path / "짝.hsdata")
    assert document_fields(app_window) == {"front": ["앞면"], "back": ["뒷면"]}
    people.open_list(path)
    assert document_fields(app_window)["back"] == [] and "성명" in document_fields(app_window)["front"]

    kept = app_window.workspace.editor.new_document(template="visitor")      # 꾸민 카드는 건드리지 않는다
    count = len(kept.side("front").items)
    people.open_list(path)
    assert len(app_window.workspace.editor.document.side("front").items) == count


def document_fields(window) -> dict[str, list[str]]:
    return {key: [item.source.column for item in side.items]
            for key, side in window.workspace.editor.document.sides.items()}


def colors(image) -> int:
    return len({image.pixel(x, y) for x in range(0, image.width(), 7) for y in range(image.height() // 8, image.height() * 7 // 8, 7)})
