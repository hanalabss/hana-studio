"""인쇄 설정의 '색 맞추기': 지원하는 프린터에서만 보이고, 고른 값이 저장되고 프린터까지 간다."""
from print_helpers import *  # noqa: F401,F403
from print_helpers import finish_job, make_page, wait_until

from services.render_job import PrintOptions
from ui.pages.settings import Prefs

VISUAL = "R600SetImgVisualParam"


def test_color_fields_show_for_rtai_and_carry_the_saved_values(env, workspace, services):
    page = make_page(env, workspace, services)
    sheet = page.make_options_sheet()
    assert list(sheet.color_fields) == ["brightness", "contrast", "saturation", "gamma"]
    assert [field.value() for field in sheet.color_fields.values()] == [0, 0, 0, 0]

    sheet.color_fields["brightness"].set_value(10)
    sheet.color_fields["contrast"].set_value(-5)
    sheet.color_fields["saturation"].set_value(20)
    page.apply_choices(sheet.choices())
    page.refresh_now()
    assert "색 조정 밝기 +10 명암 -5 채도 +20" in page.ready.options_summary.text()
    assert page.prefs.color_adjust() == (10, -5, 20), "다음 인쇄에도 쓰도록 저장한다"
    assert Prefs().print_options().saturation == 20

    again = page.make_options_sheet()
    assert again.color_fields["brightness"].value() == 10
    again.reset_color.click()
    page.apply_choices(again.choices())
    assert page.prefs.color_adjust() == (0, 0, 0)


def test_color_fields_show_for_smart_too(env, workspace, services):
    page = make_page(env, workspace, services)
    smart = next(d for d in services.printers.devices() if d.family == "smart")
    services.printers.select(smart)
    services.printers.poll_now()
    wait_until(env, lambda: not services.printers.is_busy and services.printers.status() is not None)
    page.refresh_now()
    sheet = page.make_options_sheet()
    assert list(sheet.color_fields) == ["brightness", "contrast", "saturation"], "중간 밝기는 RTAI에만 있다"
    sheet.color_fields["saturation"].set_value(15)
    page.apply_choices(sheet.choices())
    page.refresh_now()
    assert "색 조정 밝기 +0 명암 +0 채도 +15" in page.ready.options_summary.text()


def test_color_fields_are_hidden_when_the_printer_cannot_do_it(env):
    from design.model import Document
    from ui.pages.printing.options_sheet import OptionsSheet, PrintChoices, summary_text

    choices = PrintChoices(options=PrintOptions(brightness=10))
    sheet = OptionsSheet(choices, Document(), set(), [], people=False)
    assert sheet.color_fields == {} and sheet.density_fields == {}
    assert "색 조정" not in summary_text(choices, Document(), set(), False)


def test_stored_values_outside_the_range_are_clamped(env):
    prefs = Prefs()
    prefs.set_color_adjust(300, -300, 5)
    assert prefs.color_adjust() == (100, -100, 5)


def test_options_survive_a_save_and_load():
    options = PrintOptions(brightness=5, contrast=-15, saturation=30)
    loaded = PrintOptions.from_dict(options.to_dict())
    assert (loaded.brightness, loaded.contrast, loaded.saturation) == (5, -15, 30)
    assert PrintOptions.from_dict({}).saturation == 0, "예전 프로젝트 파일에는 값이 없다"


def test_chosen_values_reach_the_printer(env, workspace, services, rtai_lib, monkeypatch):
    from printer import rtai_adapter

    used = []
    original = rtai_adapter.adjust_photo
    monkeypatch.setattr(rtai_adapter, "adjust_photo",
                        lambda image, *values: (used.append(values), original(image, *values))[1])
    page = make_page(env, workspace, services)
    choices = page.choices().clone()
    choices.options.brightness, choices.options.saturation = 12, 34
    page.apply_choices(choices)
    page.refresh_now()
    workspace.set_checked_ids(workspace.store.ids()[:1])
    page.refresh_now()
    rtai_lib.reset_calls()
    handle = page.start_printing()
    assert handle is not None
    finish_job(env, page)
    sent = [call.args for call in rtai_lib.calls_named(VISUAL)]
    assert used and set(used) == {(12, 0, 34)}
    assert set(sent) == {(0, 0, 0)}, "사진에만 적용하므로 카드 전체를 바꾸는 SDK 값은 0이다"


def test_gamma_is_saved_and_shown_for_rtai(env, workspace, services):
    page = make_page(env, workspace, services)
    sheet = page.make_options_sheet()
    sheet.color_fields["gamma"].set_value(25)
    page.apply_choices(sheet.choices())
    page.refresh_now()
    assert "중간 밝기 +25" in page.ready.options_summary.text()
    assert page.prefs.gamma_adjust() == 25 and Prefs().print_options().gamma == 25
    assert PrintOptions.from_dict(PrintOptions(gamma=-30).to_dict()).gamma == -30
    again = page.make_options_sheet()
    again.reset_color.click()
    page.apply_choices(again.choices())
    assert page.prefs.gamma_adjust() == 0


def test_black_resin_choice_shows_only_with_black_text_and_a_capable_printer(env):
    from design.model import Document, TextItem
    from printer.base import CAP_BLACK_RESIN
    from ui.pages.printing.options_sheet import OptionsSheet, PrintChoices, summary_text

    document = Document()
    document.side("front").add_item(TextItem(x=5, y=5, w=60, h=10, text="HONG"))
    choices = PrintChoices()
    assert OptionsSheet(choices, document, set(), [], people=False).black_resin is None
    assert OptionsSheet(choices, Document(), {CAP_BLACK_RESIN}, [], people=False).black_resin is None

    sheet = OptionsSheet(choices, document, {CAP_BLACK_RESIN}, [], people=False)
    assert sheet.black_resin is not None and not sheet.black_resin.isChecked()
    assert sheet.choices().options.black_resin is False
    sheet.black_resin.setChecked(True)
    chosen = sheet.choices()
    assert chosen.options.black_resin is True
    assert "검정 글자는 검정 리본으로" in summary_text(chosen, document, {CAP_BLACK_RESIN}, False)
    assert "검정 리본" not in summary_text(chosen, document, set(), False)


def test_black_resin_caution_only_when_ribbon_is_unchecked_and_option_is_on(env):
    from design.model import Document, TextItem
    from printer.base import CAP_BLACK_RESIN, CAP_RIBBON_CHECKED
    from ui.pages.printing.options_sheet import OptionsSheet, PrintChoices

    document = Document()
    document.side("front").add_item(TextItem(x=5, y=5, w=60, h=10, text="HONG"))
    unchecked = OptionsSheet(PrintChoices(), document, {CAP_BLACK_RESIN}, [], people=False)     # RTAI처럼 리본 미확인
    assert unchecked.black_resin_note.isHidden()                       # 꺼져 있으면 안내 없음
    unchecked.black_resin.setChecked(True)
    assert not unchecked.black_resin_note.isHidden() and "검정(K) 패널" in unchecked.black_resin_note.text()

    checked = OptionsSheet(PrintChoices(), document, {CAP_BLACK_RESIN, CAP_RIBBON_CHECKED}, [], people=False)
    checked.black_resin.setChecked(True)
    assert checked.black_resin_note.isHidden()                         # SMART처럼 리본을 읽어 확인했으면 안내 없음
