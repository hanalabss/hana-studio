"""RTAI 색 조정(밝기·명암·채도): SDK에 넘기는 값과 순서, 그리고 실제 DLL에서 그림이 바뀌는지."""
import os
import sys

import pytest
from PIL import Image, ImageStat

from printer.base import CAP_COLOR_ADJUST, CardJob, PrinterError, SideImages, color_adjust_from
from printer.exceptions import R600PrinterError
from printer.fakes import FakeR600Library
from printer.r600_printer import R600Printer
from printer.rtai_adapter import RtaiAdapter
from printer.smart_adapter import SmartAdapter

VISUAL = "R600SetImgVisualParam"
REAL_DLL = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        "dll", "libDSRetransfer600App.dll")


@pytest.fixture
def adapter(r600_lib, rtai_device):
    adapter = RtaiAdapter(lib=r600_lib, settle_seconds=0)
    adapter.connect(rtai_device)
    r600_lib.reset_calls()
    return adapter


def visual_calls(lib):
    return [call.args for call in lib.calls_named(VISUAL)]


def test_both_families_say_they_can_adjust_color(adapter, smart_lib):
    assert CAP_COLOR_ADJUST in adapter.capabilities()
    assert CAP_COLOR_ADJUST in SmartAdapter(lib=smart_lib).capabilities()


def test_values_are_read_from_options_and_kept_inside_the_sdk_range():
    assert color_adjust_from({}) == (0, 0, 0)
    assert color_adjust_from({"brightness": 10, "contrast": -20, "saturation": 30}) == (10, -20, 30)
    assert color_adjust_from({"brightness": 500, "contrast": -500, "saturation": "12"}) == (100, -100, 12)
    assert color_adjust_from({"brightness": None, "contrast": "abc", "saturation": 7.6}) == (0, 0, 8)


def test_a_plain_print_sends_zero_because_the_sdk_remembers_the_last_value(adapter, r600_lib, make_image):
    adapter.print_card(CardJob(front=SideImages(make_image())))
    assert visual_calls(r600_lib) == [(0, 0, 0), (0, 0, 0)], "그리기 전에 한 번, 끝난 뒤 되돌리기 한 번"


def test_the_chosen_values_go_in_after_the_canvas_is_ready_and_before_the_picture(adapter, r600_lib, make_image):
    adapter.print_card(CardJob(front=SideImages(make_image()),
                               options={"brightness": 15, "contrast": -10, "saturation": 25}))
    names = r600_lib.call_names()
    first = names.index(VISUAL)
    assert names.index("R600PrepareCanvas") < first < names.index("R600DrawImage")
    assert visual_calls(r600_lib)[0] == (15, -10, 25)
    assert names[-1] == VISUAL and visual_calls(r600_lib)[-1] == (0, 0, 0), "끝나면 원래대로 돌려 둔다"


def test_both_sides_get_the_same_values(adapter, r600_lib, make_image):
    adapter.print_card(CardJob(front=SideImages(make_image()), back=SideImages(make_image()),
                               options={"saturation": 40}))
    assert visual_calls(r600_lib) == [(0, 0, 40), (0, 0, 40), (0, 0, 0)]
    names = r600_lib.call_names()
    draws = [i for i, name in enumerate(names) if name == "R600DrawImage"]
    visuals = [i for i, name in enumerate(names) if name == VISUAL]
    assert visuals[0] < draws[0] < visuals[1] < draws[1]


def test_values_are_reset_even_when_the_print_fails(adapter, r600_lib, make_image):
    r600_lib.fail("R600PrintDraw", 8388611)
    with pytest.raises(PrinterError):
        adapter.print_card(CardJob(front=SideImages(make_image()), options={"brightness": 30}))
    assert visual_calls(r600_lib)[-1] == (0, 0, 0)


def test_the_legacy_quick_print_flow_does_not_touch_color_adjust(make_image):
    from printer.printer_discovery import PrinterInfo

    lib = FakeR600Library()
    legacy = R600Printer.from_library(lib, PrinterInfo("RTAI R600 FAKE", "USB"))
    legacy.print_single_side_card(make_image(), None, "portrait", "normal")
    assert lib.calls_named(VISUAL) == []


def test_sdk_refusal_is_reported(r600_lib):
    from printer.printer_discovery import PrinterInfo

    printer = R600Printer.from_library(r600_lib, PrinterInfo("RTAI R600 FAKE", "USB"))
    r600_lib.fail(VISUAL, 8388609)
    with pytest.raises(R600PrinterError):
        printer.set_image_visual_params(200, 0, 0)


# ---------------------------------------------------------------- 실제 DLL
needs_real_dll = pytest.mark.skipif(sys.platform != "win32" or not os.path.isfile(REAL_DLL),
                                    reason="실제 RTAI DLL이 있어야 한다")


@pytest.fixture(scope="module")
def real_printer():
    """실제 DLL. 프린터가 연결돼 있지 않아도 캔버스와 미리 보기 그림은 만들어진다. 카드는 쓰지 않는다."""
    try:
        printer = R600Printer(dll_path=REAL_DLL)
    except Exception as exc:
        pytest.skip(f"실제 DLL을 불러오지 못했습니다: {exc}")
    yield printer
    try:
        printer.set_image_visual_params(0, 0, 0)
    finally:
        printer.close()


def render(printer, source, params):
    """우리 인쇄 경로와 같은 순서로 캔버스를 만들고, SDK가 만든 미리 보기 그림을 돌려준다."""
    printer.setup_canvas("portrait", 0)
    if params is not None:
        printer.set_image_visual_params(*params)
    printer.draw_image(0.0, 0.0, 53.98, 85.6, source)
    path = printer.preview_image_path(printer.commit_canvas())
    with Image.open(path) as image:
        result = image.convert("RGB")
    printer.clear_canvas()
    return result


def brightness_of(image):
    return sum(ImageStat.Stat(image).mean) / 3


def contrast_of(image):
    return sum(ImageStat.Stat(image).stddev) / 3


def saturation_of(image):
    return ImageStat.Stat(image.convert("HSV")).mean[1]


@pytest.fixture(scope="module")
def chart(tmp_path_factory):
    from PIL import ImageDraw

    image = Image.new("RGB", (638, 1011), "white")
    draw = ImageDraw.Draw(image)
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255),
              (128, 128, 128), (200, 120, 60), (60, 90, 160)]
    for index, color in enumerate(colors):
        left, top = 40 + (index % 3) * 190, 40 + (index // 3) * 150
        draw.rectangle((left, top, left + 170, top + 130), fill=color)
    for x in range(40, 600):
        value = round((x - 40) * 255 / 560)
        draw.line((x, 520, x, 640), fill=(value, value, value))
        draw.line((x, 660, x, 780), fill=(value, 60, 255 - value))
    path = tmp_path_factory.mktemp("chart") / "chart.png"
    image.save(path)
    return str(path)


@needs_real_dll
def test_real_dll_zero_means_unchanged(real_printer, chart):
    plain = render(real_printer, chart, None)
    zero = render(real_printer, chart, (0, 0, 0))
    assert abs(brightness_of(plain) - brightness_of(zero)) < 1.0
    assert abs(saturation_of(plain) - saturation_of(zero)) < 1.0


@needs_real_dll
def test_real_dll_each_value_moves_the_picture_the_expected_way(real_printer, chart):
    base = render(real_printer, chart, (0, 0, 0))
    assert brightness_of(render(real_printer, chart, (50, 0, 0))) > brightness_of(base) + 5
    assert brightness_of(render(real_printer, chart, (-50, 0, 0))) < brightness_of(base) - 5
    assert contrast_of(render(real_printer, chart, (0, 50, 0))) > contrast_of(base) + 2
    assert contrast_of(render(real_printer, chart, (0, -50, 0))) < contrast_of(base) - 2
    assert saturation_of(render(real_printer, chart, (0, 0, 50))) > saturation_of(base) + 5
    assert saturation_of(render(real_printer, chart, (0, 0, -50))) < saturation_of(base) - 5


@needs_real_dll
def test_real_dll_accepts_exactly_minus_100_to_100(real_printer):
    for value in (-100, 100):
        real_printer.set_image_visual_params(value, value, value)
    for value in (-101, 101):
        with pytest.raises(R600PrinterError):
            real_printer.set_image_visual_params(value, 0, 0)
    real_printer.set_image_visual_params(0, 0, 0)


@needs_real_dll
def test_real_dll_keeps_the_value_until_it_is_set_again(real_printer, chart):
    """우리 코드가 조정하지 않는 인쇄에도 0을 넣고, 인쇄 뒤 0으로 되돌리는 이유."""
    base = render(real_printer, chart, (0, 0, 0))
    render(real_printer, chart, (60, 0, 0))
    carried = render(real_printer, chart, None)
    assert brightness_of(carried) > brightness_of(base) + 5, "다시 넣지 않으면 앞의 값이 남는다"
    restored = render(real_printer, chart, (0, 0, 0))
    assert abs(brightness_of(restored) - brightness_of(base)) < 1.0


# ---------------------------------------------------------------- SMART: 보내기 전에 그림을 바꾼다
def smart_prepared(smart_lib, smart_device, source, options, adjust_color=True):
    adapter = SmartAdapter(lib=smart_lib)
    adapter.connect(smart_device)
    temp_files = []
    path = adapter._prepare_image(source, SideImages(source), False, options, temp_files,
                                  adjust_color=adjust_color)
    with Image.open(path) as image:
        result = image.convert("RGB")
    for name in temp_files:
        os.remove(name)
    return result


def test_smart_changes_the_picture_it_sends(smart_lib, smart_device, chart):
    def sent(**options):
        return smart_prepared(smart_lib, smart_device, chart, {"bleed_handled": True, **options})

    base = sent()
    assert sent(brightness=0, contrast=0, saturation=0).tobytes() == base.tobytes(), "0이면 그림을 건드리지 않는다"
    assert brightness_of(sent(brightness=40)) > brightness_of(base) + 5
    assert brightness_of(sent(brightness=-40)) < brightness_of(base) - 5
    assert contrast_of(sent(contrast=40)) > contrast_of(base) + 2
    assert contrast_of(sent(contrast=-40)) < contrast_of(base) - 2
    assert saturation_of(sent(saturation=40)) > saturation_of(base) + 5
    assert saturation_of(sent(saturation=-100)) < 1.0, "-100이면 회색이 된다"


def test_smart_leaves_the_fluorescent_picture_alone(smart_lib, smart_device, chart):
    options = {"bleed_handled": True, "brightness": 40, "saturation": 40}
    plain = smart_prepared(smart_lib, smart_device, chart, {"bleed_handled": True})
    uv = smart_prepared(smart_lib, smart_device, chart, options, adjust_color=False)
    assert uv.tobytes() == plain.tobytes()


# ---------------------------------------------------------------- RTAI: 중간 밝기(감마)
def test_gamma_keeps_black_and_white_and_moves_the_middle():
    from printer.base import apply_gamma, gamma_adjust_from, gamma_exponent

    assert gamma_adjust_from({}) == 0 and gamma_adjust_from({"gamma": 500}) == 100
    assert gamma_exponent(0) == 1.0 and gamma_exponent(100) == 0.5 and gamma_exponent(-100) == 2.0
    ramp = Image.new("RGB", (3, 1))
    ramp.putdata([(0, 0, 0), (128, 128, 128), (255, 255, 255)])
    assert apply_gamma(ramp, 0) is ramp
    brighter, darker = list(apply_gamma(ramp, 50).getdata()), list(apply_gamma(ramp, -50).getdata())
    assert brighter[0] == darker[0] == (0, 0, 0) and brighter[2] == darker[2] == (255, 255, 255)
    assert brighter[1][0] > 128 > darker[1][0]


def test_only_rtai_offers_gamma(adapter, smart_lib):
    from printer.base import CAP_GAMMA_ADJUST

    assert CAP_GAMMA_ADJUST in adapter.capabilities()
    assert CAP_GAMMA_ADJUST not in SmartAdapter(lib=smart_lib).capabilities()


def test_rtai_sends_a_gamma_adjusted_copy_and_removes_it_afterwards(adapter, r600_lib, make_image, monkeypatch):
    source = make_image(color=(120, 120, 120))
    drawn = {}
    original = adapter._printer.draw_image

    def spy(x, y, width, height, path, *args, **kwargs):
        with Image.open(path) as image:
            drawn["path"], drawn["pixel"] = path, image.convert("RGB").getpixel((5, 5))
        return original(x, y, width, height, path, *args, **kwargs)

    monkeypatch.setattr(adapter._printer, "draw_image", spy)
    adapter.print_card(CardJob(front=SideImages(source), options={"gamma": 50, "bleed_handled": True}))
    assert drawn["path"] != source and drawn["pixel"][0] > 125, "중간 회색이 밝아진 그림을 넘긴다"
    assert not os.path.exists(drawn["path"]), "임시 그림은 인쇄 뒤 지운다"

    adapter.print_card(CardJob(front=SideImages(source), options={"bleed_handled": True}))
    assert drawn["path"] == source, "0이면 원래 파일을 그대로 넘긴다"


@needs_real_dll
def test_real_dll_prints_the_gamma_adjusted_picture_brighter(real_printer, chart, tmp_path):
    from printer.base import apply_gamma

    adjusted = tmp_path / "gamma.png"
    with Image.open(chart) as image:
        apply_gamma(image.convert("RGB"), 60).save(adjusted)
    base = render(real_printer, chart, (0, 0, 0))
    assert brightness_of(render(real_printer, str(adjusted), (0, 0, 0))) > brightness_of(base) + 5


# ---------------------------------------------------------------- 색 조정은 사진에만
@pytest.fixture
def half_photo(tmp_path):
    """왼쪽 절반만 사진인 그림과 그 마스크."""
    source, mask = tmp_path / "card.png", tmp_path / "card_photo.png"
    Image.new("RGB", (638, 1011), (120, 100, 90)).save(source)
    area = Image.new("L", (638, 1011), 0)
    area.paste(255, (0, 0, 319, 1011))
    area.save(mask)
    return SideImages(str(source), photo_mask_path=str(mask))


def test_rtai_adjusts_only_the_photo_and_leaves_the_sdk_at_zero(adapter, r600_lib, half_photo, monkeypatch):
    seen = {}
    original = adapter._printer.draw_image

    def spy(x, y, width, height, path, *args, **kwargs):
        with Image.open(path) as image:
            seen["photo"], seen["rest"] = image.getpixel((50, 500)), image.getpixel((600, 500))
        return original(x, y, width, height, path, *args, **kwargs)

    monkeypatch.setattr(adapter._printer, "draw_image", spy)
    adapter.print_card(CardJob(front=half_photo, options={
        "brightness": 30, "saturation": 40, "gamma": 20, "bleed_handled": True}))
    assert seen["rest"] == (120, 100, 90), "사진이 아닌 곳은 그대로다"
    assert seen["photo"][0] > 140
    assert set(visual_calls(r600_lib)) == {(0, 0, 0)}, "SDK가 카드 전체를 또 바꾸면 안 된다"


def test_smart_adjusts_only_the_photo(smart_lib, smart_device, half_photo):
    adapter = SmartAdapter(lib=smart_lib)
    adapter.connect(smart_device)
    temp_files = []
    path = adapter._prepare_image(half_photo.color_path, half_photo, False,
                                  {"bleed_handled": True, "brightness": 40}, temp_files)
    with Image.open(path) as image:
        colors = {color for _, color in image.convert("RGB").getcolors(100000)}
    for name in temp_files:
        os.remove(name)
    assert (120, 100, 90) in colors and (144, 120, 108) in colors


def test_raising_saturation_keeps_gray_gray():
    from printer.base import adjust_photo

    gray = Image.new("RGB", (2, 2), (128, 128, 128))
    assert adjust_photo(gray, saturation=50).getpixel((0, 0)) == (128, 128, 128)


@needs_real_dll
@pytest.mark.parametrize("params", [(50, 0, 0), (-50, 0, 0), (0, 50, 0), (0, -50, 0), (0, 0, 50), (0, 0, -50),
                                    (0, 0, 100), (30, 20, 40)])
def test_our_photo_adjustment_matches_the_real_dll(real_printer, tmp_path, params):
    """지금까지 쓰던 설정값이 사진에서 같은 색으로 나와야 한다."""
    from printer.base import adjust_photo

    for color in ((200, 120, 60), (60, 90, 160), (230, 180, 150), (120, 40, 40)):
        source = tmp_path / "flat.png"
        flat = Image.new("RGB", (638, 1011), color)
        flat.save(source)
        sdk = render(real_printer, str(source), params)
        expected = sdk.getpixel((sdk.width // 2, sdk.height // 2))
        ours = adjust_photo(flat, *params).getpixel((300, 500))
        assert max(abs(a - b) for a, b in zip(ours, expected)) <= 4, (color, params, ours, expected)
