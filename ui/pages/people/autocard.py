"""빈 카드에 목록을 넣으면 사진과 글자를 알아서 놓는다. 하얀 카드만 보이거나 하얀 카드가 인쇄되지 않게 한다."""

from __future__ import annotations

from typing import Iterable

from data.store import DataStore
from design.binding import ColumnSource
from design.model import Document, ImageItem, TextItem

from .pairing import AUTO_CARD, BACK, FRONT

_NAME_WORDS = ("이름", "성명", "name")
MAX_LINES = 3


def is_blank_card(editor) -> bool:
    """새로 채워도 잃을 것이 없는지: 저장한 적 없고, 비어 있거나 프로그램이 만든 뒤 고치지 않은 카드."""
    if editor.path is not None:
        return False
    if getattr(editor.document, AUTO_CARD, False) and not editor.is_modified:
        return True
    return all(not s.items and not s.background for s in editor.document.sides.values())


def place_columns(document: Document, columns: Iterable[tuple[str, bool]]) -> None:
    """columns: (열 이름, 사진인지). 앞면·뒷면 그림이면 카드 가득, 아니면 사진 하나와 이름, 다음 항목 몇 개."""
    columns = list(columns)
    if getattr(document, AUTO_CARD, False):              # 앞 목록에 맞춰 만든 것을 치운다
        document.dual_side = False
        for side in document.sides.values():
            side.items.clear()
    setattr(document, AUTO_CARD, True)
    photos = [name for name, is_photo in columns if is_photo]
    texts = [name for name, is_photo in columns if not is_photo]
    if FRONT in photos and BACK in photos:
        document.dual_side = True
        for key, name in (("front", FRONT), ("back", BACK)):
            width, height = document.side_size_mm(key)
            document.ensure_side(key).add_item(ImageItem(
                name=f"{name} 그림", x=0.0, y=0.0, w=width, h=height, fit="fill", source=ColumnSource(column=name)))
        return

    side = document.side("front")
    left, top, right, bottom = document.side_bounds("front", inside_bleed=True)
    width, height = right - left, bottom - top
    portrait = side.orientation == "portrait"

    def box(x: float, y: float, w: float, h: float) -> dict[str, float]:
        return {"x": round(left + x * width, 3), "y": round(top + y * height, 3),
                "w": round(w * width, 3), "h": round(h * height, 3)}

    if photos:
        place = (0.25, 0.07, 0.50, 0.42) if portrait else (0.05, 0.13, 0.30, 0.74)
        side.add_item(ImageItem(name=photos[0], source=ColumnSource(column=photos[0]), **box(*place)))
    title = next((n for n in texts if any(word in n.casefold() for word in _NAME_WORDS)), texts[0] if texts else None)
    lines = [title] + [n for n in texts if n != title][:MAX_LINES] if title else []
    x, w = (0.41, 0.54) if photos and not portrait else (0.06, 0.88)
    y = 0.55 if portrait else 0.15
    for index, name in enumerate(lines):
        h = (0.10 if portrait else 0.20) if index == 0 else (0.07 if portrait else 0.13)
        side.add_item(TextItem(
            name=name, source=ColumnSource(column=name), bold=index == 0, v_align="middle", auto_shrink=True,
            h_align="center" if portrait or not photos else "left", color="#000000" if index == 0 else "#444444",
            font_size_pt=max(5.0, round(h * height * 0.62 * 72 / 25.4 * 2) / 2), **box(x, y, w, h)))
        y += h + (0.02 if portrait else 0.04)


def fill_blank_card(editor, store: DataStore) -> bool:
    """카드가 비어 있을 때만 목록에 맞춰 채운다. 채웠으면 True."""
    columns = [(c.name, c.type == "photo") for c in store.columns()]
    if not columns or not is_blank_card(editor):
        return False
    document = editor.document
    place_columns(document, columns)
    editor.set_document(document, None, owns_workdir=bool(document.base_dir))
    return True
