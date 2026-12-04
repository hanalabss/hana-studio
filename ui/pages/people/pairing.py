"""앞뒤 그림 짝지어 인쇄: 카드마다 앞면 그림과 뒷면 그림을 눈으로 보며 넣는다.

카드 디자인과 목록은 프로그램이 만든다. 엑셀에 짝을 적어 두었으면 그대로 불러온다.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QMimeData, QPoint, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QDrag, QImage, QImageReader, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractButton, QApplication, QFileDialog, QHBoxLayout, QScrollArea, QVBoxLayout, QWidget,
)

from data.errors import DataError
from data.importers import ImportPreview, preview_file
from data.photos import PhotoLocator, set_photo_folder
from data.store import DataStore
from design import storage
from design.binding import ColumnSource
from design.model import Document, ImageItem
from ui.editor import IMAGE_EXTENSIONS
from ui.theme import SPACE
from ui.widgets import Banner, Dialog, IconButton, QuietButton, SecondaryButton, label, paint_icon, theme_color

from .inputs import Rethemed

FRONT, BACK = "앞면", "뒷면"
SIDES = (("front", FRONT), ("back", BACK))
PAIR_BUTTON_TEXT = "앞뒤 그림 짝지어 인쇄"
IMAGE_FILTER = "그림 파일 (" + " ".join(f"*{ext}" for ext in IMAGE_EXTENSIONS) + ")"
LIST_FILTER = "엑셀·CSV 목록 (*.xlsx *.xlsm *.xls *.csv *.txt)"
SLOT_SIZE = QSize(218, 138)
_MIME = "application/x-hana-pair-slot"


@dataclass
class Pair:
    """카드 한 장: 앞뒤 그림 파일과, 엑셀에서 온 나머지 값."""
    front: str = ""
    back: str = ""
    values: dict[str, str] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.front or self.back)


def natural_key(path: str) -> list:
    """2.png가 10.png보다 앞에 오게 한다."""
    return [(0, int(part), "") if part.isdigit() else (1, 0, part)
            for part in re.split(r"(\d+)", os.path.basename(path).casefold()) if part]


def pair_columns(names: list[str]) -> tuple[str, str] | None:
    """목록의 열 이름 가운데 앞면과 뒷면 그림을 적은 열."""
    def find(word: str) -> str | None:
        pattern = re.compile(rf"(?:{word})(?:그림|사진|이미지|파일|이름|명|image|photo|file|name)*")
        return next((n for n in names if pattern.fullmatch(re.sub(r"[\s_()-]", "", n.casefold()))), None)

    front, back = find("앞면|앞|front"), find("뒷면|뒤|back")
    return (front, back) if front and back else None


def read_pairs(preview: ImportPreview, folder: str | os.PathLike | None) -> tuple[list[Pair], list[str]]:
    """(짝들, 폴더에서 못 찾은 이름들). 앞뒤를 적은 열이 없으면 DataError."""
    names = [c.name for c in preview.columns]
    columns = pair_columns(names)
    if columns is None:
        raise DataError("앞면과 뒷면을 적은 열이 없습니다. 첫 줄에 '앞면', '뒷면'이라고 적어 주세요.")
    front, back = (names.index(name) for name in columns)
    locator = PhotoLocator(folder)
    pairs, missing = [], []
    for row in preview.rows:
        paths = []
        for index in (front, back):
            found = locator.find(row[index])
            if found is None and str(row[index]).strip():
                missing.append(str(row[index]).strip())
            paths.append(str(found) if found else "")
        pairs.append(Pair(*paths, {n: row[i] for i, n in enumerate(names) if i not in (front, back)}))
    return pairs, list(dict.fromkeys(missing))


def _is_wide(path: str) -> bool:
    reader = QImageReader(path)
    reader.setAutoTransform(True)
    size = reader.size()
    return not size.isValid() or size.width() >= size.height()


def pair_document(pairs: list[Pair]) -> Document:
    """앞면 열과 뒷면 열의 그림을 카드 가득 까는 카드. 방향은 면마다 더 많은 쪽을 따르고, 뒷면이 하나도 없으면 한 면이다."""
    first = next(p.front or p.back for p in pairs if p)
    document = storage.document_from_single_image(first, back_path=first, name="앞뒤 그림 카드")
    for key, column in SIDES:
        wide = [_is_wide(path) for path in (getattr(p, key) for p in pairs) if path]
        side = document.side(key)
        if wide:
            side.orientation = "landscape" if sum(wide) * 2 >= len(wide) else "portrait"
        side.items.clear()
        if not wide:
            document.dual_side = document.dual_side and key != "back"
            continue
        width, height = document.side_size_mm(key)
        side.add_item(ImageItem(name=f"{column} 그림", x=0.0, y=0.0, w=width, h=height, fit="fill",
                                source=ColumnSource(column=column)))
    return document


def is_pair_card(document: Document) -> bool:
    """비어 있거나 pair_document가 만든 그대로인 카드인지."""
    return all(not side.background and all(
        item.kind == "image" and item.source is not None and item.source.columns() <= {FRONT, BACK}
        for item in side.items) for side in document.sides.values())


def fill_store(store: DataStore, pairs: list[Pair]) -> None:
    """짝 하나를 목록 한 줄로 넣는다."""
    pairs = [p for p in pairs if p]
    extra = list(dict.fromkeys(name for p in pairs for name in p.values if name not in (FRONT, BACK)))
    with store.transaction():
        for name in extra or ["이름"]:
            store.add_column(name)
        folder = os.path.dirname(next(p.front or p.back for p in pairs))
        for _key, name in SIDES:
            store.add_column(name, "photo")
            set_photo_folder(store, name, folder)

        def short(path: str) -> str:
            return os.path.basename(path) if os.path.dirname(path) == folder else path

        store.insert_many(
            {**({n: pair.values.get(n, "") for n in extra} or {"이름": Path(pair.front or pair.back).stem}),
             FRONT: short(pair.front), BACK: short(pair.back)} for pair in pairs)


class PictureSlot(Rethemed, QAbstractButton):
    """그림 한 칸. 누르면 고르고, 파일을 끌어다 놓거나 다른 칸으로 끌면 서로 바뀐다."""

    filesDropped = Signal(list)
    swapRequested = Signal(object)

    def __init__(self, side: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.side = side
        self.path = ""
        self._image: QImage | None = None
        self._press: QPoint | None = None
        self._hot = False
        self.setFixedSize(SLOT_SIZE)
        self.setAcceptDrops(True)
        self.setCursor(Qt.PointingHandCursor)
        self.clear_button = IconButton("close", "이 그림 빼기", "sm", "secondary", self)
        self.follow_theme()
        self.set_path("")

    def set_path(self, path: str) -> None:
        self.path = path
        self._image = None
        self.wide = _is_wide(path) if path else None
        self.clear_button.setVisible(bool(path))
        name = dict(SIDES)[self.side]
        self.setAccessibleName(f"{name} 그림: {os.path.basename(path)}" if path else f"{name} 그림 넣기")
        self.setToolTip(path)
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place_clear_button()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._place_clear_button()

    def _place_clear_button(self) -> None:
        self.clear_button.ensurePolished()
        self.clear_button.adjustSize()
        self.clear_button.move(self.width() - self.clear_button.width() - 5, 5)

    def _thumbnail(self) -> QImage:
        if self._image is None:
            reader = QImageReader(self.path)
            reader.setAutoTransform(True)
            size = reader.size()
            if size.isValid():
                reader.setScaledSize(size.scaled(SLOT_SIZE * 2, Qt.KeepAspectRatio))
            self._image = reader.read()
        return self._image

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        rect = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        strong = self._hot or self.hasFocus() or self.underMouse()
        pen = QPen(theme_color("accent" if strong else "indicator_line"), 2 if strong else 1.5)
        if not self.path:
            pen.setStyle(Qt.DashLine)
        p.setBrush(theme_color("accent_soft" if self._hot else "surface_sunken"))
        p.setPen(pen)
        p.drawRoundedRect(rect, 10, 10)
        if not self.path:
            paint_icon(p, "plus", QRectF(rect.center().x() - 14, 36, 28, 28), "accent")
            p.setPen(theme_color("text"))
            p.drawText(QRectF(0, 72, self.width(), 24), Qt.AlignCenter, f"{dict(SIDES)[self.side]} 그림 넣기")
            return
        area = rect.adjusted(6, 6, -6, -26)
        image = self._thumbnail()
        if image.isNull():
            p.setPen(theme_color("danger_text"))
            p.drawText(area, Qt.AlignCenter, "열 수 없는 그림")
        else:
            size = image.size().scaled(area.size().toSize(), Qt.KeepAspectRatio)
            target = QRect(QPoint(0, 0), size)
            target.moveCenter(area.center().toPoint())
            clip = QPainterPath()
            clip.addRoundedRect(QRectF(target), 5, 5)
            p.save()
            p.setClipPath(clip)
            p.drawImage(target, image)
            p.restore()
        p.setPen(theme_color("text_secondary"))
        name = self.fontMetrics().elidedText(os.path.basename(self.path), Qt.ElideMiddle, self.width() - 20)
        p.drawText(QRectF(8, self.height() - 26, self.width() - 16, 22), Qt.AlignCenter, name)

    # ---- 끌기 ----
    def mousePressEvent(self, event) -> None:
        self._press = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        moved = self._press is not None and (event.position().toPoint() - self._press).manhattanLength()
        if not self.path or not moved or moved < QApplication.startDragDistance():
            super().mouseMoveEvent(event)
            return
        self._press = None
        self.setDown(False)
        data = QMimeData()
        data.setData(_MIME, b"1")
        drag = QDrag(self)
        drag.setMimeData(data)
        drag.setPixmap(self.grab().scaledToWidth(130, Qt.SmoothTransformation))
        drag.exec(Qt.MoveAction)

    def _set_hot(self, hot: bool) -> None:
        self._hot = hot
        self.update()

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasFormat(_MIME) or dropped_images(event.mimeData()):
            self._set_hot(True)
            event.acceptProposedAction()

    def dragLeaveEvent(self, event) -> None:
        self._set_hot(False)

    def dropEvent(self, event) -> None:
        self._set_hot(False)
        event.acceptProposedAction()
        if event.mimeData().hasFormat(_MIME):
            if isinstance(event.source(), PictureSlot) and event.source() is not self:
                self.swapRequested.emit(event.source())
        else:
            self.filesDropped.emit(dropped_images(event.mimeData()))


def dropped_images(mime: QMimeData) -> list[str]:
    paths = [url.toLocalFile() for url in mime.urls() if url.isLocalFile()]
    return [path for path in paths if path.lower().endswith(IMAGE_EXTENSIONS)]


class PairRow(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.values: dict[str, str] = {}
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(SPACE["md"])
        self.number = label("", "strong")
        self.number.setFixedWidth(64)
        row.addWidget(self.number)
        self.front, self.back = PictureSlot("front"), PictureSlot("back")
        row.addWidget(self.front)
        row.addWidget(self.back)
        row.addStretch(1)

    def pair(self) -> Pair:
        return Pair(self.front.path, self.back.path, dict(self.values))


class PairDialog(Dialog):
    """exec()가 Accepted면 pairs()에 카드들이 있다."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(PAIR_BUTTON_TEXT,
                         "한 줄이 카드 한 장입니다. 칸을 눌러 그림을 넣으세요. 여러 장을 고르면 아래로 차례대로 들어갑니다.",
                         parent, width=600)
        self.setModal(True)
        self.resize(620, 700)
        self.rows: list[PairRow] = []
        self.banner = Banner("warn", "")
        self.banner.setVisible(False)
        self.body.addWidget(self.banner)

        tools = QHBoxLayout()
        tools.setSpacing(SPACE["sm"])
        self.list_button = SecondaryButton("엑셀에 적은 짝 불러오기", icon="import")
        self.list_button.setToolTip("첫 줄에 '앞면', '뒷면'이라고 적고, 그 아래에 그림 파일 이름을 적은 파일")
        self.list_button.clicked.connect(lambda: self.load_list())
        tools.addWidget(self.list_button)
        self.same_back_button = QuietButton("빈 뒷면에 같은 그림 넣기", icon="image", accent=True)
        self.same_back_button.clicked.connect(lambda: self.fill_backs())
        tools.addWidget(self.same_back_button)
        tools.addStretch(1)
        self.body.addLayout(tools)

        host = QWidget()
        self.column = QVBoxLayout(host)
        self.column.setContentsMargins(0, 0, SPACE["sm"], 0)
        self.column.setSpacing(SPACE["md"])
        self.column.addStretch(1)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(host)
        self.body.addWidget(self.scroll, 1)

        self.status = label("", "secondary", wrap=True)
        self.body.addWidget(self.status)
        self.add_button("취소", "secondary", "reject")
        self.print_button = self.add_button("인쇄 준비", "primary", "accept", default=True)
        self._sync()

    # ---- 파일 고르기(테스트에서 바꿔 끼운다) ----
    def ask_images(self, title: str) -> list[str]:
        return QFileDialog.getOpenFileNames(self, title, "", IMAGE_FILTER)[0]

    def ask_list(self) -> str:
        return QFileDialog.getOpenFileName(self, "짝을 적은 파일 고르기", "", LIST_FILTER)[0]

    def ask_folder(self) -> str:
        return QFileDialog.getExistingDirectory(self, "그림이 들어 있는 폴더 고르기")

    # ---- 줄 ----
    def pairs(self) -> list[Pair]:
        return [pair for pair in (row.pair() for row in self.rows) if pair]

    def _add_row(self) -> PairRow:
        row = PairRow()
        for slot in (row.front, row.back):
            slot.clicked.connect(lambda _checked=False, s=slot: self._choose(s))
            slot.filesDropped.connect(lambda paths, s=slot: self.put(s, paths))
            slot.swapRequested.connect(lambda source, s=slot: self.swap(source, s))
            slot.clear_button.clicked.connect(lambda _checked=False, s=slot: self._clear(s))
        self.rows.append(row)
        row.number.setText(f"{len(self.rows)}번")
        self.column.insertWidget(self.column.count() - 1, row)
        return row

    def _choose(self, slot: PictureSlot) -> None:
        self.put(slot, self.ask_images(f"{dict(SIDES)[slot.side]} 그림 고르기 (여러 장을 골라도 됩니다)"))

    def _clear(self, slot: PictureSlot) -> None:
        slot.set_path("")
        self._sync()

    def put(self, slot: PictureSlot, paths: list[str]) -> None:
        """첫 그림은 이 칸에, 나머지는 같은 면의 아래쪽 빈칸에 차례로 넣는다."""
        if not paths:
            return
        paths = sorted(paths, key=natural_key)
        slot.set_path(paths[0])
        index = next(i for i, row in enumerate(self.rows) if getattr(row, slot.side) is slot) + 1
        for path in paths[1:]:
            while index < len(self.rows) and getattr(self.rows[index], slot.side).path:
                index += 1
            row = self.rows[index] if index < len(self.rows) else self._add_row()
            getattr(row, slot.side).set_path(path)
            index += 1
        self._sync()

    def swap(self, source: PictureSlot, target: PictureSlot) -> None:
        first, second = source.path, target.path
        source.set_path(second)
        target.set_path(first)
        self._sync()

    def fill_backs(self) -> None:
        paths = self.ask_images("뒷면에 똑같이 넣을 그림 고르기")
        if not paths:
            return
        for row in self.rows:
            if row.front.path and not row.back.path:
                row.back.set_path(paths[0])
        self._sync()

    # ---- 엑셀 ----
    def load_list(self, path: str | None = None) -> None:
        path = path or self.ask_list()
        if not path:
            return
        try:
            self.load_preview(preview_file(path))
        except (DataError, OSError) as exc:
            self._warn(str(exc))

    def load_preview(self, preview: ImportPreview) -> None:
        """엑셀의 짝으로 줄을 다시 채운다. 그림은 엑셀 옆에서 먼저 찾고, 없으면 폴더를 묻는다."""
        pairs, missing = read_pairs(preview, Path(preview.path).parent)
        if missing:
            folder = self.ask_folder()
            if folder:
                again = read_pairs(preview, folder)
                if len(again[1]) <= len(missing):
                    pairs, missing = again
        for row in self.rows:
            row.hide()
            row.deleteLater()
        self.rows = []
        for pair in pairs:
            row = self._add_row()
            row.values = pair.values
            row.front.set_path(pair.front)
            row.back.set_path(pair.back)
        self._sync()
        if missing:
            more = f" 외 {len(missing) - 5}개" if len(missing) > 5 else ""
            self._warn(f"못 찾은 그림이 있습니다: {', '.join(missing[:5])}{more}. 빈칸을 눌러 직접 넣어도 됩니다.")

    def _warn(self, text: str) -> None:
        self.banner.set_text(text)
        self.banner.setVisible(True)

    # ---- 상태 ----
    def _sync(self) -> None:
        self.banner.setVisible(False)
        while len(self.rows) < 2 or self.rows[-1].pair():       # 다음 카드를 넣을 빈 줄을 늘 하나 둔다
            self._add_row()
        pairs = self.pairs()
        one_sided = not any(p.back for p in pairs)
        self.print_button.setText(f"{len(pairs)}장 인쇄 준비" if pairs else "인쇄 준비")
        self.same_back_button.setEnabled(any(p.front and not p.back for p in pairs))
        todo, notes = [], []
        for key, name in SIDES:
            slots = [getattr(row, key) for row in self.rows]
            empty = [str(i) for i, row in enumerate(self.rows, 1) if row.pair() and not getattr(row, key).path]
            if empty and not (key == "back" and one_sided):
                more = " 등" if len(empty) > 5 else ""
                todo.append(f"{', '.join(empty[:5])}번{more} 카드의 {name} 그림을 넣어 주세요.")
            if len({slot.wide for slot in slots if slot.path}) > 1:
                notes.append(f"{name}에 가로 그림과 세로 그림이 섞여 있어 일부가 잘립니다.")
        if pairs and not todo:
            notes.insert(0, "뒷면 그림이 없어 앞면만 인쇄합니다." if one_sided else "모든 카드의 앞뒤가 채워졌습니다.")
        self.status.setText(" ".join(todo + notes))
        self.print_button.setEnabled(bool(pairs) and not todo)
