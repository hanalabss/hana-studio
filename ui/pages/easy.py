"""쉬운 인쇄: 엑셀 열기, 카드 확인, 인쇄를 한 화면에서 한다. 처음 쓰는 사람과 어르신이 먼저 보는 화면이다."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QListWidget, QListWidgetItem, QStackedWidget, QVBoxLayout, QWidget,
)

from data.errors import DataError
from data.photos import set_photo_folder
from ui.shell import PAGE_DESIGN, PAGE_PRINT, BasePage
from ui.theme import SPACE
from ui.widgets import PrimaryButton, QuietButton, SecondaryButton, confirm, inform, label

from .people.importing import FILE_FILTER
from .people.pairing import IMAGE_FILTER
from .people.preview import CardView, render_card_image

PAGE_EASY = "easy"
STYLE = """
QPushButton#Big { font-size: 20px; font-weight: 700; min-height: 56px; padding: 0 28px; }
QListWidget { font-size: 18px; font-weight: 700; }
QListWidget::item { min-height: 46px; padding-left: 6px; }
QListWidget::indicator { width: 26px; height: 26px; }
QLabel#Steps { font-size: 24px; }
QLabel#Note { font-size: 16px; }
"""


class PictureView(CardView):
    clicked = Signal()

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()


class EasyPage(BasePage):
    def __init__(self, workspace, people, printing, parent: QWidget | None = None):
        super().__init__("쉬운 인쇄", parent)
        self.workspace, self.people, self.printing = workspace, people, printing
        self.printing_here = False                  # 이 화면에서 시작한 인쇄를 보는 중
        self._excel = ""
        self._folder = ""
        self._chosen_folder = ""                    # 사람이 직접 고른 폴더
        self._shown_store = None
        self._missing: dict[int, list[str]] = {}
        self.setStyleSheet(STYLE)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(SPACE["xl"], SPACE["xl"], SPACE["xl"], SPACE["xl"])
        outer.setSpacing(SPACE["lg"])

        top = QHBoxLayout()
        top.setSpacing(SPACE["lg"])
        self.open_button = PrimaryButton("엑셀 열기", "lg", icon="import")
        self.open_button.clicked.connect(lambda: self.open_excel())
        self.folder_button = SecondaryButton("그림 폴더 지정", "lg", icon="folder")
        self.folder_button.clicked.connect(lambda: self.choose_folder())
        self.open_note, self.folder_note = label("", "secondary"), label("", "secondary")
        for button, note in ((self.open_button, self.open_note), (self.folder_button, self.folder_note)):
            button.setObjectName("Big")
            note.setObjectName("Note")
            column = QVBoxLayout()
            column.addWidget(button)
            column.addWidget(note)
            top.addLayout(column)
        top.addStretch(1)
        self.more_button = QuietButton("자세히", accent=True)
        self.more_button.setToolTip("카드 꾸미기, 목록 고치기, 프린터 설정을 엽니다")
        self.more_button.clicked.connect(lambda: self.shell.navigate(PAGE_DESIGN))
        top.addWidget(self.more_button, 0, Qt.AlignTop)
        outer.addLayout(top)

        self.body = QStackedWidget()
        outer.addWidget(self.body, 1)
        self.steps = label("1.  엑셀 열기를 누르세요\n\n2.  카드를 눈으로 확인하세요\n\n3.  인쇄를 누르세요", "title")
        self.steps.setObjectName("Steps")
        self.steps.setAlignment(Qt.AlignCenter)
        self.body.addWidget(self.steps)

        work = QWidget()
        row = QHBoxLayout(work)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(SPACE["xl"])
        self.list = QListWidget()
        self.list.setAccessibleName("인쇄할 카드")
        self.list.currentRowChanged.connect(lambda _row: self._show_card())
        self.list.itemChanged.connect(lambda _item: self._sync_button())
        row.addWidget(self.list, 1)
        cards = QVBoxLayout()
        pictures = QHBoxLayout()                    # 앞면과 뒷면을 나란히
        pictures.setSpacing(SPACE["md"])
        cards.addLayout(pictures)
        self.views: dict[str, PictureView] = {}
        self.titles = {}
        for key, name in (("front", "앞면"), ("back", "뒷면")):
            title, view = label(name, "title"), PictureView()
            view.setAccessibleName(name)
            view.clicked.connect(lambda k=key: self.change_picture(k))
            self.titles[key], self.views[key] = title, view
            title.setAlignment(Qt.AlignHCenter)
            side = QVBoxLayout()
            side.addWidget(title)
            side.addWidget(view)
            side.addStretch(1)
            pictures.addLayout(side)
        self.card_note = label("그림이 틀렸으면 그림을 누르세요.", "secondary")
        self.card_note.setObjectName("Note")
        self.card_note.setAlignment(Qt.AlignHCenter)
        cards.addWidget(self.card_note)
        cards.addStretch(1)
        row.addLayout(cards)
        self.body.addWidget(work)

        self.print_button = PrimaryButton("인쇄", "lg", icon="print")
        self.print_button.setObjectName("Big")
        self.print_button.clicked.connect(lambda: self.start_print())
        outer.addWidget(self.print_button)

        workspace.store_changed.connect(self._on_records)
        workspace.records_changed.connect(self._on_records)
        workspace.columns_changed.connect(self._on_records)
        self.refresh()

    # ---- 파일 고르기(테스트에서 바꿔 끼운다) ----
    def ask_excel(self) -> str:
        return QFileDialog.getOpenFileName(self, "엑셀 열기", "", FILE_FILTER)[0]

    def ask_folder(self) -> str:
        return QFileDialog.getExistingDirectory(self, "그림이 들어 있는 폴더 고르기", self._folder)

    def ask_image(self) -> str:
        return QFileDialog.getOpenFileName(self, "바꿀 그림 고르기", self._folder, IMAGE_FILTER)[0]

    def tell(self, title: str, text: str) -> None:
        inform(self, title, text)

    def ask(self, title: str, text: str, yes: str = "그대로 인쇄") -> bool:
        return bool(confirm(self, title, text, confirm_text=yes, cancel_text="그만두기"))

    # ---- 1. 엑셀과 폴더 ----
    def open_excel(self, path: str | None = None) -> bool:
        path = path or self.ask_excel()
        return bool(path) and self._load(str(path))

    def choose_folder(self, folder: str | None = None) -> None:
        folder = folder or self.ask_folder()
        if not folder:
            return
        self._folder = self._chosen_folder = str(folder)
        store = self.workspace.store
        photos = [c.name for c in store.columns() if c.type == "photo"] if store is not None else []
        if photos:
            for name in photos:
                set_photo_folder(store, name, self._folder)
            self.workspace.notify_columns_changed()
            self.workspace.notify_records_changed()
        elif self._excel:
            self._load(self._excel)
        self.refresh()

    def _load(self, path: str) -> bool:
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.people.quick_import(path, self._chosen_folder or None)
        except (DataError, OSError) as exc:
            error = str(exc)
        else:
            error = ""
        finally:
            QApplication.restoreOverrideCursor()
        if error:
            self.tell("엑셀을 열지 못했습니다", error)
            return False
        self._excel = path
        self.refresh()
        return True

    # ---- 2. 카드 확인 ----
    def on_enter(self) -> None:
        self.printing_here = False
        self.refresh()

    def _on_records(self) -> None:
        if self.isVisible() and not self.workspace.store_opening:
            self.refresh()

    def _photo_columns(self, side: str) -> list[str]:
        document = self.workspace.editor.document
        if side not in document.active_side_keys():
            return []
        return [name for item in document.side(side).sorted_items() if item.kind == "image" and item.source is not None
                for name in item.source.columns()]

    def refresh(self) -> None:
        store = self.workspace.store
        same = store is self._shown_store           # 다른 목록이면 앞에서 뺀 카드를 이어받지 않는다
        self._shown_store = store
        unchecked = {item.data(Qt.UserRole) for item in self._items() if same and item.checkState() != Qt.Checked}
        current = self.current_id() if same else None
        self.list.blockSignals(True)
        self.list.clear()
        self._missing = {}
        columns = store.columns() if store is not None else []
        title = next((c.name for c in columns if c.type != "photo"), None)
        sides = [(name, self._photo_columns(key)) for key, name in (("front", "앞면"), ("back", "뒷면"))]
        for number, record in enumerate(store.rows() if store is not None else [], 1):
            values = self.workspace.binding_record(record) or {}
            missing = [name for name, names in sides if any(not values.get(column) for column in names)]
            text = f"{number}.  {record.get(title) or '카드'}" if title else f"{number}번 카드"
            if missing:
                self._missing[record["_id"]] = missing
                where = "·".join(missing) + " " if sides[1][1] else ""
                text += f"   ({where}그림 없음)"
            item = QListWidgetItem(text)
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked if record["_id"] in unchecked else Qt.Checked)
            item.setData(Qt.UserRole, record["_id"])
            self.list.addItem(item)
        ids = [item.data(Qt.UserRole) for item in self._items()]
        if ids:
            self.list.setCurrentRow(ids.index(current) if current in ids else 0)
        self.list.blockSignals(False)
        self.body.setCurrentIndex(1 if ids else 0)
        folder = next((c.options.get("folder") for c in columns if c.type == "photo" and c.options.get("folder")), "")
        self._folder = str(folder or self._chosen_folder)
        self.open_note.setText(Path(self._excel).name if self._excel and ids else "")
        self.folder_note.setText(os.path.basename(self._folder) if self._folder else "")
        self.folder_note.setToolTip(self._folder)
        self._show_card()
        self._sync_button()

    def _items(self) -> list[QListWidgetItem]:
        return [self.list.item(i) for i in range(self.list.count())]

    def current_id(self) -> int | None:
        item = self.list.currentItem()
        return item.data(Qt.UserRole) if item is not None else None

    def checked_ids(self) -> list[int]:
        return [item.data(Qt.UserRole) for item in self._items() if item.checkState() == Qt.Checked]

    def _show_card(self) -> None:
        record_id = self.current_id()
        if record_id is None:
            return
        document, store = self.workspace.editor.document, self.workspace.store
        record = self.workspace.binding_record(store.get(record_id))
        sides = document.active_side_keys()
        for key, view in self.views.items():
            view.setVisible(key in sides)
            self.titles[key].setVisible(key in sides and len(sides) > 1)
            if key in sides:
                view.setFixedWidth(370 if len(sides) > 1 else 520)
                view.set_image(render_card_image(document, key, record, store=store, record_id=record_id,
                                                 index=self.list.currentRow(), width_px=800))
                view.setCursor(Qt.PointingHandCursor if self._photo_columns(key) else Qt.ArrowCursor)
        self.card_note.setVisible(any(self._photo_columns(key) for key in sides))

    def change_picture(self, side: str) -> None:
        columns, record_id = self._photo_columns(side), self.current_id()
        path = self.ask_image() if columns and record_id is not None else ""
        if path:
            self.workspace.store.update(record_id, {columns[0]: path})
            self.workspace.notify_records_changed()

    # ---- 3. 인쇄 ----
    def _sync_button(self) -> None:
        count = len(self.checked_ids())
        self.print_button.setText(f"{count:,}장 인쇄" if count else "인쇄")
        self.print_button.setEnabled(count > 0)

    def start_print(self) -> bool:
        printing = self.printing
        if printing.services.printing.is_printing:
            self.printing_here = True
            self.shell.navigate(PAGE_PRINT)
            return False
        ids = self.checked_ids()
        ready = [i for i in ids if i not in self._missing]
        if not ready:
            self.tell("그림을 찾지 못했습니다", "'그림 폴더 지정'을 눌러 그림이 들어 있는 폴더를 골라 주세요.")
            return False
        if len(ready) < len(ids) and not self.ask(
                "그림이 없는 카드가 있습니다", f"그림이 없는 {len(ids) - len(ready):,}장은 빼고 {len(ready):,}장을 인쇄할까요?",
                f"{len(ready):,}장 인쇄"):
            return False
        printing.print_people(ready)
        printing.refresh_now()
        errors = [p.text for p in printing.problems() if p.tone == "error"]
        if errors:
            self.tell("아직 인쇄할 수 없습니다", "\n\n".join(errors))
            return False
        warnings = [p.text for p in printing.problems() if p.tone == "warn"]
        if warnings:
            if not self.ask("이대로 인쇄할까요?", "\n\n".join(warnings)):
                return False
            printing.acknowledge_warnings()
        if printing.start_printing() is None:
            self.tell("인쇄를 시작하지 못했습니다", printing.blocking_reason() or "프린터를 확인한 뒤 다시 눌러 주세요.")
            return False
        self.printing_here = True
        self.shell.navigate(PAGE_PRINT)
        return True
