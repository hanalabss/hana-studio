"""목록을 카드 그림으로 보는 화면: 왼쪽에서 인쇄할 카드를 고르고 오른쪽에서 앞면과 뒷면을 확인한다."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from ui.theme import SPACE
from ui.widgets import PrimaryButton, QuietButton, SecondaryButton, label

from .preview import CardView, render_card_image

SIDES = (("front", "앞면"), ("back", "뒷면"))
STYLE = """
QListWidget { font-size: 16px; font-weight: 600; }
QListWidget::item { min-height: 38px; }
QListWidget::indicator { width: 22px; height: 22px; }
"""


class PictureView(CardView):
    clicked = Signal()

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()


class CardsView(QWidget):
    openRequested = Signal()
    folderRequested = Signal()
    tableRequested = Signal()
    pictureRequested = Signal(int, str)         # 줄 번호(_id), 그림 열

    def __init__(self, workspace, model, parent: QWidget | None = None):
        super().__init__(parent)
        self.workspace, self.model = workspace, model
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 16)
        outer.setSpacing(SPACE["md"])

        head = QHBoxLayout()
        head.setSpacing(SPACE["md"])
        self.open_button = PrimaryButton("엑셀 열기", "lg", icon="import")
        self.open_button.clicked.connect(self.openRequested)
        self.folder_button = SecondaryButton("그림 폴더 지정", "lg", icon="folder")
        self.folder_button.clicked.connect(self.folderRequested)
        self.table_button = QuietButton("표로 보기", accent=True)
        self.table_button.setToolTip("글자를 고치거나, 줄을 더하거나, 조건으로 찾을 때 씁니다")
        self.table_button.clicked.connect(self.tableRequested)
        head.addWidget(self.open_button)
        head.addWidget(self.folder_button)
        head.addStretch(1)
        head.addWidget(self.table_button)
        outer.addLayout(head)

        row = QHBoxLayout()
        row.setSpacing(SPACE["xl"])
        outer.addLayout(row, 1)
        left = QVBoxLayout()
        self.all_check = QCheckBox("모두 고르기")
        self.all_check.clicked.connect(lambda on: model.replace_checked(self.ids() if on else []))
        left.addWidget(self.all_check, 0, Qt.AlignLeft)
        self.list = QListWidget()
        self.list.setStyleSheet(STYLE)
        self.list.setAccessibleName("인쇄할 카드")
        self.list.currentRowChanged.connect(self._on_row)
        self.list.itemChanged.connect(
            lambda item: model.set_checked([item.data(Qt.UserRole)], item.checkState() == Qt.Checked))
        left.addWidget(self.list, 1)
        row.addLayout(left, 1)

        right = QVBoxLayout()
        pictures = QHBoxLayout()
        pictures.setSpacing(SPACE["md"])
        right.addLayout(pictures)
        self.views: dict[str, PictureView] = {}
        self.titles = {}
        for key, name in SIDES:
            title, view = label(name, "title"), PictureView()
            title.setAlignment(Qt.AlignHCenter)
            view.setAccessibleName(name)
            view.clicked.connect(lambda k=key: self._on_picture(k))
            self.titles[key], self.views[key] = title, view
            side = QVBoxLayout()
            side.addWidget(title)
            side.addWidget(view)
            side.addStretch(1)
            pictures.addLayout(side)
        self.hint = label("그림이 틀렸으면 그림을 누르세요.", "secondary")
        self.hint.setAlignment(Qt.AlignHCenter)
        right.addWidget(self.hint)
        right.addStretch(1)
        row.addLayout(right)
        model.checkedChanged.connect(self.sync_checked)

    def ids(self) -> list[int]:
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())]

    def current_id(self) -> int | None:
        item = self.list.currentItem()
        return item.data(Qt.UserRole) if item is not None else None

    def photo_columns(self, side: str) -> list[str]:
        document = self.workspace.editor.document
        if side not in document.active_side_keys():
            return []
        return [name for item in document.side(side).sorted_items()
                if item.kind == "image" and item.source is not None for name in item.source.columns()]

    def refresh(self) -> None:
        store = self.workspace.store
        current = self.workspace.current_record_id
        self.list.blockSignals(True)
        self.list.clear()
        title = next((c.name for c in store.columns() if c.type != "photo"), None) if store is not None else None
        sides = [(name, self.photo_columns(key)) for key, name in SIDES]
        uses_photos = any(names for _name, names in sides)
        for number, record in enumerate(store.rows() if store is not None else [], 1):
            text = f"{number}.  {(record.get(title) if title else '') or '카드'}"
            values = (self.workspace.binding_record(record) or {}) if uses_photos else {}
            missing = [name for name, names in sides if any(not values.get(column) for column in names)]
            if missing:
                where = "·".join(missing) + " " if sides[1][1] else ""
                text += f"   ({where}그림 없음)"
            item = QListWidgetItem(text)
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
            item.setData(Qt.UserRole, record["_id"])
            item.setCheckState(Qt.Unchecked)
            self.list.addItem(item)
        ids = self.ids()
        if ids:
            self.list.setCurrentRow(ids.index(current) if current in ids else 0)
        self.list.blockSignals(False)
        self.sync_checked()
        self._show_card()

    def sync_checked(self) -> None:
        checked = self.model.checked_ids()
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            item = self.list.item(i)
            item.setCheckState(Qt.Checked if item.data(Qt.UserRole) in checked else Qt.Unchecked)
        self.list.blockSignals(False)
        self.all_check.setChecked(bool(self.list.count()) and len(checked) >= self.list.count())

    def _on_row(self, _row: int) -> None:
        if self.current_id() is not None:
            self.workspace.set_current_record(self.current_id())
        self._show_card()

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
                view.setFixedWidth(340 if len(sides) > 1 else 480)
                view.set_image(render_card_image(document, key, record, store=store, record_id=record_id,
                                                 index=self.list.currentRow(), width_px=800))
                view.setCursor(Qt.PointingHandCursor if self.photo_columns(key) else Qt.ArrowCursor)
        self.hint.setVisible(any(self.photo_columns(key) for key in sides))

    def _on_picture(self, side: str) -> None:
        columns = self.photo_columns(side)
        if columns and self.current_id() is not None:
            self.pictureRequested.emit(self.current_id(), columns[0])
