"""빈 문서일 때 보이는 시작 화면: 카드 크기·방향·면을 고르고 시작할 모양을 누른다."""

from __future__ import annotations

import os
import tempfile

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from design import presets, renderer, storage
from ui.theme import SPACE, ThemeManager
from ui.widgets import SecondaryButton, SegmentedControl, label, theme_color

from .common import ClickFrame, fit_segments, group

SIZE_OPTIONS = (
    ("cr80", "표준 카드 (CR80)", "신용카드와 같은 크기입니다. 85.6 × 54 mm"),
    ("cut_54x86", "54 × 86 mm", "가장자리에 흰 여백을 조금 두고 인쇄할 때 씁니다."),
    ("cut_54x86_bleed", "54 × 86 mm + 재단 여백",
     "가장자리까지 색을 채울 때 씁니다. 사방 2 mm는 잘려 나가므로 58 × 90 mm로 꾸밉니다."),
)

SAMPLE_RECORD = {
    "이름": "김하늘", "부서": "경영지원팀", "직급": "사원", "사번": "HN260417",
    "학과": "시각디자인과", "학번": "20261234", "회원번호": "M000128", "방문처": "3층 회의실",
}

_THUMB_W, _THUMB_H = 184, 124


def pil_to_qimage(image) -> QImage:
    rgb = image.convert("RGB")
    data = rgb.tobytes("raw", "RGB")
    return QImage(data, rgb.width, rgb.height, rgb.width * 3, QImage.Format.Format_RGB888).copy()


def card_pixmap(document, side_key: str, record, box_w: int, box_h: int, *, context=None,
                dpr: float = 1.0, margin: int = 6) -> QPixmap:
    """한 면을 그려 box 안에 맞춘 둥근 모서리 카드 그림."""
    width_mm, height_mm = document.side_size_mm(side_key)
    scale = min((box_w - 2 * margin) / width_mm, (box_h - 2 * margin) / height_mm)
    dpi = max(40.0, scale * 25.4 * dpr * 1.5)
    rendered = renderer.render_side(document, side_key, record, dpi=dpi, context=context, design_mode=True)
    image = pil_to_qimage(rendered.color)
    pixmap = QPixmap(round(box_w * dpr), round(box_h * dpr))
    pixmap.setDevicePixelRatio(dpr)
    pixmap.fill(Qt.transparent)
    card_w, card_h = width_mm * scale, height_mm * scale
    rect = QRectF((box_w - card_w) / 2, (box_h - card_h) / 2, card_w, card_h)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
    path = QPainterPath()
    radius = 3.0 * scale
    path.addRoundedRect(rect, radius, radius)
    painter.save()
    painter.setClipPath(path)
    painter.drawImage(rect, image)
    painter.restore()
    painter.setPen(QPen(theme_color("control_line"), 1))
    painter.setBrush(Qt.NoBrush)
    painter.drawPath(path)
    painter.end()
    return pixmap


class TemplateCard(ClickFrame):
    def __init__(self, key: str, title: str, description: str, parent: QWidget | None = None) -> None:
        super().__init__("TemplateCard", parent)
        self.key = key
        self.setAccessibleName(f"{title}로 시작")
        self.setToolTip(f"{title}로 시작합니다")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 14)
        layout.setSpacing(4)
        self.thumb = QLabel()
        self.thumb.setFixedHeight(_THUMB_H)
        self.thumb.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.thumb)
        layout.addSpacing(6)
        layout.addWidget(label(title, "strong"))
        text = label(description, "caption", wrap=True)
        text.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        text.setMinimumHeight(34)
        layout.addWidget(text)
        layout.addStretch(1)
        self.setMinimumWidth(168)


RECENT_SHOWN = 5


def recent_pixmap(path: str, box_w: int, box_h: int, dpr: float = 1.0) -> QPixmap | None:
    """저장된 디자인의 앞면 그림. 열 수 없는 파일이면 None."""
    try:
        with tempfile.TemporaryDirectory(prefix="hana_recent_") as workdir:
            document = storage.load(path, workdir)
            return card_pixmap(document, "front", None, box_w, box_h, dpr=dpr)
    except Exception:
        return None


class StartPanel(QWidget):
    """startRequested(template_key), openRequested(), imageRequested(), openPathRequested(path)를 보낸다."""

    openPathRequested = Signal(str)
    startRequested = Signal(str)
    openRequested = Signal()
    imageRequested = Signal()
    pairRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StartPanel")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        outer.addWidget(scroll)
        body = QWidget()
        body.setObjectName("StartBody")
        scroll.setWidget(body)
        center = QHBoxLayout(body)
        center.setContentsMargins(SPACE["xxl"], SPACE["xl"], SPACE["xxl"], SPACE["xl"])
        column_host = QWidget()
        column_host.setMaximumWidth(1180)
        center.addWidget(column_host, 1)
        column = QVBoxLayout(column_host)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)

        column.addWidget(label("어떤 카드를 만들까요?", "heading"))
        column.addSpacing(SPACE["xs"])
        column.addWidget(label(
            "크기를 고르고 시작할 모양을 누르면 바로 꾸밀 수 있습니다. 크기와 방향은 나중에도 바꿀 수 있습니다.",
            "secondary", wrap=True))
        column.addSpacing(SPACE["lg"])

        options = QFrame()
        options.setObjectName("StartOptions")
        row = QHBoxLayout(options)
        row.setContentsMargins(SPACE["lg"], SPACE["md"], SPACE["lg"], SPACE["md"])
        row.setSpacing(SPACE["xl"])
        self.size_control = SegmentedControl([(key, text) for key, text, _ in SIZE_OPTIONS], current="cr80")
        self.size_control.set_tips({key: hint for key, _, hint in SIZE_OPTIONS})
        row.addWidget(group("카드 크기", self.size_control), 0, Qt.AlignTop)
        self.orientation_control = SegmentedControl([("landscape", "가로"), ("portrait", "세로")])
        row.addWidget(group("방향", self.orientation_control), 0, Qt.AlignTop)
        self.sides_control = SegmentedControl([("single", "한 면"), ("dual", "양면")])
        row.addWidget(group("인쇄 면", self.sides_control), 0, Qt.AlignTop)
        row.addStretch(1)
        column.addWidget(options)
        column.addSpacing(SPACE["xl"])

        # 최근에 작업한 디자인(있을 때만 보인다). 새로 만드는 것보다 하던 것을 다시 여는 일이 더 잦다.
        self.recent_box = QWidget()
        recent_column = QVBoxLayout(self.recent_box)
        recent_column.setContentsMargins(0, 0, 0, 0)
        recent_column.setSpacing(0)
        recent_column.addWidget(label("최근에 작업한 디자인", "title"))
        recent_column.addSpacing(SPACE["sm"] + 2)
        self.recent_grid = QGridLayout()
        self.recent_grid.setContentsMargins(0, 0, 0, 0)
        self.recent_grid.setSpacing(SPACE["md"])
        recent_column.addLayout(self.recent_grid)
        recent_column.addSpacing(SPACE["xl"])
        column.addWidget(self.recent_box)
        self.recent_box.setVisible(False)
        self.recent_cards: list[TemplateCard] = []
        self._recent_entries: list = []
        self._recent_thumbs: dict[tuple[str, float], QPixmap] = {}

        self.templates_title = label("시작할 모양", "title")
        column.addWidget(self.templates_title)
        column.addSpacing(SPACE["sm"] + 2)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(SPACE["md"])
        self.cards: dict[str, TemplateCard] = {}
        for index, template in enumerate(presets.TEMPLATES):
            card = TemplateCard(template.key, template.label, template.description)
            card.clicked.connect(lambda key=template.key: self.choose(key))
            self.cards[template.key] = card
            grid.addWidget(card, 0, index)
            grid.setColumnStretch(index, 1)
        column.addLayout(grid)
        column.addSpacing(SPACE["xl"])

        existing = QHBoxLayout()
        existing.setSpacing(SPACE["sm"])
        existing.addWidget(label("이미 만든 것이 있다면", "secondary"))
        existing.addSpacing(SPACE["xs"])
        self.open_button = SecondaryButton("저장한 디자인 열기", icon="folder")
        self.open_button.clicked.connect(self.openRequested)
        existing.addWidget(self.open_button)
        self.image_button = SecondaryButton("완성된 그림 한 장으로 시작", icon="image")
        self.image_button.setToolTip("다른 프로그램에서 만든 카드 그림을 그대로 인쇄할 때 씁니다")
        self.image_button.clicked.connect(self.imageRequested)
        existing.addWidget(self.image_button)
        self.pair_button = SecondaryButton("앞뒤 그림 짝지어 인쇄", icon="image")
        self.pair_button.setToolTip("카드마다 앞면 그림과 뒷면 그림을 골라 양면으로 인쇄합니다")
        self.pair_button.clicked.connect(self.pairRequested)
        existing.addWidget(self.pair_button)
        existing.addStretch(1)
        column.addLayout(existing)
        column.addStretch(1)

        for control in (self.size_control, self.orientation_control, self.sides_control):
            fit_segments(control)
        self.size_control.currentChanged.connect(self._on_options_changed)
        self.orientation_control.currentChanged.connect(self._on_options_changed)
        ThemeManager.instance().themeChanged.connect(self.refresh_thumbnails)
        ThemeManager.instance().themeChanged.connect(self._on_theme_for_recents)
        self._thumbs_stale = True
        self._sync_hint()

    # ---- 최근에 작업한 디자인 ----
    def set_recents(self, entries) -> None:
        """entries: path, name, opened_at이 있는 것들(최근 것부터). 없는 파일은 빼고 넘겨야 한다."""
        self._recent_entries = list(entries)[:RECENT_SHOWN]
        while self.recent_grid.count():
            child = self.recent_grid.takeAt(0)
            if child.widget() is not None:
                child.widget().hide()
                child.widget().deleteLater()
        self.recent_cards = []
        for index, entry in enumerate(self._recent_entries):
            name = entry.name or os.path.splitext(os.path.basename(entry.path))[0]
            when = (entry.opened_at or "")[:10]
            card = TemplateCard(entry.path, name, f"{when}에 작업" if when else "저장한 디자인")
            card.setAccessibleName(f"{name} 다시 열기")
            card.setToolTip(entry.path)
            card.clicked.connect(lambda path=entry.path: self.openPathRequested.emit(path))
            self.recent_cards.append(card)
            self.recent_grid.addWidget(card, 0, index)
        for index in range(RECENT_SHOWN):
            self.recent_grid.setColumnStretch(index, 1)
        self.recent_box.setVisible(bool(self._recent_entries))
        self.templates_title.setText("새로 만들기" if self._recent_entries else "시작할 모양")
        if self.isVisible():
            self._refresh_recent_thumbnails()

    def _refresh_recent_thumbnails(self) -> None:
        dpr = self.devicePixelRatioF()
        for card, entry in zip(self.recent_cards, self._recent_entries):
            try:
                key = (entry.path, os.path.getmtime(entry.path))
            except OSError:
                continue
            if key not in self._recent_thumbs:
                pixmap = recent_pixmap(entry.path, _THUMB_W, _THUMB_H, dpr)
                if pixmap is None:
                    continue
                self._recent_thumbs[key] = pixmap
            card.thumb.setPixmap(self._recent_thumbs[key])

    def _on_theme_for_recents(self, *_args) -> None:
        self._recent_thumbs.clear()
        if self.isVisible():
            self._refresh_recent_thumbnails()

    # ---- 고른 값 ----
    def preset_key(self) -> str:
        return self.size_control.current()

    def orientation(self) -> str:
        return self.orientation_control.current()

    def dual_side(self) -> bool:
        return self.sides_control.current() == "dual"

    def choose(self, template_key: str) -> None:
        self.startRequested.emit(template_key)

    # ---- 그림 ----
    def _sync_hint(self) -> None:
        """설명은 칸의 툴팁에 있다. 고른 크기의 설명은 칸 묶음 툴팁으로도 보인다."""
        self.size_control.setToolTip(next(hint for key, _, hint in SIZE_OPTIONS if key == self.preset_key()))

    def _on_options_changed(self, *_args) -> None:
        self._sync_hint()
        self._thumbs_stale = True
        if self.isVisible():
            self.refresh_thumbnails()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._thumbs_stale:
            self.refresh_thumbnails()
        self._refresh_recent_thumbnails()

    def refresh_thumbnails(self, *_args) -> None:
        preset = presets.get_preset(self.preset_key())
        dpr = self.devicePixelRatioF()
        for key, card in self.cards.items():
            document = presets.build_template(key, preset, self.orientation())
            card.thumb.setPixmap(card_pixmap(document, "front", SAMPLE_RECORD, _THUMB_W, _THUMB_H, dpr=dpr))
        self._thumbs_stale = False
