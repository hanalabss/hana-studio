"""라이선스 관리 창. 어드민·마스터 키로 들어왔을 때만 열린다.

등급: 마스터(모든 키) > 어드민(마스터를 뺀 나머지 키) > 일반(프로그램 사용만).
화면의 단추는 편의일 뿐이고, 권한은 서버(license_admin 함수)가 요청마다 다시 확인한다.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time
from typing import Callable, Optional

from PySide6.QtCore import QDate, Qt, QThread, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QDialog, QHBoxLayout, QHeaderView, QLineEdit, QMenu,
    QTableWidget, QTableWidgetItem, QWidget,
)

from ui.widgets import (
    ComboBox, DangerButton, DateField, Dialog, FormRow, PrimaryButton, QuietButton, SearchField, SecondaryButton,
    confirm, inform, label,
)

from .admin import generate_license_key
from .config import SUPABASE_KEY, SUPABASE_URL

ROLE_NAMES = {'master': '마스터', 'admin': '어드민', 'user': '일반'}
ROLE_HELP = {
    'user': '프로그램만 쓸 수 있습니다. 처음 인증한 PC 한 대에 묶입니다.',
    'admin': '마스터를 뺀 나머지 키를 등록·수정·삭제할 수 있습니다.',
    'master': '어드민과 다른 마스터까지 모든 키를 다룰 수 있습니다.',
}
STATUS_NAMES = {'active': '사용', 'unused': '사용 전', 'revoked': '정지'}
ACTION_NAMES = {'create': '등록', 'status': '상태 변경', 'role': '등급 변경', 'edit': '수정', 'release': 'PC 풀기', 'delete': '삭제'}
KEY_PREFIX = {'user': 'HANA', 'admin': 'ADMIN', 'master': 'ADMIN'}      # 등급은 서버 값으로 정한다. 머리글은 알아보기 위한 것

ADMIN_ERRORS = {
    'NOT_ADMIN': '어드민이나 마스터 키로 인증한 PC에서만 할 수 있습니다.',
    'NOT_ALLOWED': '마스터만 할 수 있는 일입니다.',
    'DUPLICATE': '같은 키가 이미 있습니다. 다시 만들어 주세요.',
    'BAD_KEY': '키 형식이 올바르지 않습니다.',
    'BAD_STATUS': '바꿀 수 없는 상태입니다.',
    'BAD_ROLE': '바꿀 수 없는 등급입니다.',
    'BAD_DATE': '유효 기간의 날짜가 올바르지 않습니다.',
    'SELF': '지금 쓰고 있는 키는 바꿀 수 없습니다. 다른 어드민이나 마스터에게 부탁해 주세요.',
    'SELF_REVOKE': '지금 쓰고 있는 키는 정지할 수 없습니다.',
    'NOT_REVOKED': '정지한 키만 삭제할 수 있습니다. 먼저 정지해 주세요.',
    'NOT_FOUND': '그 키를 찾지 못했습니다. 목록을 새로 고쳐 주세요.',
}
SERVER_NOT_READY = '서버에 새 라이선스 관리 기능이 아직 적용되지 않았습니다. 개발 담당자에게 알려 주세요.'


def admin_call(action: str, args: Optional[dict] = None) -> dict:
    """서버의 관리 함수를 부른다. 이 PC에 저장된 키와 PC 값을 함께 보내고, 권한은 서버가 확인한다."""
    from supabase import create_client

    from .device import get_device_hash
    from .dialog import load_license_key

    admin_key = load_license_key()
    if not admin_key:
        raise RuntimeError(ADMIN_ERRORS['NOT_ADMIN'])
    try:
        data = create_client(SUPABASE_URL, SUPABASE_KEY).rpc('license_admin', {
            'p_admin_key': admin_key, 'p_device_hash': get_device_hash(), 'p_action': action, 'p_args': args or {},
        }).execute().data or {}
    except Exception as exc:
        if getattr(exc, 'code', None) == 'PGRST202':       # 서버에 그 함수가 없다
            raise RuntimeError(SERVER_NOT_READY) from exc
        print(f"[LICENSE] 관리 요청 실패: {type(exc).__name__}")
        raise RuntimeError('서버에 연결하지 못했습니다. 인터넷 연결을 확인해 주세요.') from exc
    if not data.get('success'):
        raise RuntimeError(ADMIN_ERRORS.get(data.get('code'), '서버가 요청을 처리하지 못했습니다.'))
    return data


@dataclass
class LicenseInfo:
    license_key: str
    status: str = 'active'
    role: str = 'user'
    device_hash: Optional[str] = None
    bind_device: bool = True
    expires_at: Optional[str] = None
    memo: str = ''
    customer: str = ''
    mine: bool = False

    @classmethod
    def from_row(cls, row: dict) -> 'LicenseInfo':
        return cls(row.get('license_key') or '', row.get('status') or 'unused', row.get('role') or 'user', row.get('device_hash'),
                   row.get('bind_device') is not False, row.get('expires_at'), row.get('memo') or '', row.get('customer_name') or '', bool(row.get('mine')))

    @property
    def expired(self) -> bool:
        moment = parse_time(self.expires_at)
        return moment is not None and moment < datetime.now(moment.tzinfo)

    @property
    def device_text(self) -> str:
        if not self.bind_device:
            return '제한 없음'
        return '등록됨' if self.device_hash else '등록 전'


def parse_time(value: Optional[str]) -> Optional[datetime]:
    """서버 시각을 이 PC의 시각으로."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone()
    except ValueError:
        return None


def date_text(value: Optional[str]) -> str:
    moment = parse_time(value)
    return moment.strftime('%Y-%m-%d') if moment else '무제한'


def end_of_day(date: QDate) -> str:
    """그 날 밤까지 쓸 수 있게 한다(이 PC의 시간대로)."""
    return datetime.combine(date.toPython(), time(23, 59, 59)).astimezone().isoformat()


def allowed_roles(my_role: str) -> list[str]:
    """내가 줄 수 있는 등급(서버 규칙과 같다)."""
    return {'master': ['user', 'admin', 'master'], 'admin': ['user', 'admin']}.get(my_role, [])


def allowed_actions(lic: Optional[LicenseInfo]) -> set[str]:
    """고른 키에 할 수 있는 일. 마스터 키는 어드민의 목록에 오지 않는다."""
    if lic is None or lic.mine:
        return set()
    actions = {'edit', 'role', 'status'}
    if lic.bind_device and lic.device_hash:
        actions.add('release')
    if lic.status == 'revoked':
        actions.add('delete')
    return actions


class ServerCall(QThread):
    """서버 요청을 화면이 멈추지 않게 뒤에서 부른다."""
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, action: str, args: Optional[dict] = None, parent=None):
        super().__init__(parent)
        self.action, self.args = action, args

    def run(self):
        try:
            self.done.emit(admin_call(self.action, self.args))
        except Exception as exc:
            self.failed.emit(str(exc))


def _role_box(roles: list[str], current: str) -> ComboBox:
    box = ComboBox([ROLE_NAMES[role] for role in roles])
    box.setCurrentIndex(roles.index(current) if current in roles else 0)
    return box


class _ExpiryField(QWidget):
    """유효 기간: 날짜 또는 무제한."""

    def __init__(self, date: QDate, unlimited: bool):
        super().__init__()
        self.date = DateField(date)
        self.unlimited = QCheckBox('무제한')
        self.unlimited.toggled.connect(lambda on: self.date.setEnabled(not on))
        self.unlimited.setChecked(unlimited)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)
        row.addWidget(self.date)
        row.addWidget(self.unlimited)
        row.addStretch(1)

    def value(self) -> Optional[str]:
        return None if self.unlimited.isChecked() else end_of_day(self.date.date())


def _customer_field(text: str = '') -> QLineEdit:
    field = QLineEdit(text)
    field.setMaxLength(100)
    field.setPlaceholderText('회사나 고객 이름')
    return field


def _memo_field(text: str = '') -> QLineEdit:
    memo = QLineEdit(text)
    memo.setMaxLength(200)
    memo.setPlaceholderText('담당자, 설치 장소 등')
    return memo


class CreateLicenseDialog(Dialog):
    """새 키 등록."""

    def __init__(self, parent=None, my_role: str = 'admin'):
        super().__init__('새 키 등록', None, parent)
        self.roles = allowed_roles(my_role)
        self.role_box = _role_box(self.roles, 'user')
        self.role_help = label('', 'hint', wrap=True)
        self.expiry = _ExpiryField(QDate.currentDate().addYears(1), False)
        self.customer_input = _customer_field()
        self.memo_input = _memo_field()
        self.body.addWidget(FormRow('등급', self.role_box))
        self.body.addWidget(self.role_help)
        self.body.addWidget(FormRow('고객', self.customer_input))
        self.body.addWidget(FormRow('유효 기간', self.expiry))
        self.body.addWidget(FormRow('메모', self.memo_input))
        self.role_box.currentIndexChanged.connect(self._on_role)
        self.add_button('취소', 'secondary', 'reject')
        self.add_button('등록', 'primary', 'accept', default=True)
        self._on_role()

    @property
    def role(self) -> str:
        return self.roles[self.role_box.currentIndex()]

    def _on_role(self) -> None:
        extra = '' if self.role == 'user' else ' 어느 PC에서나 쓸 수 있으니 꼭 필요한 사람에게만 주세요.'
        self.role_help.setText(ROLE_HELP[self.role] + extra)

    def values(self) -> dict:
        return {'license_key': generate_license_key(KEY_PREFIX[self.role]), 'role': self.role,
                'expires_at': self.expiry.value(), 'customer_name': self.customer_input.text().strip(),
                'memo': self.memo_input.text().strip()}


class EditLicenseDialog(Dialog):
    """고객, 유효 기간, 메모 수정."""

    def __init__(self, lic: LicenseInfo, parent=None):
        super().__init__('키 수정', lic.license_key, parent)
        self.lic = lic
        moment = parse_time(lic.expires_at)
        self._date = QDate(moment.year, moment.month, moment.day) if moment else QDate.currentDate().addYears(1)
        self.expiry = _ExpiryField(self._date, moment is None)
        self.customer_input = _customer_field(lic.customer)
        self.memo_input = _memo_field(lic.memo)
        self.body.addWidget(FormRow('고객', self.customer_input))
        self.body.addWidget(FormRow('유효 기간', self.expiry))
        self.body.addWidget(FormRow('메모', self.memo_input))
        self.add_button('취소', 'secondary', 'reject')
        self.add_button('저장', 'primary', 'accept', default=True)

    def values(self) -> dict:
        """바꾼 것만 보낸다(메모만 고쳤는데 만료 시각이 바뀌는 일이 없게)."""
        changed: dict = {}
        unlimited = self.expiry.unlimited.isChecked()
        if unlimited != (self.lic.expires_at is None) or (not unlimited and self.expiry.date.date() != self._date):
            changed['expires_at'] = self.expiry.value()
        if self.customer_input.text().strip() != self.lic.customer.strip():
            changed['customer_name'] = self.customer_input.text().strip()
        if self.memo_input.text().strip() != self.lic.memo:
            changed['memo'] = self.memo_input.text().strip()
        return changed


class RoleDialog(Dialog):
    """쓰던 키를 그대로 두고 등급만 바꾼다."""

    def __init__(self, lic: LicenseInfo, my_role: str, parent=None):
        super().__init__('등급 바꾸기', f"{lic.license_key}\n지금 등급: {ROLE_NAMES.get(lic.role, lic.role)}", parent)
        self.lic = lic
        self.roles = allowed_roles(my_role)
        self.role_box = _role_box(self.roles, lic.role)
        self.role_help = label('', 'hint', wrap=True)
        self.body.addWidget(FormRow('새 등급', self.role_box))
        self.body.addWidget(self.role_help)
        self.add_button('취소', 'secondary', 'reject')
        self.save_button = self.add_button('바꾸기', 'primary', 'accept', default=True)
        self.role_box.currentIndexChanged.connect(self._on_role)
        self._on_role()

    @property
    def role(self) -> str:
        return self.roles[self.role_box.currentIndex()]

    def _on_role(self) -> None:
        self.save_button.setEnabled(self.role != self.lic.role)
        order = ['user', 'admin', 'master']
        extra = ''
        if order.index(self.role) > order.index(self.lic.role):
            extra = ' 등록된 PC와 유효 기간은 그대로입니다. 그 PC에서 프로그램을 다시 켜면 적용됩니다.'
        elif self.role == 'user' and self.lic.role != 'user' and not self.lic.bind_device:
            extra = ' 다음에 인증하는 PC 한 대에 묶입니다.'
        self.role_help.setText(ROLE_HELP[self.role] + extra)


def _table(columns: list[tuple[str, int]]) -> QTableWidget:
    table = QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels([name for name, _ in columns])
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(38)
    table.setShowGrid(False)
    header = table.horizontalHeader()
    for i, (_name, width) in enumerate(columns):
        if width:
            table.setColumnWidth(i, width)
        else:
            header.setSectionResizeMode(i, QHeaderView.Stretch)
    return table


def _fill(table: QTableWidget, row: int, texts: list[str], mono: tuple[int, ...] = ()) -> None:
    for column, text in enumerate(texts):
        item = QTableWidgetItem(text)
        item.setToolTip(text)
        if column in mono:
            item.setFont(QFont('Consolas', 10))
        table.setItem(row, column, item)


def log_detail(entry: dict) -> str:
    """기록 한 줄을 쉬운 말로."""
    detail = entry.get('detail') or {}
    action = entry.get('action')
    if action == 'create':
        return f"{ROLE_NAMES.get(detail.get('role'), '')} · {date_text(detail.get('expires_at'))}"
    if action == 'role':
        return f"{ROLE_NAMES.get(detail.get('from'), '')} → {ROLE_NAMES.get(detail.get('to'), '')}"
    if action == 'status':
        return f"{STATUS_NAMES.get(detail.get('from'), '')} → {STATUS_NAMES.get(detail.get('to'), '')}"
    if action == 'edit':
        parts = []
        if 'expires_to' in detail:
            parts.append(f"유효 기간 {date_text(detail.get('expires_from'))} → {date_text(detail.get('expires_to'))}")
        if 'customer_to' in detail:
            parts.append(f"고객 「{detail.get('customer_from') or ''}」 → 「{detail.get('customer_to') or ''}」")
        if 'memo_to' in detail:
            parts.append(f"메모 「{detail.get('memo_from') or ''}」 → 「{detail.get('memo_to') or ''}」")
        return ', '.join(parts)
    return ''


class LogDialog(Dialog):
    """누가 언제 무엇을 바꿨는지(최근 300개)."""

    def __init__(self, entries: list[dict], parent=None):
        super().__init__('변경 기록', '최근 300개까지 보입니다.', parent, width=980)
        self.resize(1040, 560)
        self.table = _table([('언제', 140), ('누가', 260), ('한 일', 90), ('키', 210), ('내용', 0)])
        self.table.setRowCount(len(entries))
        for row, entry in enumerate(entries):
            moment = parse_time(entry.get('at'))
            who = ROLE_NAMES.get(entry.get('actor_role'), '')
            name = entry.get('actor_memo') or entry.get('actor_key') or ''
            _fill(self.table, row, [
                moment.strftime('%Y-%m-%d %H:%M') if moment else '', f'{name} ({who})' if name else who,
                ACTION_NAMES.get(entry.get('action'), entry.get('action') or ''), entry.get('target_key') or '', log_detail(entry)], (3,))
        self.set_body(self.table)
        self.add_button('닫기', 'secondary', 'accept', default=True)


class AdminPanel(Dialog):
    """라이선스 관리 창."""

    def __init__(self, parent=None):
        super().__init__('라이선스 관리', '키 목록을 불러오는 중입니다.', parent, width=1080)
        self.resize(1200, 680)
        self.my_role = ''
        self.licenses: list[LicenseInfo] = []
        self.shown: list[LicenseInfo] = []
        self._calls: list[ServerCall] = []
        self._closed = False

        top = QHBoxLayout()
        self.create_btn = PrimaryButton('새 키 등록')
        self.refresh_btn = SecondaryButton('새로 고침')
        self.log_btn = QuietButton('변경 기록')
        self.search = SearchField('키, 고객, 메모로 찾기')
        self.search.setMaximumWidth(280)
        for button in (self.create_btn, self.refresh_btn, self.log_btn):
            top.addWidget(button)
        top.addStretch(1)
        top.addWidget(self.search)
        self.body.addLayout(top)

        self.table = _table([('키', 200), ('고객', 170), ('등급', 130), ('상태', 80), ('유효 기간', 150), ('PC', 90), ('메모', 0)])
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._show_menu)
        self.table.itemSelectionChanged.connect(self._sync_buttons)
        self.body.addWidget(self.table, 1)

        row = QHBoxLayout()
        self.buttons = {
            'copy': SecondaryButton('키 복사'), 'edit': SecondaryButton('고객·기간·메모 수정'), 'role': SecondaryButton('등급 바꾸기'),
            'status': SecondaryButton('정지'), 'release': SecondaryButton('PC 풀기'), 'delete': DangerButton('삭제'),
        }
        for name, button in self.buttons.items():
            button.clicked.connect(lambda _checked=False, n=name: self.act(n))
            row.addWidget(button)
        row.addStretch(1)
        self.body.addLayout(row)
        self.hint = label('', 'hint', wrap=True)
        self.body.addWidget(self.hint)

        self.create_btn.clicked.connect(self.create_license)
        self.refresh_btn.clicked.connect(self.reload)
        self.log_btn.clicked.connect(self.show_log)
        self.search.textChanged.connect(lambda _text: self._fill_table())
        self.add_button('닫기', 'secondary', 'accept')
        self._sync_buttons()
        self.reload()

    # ------------------------------------------------------------------ 서버

    def _call(self, action: str, args: Optional[dict], on_done: Callable[[dict], None], problem: str) -> None:
        call = ServerCall(action, args, self)
        self._calls.append(call)
        call.done.connect(lambda data: None if self._closed else on_done(data))
        call.failed.connect(lambda message: self._on_failed(action, problem, message))
        call.finished.connect(lambda: self._on_finished(call))
        self._sync_buttons()
        call.start()

    def _on_finished(self, call: ServerCall) -> None:
        if call in self._calls:
            self._calls.remove(call)
            call.deleteLater()
        self._sync_buttons()

    def _on_failed(self, action: str, problem: str, message: str) -> None:
        if self._closed:
            return
        if action == 'list':
            self.licenses, self.my_role = [], ''
            self._fill_table()
            self.set_description(f'목록을 불러오지 못했습니다. {message}')
        else:
            inform(self, problem, message)

    def done(self, result: int) -> None:
        self._closed = True
        for call in list(self._calls):       # 창이 먼저 사라지면 요청 중인 스레드가 끊겨 프로그램이 죽는다
            call.blockSignals(True)
            call.wait()
        self._calls.clear()
        super().done(result)

    def reload(self) -> None:
        self._call('list', None, self._on_list, '목록을 불러올 수 없습니다')

    def _on_list(self, data: dict) -> None:
        self.my_role = data.get('role') or ''
        self.licenses = [LicenseInfo.from_row(row) for row in data.get('licenses') or []]
        note = '' if self.my_role == 'master' else ' 마스터 키는 보이지 않습니다.'
        self.set_description(f"내 등급: {ROLE_NAMES.get(self.my_role, '알 수 없음')} · 키 {len(self.licenses)}개.{note}")
        self._fill_table()

    # ------------------------------------------------------------------ 목록

    def _fill_table(self) -> None:
        kept = self.selected()
        word = self.search.text().strip().lower()
        self.shown = [lic for lic in self.licenses if word in f'{lic.license_key} {lic.customer} {lic.memo}'.lower()]
        self.table.setRowCount(len(self.shown))
        self.table.clearSelection()
        for row, lic in enumerate(self.shown):
            _fill(self.table, row, [
                lic.license_key, lic.customer, ROLE_NAMES.get(lic.role, lic.role) + (' (내 키)' if lic.mine else ''), STATUS_NAMES.get(lic.status, lic.status),
                date_text(lic.expires_at) + (' (만료)' if lic.expired else ''), lic.device_text, lic.memo], (0,))
            if kept and kept.license_key == lic.license_key:
                self.table.selectRow(row)
        self._sync_buttons()

    def selected(self) -> Optional[LicenseInfo]:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        row = rows[0].row() if rows else -1
        return self.shown[row] if 0 <= row < len(self.shown) else None

    def _sync_buttons(self) -> None:
        lic, busy = self.selected(), bool(self._calls)
        can = allowed_actions(lic)
        for name, button in self.buttons.items():
            button.setEnabled(lic is not None if name == 'copy' else name in can and not busy)
        self.buttons['status'].setText('다시 사용' if lic and lic.status == 'revoked' else '정지')
        self.create_btn.setEnabled(bool(self.my_role) and not busy)
        self.log_btn.setEnabled(bool(self.my_role) and not busy)
        self.refresh_btn.setEnabled(not busy)
        if lic is None:
            self.hint.setText('키를 고르면 할 수 있는 일이 켜집니다.')
        elif lic.mine:
            self.hint.setText('지금 쓰고 있는 키는 여기서 바꿀 수 없습니다.')
        elif lic.status != 'revoked':
            self.hint.setText('삭제하려면 먼저 정지해 주세요.')
        else:
            self.hint.setText('정지한 키입니다. 이 키로는 프로그램을 쓸 수 없습니다.')

    def _show_menu(self, pos) -> None:
        row = self.table.rowAt(pos.y())
        if row < 0:
            return
        self.table.selectRow(row)
        menu = QMenu(self)
        for name, button in self.buttons.items():
            if button.isEnabled():
                menu.addAction(button.text(), lambda n=name: self.act(n))
        menu.exec(self.table.viewport().mapToGlobal(pos))

    # ------------------------------------------------------------------ 할 일

    def create_license(self) -> None:
        dialog = CreateLicenseDialog(self, self.my_role)
        if dialog.exec() == QDialog.Accepted:
            self._call('create', dialog.values(), self._on_created, '키를 등록하지 못했습니다')

    def _on_created(self, data: dict) -> None:
        key = data.get('license_key') or ''
        QApplication.clipboard().setText(key)
        inform(self, '새 키를 등록했습니다', f'{key}\n\n클립보드에 복사했습니다.')
        self.reload()

    def show_log(self) -> None:
        self._call('log', None, lambda data: LogDialog(data.get('log') or [], self).exec(), '변경 기록을 볼 수 없습니다')

    def act(self, name: str) -> None:
        lic = self.selected()
        if lic is None:
            return
        if name == 'copy':
            QApplication.clipboard().setText(lic.license_key)
            self.hint.setText('키를 복사했습니다.')
            return
        if name not in allowed_actions(lic):
            return
        who = '\n'.join(text for text in (lic.license_key, lic.customer, lic.memo) if text)
        args: dict = {'license_key': lic.license_key}
        if name == 'edit':
            dialog = EditLicenseDialog(lic, self)
            if dialog.exec() != QDialog.Accepted or not dialog.values():
                return
            args.update(dialog.values())
        elif name == 'role':
            dialog = RoleDialog(lic, self.my_role, self)
            if dialog.exec() != QDialog.Accepted or dialog.role == lic.role:
                return
            args['role'] = dialog.role
        elif name == 'status':
            args['status'] = 'active' if lic.status == 'revoked' else 'revoked'
            if args['status'] == 'revoked' and not confirm(
                    self, '이 키를 정지할까요?', f'{who}\n\n다음에 프로그램을 켤 때부터 쓸 수 없습니다. 언제든 다시 사용하게 할 수 있습니다.', '정지', danger=True):
                return
        elif name == 'release':
            if not confirm(self, '등록된 PC를 풀까요?', f'{who}\n\n다음에 이 키를 인증하는 PC 한 대에 새로 묶입니다.', 'PC 풀기'):
                return
        elif name == 'delete':
            if not confirm(self, '이 키를 삭제할까요?', f'{who}\n\n삭제하면 되돌릴 수 없습니다. 변경 기록은 남습니다.', '삭제', danger=True):
                return
        self._call(name, args, lambda _data: self.reload(), '키를 바꾸지 못했습니다')
