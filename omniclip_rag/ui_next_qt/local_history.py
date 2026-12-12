"""Opt-in queries, independent from activity and diagnostic logs."""
import hashlib
import json
from pathlib import Path

from PySide6 import QtCore, QtWidgets


def scope(paths, vaults, owner=''):
    token = hashlib.sha256(json.dumps([owner, sorted(vaults)], default=str).encode()).hexdigest()
    return Path(paths.global_root) / 'query-history' / (token + '.json')


def read(path):
    if not path.exists():
        return {'enabled': False, 'items': [], 'stars': []}
    data = json.loads(path.read_text(encoding='utf8'))
    if not (isinstance(data, dict) and type(data.get('enabled')) is bool and all(
            isinstance(data.get(k), list) and all(isinstance(v, str) for v in data[k])
            for k in ('items', 'stars'))):
        raise ValueError('Invalid history')
    return data


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    output = QtCore.QSaveFile(str(path))
    payload = json.dumps(data, ensure_ascii=False).encode()
    if not output.open(QtCore.QIODevice.OpenModeFlag.WriteOnly) or output.write(payload) != len(payload) or not output.commit():
        raise OSError(output.errorString())


def record(path, text):
    data = read(path)
    if data['enabled']:
        group = 'stars' if text in data['stars'] else 'items'
        data[group] = [text] + [x for x in data[group] if x != text]
        del data['items'][100:]
        write(path, data)


def show_history(w):
    config, paths = w._config, w._paths
    if w._runtime_snapshot_provider:
        try:
            config, paths = w._runtime_snapshot_provider()
            if config is None or paths is None:
                raise ValueError('Workspace unavailable')
        except (OSError, ValueError, RuntimeError) as exc:
            w.statusMessageChanged.emit(str(exc))
            return
    path = scope(paths, w._selected_markdown_vaults_from_config(config), config.vault_path)
    en = w._language_code.startswith('en')
    dialog = QtWidgets.QDialog(w)
    dialog.setWindowTitle('History' if en else '查询历史')
    dialog.resize(620, 460)
    layout = QtWidgets.QVBoxLayout(dialog)
    try:
        data = read(path)
    except (ValueError, OSError):
        QtWidgets.QMessageBox.warning(w, dialog.windowTitle(),
            ('Cannot read history. Repair or move this file: ' if en else '历史无法读取，请修复或移走原文件后重试。') + str(path))
        return
    note = QtWidgets.QLabel('Save successful queries locally for these vaults. No results. Logs are separate.' if en else
                            '仅在本机为当前库范围保存成功的问题，不保存结果。暂停或清空历史不影响独立的活动与诊断日志。')
    note.setWordWrap(True)
    layout.addWidget(note)
    enabled = QtWidgets.QCheckBox('Record queries' if en else '记录查询历史')
    enabled.setChecked(data['enabled'])
    layout.addWidget(enabled)
    items = QtWidgets.QListWidget()
    layout.addWidget(items)
    buttons = QtWidgets.QHBoxLayout()
    layout.addLayout(buttons)
    role = QtCore.Qt.ItemDataRole.UserRole

    def refresh():
        items.clear()
        for group in ('stars', 'items'):
            for text in data[group]:
                item = QtWidgets.QListWidgetItem(('★  ' if group == 'stars' else '') + text, items)
                item.setData(role, text)
                item.setToolTip(text)

    def change(action):
        item = items.currentItem()
        if action == 'enabled':
            data['enabled'] = enabled.isChecked()
        elif action == 'clear':
            if QtWidgets.QMessageBox.question(dialog, dialog.windowTitle(),
                    'Clear non-favorites?' if en else '清空普通记录并保留收藏？') != QtWidgets.QMessageBox.StandardButton.Yes:
                return
            data['items'].clear()
        elif item:
            text = item.data(role)
            starred = text in data['stars']
            data['stars' if starred else 'items'].remove(text)
            if action == 'star':
                data['items' if starred else 'stars'].insert(0, text)
                del data['items'][100:]
        try:
            write(path, data)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(dialog, dialog.windowTitle(), str(exc))
            dialog.reject()
            return
        refresh()

    def replay(item):
        w.query_edit.setText(item.data(role))
        dialog.accept()
        w.search()

    enabled.toggled.connect(lambda: change('enabled'))
    items.itemClicked.connect(lambda item: w.query_edit.setText(item.data(role)))
    items.itemActivated.connect(replay)
    for key, label in zip(('star', 'delete', 'clear'), ('☆ / ★', 'Delete', 'Clear recent') if en else ('收藏 / 取消收藏', '删除', '清空普通记录')):
        button = QtWidgets.QPushButton(label)
        button.setAutoDefault(False)
        button.clicked.connect(lambda _, action=key: change(action))
        buttons.addWidget(button)
    refresh()
    dialog.exec()
