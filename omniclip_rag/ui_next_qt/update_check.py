"""Optional GitHub release checks. Never download or execute application code."""
import json
import re
import threading
import time
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from PySide6 import QtCore, QtGui, QtWidgets

from .. import __version__

LATEST = 'https://github.com/EllisMorrow/Caelune/releases/latest'
API = 'https://api.github.com/repos/EllisMorrow/Caelune/releases/latest'
MANIFEST = LATEST + '/download/latest.json'


class GithubRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        if url.scheme != 'https' or url.netloc not in {
            'github.com', 'api.github.com', 'release-assets.githubusercontent.com',
            'objects.githubusercontent.com',
        }:
            raise ValueError('Unexpected release host')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def version(value):
    if not isinstance(value, str) or not re.fullmatch(r'v?[0-9]{1,8}(\.[0-9]{1,8}){2}', value):
        raise ValueError('Invalid release')
    return tuple(map(int, value.lstrip('v').split('.')))


def fetch(url):
    request = Request(url, headers={'User-Agent': 'Caelune-UpdateCheck'})
    with build_opener(GithubRedirect()).open(request, timeout=8) as response:
        data = response.read(262145)
    if len(data) > 262144:
        raise ValueError('Oversized response')
    payload = json.loads(data)
    if not isinstance(payload, dict):
        raise ValueError('Invalid response')
    return payload


def latest_version(auto):
    if auto:
        try:
            return version(fetch(MANIFEST).get('version'))
        except HTTPError as error:
            if error.code != 404:
                raise
    return version(fetch(API).get('tag_name'))


class UpdateCheck(QtWidgets.QWidget):
    finished = QtCore.Signal(str)

    def __init__(self, english, parent):
        super().__init__(parent)
        self.en = english
        self.settings = QtCore.QSettings('Caelune', 'ReleaseCheck')
        self.busy = False
        self.badge = QtWidgets.QPushButton(parent)
        self.badge.hide()
        self.badge.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl(LATEST)))
        layout = QtWidgets.QVBoxLayout(self)
        self.toggle = QtWidgets.QCheckBox('Check GitHub daily for updates' if english else '每天自动向 GitHub 检查更新')
        self.toggle.setChecked(self.settings.value('enabled', False, type=bool))
        self.button = QtWidgets.QPushButton('Check now' if english else '立即检查更新')
        self.status = QtWidgets.QLabel('v' + __version__)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.button)
        row.addWidget(self.status, 1)
        layout.addWidget(self.toggle)
        layout.addLayout(row)
        note = QtWidgets.QLabel('Optional. GitHub receives a version request and can count downloads. No notes, searches or device IDs are sent.' if english else '可选。仅向 GitHub 请求版本信息，GitHub 可统计下载次数。不会发送笔记、查询内容或设备标识。')
        note.setWordWrap(True)
        layout.addWidget(note)
        self.button.clicked.connect(lambda: self.check(False))
        self.toggle.toggled.connect(self.configure)
        self.finished.connect(self.display)
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(lambda: self.check(True))
        if self.toggle.isChecked():
            cached = self.settings.value('latest', '', type=str)
            if cached and re.fullmatch(r'[0-9]{1,8}(\.[0-9]{1,8}){2}', cached) and version(cached) > version(__version__):
                self.display(cached)
            self.timer.start(30000)

    def configure(self, enabled):
        self.settings.setValue('enabled', enabled)
        self.settings.sync()
        if enabled:
            self.timer.start(1000)
        else:
            self.timer.stop()
            self.badge.hide()

    def check(self, auto):
        if auto:
            if not self.toggle.isChecked():
                return
            self.timer.start(3600000)
        if self.busy:
            return
        if auto:
            self.settings.sync()
            now = int(time.time())
            if 0 <= now - self.settings.value('attempt', 0, type=int) < 86400:
                return
            self.settings.setValue('attempt', now)
            self.settings.sync()
        self.busy = True
        self.button.setEnabled(False)
        self.toggle.setEnabled(False)
        self.status.setText('Checking…' if self.en else '正在检查…')

        def run():
            try:
                result = '.'.join(map(str, latest_version(auto)))
            except (HTTPException, OSError, ValueError, RecursionError, OverflowError):
                result = ''
            try:
                self.finished.emit(result)
            except RuntimeError:
                pass  # Window closed during the request.

        threading.Thread(target=run, daemon=True).start()

    def display(self, value):
        self.busy = False
        self.button.setEnabled(True)
        self.toggle.setEnabled(True)
        if not value:
            self.status.setText('Check failed. Try again later.' if self.en else '检查失败，请稍后重试。')
            return
        self.settings.setValue('latest', value)
        newer = version(value) > version(__version__)
        self.badge.setVisible(newer)
        self.badge.setText(('Update available' if self.en else '发现新版') + f' v{value} ↗')
        self.status.setText(f'v{__version__} · ' + (self.badge.text() if newer else ('Up to date' if self.en else '暂无新版')))
