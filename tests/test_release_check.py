import json
from urllib.error import HTTPError
from unittest.mock import Mock

import pytest
from PySide6 import QtCore, QtWidgets

import build
from omniclip_rag.ui_next_qt import update_check as updates


def test_manifest_and_manual_check(monkeypatch, tmp_path):
    monkeypatch.setattr(build, 'DIST_ROOT', tmp_path)
    build.write_update_manifest()
    manifest = json.loads((tmp_path / 'latest.json').read_text())
    fetch = Mock(side_effect=[manifest, {'tag_name': 'v0.10.0'}])
    monkeypatch.setattr(updates, 'fetch', fetch)
    assert updates.latest_version(True) == updates.version(updates.__version__)
    fetch.assert_called_once_with(updates.MANIFEST)
    assert updates.latest_version(False) > (0, 9, 9)
    fetch.assert_called_with(updates.API)


def test_missing_manifest(monkeypatch):
    fetch = Mock(side_effect=[HTTPError(updates.MANIFEST, 404, '', {}, None), {'tag_name': 'v1.0.0'}])
    monkeypatch.setattr(updates, 'fetch', fetch)
    assert updates.latest_version(True) == (1, 0, 0)
    fetch.assert_called_with(updates.API)


def test_untrusted_release():
    with pytest.raises(ValueError):
        updates.version('v1.0.0-rc1')
    with pytest.raises(ValueError):
        updates.GithubRedirect().redirect_request(None, None, 302, '', {}, 'https://example.org/')


def test_settings_and_badge(tmp_path, monkeypatch):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = QtCore.QSettings(str(tmp_path / 'test.ini'), QtCore.QSettings.IniFormat)
    monkeypatch.setattr(QtCore, 'QSettings', lambda *_: settings)
    replies = Mock(side_effect=[(99, 0, 1), TimeoutError()])
    monkeypatch.setattr(updates, 'latest_version', replies)
    opened = Mock()
    monkeypatch.setattr(updates.QtGui.QDesktopServices, 'openUrl', opened)
    parent = QtWidgets.QWidget()
    panel = updates.UpdateCheck(False, parent)
    assert not panel.toggle.isChecked() and not panel.timer.isActive()
    panel.toggle.click()
    assert updates.UpdateCheck(True, parent).timer.isActive()
    def wait():
        timer = QtCore.QElapsedTimer()
        timer.start()
        while panel.busy and timer.elapsed() < 2000:
            app.processEvents()
        assert not panel.busy and panel.button.isEnabled()
    panel.check(True)
    wait()
    assert not panel.badge.isHidden()
    panel.badge.click()
    opened.assert_called_once_with(QtCore.QUrl(updates.LATEST))
    panel.check(True)
    replies.assert_called_once_with(True)
    panel.toggle.click()
    assert not panel.timer.isActive() and panel.badge.isHidden()
    panel.button.click()
    wait()
    assert '失败' in panel.status.text()
    parent.deleteLater()
