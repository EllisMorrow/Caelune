import json
from unittest.mock import Mock
from concurrent.futures import ThreadPoolExecutor

import pytest
from PySide6 import QtCore, QtWidgets

import build
from omniclip_rag.ui_next_qt import update_check as updates


def test_manifest_and_manual_check(monkeypatch, tmp_path):
    monkeypatch.setattr(build, 'DIST_ROOT', tmp_path)
    build.write_update_manifest()
    manifest = json.loads((tmp_path / 'latest.json').read_text())
    assert updates.version(manifest['version']) == updates.version(updates.__version__)
    monkeypatch.setenv('ProgramData', str(tmp_path))
    release = {'tag_name': 'v0.10.0', 'assets': [{'name': 'latest.json', 'state': 'uploaded'}]}
    fetch = Mock(side_effect=lambda url: release if url == updates.API else {'version': '0.10.0'})
    monkeypatch.setattr(updates, 'fetch', fetch)
    assert updates.latest_version(False) > (0, 9, 9)
    fetch.assert_called_once_with(updates.API)
    for _ in range(3):
        assert updates.latest_version(True) == (0, 10, 0)
    assert fetch.call_count == 5
    assert fetch.call_args_list[2].args == (updates.ASSETS + '/v0.10.0/latest.json',)
    release['tag_name'] = 'v0.11.0'
    fetch.side_effect = [release, TimeoutError(), release]
    for _ in range(2):
        assert updates.latest_version(True) == (0, 11, 0)
    assert fetch.call_count == 8


def test_missing_manifest(monkeypatch):
    fetch = Mock(return_value={'tag_name': 'v1.0.0'})
    monkeypatch.setattr(updates, 'fetch', fetch)
    assert updates.latest_version(True) == (1, 0, 0)
    fetch.assert_called_once_with(updates.API)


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


def test_parallel_version_claims(tmp_path, monkeypatch):
    release = {'tag_name': 'v0.6.0', 'assets': [{'name': 'latest.json', 'state': 'uploaded'}]}
    fetch = Mock(return_value={'version': '0.6.0'})
    monkeypatch.setattr(updates, 'fetch', fetch)
    def attempt(_):
        try:
            updates.check_once(release, (0, 6, 0), tmp_path)
        except FileExistsError:
            pass
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(attempt, range(32)))
    fetch.assert_called_once_with(updates.ASSETS + '/v0.6.0/latest.json')

def test_read_only_machine_still_checks_versions(tmp_path, monkeypatch):
    blocked = tmp_path / 'file'
    blocked.touch()
    monkeypatch.setenv('ProgramData', str(blocked))
    release = {'tag_name': 'v0.6.0', 'assets': [{'name': 'latest.json', 'state': 'uploaded'}]}
    fetch = Mock(return_value=release)
    monkeypatch.setattr(updates, 'fetch', fetch)
    assert updates.latest_version(True) == (0, 6, 0)
    fetch.assert_called_once_with(updates.API)
