from __future__ import annotations

import os
from pathlib import Path

import pytest

from omniclip_rag.config import (
    AppConfig,
    SUPPORTED_UI_THEMES,
    build_data_paths,
    load_config,
    resolve_ui_theme_preferences,
    save_config,
)
from omniclip_rag.ui_next_qt.theme import (
    LIGHT_THEME_COLORS,
    THEME_FAMILY_ORDER,
    THEME_SEMANTIC_COLORS,
    build_mode_toggle_icon,
    build_theme,
    build_theme_preview_icon,
    resolve_theme_colors,
)


def _relative_luminance(hex_color: str) -> float:
    value = hex_color.lstrip('#')
    channels = [int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast_ratio(fg: str, bg: str) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    lighter, darker = (l1, l2) if l1 >= l2 else (l2, l1)
    return (lighter + 0.05) / (darker + 0.05)


def test_ten_dual_mode_themes_have_complete_palettes_and_readable_contrast() -> None:
    assert len(THEME_FAMILY_ORDER) == 10
    assert tuple(SUPPORTED_UI_THEMES) == THEME_FAMILY_ORDER

    expected_keys = set(LIGHT_THEME_COLORS.keys()) | set(THEME_SEMANTIC_COLORS['light'].keys())
    for family in THEME_FAMILY_ORDER:
        for mode in ('light', 'dark'):
            colors = resolve_theme_colors(family, mode)
            missing = expected_keys - set(colors.keys())
            assert not missing, f'{family}-{mode} missing color keys: {sorted(missing)}'
            assert _contrast_ratio(colors['ink'], colors['bg']) >= 4.5, f'{family}-{mode} ink/bg contrast too low'
            assert _contrast_ratio(colors['ink'], colors['card']) >= 4.5, f'{family}-{mode} ink/card contrast too low'
            assert _contrast_ratio(colors['input_fg'], colors['input_bg']) >= 4.5, f'{family}-{mode} input contrast too low'
            assert _contrast_ratio(colors['accent_contrast'], colors['accent']) >= 4.5, f'{family}-{mode} button contrast too low'
            assert _contrast_ratio(colors['ink'], colors['search_current_bg']) >= 4.5, f'{family}-{mode} search highlight contrast too low'
            assert _contrast_ratio(colors['accent'], colors['card']) >= 4.5, f'{family}-{mode} accent/card contrast too low'


@pytest.mark.parametrize(
    ('raw_theme', 'expected'),
    [
        ('system', ('classic', 'light', True)),
        ('light', ('classic', 'light', False)),
        ('dark', ('classic', 'dark', False)),
        ('sepia', ('sepia', 'light', False)),
        ('nord', ('nord', 'light', False)),
        ('solarized-light', ('solarized', 'light', False)),
        ('solarized-dark', ('solarized', 'dark', False)),
        ('graphite', ('graphite', 'dark', False)),
    ],
)
def test_legacy_theme_preferences_migration(raw_theme: str, expected: tuple[str, str, bool]) -> None:
    assert resolve_ui_theme_preferences(raw_theme) == expected


def test_theme_preferences_roundtrip_persistence(tmp_path: Path) -> None:
    paths = build_data_paths(tmp_path, str(tmp_path / 'vault'))
    paths.root.mkdir(parents=True, exist_ok=True)
    config = AppConfig(
        vault_path=str(tmp_path / 'vault'),
        data_root=str(paths.global_root),
        ui_theme='twilight',
        ui_theme_mode='dark',
        ui_follow_system_theme=False,
    )
    save_config(config, paths)
    loaded = load_config(paths)
    assert loaded is not None
    assert loaded.ui_theme == 'twilight'
    assert loaded.ui_theme_mode == 'dark'
    assert loaded.ui_follow_system_theme is False


def test_qt_preview_icons_and_mode_toggle_render() -> None:
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6 import QtCore, QtGui, QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    for family in THEME_FAMILY_ORDER:
        for mode in ('light', 'dark'):
            icon = build_theme_preview_icon(family, mode, diameter=24, gap=4, dpr=2.0)
            assert not icon.isNull()
            normal_img = icon.pixmap(QtCore.QSize(52, 24), QtGui.QIcon.Mode.Normal).toImage()
            selected_img = icon.pixmap(QtCore.QSize(52, 24), QtGui.QIcon.Mode.Selected).toImage()
            assert normal_img == selected_img, f'{family}-{mode} selected icon must not alter colors'

    for mode in ('light', 'dark'):
        theme = build_theme('sage', 100, theme_mode=mode, follow_system=False)
        toggle_icon = build_mode_toggle_icon(theme.effective_mode, theme.colors)
        assert not toggle_icon.isNull()


def test_qt_theme_interactions_follow_system_toggle_and_font_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6 import QtCore, QtWidgets
    from omniclip_rag.ui_next_qt.main_window import MainWindow
    from omniclip_rag.ui_next_qt import main_window as main_window_mod
    from omniclip_rag.ui_next_qt import theme as theme_mod

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    monkeypatch.setattr(theme_mod, 'detect_system_theme_mode', lambda: 'dark')
    monkeypatch.setattr(main_window_mod, 'detect_system_theme_mode', lambda: 'dark')

    paths = build_data_paths(tmp_path, str(tmp_path / 'vault'))
    paths.root.mkdir(parents=True, exist_ok=True)
    config = AppConfig(
        vault_path=str(tmp_path / 'vault'),
        data_root=str(paths.global_root),
        ui_language='zh-CN',
        ui_theme='sepia',
        ui_theme_mode='light',
        ui_follow_system_theme=True,
    )
    save_config(config, paths)
    initial_theme = build_theme(
        config.ui_theme,
        config.ui_scale_percent,
        config.ui_font_family,
        theme_mode=config.ui_theme_mode,
        follow_system=config.ui_follow_system_theme,
    )
    window = MainWindow(config=config, paths=paths, language_code='zh-CN', theme=initial_theme, version='0.7.0')
    try:
        # 1. Following system (dark): tooltip warns that clicking stops following system
        assert window._theme.effective_mode == 'dark'
        assert '停止跟随系统' in window.theme_mode_toggle_button.toolTip()

        # 2. Unchecking follow-system and applying keeps current effective dark mode
        window.config_workspace.ui_follow_system_theme_check.setChecked(False)
        window.config_workspace._apply_ui_preferences()
        assert window._theme.follow_system is False
        assert window._theme.effective_mode == 'dark'
        assert window._config.ui_theme_mode == 'dark'

        # 3. Manual mode ignores system theme change
        monkeypatch.setattr(theme_mod, 'detect_system_theme_mode', lambda: 'light')
        monkeypatch.setattr(main_window_mod, 'detect_system_theme_mode', lambda: 'light')
        window._on_system_color_scheme_changed()
        assert window._theme.effective_mode == 'dark'

        # 4. Re-enabling follow-system responds live to Qt ColorScheme signal even if registry lags behind
        window.apply_ui_preferences('sepia', 100, '', theme_mode='dark', follow_system=True)
        assert window._theme.effective_mode == 'light'
        # User unchecks follow-system without clicking Apply yet
        window.config_workspace.ui_follow_system_theme_check.setChecked(False)
        # Qt notifies Dark while registry still reports Light
        scheme_enum = getattr(QtCore.Qt, 'ColorScheme', None)
        if scheme_enum is not None:
            window._on_system_color_scheme_changed(scheme_enum.Dark)
            assert window._theme.effective_mode == 'dark'
            # Unsaved checkbox edit must NOT be overwritten by automatic system theme refresh
            assert window.config_workspace.ui_follow_system_theme_check.isChecked() is False

        # 5. _collect_config() also preserves current effective dark mode when follow-system is unchecked
        collected, _ = window.config_workspace._collect_config(False)
        assert collected.ui_follow_system_theme is False
        assert collected.ui_theme_mode == 'dark'

        # 6. Clicking top-right sun/moon button switches immediately and disables follow-system
        window.config_workspace.ui_follow_system_theme_check.setChecked(True)
        window.theme_mode_toggle_button.click()
        assert window._theme.effective_mode == 'light'
        assert window._theme.follow_system is False
        assert window.config_workspace.ui_follow_system_theme_check.isChecked() is False
        reloaded = load_config(paths)
        assert reloaded is not None
        assert reloaded.ui_theme_mode == 'light'
        assert reloaded.ui_follow_system_theme is False

        # 7. Font search box rejects invalid text on editingFinished and restores valid item
        font_combo = window.config_workspace.ui_font_combo
        assert font_combo.isEditable()
        font_combo.lineEdit().setText('NonExistentFontXYZ123')
        font_combo.lineEdit().editingFinished.emit()
        assert font_combo.currentIndex() == 0
    finally:
        window.close()


def test_unsaved_ui_drafts_are_not_persisted_by_mode_toggle_or_language_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6 import QtCore, QtWidgets
    from omniclip_rag.ui_next_qt.main_window import MainWindow
    from omniclip_rag.ui_next_qt import main_window as main_window_mod
    from omniclip_rag.ui_next_qt import theme as theme_mod

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    monkeypatch.setattr(theme_mod, 'detect_system_theme_mode', lambda: 'light')
    monkeypatch.setattr(main_window_mod, 'detect_system_theme_mode', lambda: 'light')

    paths = build_data_paths(tmp_path, str(tmp_path / 'vault'))
    paths.root.mkdir(parents=True, exist_ok=True)
    config = AppConfig(
        vault_path=str(tmp_path / 'vault'),
        data_root=str(paths.global_root),
        ui_language='zh-CN',
        ui_theme='sepia',
        ui_theme_mode='light',
        ui_follow_system_theme=True,
        ui_scale_percent=100,
    )
    save_config(config, paths)
    initial_theme = build_theme(
        config.ui_theme,
        config.ui_scale_percent,
        config.ui_font_family,
        theme_mode=config.ui_theme_mode,
        follow_system=config.ui_follow_system_theme,
    )
    window = MainWindow(config=config, paths=paths, language_code='zh-CN', theme=initial_theme, version='0.7.0')
    replacement = None
    try:
        # Modify appearance form without clicking Apply
        window.config_workspace._set_ui_theme_combo_code('rose')
        window.config_workspace.ui_scale_spin.setValue(150)

        # Trigger a live runtime preference change (AI export checkbox)
        window.config_workspace.export_ai_check.setChecked(True)
        window.config_workspace._on_live_runtime_preferences_changed()

        # Click top-right mode toggle button
        window.theme_mode_toggle_button.click()
        assert window._theme.theme_code == 'sepia'
        assert window._theme.scale_percent == 100
        assert window._theme.effective_mode == 'dark'

        disk_after_toggle = load_config(paths)
        assert disk_after_toggle is not None
        assert disk_after_toggle.ui_theme == 'sepia'
        assert disk_after_toggle.ui_scale_percent == 100
        assert disk_after_toggle.ui_theme_mode == 'dark'
        assert disk_after_toggle.ui_follow_system_theme is False

        # Re-enable follow-system on old window, then switch language while unsaved draft is still rose/150
        window.apply_ui_preferences('sepia', 100, '', theme_mode='dark', follow_system=True)
        window.config_workspace._set_ui_theme_combo_code('rose')
        window.config_workspace.ui_scale_spin.setValue(150)
        window._replace_window_for_language('en')
        replacement = window._replacement_window
        assert replacement is not None
        app.processEvents()

        # Disk and replacement window must still have applied sepia/100 (never rose/150)
        disk_after_lang = load_config(paths)
        assert disk_after_lang is not None
        assert disk_after_lang.ui_language == 'en'
        assert disk_after_lang.ui_theme == 'sepia'
        assert disk_after_lang.ui_scale_percent == 100
        assert replacement._theme.theme_code == 'sepia'
        assert replacement._theme.scale_percent == 100
        # Unsaved draft is preserved in the replacement window's form widgets
        assert replacement.config_workspace.ui_theme_combo.currentData() == 'rose'
        assert replacement.config_workspace.ui_scale_spin.value() == 150

        # Old window must NOT react to system color scheme changes after replacement
        replacement.apply_ui_preferences('sepia', 100, '', theme_mode='dark', follow_system=False)
        style_before = app.styleSheet()
        scheme_enum = getattr(QtCore.Qt, 'ColorScheme', None)
        if scheme_enum is not None:
            window._on_system_color_scheme_changed(scheme_enum.Light)
        assert replacement._theme.effective_mode == 'dark'
        assert app.styleSheet() == style_before
    finally:
        if replacement is not None:
            try:
                replacement.close()
            except RuntimeError:
                pass
        try:
            window.close()
        except RuntimeError:
            pass


def test_searchable_text_panel_preserves_selection_on_theme_change_and_supports_enter_navigation() -> None:
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6 import QtCore, QtGui, QtWidgets
    from omniclip_rag.ui_next_qt.searchable_text_panel import SearchableTextPanel

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    light_theme = build_theme('sepia', 100, theme_mode='light', follow_system=False)
    dark_theme = build_theme('sepia', 100, theme_mode='dark', follow_system=False)
    panel = SearchableTextPanel(empty_text='', theme=light_theme, tr=lambda key, **kw: key)
    try:
        panel.set_text('first needle here\nsecond other text\nthird needle here')
        panel.search_edit.setText('needle')

        # First Enter finds 1/2
        press_enter = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_Return,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        QtWidgets.QApplication.sendEvent(panel.search_edit, press_enter)
        assert panel._current_match_index == 0

        # Second Enter moves to 2/2
        press_enter_2 = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_Return,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        QtWidgets.QApplication.sendEvent(panel.search_edit, press_enter_2)
        assert panel._current_match_index == 1

        # Shift+Enter moves back to 1/2
        press_shift_enter = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_Return,
            QtCore.Qt.KeyboardModifier.ShiftModifier,
        )
        QtWidgets.QApplication.sendEvent(panel.search_edit, press_shift_enter)
        assert panel._current_match_index == 0

        # User manually selects 'other'
        doc_text = panel.text_edit.toPlainText()
        start = doc_text.index('other')
        cursor = panel.text_edit.textCursor()
        cursor.setPosition(start)
        cursor.setPosition(start + len('other'), QtGui.QTextCursor.MoveMode.KeepAnchor)
        panel.text_edit.setTextCursor(cursor)
        assert panel.text_edit.textCursor().selectedText() == 'other'

        # Theme change must preserve user's manual text selection
        panel.set_theme(dark_theme)
        assert panel.text_edit.textCursor().selectedText() == 'other'
    finally:
        panel.close()
