from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6 import QtCore, QtGui, QtWidgets

from omniclip_rag.config import AppConfig, ensure_data_paths, save_config
from omniclip_rag.models import SearchHit
from omniclip_rag.ui_i18n import text as i18n_text
from omniclip_rag.ui_next_qt.main_window import MainWindow
from omniclip_rag.ui_next_qt.searchable_text_panel import SearchableTextPanel
from omniclip_rag.ui_next_qt.theme import apply_application_style, build_theme


def _get_app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_reading_typography_preserves_raw_text_and_isolates_log_panel() -> None:
    app = _get_app()
    theme = build_theme('classic', 100, theme_mode='light', follow_system=False)
    tr = lambda key, **kw: i18n_text('zh-CN', key, **kw)

    sample = (
        '# 一级标题\n\n'
        '第一段正文内容，包含中文与 English 混排。\n\n'
        '> 引用段落文字\n\n'
        '- 列表第一项\n'
        '- 列表第二项\n\n'
        '```python\n'
        'print("hello")\n'
        '```\n'
    )

    panel = SearchableTextPanel(empty_text='empty', theme=theme, tr=tr, log=False)
    panel.enable_reading_tools()
    panel.add_reading_switch(False)
    panel.resize(1600, 900)
    panel.show()
    panel.set_text(sample)
    app.processEvents()

    # Exact raw text integrity in standard preview
    assert panel.plain_text() == sample

    # Normal preview line-height (~145%) on body block, compact (~118%) on code block
    doc = panel.text_edit.document()
    body_block = doc.findBlockByNumber(2)
    code_block = doc.findBlockByNumber(10)
    assert body_block.blockFormat().lineHeight() == 145.0
    assert code_block.blockFormat().lineHeight() == 118.0
    assert panel.read_button.sizePolicy().horizontalPolicy() == QtWidgets.QSizePolicy.Policy.Fixed

    # Toggle Reading View: higher line-height (~158%) and balanced horizontal centering on wide screen
    panel.read_button.setChecked(True)
    app.processEvents()
    body_block_r = panel.text_edit.document().findBlockByNumber(2)
    assert body_block_r.blockFormat().lineHeight() == 158.0
    margins = panel.text_edit.viewportMargins()
    assert margins.left() > 0 and margins.right() > 0
    assert abs(margins.left() - margins.right()) <= 1
    # Original text preserved for Copy All even in reading mode
    assert panel._original == sample

    # NoWrap disables viewport margins so code/tables can scroll horizontally
    panel._toggle_wrap()
    app.processEvents()
    nowrap_margins = panel.text_edit.viewportMargins()
    assert (nowrap_margins.left(), nowrap_margins.right()) == (0, 0)

    # Log panel remains QPlainTextEdit and untouched by reading typography
    log_panel = SearchableTextPanel(empty_text='empty', theme=theme, tr=tr, log=True)
    assert isinstance(log_panel.text_edit, QtWidgets.QPlainTextEdit)
    log_panel.set_text('line 1\nline 2')
    assert log_panel.plain_text() == 'line 1\nline 2'

    panel.deleteLater()
    log_panel.deleteLater()
    app.processEvents()


def test_reading_continuity_preserves_selection_and_search_across_zoom_and_theme() -> None:
    app = _get_app()
    light = build_theme('classic', 100, theme_mode='light', follow_system=False)
    dark = build_theme('classic', 100, theme_mode='dark', follow_system=False)
    tr = lambda key, **kw: i18n_text('zh-CN', key, **kw)

    panel = SearchableTextPanel(empty_text='empty', theme=light, tr=tr, log=False)
    panel.enable_reading_tools()
    panel.add_reading_switch(False)
    panel.set_text('系统思维与知识卡片。\n\n第二段再次提到系统思维与反馈回路。')

    # Active search + manual selection
    panel.search_edit.setText('系统思维')
    panel.find_text()
    assert len(panel._matches) == 2

    cursor = panel.text_edit.textCursor()
    cursor.setPosition(12)
    cursor.setPosition(20, QtGui.QTextCursor.MoveMode.KeepAnchor)
    panel.text_edit.setTextCursor(cursor)
    selected_before = panel.text_edit.textCursor().selectedText()
    assert selected_before

    # Zoom preserves selection and search matches without emitting textChanged
    changed_events = []
    panel.text_edit.document().contentsChanged.connect(lambda: changed_events.append(1))
    panel._adjust_zoom(2)
    assert panel.text_edit.textCursor().selectedText() == selected_before
    assert len(panel._matches) == 2

    # Theme switch preserves selection and search matches
    panel.set_theme(dark)
    assert panel.text_edit.textCursor().selectedText() == selected_before
    assert len(panel._matches) == 2

    panel.deleteLater()
    app.processEvents()


def test_query_progress_panel_and_ctrl_shift_c_shortcut(tmp_path: Path, monkeypatch) -> None:
    app = _get_app()
    vault = tmp_path / 'vault'
    vault.mkdir()
    (vault / 'a.md').write_text('# A\n\nBody text', encoding='utf-8')
    data_root = tmp_path / 'data'
    cfg = AppConfig(
        vault_path=str(vault),
        vault_paths=[str(vault)],
        md_selected_vault_paths=[str(vault)],
        data_root=str(data_root),
        ui_theme='classic',
        ui_theme_mode='light',
        ui_follow_system_theme=False,
        ui_scale_percent=100,
        ui_language='zh-CN',
    )
    paths = ensure_data_paths(data_root, str(vault))
    save_config(cfg, paths)
    theme = build_theme('classic', 100, theme_mode='light', follow_system=False)
    apply_application_style(app, theme, tooltips_enabled=True)

    win = MainWindow(config=cfg, paths=paths, theme=theme, language_code='zh-CN', version='0.7.2')
    qw = win.query_workspace
    try:
        # Idle -> progress panel hidden
        assert qw.query_progress_panel.isHidden()

        # Running -> progress panel visible with determinate bar & multi-vault info
        qw._busy = True
        qw._cancelling = False
        qw._query_started_monotonic = time.monotonic() - 3.5
        qw._query_progress_payload = {
            'overall_percent': 65.0,
            'stage_status': 'rerank',
            'vault_index': 2,
            'vault_total': 2,
        }
        qw._refresh_query_status_banner()
        assert not qw.query_progress_panel.isHidden()
        assert '重排' in qw.query_progress_title.text()
        assert '知识库 2/2' in qw.query_progress_detail.text()
        assert qw.query_progress_bar.maximum() == 100
        assert qw.query_progress_bar.value() == 65

        # Cancelling -> indeterminate bar
        qw._cancelling = True
        qw._refresh_query_status_banner()
        assert qw.query_progress_bar.minimum() == 0 and qw.query_progress_bar.maximum() == 0
        assert '取消' in qw.query_progress_title.text()

        # Ctrl+Shift+C blocked while busy, works when idle
        copied_calls = []
        monkeypatch.setattr(qw, 'copy_current_context', lambda: copied_calls.append(1))
        win.layout_controls.copy_context()
        assert copied_calls == []

        qw._busy = False
        qw._cancelling = False
        qw._refresh_query_status_banner()
        assert qw.query_progress_panel.isHidden()

        win.layout_controls.copy_context()
        assert copied_calls == [1]
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


def test_reading_position_preserved_for_long_single_paragraph_multi_paragraph_and_chinese() -> None:
    app = _get_app()
    light = build_theme('classic', 100, theme_mode='light', follow_system=False)
    dark = build_theme('classic', 100, theme_mode='dark', follow_system=False)
    tr = lambda key, **kw: i18n_text('zh-CN', key, **kw)

    # 1. GPT exact repro: 650x350, single long paragraph ('long paragraph ' * 1100), scroll to middle, switch theme
    panel = SearchableTextPanel(empty_text='empty', theme=light, tr=tr, log=False)
    panel.enable_reading_tools()
    panel.add_reading_switch(False)
    panel.resize(650, 350)
    panel.show()
    single_para = 'long paragraph ' * 1100
    panel.set_text(single_para)
    app.processEvents()

    vbar = panel.text_edit.verticalScrollBar()
    assert vbar.maximum() > 500
    vbar.setValue(vbar.maximum() // 2)
    app.processEvents()
    before_pos = panel.text_edit.cursorForPosition(QtCore.QPoint(4, 4)).position()
    assert before_pos > 4000

    # Set a manual selection inside the long paragraph
    sel_cur = panel.text_edit.textCursor()
    sel_cur.setPosition(before_pos + 10)
    sel_cur.setPosition(before_pos + 30, QtGui.QTextCursor.MoveMode.KeepAnchor)
    panel.text_edit.setTextCursor(sel_cur)
    selected_before = panel.text_edit.textCursor().selectedText()

    # Switch theme at same scale -> exact scroll position preserved (must NOT jump to 0!)
    panel.set_theme(dark)
    app.processEvents()
    after_theme_pos = panel.text_edit.cursorForPosition(QtCore.QPoint(4, 4)).position()
    assert abs(after_theme_pos - before_pos) <= 40, f'Expected ~{before_pos}, got {after_theme_pos}'
    assert panel.text_edit.textCursor().selectedText() == selected_before

    # Zoom in (+2pt) on single long paragraph -> must stay near same visible char offset, NOT jump to 0
    panel._adjust_zoom(2)
    app.processEvents()
    after_zoom_pos = panel.text_edit.cursorForPosition(QtCore.QPoint(4, 4)).position()
    assert abs(after_zoom_pos - before_pos) <= 250, f'Zoom jumped: {before_pos} -> {after_zoom_pos}'
    assert panel.text_edit.textCursor().selectedText() == selected_before

    # Toggle Reading View on single long paragraph -> must stay near visible char offset
    panel.read_button.setChecked(True)
    app.processEvents()
    after_reading_pos = panel.text_edit.cursorForPosition(QtCore.QPoint(4, 4)).position()
    assert abs(after_reading_pos - after_zoom_pos) <= 400, f'Reading toggle jumped: {after_zoom_pos} -> {after_reading_pos}'

    # 2. Long Chinese multi-paragraph text: scroll to middle, switch theme & zoom
    panel.read_button.setChecked(False)
    panel._adjust_zoom(0)
    zh_long = '\n\n'.join(
        f'## 第{i}节 知识系统与反馈回路\n' + ('这是一段用于测试中文长文连续阅读位置恢复的正文内容。' * 12)
        for i in range(1, 35)
    )
    panel.set_text(zh_long)
    app.processEvents()
    vbar.setValue(vbar.maximum() // 2)
    app.processEvents()
    zh_before = panel.text_edit.cursorForPosition(QtCore.QPoint(4, 4)).position()
    assert zh_before > 1000
    panel.set_theme(light)
    app.processEvents()
    zh_after_theme = panel.text_edit.cursorForPosition(QtCore.QPoint(4, 4)).position()
    assert abs(zh_after_theme - zh_before) <= 40
    panel._adjust_zoom(2)
    app.processEvents()
    zh_after_zoom = panel.text_edit.cursorForPosition(QtCore.QPoint(4, 4)).position()
    assert abs(zh_after_zoom - zh_before) <= 250

    # 3. Log panel (QPlainTextEdit): scroll position preserved across theme switch
    log_panel = SearchableTextPanel(empty_text='empty', theme=light, tr=tr, log=True)
    log_panel.resize(650, 350)
    log_panel.show()
    log_panel.set_text('\n'.join(f'12:00:{i % 60:02d}  Log line #{i}' for i in range(300)))
    app.processEvents()
    log_vbar = log_panel.text_edit.verticalScrollBar()
    assert log_vbar.maximum() > 50
    log_mid = log_vbar.maximum() // 2
    log_vbar.setValue(log_mid)
    app.processEvents()
    log_panel.set_theme(dark)
    app.processEvents()
    assert abs(log_vbar.value() - log_mid) <= 2

    panel.deleteLater()
    log_panel.deleteLater()
    app.processEvents()


def test_reading_view_toggle_preserves_or_clears_selection_safely_with_and_without_search() -> None:
    app = _get_app()
    theme = build_theme('classic', 100, theme_mode='light', follow_system=False)
    tr = lambda key, **kw: i18n_text('zh-CN', key, **kw)

    panel = SearchableTextPanel(empty_text='empty', theme=theme, tr=tr, log=False)
    panel.enable_reading_tools()
    panel.add_reading_switch(False)
    panel.resize(700, 400)
    panel.show()

    def _select_substring(needle: str, occurrence: int = 0) -> str:
        full = panel.text_edit.toPlainText()
        pos = -1
        for _ in range(occurrence + 1):
            pos = full.find(needle, pos + 1)
            assert pos >= 0
        cur = panel.text_edit.textCursor()
        cur.setPosition(pos)
        cur.setPosition(pos + len(needle), QtGui.QTextCursor.MoveMode.KeepAnchor)
        panel.text_edit.setTextCursor(cur)
        return panel.text_edit.textCursor().selectedText()

    # 1. GPT exact repro: unchanged display text, active search on 2nd match, manual selection elsewhere
    plain_doc = (
        '第一处出现目标关键词在这里。\n\n'
        '这里是用户真正想复制的独立正文段落。\n\n'
        '第二处出现目标关键词在末尾。'
    )
    panel.set_text(plain_doc)
    app.processEvents()
    panel.search_edit.setText('目标关键词')
    panel.find_text()
    assert len(panel._matches) == 2
    panel.find_next()
    assert panel._current_match_index == 1

    manual_sel = _select_substring('用户真正想复制的独立正文段落')
    assert manual_sel == '用户真正想复制的独立正文段落'

    # Toggle Reading View ON: manual selection MUST stay intact (not replaced by match #0!), match index stays 1
    panel.read_button.setChecked(True)
    app.processEvents()
    assert panel.text_edit.textCursor().selectedText() == '用户真正想复制的独立正文段落'
    assert panel._active_search == '目标关键词'
    assert panel._current_match_index == 1
    assert len(panel.text_edit.extraSelections()) == 3  # 2 matches + 1 current highlight

    # Toggle back to Source: manual selection and 2nd match index still intact
    panel.read_button.setChecked(False)
    app.processEvents()
    assert panel.text_edit.textCursor().selectedText() == '用户真正想复制的独立正文段落'
    assert panel._active_search == '目标关键词'
    assert panel._current_match_index == 1

    # 2. Without search: manual selection preserved cleanly across Reading View toggle
    panel.search_edit.clear()
    panel.find_text()
    assert panel._active_search == ''
    _select_substring('独立正文段落')
    panel.read_button.setChecked(True)
    app.processEvents()
    assert panel.text_edit.textCursor().selectedText() == '独立正文段落'
    panel.read_button.setChecked(False)
    app.processEvents()
    assert panel.text_edit.textCursor().selectedText() == '独立正文段落'

    # 3. Markdown link transformation: shifted unique selection maps accurately; unmappable/ambiguous clears safely
    md_doc = (
        '开头包含关键词和链接 [参考手册](https://example.com/very/long/path/guide.html) 以及说明。\n\n'
        '这里有一段唯一可定位的后缀文字，且再次出现关键词。\n\n'
        '重复词组 与 重复词组 在后面出现两次。'
    )
    panel.set_text(md_doc)
    app.processEvents()
    panel.search_edit.setText('关键词')
    panel.find_text()
    panel.find_next()
    assert panel._current_match_index == 1

    # 3a. Unique selection after transformed link -> accurately remapped despite shifted offsets
    _select_substring('唯一可定位的后缀文字')
    panel.read_button.setChecked(True)
    app.processEvents()
    assert panel.text_edit.textCursor().selectedText() == '唯一可定位的后缀文字'
    assert panel._current_match_index == 1

    # 3b. Selection on URL text that disappears in Reading View -> cleared (never selects search match!)
    panel.read_button.setChecked(False)
    app.processEvents()
    _select_substring('https://example.com/very/long/path/guide.html')
    panel.read_button.setChecked(True)
    app.processEvents()
    assert panel.text_edit.textCursor().selectedText() == ''
    assert panel._active_search == '关键词'
    assert panel._current_match_index == 1

    # 3c. Ambiguous repeated selection after shifted offset -> cleared rather than selecting wrong text
    panel.read_button.setChecked(False)
    app.processEvents()
    _select_substring('重复词组', occurrence=1)
    panel.read_button.setChecked(True)
    app.processEvents()
    assert panel.text_edit.textCursor().selectedText() == ''
    assert panel._current_match_index == 1

    # 4. UTF-16 supplementary-plane characters (Emoji, multiple Emoji, CJK Extension B),
    #    multi-line selections, and removed-URL colliding with body text
    def _select_substring_utf16(needle: str, occurrence: int = 0) -> str:
        full = panel.text_edit.toPlainText()
        pos = -1
        for _ in range(occurrence + 1):
            pos = full.find(needle, pos + 1)
            assert pos >= 0
        qt_start = len(full[:pos].encode('utf-16-le')) // 2
        qt_end = qt_start + (len(needle.encode('utf-16-le')) // 2)
        cur = panel.text_edit.textCursor()
        cur.setPosition(qt_start)
        cur.setPosition(qt_end, QtGui.QTextCursor.MoveMode.KeepAnchor)
        panel.text_edit.setTextCursor(cur)
        return panel.text_edit.textCursor().selectedText()

    # 4a. GPT exact repro: Emoji + Markdown link -> 'hello' MUST stay 'hello' (NOT ' hell')
    panel.read_button.setChecked(False)
    panel.search_edit.clear()
    panel.find_text()
    panel.set_text('😀 [link](url) hello world')
    app.processEvents()
    assert _select_substring_utf16('hello') == 'hello'
    panel.read_button.setChecked(True)
    app.processEvents()
    assert panel.text_edit.textCursor().selectedText() == 'hello'
    panel.read_button.setChecked(False)
    app.processEvents()
    assert panel.text_edit.textCursor().selectedText() == 'hello'

    # 4b. Multiple Emoji + CJK Extension B + multi-line selection across transformed link
    complex_doc = (
        '😀🚀🎉 扩展字𠀀𠀁 [参考](https://example.com/p) 前段说明\n'
        '跨行选区第一行😀与𠀂\n'
        '跨行选区第二行末尾'
    )
    panel.set_text(complex_doc)
    app.processEvents()
    expected_ml = '跨行选区第一行😀与𠀂\n跨行选区第二行末尾'
    assert _select_substring_utf16(expected_ml).replace('\u2029', '\n') == expected_ml
    panel.read_button.setChecked(True)
    app.processEvents()
    assert panel.text_edit.textCursor().selectedText().replace('\u2029', '\n') == expected_ml
    panel.read_button.setChecked(False)
    app.processEvents()
    assert panel.text_edit.textCursor().selectedText().replace('\u2029', '\n') == expected_ml

    # 4c. Removed URL text identical to another word in body -> MUST clear, NEVER jump to the other word!
    panel.set_text('😀 查看 [文档](same_token) 以及正文里的 same_token 结束')
    app.processEvents()
    assert _select_substring_utf16('same_token', occurrence=0) == 'same_token'
    panel.read_button.setChecked(True)
    app.processEvents()
    assert panel.text_edit.textCursor().selectedText() == ''

    panel.deleteLater()
    app.processEvents()


def test_visual_matrix_themes_scales_and_languages_smoke(tmp_path: Path) -> None:
    app = _get_app()
    vault = tmp_path / 'vault'
    vault.mkdir()
    (vault / 'sample.md').write_text('# Title\n\nContent', encoding='utf-8')
    data_root = tmp_path / 'data'

    matrix = [
        ('classic', 'light', 80, 'zh-CN', (1366, 768)),
        ('classic', 'dark', 125, 'en', (1920, 1080)),
        ('sepia', 'light', 150, 'zh-CN', (1920, 1080)),
        ('sepia', 'dark', 200, 'zh-CN', (2560, 1440)),
        ('solarized', 'light', 100, 'en', (1366, 768)),
        ('solarized', 'dark', 100, 'zh-CN', (1440, 900)),
    ]
    for theme_id, mode, scale, lang, (w, h) in matrix:
        cfg = AppConfig(
            vault_path=str(vault),
            vault_paths=[str(vault)],
            md_selected_vault_paths=[str(vault)],
            data_root=str(data_root),
            ui_theme=theme_id,
            ui_theme_mode=mode,
            ui_follow_system_theme=False,
            ui_scale_percent=scale,
            ui_language=lang,
        )
        paths = ensure_data_paths(data_root, str(vault))
        save_config(cfg, paths)
        theme = build_theme(theme_id, scale, theme_mode=mode, follow_system=False)
        apply_application_style(app, theme, tooltips_enabled=True)
        win = MainWindow(config=cfg, paths=paths, theme=theme, language_code=lang, version='0.7.2')
        win.resize(w, h)
        win.show()
        app.processEvents()

        qw = win.query_workspace
        # 1. Query tab controls: valid sizes, no overlap, within window bounds
        win.main_tabs.setCurrentIndex(0)
        app.processEvents()
        assert qw.query_edit.width() >= 200 and qw.query_edit.height() >= 24
        row_buttons = [
            btn for btn in (
                qw.search_button,
                qw.query_status_button,
                qw.history_button,
                qw.search_controls_toggle_button,
            )
            if not btn.isHidden()
        ]
        rects = []
        for btn in row_buttons:
            assert btn.width() > 0 and btn.height() > 0
            assert btn.width() >= btn.minimumSizeHint().width() - 2
            top_left = btn.mapTo(win, QtCore.QPoint(0, 0))
            rect = QtCore.QRect(top_left, btn.size())
            assert rect.right() <= win.width() + 4, f'{theme_id}/{scale}/{lang} button overflow: {rect}'
            for prev in rects:
                assert not rect.intersects(prev), f'{theme_id}/{scale}/{lang} button overlap: {rect} vs {prev}'
            rects.append(rect)

        # 2. Results & reading tab: table & reader have reasonable usable space
        qw.results_model.set_results([
            SearchHit(score=88.0, title='Demo', anchor='H1', source_path='sample.md', rendered_text='# Demo\n\nText', chunk_id='c1')
        ])
        win.main_tabs.setCurrentIndex(1)
        qw.views.mode.setCurrentIndex(2)
        app.processEvents()
        assert qw.table_view.width() >= int(w * 0.5) and qw.table_view.height() >= 80
        assert qw.preview_panel.text_edit.width() >= int(w * 0.4) and qw.preview_panel.text_edit.height() >= 80

        win.close()
        win.deleteLater()
        app.processEvents()
