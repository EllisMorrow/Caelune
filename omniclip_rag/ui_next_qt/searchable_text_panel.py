from __future__ import annotations

import re

from PySide6 import QtCore, QtGui, QtWidgets

from .theme import ThemeState


class _ReadingEditor(QtWidgets.QTextEdit):
    reading_width = None

    def wheelEvent(self, event):
        if event.modifiers() == QtCore.Qt.KeyboardModifier.ControlModifier and hasattr(self, 'zoom_reader'):
            self.zoom_reader(1 if event.angleDelta().y() > 0 else -1)
            event.accept()
            return
        super().wheelEvent(event)

    def resizeEvent(self, event):
        if self.reading_width is not None:
            self.setViewportMargins(0, 0, max(0, self.width() - self.reading_width), 0)
        super().resizeEvent(event)

        self.update_scroll_margin()

    def update_scroll_margin(self):
        # Leave enough scroll range to put even the final heading at the top.
        frame = self.document().rootFrame()
        fmt = frame.frameFormat()
        fmt.setBottomMargin(max(0, self.viewport().height()))
        frame.setFrameFormat(fmt)

    def firstVisibleBlock(self):
        return self.cursorForPosition(QtCore.QPoint(1, 1)).block()

    def align_block_to_top(self, block: QtGui.QTextBlock) -> None:
        self.setTextCursor(QtGui.QTextCursor(block))
        rect = self.document().documentLayout().blockBoundingRect(block)
        self.verticalScrollBar().setValue(round(rect.top()))

    def indent_lists(self):
        self.update_scroll_margin()
        document = self.document()
        metrics = QtGui.QFontMetricsF(document.defaultFont())
        cursor = QtGui.QTextCursor(document)
        cursor.beginEditBlock()
        block = document.firstBlock()
        while block.isValid():
            match = re.match(r'^[ \t]*[-+*•][ \t]+', block.text())
            if match:
                width = metrics.horizontalAdvance(match.group(), document.defaultTextOption())
                fmt = block.blockFormat()
                fmt.setLeftMargin(width)
                fmt.setTextIndent(-width)
                cursor.setPosition(block.position())
                cursor.setBlockFormat(fmt)
            block = block.next()
        cursor.endEditBlock()


class _ReadingHighlighter(QtGui.QSyntaxHighlighter):
    def __init__(self, document, color):
        super().__init__(document)
        self.color = color
        self.headings = ()
        self.reading = False

    def highlightBlock(self, text):
        if self.reading:
            fence = text.lstrip().startswith(('~~~', chr(96) * 3))
            code = self.previousBlockState() == 1
            self.setCurrentBlockState(int(code != fence))
            if code or fence:
                fmt = QtGui.QTextCharFormat()
                fmt.setFontFamilies([QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont).family()])
                self.setFormat(0, self.currentBlock().length() - 1, fmt)
                return
            if text.startswith('>'):
                fmt = QtGui.QTextCharFormat()
                fmt.setFontItalic(True)
                self.setFormat(0, self.currentBlock().length() - 1, fmt)
            if len(text) < 8192:
                for match in re.finditer(r'\*\*[^*]+\*\*|\[[^\]]+\](?:\([^)]+\))?', text):
                    fmt = QtGui.QTextCharFormat()
                    if match.group().startswith('*'):
                        fmt.setFontWeight(QtGui.QFont.Weight.Bold)
                    else:
                        fmt.setFontUnderline(True)
                    start = len(text[:match.start()].encode('utf-16-le')) // 2
                    self.setFormat(start, len(match.group().encode('utf-16-le')) // 2, fmt)
        if re.match(r'^#{2,6}\s', text) or text.startswith(('# ', '笔记片段', 'Note fragment ')) or text in self.headings:
            fmt = QtGui.QTextCharFormat()
            fmt.setFontWeight(QtGui.QFont.Weight.DemiBold)
            fmt.setForeground(QtGui.QColor(self.color))
            self.setFormat(0, self.currentBlock().length() - 1, fmt)


class _TimestampHighlighter(QtGui.QSyntaxHighlighter):
    def __init__(self, document, color):
        super().__init__(document)
        self.color = color

    def highlightBlock(self, text):
        prefix = re.match(r'^(?:#\d+  )?\d{2}:\d{2}:\d{2}  ', text)
        if prefix:
            fmt = QtGui.QTextCharFormat()
            fmt.setForeground(QtGui.QColor(self.color))
            self.setFormat(0, prefix.end(), fmt)
            fmt.setFontWeight(QtGui.QFont.Weight.DemiBold)
            fmt.clearForeground()
            self.setFormat(prefix.end(), self.currentBlock().length() - 1 - prefix.end(), fmt)


class SearchableTextPanel(QtWidgets.QWidget):
    def __init__(self, *, empty_text: str, theme: ThemeState, tr, log: bool = False, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self._tr = tr
        self._active_search = ''
        self._matches: list[tuple[int, int]] = []
        self._current_match_index = -1
        self._empty_text = empty_text
        self._zoom = 0
        self._reading_actions = []
        self._reading_buttons = []
        self._original = ''
        self._reading = False
        self.populate_context_menu = None
        self._highlighter = None
        self._timestamps = None

        root_layout = QtWidgets.QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(10)

        self.header_widget = QtWidgets.QWidget(self)
        self.header_layout = QtWidgets.QHBoxLayout(self.header_widget)
        self.header_layout.setContentsMargins(0, 0, 0, 0)
        self.header_layout.setSpacing(8)
        self.header_widget.setVisible(False)
        root_layout.addWidget(self.header_widget)

        self.text_edit = QtWidgets.QPlainTextEdit(self) if log else _ReadingEditor(self)
        self.text_edit.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.text_edit.customContextMenuRequested.connect(self._show_menu)
        self.text_edit.setObjectName('SearchableTextBody')
        self.text_edit.setReadOnly(True)
        self.text_edit.setPlainText(empty_text)
        self.text_edit.setLineWrapMode(self.text_edit.LineWrapMode.WidgetWidth)
        root_layout.addWidget(self.text_edit, 1)

        footer = QtWidgets.QWidget(self)
        footer_layout = QtWidgets.QHBoxLayout(footer)
        footer_layout.setContentsMargins(0, 0, 0, 0)
        footer_layout.setSpacing(8)
        root_layout.addWidget(footer)

        self.footer_layout = footer_layout
        footer_layout.addStretch(1)

        self.search_status_label = QtWidgets.QLabel(self._tr('text_search_empty'), footer)
        self.search_status_label.setProperty('role', 'muted')
        footer_layout.addWidget(self.search_status_label)

        self.search_edit = QtWidgets.QLineEdit(footer)
        self.search_edit.setObjectName('InlineSearchInput')
        self.search_edit.setMinimumWidth(220)
        self.search_edit.installEventFilter(self)
        self.search_edit.textEdited.connect(lambda _: self._reset_search_state(reapply=False))
        footer_layout.addWidget(self.search_edit)

        self.search_button = QtWidgets.QPushButton(self._tr('text_search_button'), footer)
        self.search_button.clicked.connect(self.find_text)
        footer_layout.addWidget(self.search_button)

        self.next_button = QtWidgets.QPushButton(self._tr('text_search_next'), footer)
        self.next_button.clicked.connect(self.find_next)
        footer_layout.addWidget(self.next_button)

    def add_footer_action(self, label, callback):
        button = QtWidgets.QPushButton(label, self)
        button.clicked.connect(callback)
        self.footer_layout.insertWidget(len(self._reading_actions), button)
        self._reading_actions.append((label, callback))
        self._reading_buttons.append(button)
        return button

    def compact_footer(self, compact, en):
        if not hasattr(self, 'zoom_menu'):
            self.zoom_menu = QtWidgets.QPushButton('Zoom' if en else '字号')
            menu = QtWidgets.QMenu(self.zoom_menu)
            for label, callback in self._reading_actions[:3]:
                menu.addAction(label, callback)
            self.zoom_menu.setMenu(menu)
            self.footer_layout.insertWidget(0, self.zoom_menu)
        self.zoom_menu.setVisible(compact)
        for button in self._reading_buttons[:3]:
            button.setVisible(not compact)
        self.search_edit.setMinimumWidth(90 if compact else 180)

    def enable_timestamps(self):
        self._timestamps = _TimestampHighlighter(self.text_edit.document(), self._theme.colors['muted'])

    def enable_reading_tools(self):
        self.text_edit.setAcceptRichText(False)
        self._highlighter = _ReadingHighlighter(self.text_edit.document(), self._theme.colors['ink'])
        self._highlighter.headings = (self._tr('preview_excerpt_label'), self._tr('preview_full_label'))
        self.add_footer_action(self._tr('reader_smaller'), lambda: self._adjust_zoom(-1))
        self.add_footer_action(self._tr('reader_larger'), lambda: self._adjust_zoom(1))
        self.add_footer_action(self._tr('reader_reset'), lambda: self._adjust_zoom(0))
        self._apply_reading_font()

    def add_reading_switch(self, en):
        self._en = en
        self.text_edit.zoom_reader = self._adjust_zoom
        self.read_button = QtWidgets.QPushButton('Reading view' if en else '阅读视图')
        self.read_button.setCheckable(True)
        self.header_layout.addWidget(self.read_button)
        self.set_header_visible(True)

        def switch(enabled):
            line = self.text_edit.firstVisibleBlock().blockNumber() + 1
            self._reading = enabled
            self.set_text(self._original or self.text_edit.toPlainText())
            self.scroll_to_line(line)
        self.read_button.toggled.connect(switch)

    def _adjust_zoom(self, delta):
        line = self.text_edit.firstVisibleBlock().blockNumber() + 1
        self._zoom = max(-3, min(12, self._zoom + delta)) if delta else 0
        self._apply_reading_font()
        self.scroll_to_line(line)

    def _apply_reading_font(self):
        font = QtWidgets.QApplication.font()
        font.setPointSize(max(9, font.pointSize() + (1 if self._highlighter else 0) + self._zoom))
        self.text_edit.document().setDefaultFont(font)
        self.text_edit.setFont(font)
        self.text_edit.setStyleSheet(f'font-size: {font.pointSize()}pt;')
        if self._highlighter is not None:
            self.text_edit.indent_lists()
            self.text_edit.reading_width = int(font.pointSize() * 78)
            self.text_edit.setViewportMargins(
                0, 0, max(0, self.text_edit.width() - self.text_edit.reading_width), 0,
            )

    def _show_menu(self, point):
        menu = self.text_edit.createStandardContextMenu()
        menu.addSeparator()
        menu.addAction(self._tr('reader_copy_all'), lambda: QtWidgets.QApplication.clipboard().setText(self._original if self._reading else self.plain_text()))
        menu.addAction(self._tr('reader_wrap'), self._toggle_wrap)
        menu.addAction(self._tr('reader_find'), self.search_edit.setFocus)
        for label, callback in self._reading_actions:
            menu.addAction(label, callback)
        if self.populate_context_menu is not None:
            self.populate_context_menu(menu)
        menu.exec(self.text_edit.viewport().mapToGlobal(point))

    def _toggle_wrap(self):
        mode = self.text_edit.LineWrapMode
        self.text_edit.setLineWrapMode(mode.NoWrap if self.text_edit.lineWrapMode() == mode.WidgetWidth else mode.WidgetWidth)

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if watched is self.search_edit and event.type() == QtCore.QEvent.Type.KeyPress:
            key = event.key()
            if key in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
                query = self.search_edit.text().strip()
                if not query:
                    self.find_text()
                    return True
                if self._active_search == query and self._matches:
                    if event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier:
                        self.find_previous()
                    else:
                        self.find_next()
                else:
                    self.find_text()
                return True
            if key == QtCore.Qt.Key.Key_Escape:
                self.search_edit.clearFocus()
                self.text_edit.setFocus()
                return True
        return super().eventFilter(watched, event)

    def set_theme(self, theme: ThemeState) -> None:
        self._theme = theme
        vbar = self.text_edit.verticalScrollBar()
        scroll_value = vbar.value() if vbar is not None else 0
        self._apply_reading_font()
        if self._highlighter is not None:
            self._highlighter.color = theme.colors['ink']
            self._highlighter.rehighlight()
        if self._timestamps is not None:
            self._timestamps.color = theme.colors['muted']
            self._timestamps.rehighlight()
        self._apply_highlights(navigate=False)
        if vbar is not None:
            vbar.setValue(scroll_value)

    def set_header_visible(self, visible: bool) -> None:
        self.header_widget.setVisible(visible)

    def set_text(self, text_value: str) -> None:
        if self._highlighter:
            self._original = text_value
            if hasattr(self, 'read_button'):
                too_large = len(text_value) > 500_000
                self.read_button.setEnabled(not too_large)
                if too_large:
                    self.read_button.setText('Large text · source' if self._en else '大文本 · 原文')
                else:
                    self.read_button.setText(('Source' if self._en else '查看原文') if self._reading else ('Reading view' if self._en else '阅读视图'))
            # Plain text only. Never interpret HTML or fetch a link/image.
            self._highlighter.reading = self._reading and len(text_value) <= 500_000
            if self._highlighter.reading:
                lines = text_value.split('\n')
                code = False
                for i, line in enumerate(lines):
                    if line.lstrip().startswith((chr(96) * 3, '~~~')):
                        code = not code
                    elif not code and len(line) < 8192:
                        line = re.sub(r'!\[([^\]]*)\]\([^)]+\)', r'[Image · \1]', line)
                        line = re.sub(r'(?<!\!)\[([^\]]+)\]\([^)]+\)', r'[\1]', line)
                        lines[i] = '────────────' if line == '---' else line
                text_value = '\n'.join(lines)
        self.text_edit.setPlainText(text_value or self._empty_text)
        if self._highlighter:
            self.text_edit.indent_lists()
        self._reset_search_state(reapply=bool(self._active_search))

    def append_text(self, text_value: str) -> None:
        if self.text_edit.document().isEmpty() or (self.text_edit.blockCount() == 1 and self.text_edit.toPlainText() == self._empty_text):
            self.set_text(text_value)
            return
        scrollbar = self.text_edit.verticalScrollBar()
        position = scrollbar.value()
        follow = position == scrollbar.maximum() and not self._active_search
        match_index = self._current_match_index
        self.text_edit.appendPlainText(text_value)
        if self._active_search:
            self._matches = self._match_offsets(self._active_search)
            self._current_match_index = min(max(match_index, 0), len(self._matches) - 1)
            self._apply_highlights(navigate=False)
        scrollbar.setValue(scrollbar.maximum() if follow else position)

    def plain_text(self) -> str:
        text_value = self.text_edit.toPlainText()
        return '' if text_value == self._empty_text else text_value

    def clear(self) -> None:
        self.set_text(self._empty_text)

    def find_text(self) -> None:
        query = self.search_edit.text().strip()
        if not query:
            self._reset_search_state(reapply=False)
            self.search_status_label.setText(self._tr('text_search_empty'))
            return
        self._active_search = query
        self._matches = self._match_offsets(query)
        self._current_match_index = 0 if self._matches else -1
        self._apply_highlights()

    def find_previous(self):
        if not self._matches or self.search_edit.text().strip() != self._active_search:
            self.find_text()
        if self._matches:
            self._current_match_index = (self._current_match_index - 1) % len(self._matches)
            self._apply_highlights()

    def find_next(self) -> None:
        query = self.search_edit.text().strip()
        if not query:
            self.search_status_label.setText(self._tr('text_search_empty'))
            return
        if not self._matches or query != self._active_search:
            self.find_text()
            return
        self._current_match_index = (self._current_match_index + 1) % len(self._matches)
        self._apply_highlights()

    def scroll_to_line(self, line_no: int) -> None:
        block = self.text_edit.document().findBlockByNumber(max(line_no - 1, 0))
        if not block.isValid():
            return
        self.text_edit.align_block_to_top(block)

    def _reset_search_state(self, *, reapply: bool) -> None:
        self._active_search = ''
        self._matches = []
        self._current_match_index = -1
        self.search_status_label.setText(self._tr('text_search_empty'))
        if reapply and self.search_edit.text().strip():
            self.find_text()
        else:
            self.text_edit.setExtraSelections([])

    def _match_offsets(self, needle: str) -> list[tuple[int, int]]:
        document = self.text_edit.document()
        matches: list[tuple[int, int]] = []
        cursor = document.find(needle)
        while not cursor.isNull():
            matches.append((cursor.selectionStart(), cursor.selectionEnd()))
            cursor = document.find(needle, cursor)
        return matches

    def _selection(self, start: int, end: int, *, background: str) -> QtWidgets.QTextEdit.ExtraSelection:
        cursor = self.text_edit.textCursor()
        cursor.setPosition(start)
        cursor.setPosition(end, QtGui.QTextCursor.MoveMode.KeepAnchor)
        selection = QtWidgets.QTextEdit.ExtraSelection()
        selection.cursor = cursor
        fmt = QtGui.QTextCharFormat()
        fmt.setBackground(QtGui.QColor(background))
        fmt.setForeground(QtGui.QColor(self._theme.colors['ink']))
        selection.format = fmt
        return selection

    def _apply_highlights(self, *, navigate: bool = True) -> None:
        if not self._matches:
            self.text_edit.setExtraSelections([])
            if self.search_edit.text().strip():
                self.search_status_label.setText(self._tr('text_search_none'))
            return
        selections = [
            self._selection(start, end, background=self._theme.colors['accent_soft'])
            for start, end in self._matches
        ]
        current_index = max(self._current_match_index, 0)
        current_index = min(current_index, len(self._matches) - 1)
        current_start, current_end = self._matches[current_index]
        selections.append(self._selection(current_start, current_end, background=self._theme.colors['search_current_bg']))
        self.text_edit.setExtraSelections(selections)
        if navigate:
            cursor = self.text_edit.textCursor()
            cursor.setPosition(current_start)
            cursor.setPosition(current_end, QtGui.QTextCursor.MoveMode.KeepAnchor)
            self.text_edit.setTextCursor(cursor)
            self.text_edit.ensureCursorVisible()
        self.search_status_label.setText(self._tr('text_search_status', index=current_index + 1, total=len(self._matches)))
