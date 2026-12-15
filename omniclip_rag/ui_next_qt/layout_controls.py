"""Window-local shortcuts and display-only preferences."""
from PySide6 import QtCore, QtGui, QtWidgets


def shortcut(widget, key, action):
    binding = QtGui.QShortcut(QtGui.QKeySequence(key), widget)
    binding.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
    binding.activated.connect(action)


class LayoutControls(QtCore.QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        w = self.w = window.query_workspace
        self.config = window.config_workspace
        self.config.reset_layout.clicked.connect(self.reset)
        shortcut(window, 'Ctrl+K', self.focus_query)
        shortcut(window, 'Ctrl+Shift+C', self.copy_context)
        for key in ('Ctrl+Return', 'Ctrl+Enter'):
            shortcut(w.query_edit, key, w.search_and_copy)
        for panel, step in ((w.preview_panel, w._step_preview), (w.context_panel, w._step_context)):
            shortcut(panel, 'Alt+Up', lambda move=step: move(-1))
            shortcut(panel, 'Alt+Down', lambda move=step: move(1))
        for panel in (w.preview_panel, w.context_panel, w.log_panel):
            shortcut(panel, 'Ctrl+F', lambda p=panel: self.focus_find(p))
            shortcut(panel, 'F3', panel.find_next)
            shortcut(panel, 'Shift+F3', panel.find_previous)
        shortcut(w.views.search, 'Esc', w.views.search.clear)
        shortcut(w.table_view, 'Ctrl+F', w.views.search.setFocus)
        w.results_splitter.handle(1).installEventFilter(self)
        w.outline.splitter.handle(1).installEventFilter(self)
        self.load()

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Type.MouseButtonDblClick:
            if obj is self.w.results_splitter.handle(1):
                self.w.results_splitter.setSizes(self.w.default_results_splitter_sizes())
            else:
                self.w.outline.splitter.setSizes([240, 720])
            return True
        return False

    def focus_query(self):
        self.window.main_tabs.setCurrentWidget(self.w)
        self.w.query_edit.setFocus()
        self.w.query_edit.selectAll()

    def copy_context(self):
        if self.w._busy:
            return
        self.w.copy_current_context()

    @staticmethod
    def focus_find(panel):
        panel.search_edit.setFocus()
        panel.search_edit.selectAll()

    def settings(self):
        return QtCore.QSettings(str(self.window._paths.global_root / 'desktop-layout.ini'),
                                QtCore.QSettings.Format.IniFormat)

    def save(self):
        prefs = self.settings()
        w = self.w
        prefs.setValue('mode', w.views.mode.currentIndex())
        prefs.setValue('tab', self.config.sub_tabs.currentIndex())
        prefs.setValue('outline', int(w.outline.toggle.isChecked()))
        if w.outline.width() > 0 and w.outline.toggle.isChecked():
            prefs.setValue('width', w.outline.width())
        for i in range(w.results_model.columnCount()):
            prefs.setValue(f'column{i}', w.table_view.columnWidth(i))
        for key, panel in (('preview', w.preview_panel), ('context', w.context_panel)):
            prefs.setValue(key, panel._zoom)
            prefs.setValue(key + 'Reading', int(panel.read_button.isChecked()))
        prefs.sync()
        if prefs.status() != QtCore.QSettings.Status.NoError:
            w.append_external_log('Layout save failed' if w._en else '布局保存失败')

    def load(self):
        prefs = self.settings()
        w = self.w

        def number(key, low, high, default=0):
            try:
                n = int(prefs.value(key, default))
                return n if low <= n <= high else default
            except (TypeError, ValueError, OverflowError):
                return default

        w.views.mode.setCurrentIndex(number('mode', 0, 2))
        self.config.sub_tabs.setCurrentIndex(number('tab', 0, self.config.sub_tabs.count() - 1))
        w.outline.toggle.setChecked(bool(number('outline', 0, 1)))
        w.outline.splitter.setSizes([number('width', 90, 800, 240), 720])
        for i in range(w.results_model.columnCount()):
            w.table_view.setColumnWidth(i, number(f'column{i}', 40, 1600, w.table_view.columnWidth(i)))
        for key, panel in (('preview', w.preview_panel), ('context', w.context_panel)):
            panel._zoom = number(key, -3, 12)
            panel._apply_reading_font()
            panel.read_button.setChecked(bool(number(key + 'Reading', 0, 1)))

    def reset(self):
        w = self.w
        w.focus_reader.setChecked(False)
        w.views.mode.setCurrentIndex(0)
        w._refresh_results_columns()
        w.outline.toggle.setChecked(False)
        w.outline.splitter.setSizes([240, 720])
        w.results_splitter.setSizes(w.default_results_splitter_sizes())
        w._search_controls_collapsed = False
        w._apply_search_controls_collapsed()
        self.window._header_collapsed = False
        self.window._refresh_header_collapsed()
        for panel in (w.context_panel, w.preview_panel):
            panel._adjust_zoom(0)
        self.save()
        self.window.statusBar().showMessage('Layout reset' if w._en else '已重置界面布局', 2500)
