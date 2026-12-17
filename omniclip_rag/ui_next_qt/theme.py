from __future__ import annotations

import sys
from dataclasses import dataclass

from PySide6 import QtCore, QtGui, QtWidgets

from ..config import normalize_ui_theme, normalize_ui_theme_mode, resolve_ui_theme_preferences
from .theme_palettes import (
    AMBER_DARK_COLORS,
    AMBER_DARK_SEMANTIC,
    AMBER_LIGHT_COLORS,
    AMBER_LIGHT_SEMANTIC,
    GRAPHITE_LIGHT_COLORS,
    GRAPHITE_LIGHT_SEMANTIC,
    NORD_DARK_COLORS,
    NORD_DARK_SEMANTIC,
    OCEAN_DARK_COLORS,
    OCEAN_DARK_SEMANTIC,
    OCEAN_LIGHT_COLORS,
    OCEAN_LIGHT_SEMANTIC,
    ROSE_DARK_COLORS,
    ROSE_DARK_SEMANTIC,
    ROSE_LIGHT_COLORS,
    ROSE_LIGHT_SEMANTIC,
    SAGE_DARK_COLORS,
    SAGE_DARK_SEMANTIC,
    SAGE_LIGHT_COLORS,
    SAGE_LIGHT_SEMANTIC,
    SEPIA_DARK_COLORS,
    SEPIA_DARK_SEMANTIC,
    TWILIGHT_DARK_COLORS,
    TWILIGHT_DARK_SEMANTIC,
    TWILIGHT_LIGHT_COLORS,
    TWILIGHT_LIGHT_SEMANTIC,
)

LIGHT_THEME_COLORS = {
    'bg': '#F5F7FA',
    'card': '#FFFFFF',
    'soft': '#EEF3F7',
    'soft_2': '#F8FAFC',
    'ink': '#16202A',
    'muted': '#667085',
    'accent': '#0F7B6C',
    'accent_dark': '#0B5D52',
    'accent_soft': '#E6F5F2',
    'danger': '#B54708',
    'danger_dark': '#93370D',
    'border': '#D7E0E8',
    'select': '#E3F4EF',
    'chip_ok_bg': '#E7F6EC',
    'chip_ok_fg': '#166534',
    'chip_warn_bg': '#FFF4DD',
    'chip_warn_fg': '#9A6700',
    'chip_neutral_bg': '#EEF3F7',
    'chip_neutral_fg': '#344054',
    'input_bg': '#FFFFFF',
    'input_fg': '#16202A',
    'input_border': '#D7E0E8',
    'secondary_active': '#E5ECF3',
    'tree_bg': '#FFFFFF',
    'tree_heading_bg': '#EEF3F7',
    'search_current_bg': '#FDE68A',
    'query_idle_bg': '#F3F6FA',
    'query_idle_fg': '#344054',
    'query_idle_border': '#D7E0E8',
    'query_running_bg': '#E6F5F2',
    'query_running_fg': '#0B5D52',
    'query_running_border': '#9BD8CB',
    'query_blocked_bg': '#FFF4DD',
    'query_blocked_fg': '#9A6700',
    'query_blocked_border': '#F2C97D',
    'query_done_bg': '#EAF2FF',
    'query_done_fg': '#1D4ED8',
    'query_done_border': '#A7C4FF',
}

DARK_THEME_COLORS = {
    'bg': '#0E1620',
    'card': '#16212C',
    'soft': '#1C2A38',
    'soft_2': '#101A24',
    'ink': '#E7F0F7',
    'muted': '#9CB1C4',
    'accent': '#2DB39B',
    'accent_dark': '#8AE7D8',
    'accent_soft': '#143B36',
    'danger': '#D66A4A',
    'danger_dark': '#F08A6D',
    'border': '#304152',
    'select': '#22483F',
    'chip_ok_bg': '#143B36',
    'chip_ok_fg': '#8AE7D8',
    'chip_warn_bg': '#4A3614',
    'chip_warn_fg': '#F6CB6B',
    'chip_neutral_bg': '#223141',
    'chip_neutral_fg': '#D0D8E2',
    'input_bg': '#0C141D',
    'input_fg': '#E7F0F7',
    'input_border': '#425567',
    'secondary_active': '#263646',
    'tree_bg': '#0F1822',
    'tree_heading_bg': '#1C2A38',
    'search_current_bg': '#6F5510',
    'query_idle_bg': '#1B2734',
    'query_idle_fg': '#D0D8E2',
    'query_idle_border': '#405366',
    'query_running_bg': '#143B36',
    'query_running_fg': '#8AE7D8',
    'query_running_border': '#2A8C7C',
    'query_blocked_bg': '#4A3614',
    'query_blocked_fg': '#F6CB6B',
    'query_blocked_border': '#8C6730',
    'query_done_bg': '#16314B',
    'query_done_fg': '#9FD3FF',
    'query_done_border': '#2D5E86',
}

SEPIA_THEME_COLORS = {
    'bg': '#F2E8D8',
    'card': '#FBF4E8',
    'soft': '#EADCC7',
    'soft_2': '#F7EEDF',
    'ink': '#3C2F25',
    'muted': '#7A6657',
    'accent': '#8A5B32',
    'accent_dark': '#6E4726',
    'accent_soft': '#F1E2CF',
    'danger': '#B65432',
    'danger_dark': '#943E1C',
    'border': '#D6C3A9',
    'select': '#E7D8BF',
    'chip_ok_bg': '#E6F0DF',
    'chip_ok_fg': '#3F6A33',
    'chip_warn_bg': '#FAE8C8',
    'chip_warn_fg': '#8D5D00',
    'chip_neutral_bg': '#E9DFD0',
    'chip_neutral_fg': '#5D4E42',
    'input_bg': '#FFF9F1',
    'input_fg': '#3C2F25',
    'input_border': '#CDB99D',
    'secondary_active': '#E1D2BB',
    'tree_bg': '#FFF9F1',
    'tree_heading_bg': '#EADCC7',
    'search_current_bg': '#E8C76A',
    'query_idle_bg': '#EFE5D7',
    'query_idle_fg': '#5D4E42',
    'query_idle_border': '#CDB99D',
    'query_running_bg': '#E8EFE0',
    'query_running_fg': '#486738',
    'query_running_border': '#9EB88E',
    'query_blocked_bg': '#F9E7C9',
    'query_blocked_fg': '#8D5D00',
    'query_blocked_border': '#D9B06B',
    'query_done_bg': '#E6EDF8',
    'query_done_fg': '#365A91',
    'query_done_border': '#A7B9D8',
}

NORD_THEME_COLORS = {
    'bg': '#ECEFF4',
    'card': '#F8FAFC',
    'soft': '#E5E9F0',
    'soft_2': '#EEF2F7',
    'ink': '#2E3440',
    'muted': '#5E6A7E',
    'accent': '#5E81AC',
    'accent_dark': '#48688F',
    'accent_soft': '#E5ECF5',
    'danger': '#BF616A',
    'danger_dark': '#A64E57',
    'border': '#D8DEE9',
    'select': '#E1E8F2',
    'chip_ok_bg': '#E4F0EA',
    'chip_ok_fg': '#3B6B59',
    'chip_warn_bg': '#F8ECD6',
    'chip_warn_fg': '#8C6A23',
    'chip_neutral_bg': '#E9EEF4',
    'chip_neutral_fg': '#4C566A',
    'input_bg': '#FFFFFF',
    'input_fg': '#2E3440',
    'input_border': '#C7D0DD',
    'secondary_active': '#DCE4EF',
    'tree_bg': '#FFFFFF',
    'tree_heading_bg': '#E5E9F0',
    'search_current_bg': '#EBCB8B',
    'query_idle_bg': '#EEF2F7',
    'query_idle_fg': '#4C566A',
    'query_idle_border': '#C7D0DD',
    'query_running_bg': '#E3EDF8',
    'query_running_fg': '#48688F',
    'query_running_border': '#9FB8D8',
    'query_blocked_bg': '#FAE7E8',
    'query_blocked_fg': '#A64E57',
    'query_blocked_border': '#D9A0A6',
    'query_done_bg': '#E7EEF8',
    'query_done_fg': '#3B5D88',
    'query_done_border': '#ABC0DA',
}

SOLARIZED_LIGHT_THEME_COLORS = {
    'bg': '#FDF6E3',
    'card': '#FFFBF1',
    'soft': '#EEE8D5',
    'soft_2': '#F7F0DD',
    'ink': '#51666D',
    'muted': '#607277',
    'accent': '#268BD2',
    'accent_dark': '#1C6CA4',
    'accent_soft': '#E9F3FB',
    'danger': '#DC322F',
    'danger_dark': '#B62A27',
    'border': '#D6CFBA',
    'select': '#E8E1CC',
    'chip_ok_bg': '#E8F3E6',
    'chip_ok_fg': '#3C6D3A',
    'chip_warn_bg': '#F9E9C7',
    'chip_warn_fg': '#8A650A',
    'chip_neutral_bg': '#EEE8D5',
    'chip_neutral_fg': '#586E75',
    'input_bg': '#FFFDF7',
    'input_fg': '#586E75',
    'input_border': '#CCC5B2',
    'secondary_active': '#E6DFCB',
    'tree_bg': '#FFFDF7',
    'tree_heading_bg': '#EEE8D5',
    'search_current_bg': '#F5DF8E',
    'query_idle_bg': '#F0EADA',
    'query_idle_fg': '#586E75',
    'query_idle_border': '#CCC5B2',
    'query_running_bg': '#E7F0F8',
    'query_running_fg': '#1C6CA4',
    'query_running_border': '#97BCD7',
    'query_blocked_bg': '#FBE4E3',
    'query_blocked_fg': '#B62A27',
    'query_blocked_border': '#D9A19F',
    'query_done_bg': '#EAF2F3',
    'query_done_fg': '#47727C',
    'query_done_border': '#A9C3C8',
}

SOLARIZED_DARK_THEME_COLORS = {
    'bg': '#002B36',
    'card': '#073642',
    'soft': '#0B3E4C',
    'soft_2': '#06303B',
    'ink': '#EEE8D5',
    'muted': '#93A1A1',
    'accent': '#36B5AB',
    'accent_dark': '#5CC3BB',
    'accent_soft': '#0F4A4E',
    'danger': '#DC322F',
    'danger_dark': '#F26A67',
    'border': '#1F4D58',
    'select': '#12424D',
    'chip_ok_bg': '#0F4A3A',
    'chip_ok_fg': '#8FD4B3',
    'chip_warn_bg': '#4B3A14',
    'chip_warn_fg': '#F0C96A',
    'chip_neutral_bg': '#123C48',
    'chip_neutral_fg': '#D5D0C0',
    'input_bg': '#052A34',
    'input_fg': '#EEE8D5',
    'input_border': '#2A5661',
    'secondary_active': '#124450',
    'tree_bg': '#052A34',
    'tree_heading_bg': '#0B3E4C',
    'search_current_bg': '#745800',
    'query_idle_bg': '#113943',
    'query_idle_fg': '#D5D0C0',
    'query_idle_border': '#355C66',
    'query_running_bg': '#0F4A4E',
    'query_running_fg': '#8CD9D1',
    'query_running_border': '#2D8F89',
    'query_blocked_bg': '#4B2626',
    'query_blocked_fg': '#F49A97',
    'query_blocked_border': '#8E4A49',
    'query_done_bg': '#163F49',
    'query_done_fg': '#A6D5DD',
    'query_done_border': '#3B7480',
}

GRAPHITE_THEME_COLORS = {
    'bg': '#16181C',
    'card': '#20242A',
    'soft': '#272C33',
    'soft_2': '#1A1E24',
    'ink': '#ECEFF4',
    'muted': '#A7B0BC',
    'accent': '#7AA2F7',
    'accent_dark': '#A4C2FF',
    'accent_soft': '#21324C',
    'danger': '#F7768E',
    'danger_dark': '#FF9AAF',
    'border': '#343A43',
    'select': '#2A313B',
    'chip_ok_bg': '#203629',
    'chip_ok_fg': '#9BD0A7',
    'chip_warn_bg': '#4A3A22',
    'chip_warn_fg': '#F2C97A',
    'chip_neutral_bg': '#2B3139',
    'chip_neutral_fg': '#D4DAE3',
    'input_bg': '#14181E',
    'input_fg': '#ECEFF4',
    'input_border': '#3B4350',
    'secondary_active': '#313843',
    'tree_bg': '#15191F',
    'tree_heading_bg': '#262B33',
    'search_current_bg': '#796100',
    'query_idle_bg': '#242A31',
    'query_idle_fg': '#D4DAE3',
    'query_idle_border': '#46505D',
    'query_running_bg': '#23354E',
    'query_running_fg': '#B8D1FF',
    'query_running_border': '#5379B8',
    'query_blocked_bg': '#4E2A31',
    'query_blocked_fg': '#F5B2BE',
    'query_blocked_border': '#8A5661',
    'query_done_bg': '#21333B',
    'query_done_fg': '#A9D7E3',
    'query_done_border': '#4A7A88',
}

THEME_FAMILY_ORDER: tuple[str, ...] = (
    'classic',
    'sepia',
    'nord',
    'solarized',
    'graphite',
    'sage',
    'twilight',
    'rose',
    'ocean',
    'amber',
)

THEME_COLOR_MAP = {
    'classic-light': LIGHT_THEME_COLORS,
    'classic-dark': DARK_THEME_COLORS,
    'sepia-light': SEPIA_THEME_COLORS,
    'sepia-dark': SEPIA_DARK_COLORS,
    'nord-light': NORD_THEME_COLORS,
    'nord-dark': NORD_DARK_COLORS,
    'solarized-light': SOLARIZED_LIGHT_THEME_COLORS,
    'solarized-dark': SOLARIZED_DARK_THEME_COLORS,
    'graphite-light': GRAPHITE_LIGHT_COLORS,
    'graphite-dark': GRAPHITE_THEME_COLORS,
    'sage-light': SAGE_LIGHT_COLORS,
    'sage-dark': SAGE_DARK_COLORS,
    'twilight-light': TWILIGHT_LIGHT_COLORS,
    'twilight-dark': TWILIGHT_DARK_COLORS,
    'rose-light': ROSE_LIGHT_COLORS,
    'rose-dark': ROSE_DARK_COLORS,
    'ocean-light': OCEAN_LIGHT_COLORS,
    'ocean-dark': OCEAN_DARK_COLORS,
    'amber-light': AMBER_LIGHT_COLORS,
    'amber-dark': AMBER_DARK_COLORS,
    # Legacy aliases preserved for compatibility
    'light': LIGHT_THEME_COLORS,
    'dark': DARK_THEME_COLORS,
    'sepia': SEPIA_THEME_COLORS,
    'nord': NORD_THEME_COLORS,
    'graphite': GRAPHITE_THEME_COLORS,
}

# Interaction and hierarchy colors are kept separate from the classic palette
# definitions above.  This lets every theme retain its identity while all
# controls share the same visual language (focus, hover, status and emphasis).
THEME_SEMANTIC_COLORS = {
    'light': {
        'accent': '#087C99',
        'accent_dark': '#08657D',
        'accent_soft': '#E2F5F9',
        'accent_contrast': '#FFFFFF',
        'focus': '#22A6C3',
        'brand_gold': '#E6A817',
        'brand_gold_soft': '#FFF6D8',
        'brand_gold_fg': '#7A5200',
        'hover': '#F1F6F9',
        'pressed': '#E3ECF2',
        'disabled_bg': '#EDF1F4',
        'disabled_fg': '#98A2B3',
        'table_alt': '#F8FAFC',
        'table_hover': '#EAF6F8',
    },
    'dark': {
        'accent': '#35BFD4',
        'accent_dark': '#79D8E5',
        'accent_soft': '#123945',
        'accent_contrast': '#071B24',
        'focus': '#58CFE0',
        'brand_gold': '#F1B84B',
        'brand_gold_soft': '#43361B',
        'brand_gold_fg': '#FFD983',
        'hover': '#1B3040',
        'pressed': '#223B4E',
        'disabled_bg': '#17242E',
        'disabled_fg': '#6E8292',
        'table_alt': '#111D27',
        'table_hover': '#183743',
    },
    'sepia': {
        'accent_contrast': '#FFFFFF',
        'focus': '#A87443',
        'brand_gold': '#C88B22',
        'brand_gold_soft': '#F7E6BD',
        'brand_gold_fg': '#70470B',
        'hover': '#F4EADB',
        'pressed': '#E8D9C3',
        'disabled_bg': '#E9DDCB',
        'disabled_fg': '#9A897A',
        'table_alt': '#F8EFE2',
        'table_hover': '#F2E1CA',
    },
    'nord': {
        'accent': '#4D7099',
        'accent_dark': '#3E5D82',
        'accent_soft': '#E3EAF3',
        'accent_contrast': '#FFFFFF',
        'focus': '#6A91C0',
        'brand_gold': '#D6A84A',
        'brand_gold_soft': '#F6EBCF',
        'brand_gold_fg': '#72551D',
        'hover': '#EFF3F8',
        'pressed': '#DCE4EE',
        'disabled_bg': '#E4E8EE',
        'disabled_fg': '#8993A2',
        'table_alt': '#F2F5F9',
        'table_hover': '#E4ECF5',
    },
    'solarized-light': {
        'accent': '#1477B8',
        'accent_dark': '#105F93',
        'accent_soft': '#E5F0F7',
        'accent_contrast': '#FFFFFF',
        'focus': '#3A9DDD',
        'brand_gold': '#B58900',
        'brand_gold_soft': '#F7EBC4',
        'brand_gold_fg': '#6F5200',
        'hover': '#F8F1DE',
        'pressed': '#EAE2CD',
        'disabled_bg': '#EFE8D5',
        'disabled_fg': '#99A2A1',
        'table_alt': '#FAF4E5',
        'table_hover': '#EAF2EE',
    },
    'solarized-dark': {
        'accent_contrast': '#04282D',
        'focus': '#4CC4BA',
        'brand_gold': '#D8A824',
        'brand_gold_soft': '#413B1C',
        'brand_gold_fg': '#F1D16E',
        'hover': '#0D414C',
        'pressed': '#124B57',
        'disabled_bg': '#0A333D',
        'disabled_fg': '#668487',
        'table_alt': '#07313B',
        'table_hover': '#104650',
    },
    'graphite': {
        'accent_contrast': '#0B1425',
        'focus': '#8AB0FA',
        'brand_gold': '#E5B552',
        'brand_gold_soft': '#453A24',
        'brand_gold_fg': '#F4D58A',
        'hover': '#2A3038',
        'pressed': '#343B45',
        'disabled_bg': '#23272D',
        'disabled_fg': '#727B87',
        'table_alt': '#1B1F24',
        'table_hover': '#293446',
    },
    'sepia-dark': SEPIA_DARK_SEMANTIC,
    'nord-dark': NORD_DARK_SEMANTIC,
    'graphite-light': GRAPHITE_LIGHT_SEMANTIC,
    'sage-light': SAGE_LIGHT_SEMANTIC,
    'sage-dark': SAGE_DARK_SEMANTIC,
    'twilight-light': TWILIGHT_LIGHT_SEMANTIC,
    'twilight-dark': TWILIGHT_DARK_SEMANTIC,
    'rose-light': ROSE_LIGHT_SEMANTIC,
    'rose-dark': ROSE_DARK_SEMANTIC,
    'ocean-light': OCEAN_LIGHT_SEMANTIC,
    'ocean-dark': OCEAN_DARK_SEMANTIC,
    'amber-light': AMBER_LIGHT_SEMANTIC,
    'amber-dark': AMBER_DARK_SEMANTIC,
}
THEME_SEMANTIC_COLORS['classic-light'] = THEME_SEMANTIC_COLORS['light']
THEME_SEMANTIC_COLORS['classic-dark'] = THEME_SEMANTIC_COLORS['dark']
THEME_SEMANTIC_COLORS['sepia-light'] = THEME_SEMANTIC_COLORS['sepia']
THEME_SEMANTIC_COLORS['nord-light'] = THEME_SEMANTIC_COLORS['nord']
THEME_SEMANTIC_COLORS['graphite-dark'] = THEME_SEMANTIC_COLORS['graphite']


@dataclass(slots=True)
class ThemeState:
    theme_code: str
    effective_theme: str
    scale_percent: int
    colors: dict[str, str]
    font_family: str = ""
    theme_mode: str = "light"
    follow_system: bool = False
    effective_mode: str = "light"


def _srgb_channel_luminance(channel_0_to_255: int) -> float:
    srgb = max(0.0, min(1.0, channel_0_to_255 / 255.0))
    return srgb / 12.92 if srgb <= 0.03928 else ((srgb + 0.055) / 1.055) ** 2.4


def color_contrast_ratio(first: str | QtGui.QColor, second: str | QtGui.QColor) -> float:
    c1 = first if isinstance(first, QtGui.QColor) else QtGui.QColor(str(first))
    c2 = second if isinstance(second, QtGui.QColor) else QtGui.QColor(str(second))
    l1 = 0.2126 * _srgb_channel_luminance(c1.red()) + 0.7152 * _srgb_channel_luminance(c1.green()) + 0.0722 * _srgb_channel_luminance(c1.blue())
    l2 = 0.2126 * _srgb_channel_luminance(c2.red()) + 0.7152 * _srgb_channel_luminance(c2.green()) + 0.0722 * _srgb_channel_luminance(c2.blue())
    lighter, darker = (l1, l2) if l1 >= l2 else (l2, l1)
    return (lighter + 0.05) / (darker + 0.05)


def _blend_hex_colors(base_hex: str, target_hex: str, ratio: float) -> str:
    c1 = QtGui.QColor(base_hex)
    c2 = QtGui.QColor(target_hex)
    t = max(0.0, min(1.0, float(ratio)))
    r = int(round(c1.red() + (c2.red() - c1.red()) * t))
    g = int(round(c1.green() + (c2.green() - c1.green()) * t))
    b = int(round(c1.blue() + (c2.blue() - c1.blue()) * t))
    return QtGui.QColor(r, g, b).name()


def _ensure_min_contrast(
    candidate_hex: str,
    target_hex: str,
    backgrounds: tuple[str, ...],
    min_ratio: float,
) -> str:
    valid_bgs = [bg for bg in backgrounds if bg]
    if not valid_bgs:
        return candidate_hex
    if min(color_contrast_ratio(candidate_hex, bg) for bg in valid_bgs) >= min_ratio:
        return candidate_hex
    for step in range(1, 21):
        blended = _blend_hex_colors(candidate_hex, target_hex, step / 20.0)
        if min(color_contrast_ratio(blended, bg) for bg in valid_bgs) >= min_ratio:
            return blended
    return target_hex


def resolve_checkbox_colors(colors: dict[str, str]) -> dict[str, str]:
    ink = colors.get('ink', '#16202A')
    muted = colors.get('muted', '#667085')
    card = colors.get('card', '#FFFFFF')
    tree_bg = colors.get('tree_bg', card)
    table_alt = colors.get('table_alt', card)
    select_bg = colors.get('select', card)
    input_bg = colors.get('input_bg', card)
    accent = colors.get('accent', '#0F7B6C')
    accent_dark = colors.get('accent_dark', accent)
    accent_soft = colors.get('accent_soft', select_bg)
    accent_contrast = colors.get('accent_contrast', '#FFFFFF')
    disabled_bg = colors.get('disabled_bg', colors.get('soft', card))
    disabled_fg = colors.get('disabled_fg', muted)

    border = _ensure_min_contrast(muted, ink, (card, tree_bg, table_alt, input_bg), 3.5)
    border_selected = _ensure_min_contrast(border, ink, (select_bg, input_bg), 3.8)
    hover_border = _ensure_min_contrast(accent, ink, (card, tree_bg, table_alt, accent_soft), 3.5)

    check_fg = accent_contrast
    if color_contrast_ratio(check_fg, accent) < 4.5:
        white_ratio = color_contrast_ratio('#FFFFFF', accent)
        dark_ratio = color_contrast_ratio('#0B1218', accent)
        check_fg = '#FFFFFF' if white_ratio >= dark_ratio else '#0B1218'

    checked_hover_fg = check_fg
    if color_contrast_ratio(checked_hover_fg, accent_dark) < 4.5:
        white_ratio = color_contrast_ratio('#FFFFFF', accent_dark)
        dark_ratio = color_contrast_ratio('#0B1218', accent_dark)
        checked_hover_fg = '#FFFFFF' if white_ratio >= dark_ratio else '#0B1218'

    return {
        'checkbox_bg': input_bg,
        'checkbox_border': border,
        'checkbox_border_selected': border_selected,
        'checkbox_hover_bg': accent_soft,
        'checkbox_hover_border': hover_border,
        'checkbox_checked_bg': accent,
        'checkbox_checked_hover_bg': accent_dark,
        'checkbox_checked_border': accent,
        'checkbox_check_fg': check_fg,
        'checkbox_checked_hover_fg': checked_hover_fg,
        'checkbox_disabled_bg': disabled_bg,
        'checkbox_disabled_border': disabled_fg,
        'checkbox_disabled_check': disabled_fg,
    }


class _TooltipProxyStyle(QtWidgets.QProxyStyle):
    def __init__(
        self,
        base: QtWidgets.QStyle,
        *,
        wakeup_delay_ms: int = 120,
        theme: ThemeState | None = None,
    ) -> None:
        super().__init__(base)
        self._wakeup_delay_ms = max(0, int(wakeup_delay_ms))
        self._theme = theme

    def styleHint(
        self,
        hint: QtWidgets.QStyle.StyleHint,
        option: QtWidgets.QStyleOption | None = None,
        widget: QtWidgets.QWidget | None = None,
        returnData: QtWidgets.QStyleHintReturn | None = None,
    ) -> int:
        if hint == QtWidgets.QStyle.StyleHint.SH_ToolTip_WakeUpDelay:
            return self._wakeup_delay_ms
        return super().styleHint(hint, option, widget, returnData)

    def _indicator_extent(self) -> int:
        if self._theme is None:
            return 17
        return scaled(self._theme, 17, minimum=15)

    def pixelMetric(
        self,
        metric: QtWidgets.QStyle.PixelMetric,
        option: QtWidgets.QStyleOption | None = None,
        widget: QtWidgets.QWidget | None = None,
    ) -> int:
        if metric in (
            QtWidgets.QStyle.PixelMetric.PM_IndicatorWidth,
            QtWidgets.QStyle.PixelMetric.PM_IndicatorHeight,
        ):
            return self._indicator_extent()
        return super().pixelMetric(metric, option, widget)

    def drawPrimitive(
        self,
        element: QtWidgets.QStyle.PrimitiveElement,
        option: QtWidgets.QStyleOption,
        painter: QtGui.QPainter,
        widget: QtWidgets.QWidget | None = None,
    ) -> None:
        if (
            self._theme is not None
            and element
            in (
                QtWidgets.QStyle.PrimitiveElement.PE_IndicatorCheckBox,
                QtWidgets.QStyle.PrimitiveElement.PE_IndicatorItemViewItemCheck,
            )
        ):
            self._draw_themed_checkbox(option, painter)
            return
        super().drawPrimitive(element, option, painter, widget)

    def _draw_themed_checkbox(
        self,
        option: QtWidgets.QStyleOption,
        painter: QtGui.QPainter,
    ) -> None:
        assert self._theme is not None
        colors = self._theme.colors
        rect = option.rect
        if not rect.isValid() or rect.width() <= 0 or rect.height() <= 0:
            return

        state = option.state
        enabled = bool(state & QtWidgets.QStyle.StateFlag.State_Enabled)
        checked = bool(state & QtWidgets.QStyle.StateFlag.State_On)
        partial = bool(state & QtWidgets.QStyle.StateFlag.State_NoChange)
        hovered = enabled and bool(state & QtWidgets.QStyle.StateFlag.State_MouseOver)
        selected = bool(state & QtWidgets.QStyle.StateFlag.State_Selected)

        target_size = min(float(self._indicator_extent()), float(min(rect.width(), rect.height())))
        side = max(12.0, target_size - 1.0)
        cx = rect.center().x() + 0.5
        cy = rect.center().y() + 0.5
        box = QtCore.QRectF(cx - side / 2.0, cy - side / 2.0, side, side)
        pen_width = 1.8 if (hovered or (selected and not checked and not partial)) else 1.5
        inset = pen_width / 2.0
        draw_box = box.adjusted(inset, inset, -inset, -inset)
        corner_radius = max(3.0, min(5.0, side * 0.22))

        if not enabled:
            fill_color = QtGui.QColor(colors['checkbox_disabled_bg'])
            border_color = QtGui.QColor(colors['checkbox_disabled_border'])
            mark_color = QtGui.QColor(colors['checkbox_disabled_check'])
        elif checked or partial:
            fill_color = QtGui.QColor(colors['checkbox_checked_hover_bg'] if hovered else colors['checkbox_checked_bg'])
            border_color = QtGui.QColor(colors['checkbox_checked_hover_bg'] if hovered else colors['checkbox_checked_border'])
            mark_color = QtGui.QColor(colors['checkbox_checked_hover_fg'] if hovered else colors['checkbox_check_fg'])
        else:
            fill_color = QtGui.QColor(colors['checkbox_hover_bg'] if hovered else colors['checkbox_bg'])
            border_color = QtGui.QColor(
                colors['checkbox_hover_border']
                if hovered
                else (colors['checkbox_border_selected'] if selected else colors['checkbox_border'])
            )
            mark_color = QtGui.QColor(colors['checkbox_check_fg'])

        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(fill_color)
        painter.setPen(QtGui.QPen(border_color, pen_width, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap, QtCore.Qt.PenJoinStyle.RoundJoin))
        painter.drawRoundedRect(draw_box, corner_radius, corner_radius)

        if checked:
            stroke = max(1.8, side * 0.14)
            check_pen = QtGui.QPen(
                mark_color,
                stroke,
                QtCore.Qt.PenStyle.SolidLine,
                QtCore.Qt.PenCapStyle.RoundCap,
                QtCore.Qt.PenJoinStyle.RoundJoin,
            )
            painter.setPen(check_pen)
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            p1 = QtCore.QPointF(box.left() + box.width() * 0.24, box.top() + box.height() * 0.53)
            p2 = QtCore.QPointF(box.left() + box.width() * 0.43, box.top() + box.height() * 0.72)
            p3 = QtCore.QPointF(box.left() + box.width() * 0.77, box.top() + box.height() * 0.30)
            path = QtGui.QPainterPath(p1)
            path.lineTo(p2)
            path.lineTo(p3)
            painter.drawPath(path)
        elif partial:
            stroke = max(1.8, side * 0.14)
            dash_pen = QtGui.QPen(
                mark_color,
                stroke,
                QtCore.Qt.PenStyle.SolidLine,
                QtCore.Qt.PenCapStyle.RoundCap,
            )
            painter.setPen(dash_pen)
            y_mid = box.center().y()
            painter.drawLine(
                QtCore.QPointF(box.left() + box.width() * 0.25, y_mid),
                QtCore.QPointF(box.left() + box.width() * 0.75, y_mid),
            )
        painter.restore()


class _TooltipVisibilityFilter(QtCore.QObject):
    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if event.type() == QtCore.QEvent.Type.ToolTip:
            event.ignore()
            return True
        return False


def detect_system_theme_mode() -> str:
    if sys.platform != 'win32':
        return 'light'
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r'Software\Microsoft\Windows\CurrentVersion\Themes\Personalize',
        ) as key:
            apps_use_light_theme, _ = winreg.QueryValueEx(key, 'AppsUseLightTheme')
        return 'light' if int(apps_use_light_theme) else 'dark'
    except Exception:
        return 'light'


def resolve_theme_colors(theme_code: str, mode: str) -> dict[str, str]:
    normalized_family = normalize_ui_theme(theme_code)
    normalized_mode = normalize_ui_theme_mode(mode)
    variant_key = f'{normalized_family}-{normalized_mode}'
    colors = dict(THEME_COLOR_MAP.get(variant_key, LIGHT_THEME_COLORS))
    colors.update(THEME_SEMANTIC_COLORS.get(variant_key, THEME_SEMANTIC_COLORS['classic-light']))
    colors.update(resolve_checkbox_colors(colors))
    return colors


def build_theme(
    theme_code: str,
    scale_percent: int,
    font_family: str = "",
    *,
    theme_mode: str | None = None,
    follow_system: bool | None = None,
    system_mode_override: str | None = None,
) -> ThemeState:
    resolved_family, resolved_mode, resolved_follow = resolve_ui_theme_preferences(
        theme_code,
        theme_mode,
        follow_system,
    )
    scale = max(80, min(int(scale_percent or 100), 200))
    if resolved_follow:
        effective_mode = (
            normalize_ui_theme_mode(system_mode_override)
            if system_mode_override in {'light', 'dark'}
            else detect_system_theme_mode()
        )
    else:
        effective_mode = resolved_mode
    effective_theme = f'{resolved_family}-{effective_mode}'
    colors = resolve_theme_colors(resolved_family, effective_mode)
    return ThemeState(
        theme_code=resolved_family,
        effective_theme=effective_theme,
        scale_percent=scale,
        colors=colors,
        font_family=font_family,
        theme_mode=resolved_mode,
        follow_system=resolved_follow,
        effective_mode=effective_mode,
    )


def build_theme_preview_icon(
    theme_code: str,
    mode: str,
    *,
    diameter: int = 24,
    gap: int = 4,
    dpr: float = 2.0,
) -> QtGui.QIcon:
    """Render side-by-side light & dark circular 'Aa' swatches without state tinting."""
    active_mode = normalize_ui_theme_mode(mode)
    width = diameter * 2 + gap
    height = diameter
    pixmap = QtGui.QPixmap(max(16, int(round(width * dpr))), max(16, int(round(height * dpr))))
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(dpr)

    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing, True)

    font = QtGui.QFont()
    font.setFamily('Segoe UI')
    font.setBold(True)
    font.setPixelSize(max(9, int(round(diameter * 0.44))))
    painter.setFont(font)
    metrics = QtGui.QFontMetricsF(font)
    width_upper = metrics.horizontalAdvance('A')
    width_lower = metrics.horizontalAdvance('a')
    total_width = width_upper + width_lower
    baseline_y = (diameter + metrics.capHeight()) / 2.0

    for idx, swatch_mode in enumerate(('light', 'dark')):
        colors = resolve_theme_colors(theme_code, swatch_mode)
        offset_x = idx * (diameter + gap)
        is_active = swatch_mode == active_mode
        pen_width = 1.6 if is_active else 1.0
        margin = pen_width / 2.0 + 0.25
        rect = QtCore.QRectF(offset_x + margin, margin, diameter - margin * 2.0, diameter - margin * 2.0)
        border_color = colors['accent'] if is_active else colors['border']
        painter.setBrush(QtGui.QColor(colors['card']))
        painter.setPen(QtGui.QPen(QtGui.QColor(border_color), pen_width))
        painter.drawEllipse(rect)

        start_x = offset_x + (diameter - total_width) / 2.0
        painter.setPen(QtGui.QColor(colors['ink']))
        painter.drawText(QtCore.QPointF(start_x, baseline_y), 'A')
        painter.setPen(QtGui.QColor(colors['accent']))
        painter.drawText(QtCore.QPointF(start_x + width_upper, baseline_y), 'a')

    painter.end()

    icon = QtGui.QIcon()
    for icon_mode in (
        QtGui.QIcon.Mode.Normal,
        QtGui.QIcon.Mode.Active,
        QtGui.QIcon.Mode.Selected,
        QtGui.QIcon.Mode.Disabled,
    ):
        icon.addPixmap(pixmap, icon_mode, QtGui.QIcon.State.Off)
        icon.addPixmap(pixmap, icon_mode, QtGui.QIcon.State.On)
    return icon


def build_mode_toggle_icon(
    effective_mode: str,
    colors: dict[str, str],
    *,
    size: int = 18,
    dpr: float = 2.0,
) -> QtGui.QIcon:
    """Render a crisp vector sun (in dark mode) or moon (in light mode) icon."""
    import math

    pixel_size = max(16, int(round(size * dpr)))
    pixmap = QtGui.QPixmap(pixel_size, pixel_size)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(dpr)

    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    stroke_color = QtGui.QColor(colors['ink'])
    pen = QtGui.QPen(stroke_color, 1.5, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)

    center = size / 2.0
    if normalize_ui_theme_mode(effective_mode) == 'dark':
        # Sun icon: click to switch to light mode
        radius = size * 0.21
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QtCore.QPointF(center, center), radius, radius)
        inner_r = size * 0.32
        outer_r = size * 0.42
        for index in range(8):
            angle = index * (math.pi / 4.0)
            x1 = center + math.cos(angle) * inner_r
            y1 = center + math.sin(angle) * inner_r
            x2 = center + math.cos(angle) * outer_r
            y2 = center + math.sin(angle) * outer_r
            painter.drawLine(QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2))
    else:
        # Crescent moon icon: click to switch to dark mode
        outer_path = QtGui.QPainterPath()
        r = size * 0.34
        outer_path.addEllipse(QtCore.QPointF(center, center), r, r)
        cut_path = QtGui.QPainterPath()
        cut_path.addEllipse(QtCore.QPointF(center + r * 0.42, center - r * 0.32), r * 0.85, r * 0.85)
        crescent = outer_path.subtracted(cut_path)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(stroke_color)
        painter.drawPath(crescent)
    painter.end()

    icon = QtGui.QIcon()
    for icon_mode in (
        QtGui.QIcon.Mode.Normal,
        QtGui.QIcon.Mode.Active,
        QtGui.QIcon.Mode.Selected,
        QtGui.QIcon.Mode.Disabled,
    ):
        icon.addPixmap(pixmap, icon_mode, QtGui.QIcon.State.Off)
    return icon


def scaled(theme: ThemeState, value: int, *, minimum: int = 0) -> int:
    factor = theme.scale_percent / 100.0
    return max(int(round(value * factor)), minimum)


def _configure_tooltip_behavior(app: QtWidgets.QApplication, *, enabled: bool) -> None:
    tooltip_filter = getattr(app, '_omniclip_tooltip_filter', None)
    # Leave normal event delivery entirely to Qt when tooltips are enabled.
    if enabled and tooltip_filter is not None:
        app.removeEventFilter(tooltip_filter)
        app._omniclip_tooltip_filter = None
        tooltip_filter.deleteLater()
    elif not enabled and tooltip_filter is None:
        app._omniclip_tooltip_filter = _TooltipVisibilityFilter(app)
        app.installEventFilter(app._omniclip_tooltip_filter)
    app.setProperty('_omniclip_tooltips_enabled', bool(enabled))
    if not enabled:
        QtWidgets.QToolTip.hideText()


def apply_application_style(
    app: QtWidgets.QApplication,
    theme: ThemeState,
    *,
    tooltips_enabled: bool = True,
) -> None:
    colors = theme.colors
    base_style = QtWidgets.QStyleFactory.create('Fusion') or app.style()
    app.setStyle(_TooltipProxyStyle(base_style, theme=theme))
    available = set(QtGui.QFontDatabase.families())
    families = [family for family in (
        theme.font_family, 'Microsoft YaHei UI', 'Microsoft YaHei', 'Noto Sans CJK SC', 'Segoe UI',
    ) if family in available]
    font = app.font()
    if families:
        font.setFamilies(list(dict.fromkeys(families)))
    font.setPointSize(max(int(round(10 * theme.scale_percent / 100.0)), 9))
    app.setFont(font)
    palette = app.palette()
    palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor(colors['bg']))
    palette.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor(colors['ink']))
    palette.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor(colors['input_bg']))
    palette.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor(colors['soft_2']))
    palette.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor(colors['input_fg']))
    palette.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor(colors['soft']))
    palette.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor(colors['ink']))
    palette.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor(colors['select']))
    palette.setColor(QtGui.QPalette.ColorRole.HighlightedText, QtGui.QColor(colors['ink']))
    app.setPalette(palette)
    _configure_tooltip_behavior(app, enabled=tooltips_enabled)
    app.setStyleSheet(build_stylesheet(theme))


def build_stylesheet(theme: ThemeState) -> str:
    colors = theme.colors
    radius = scaled(theme, 10, minimum=8)
    control_radius = max(radius - 2, 7)
    padding_y = scaled(theme, 7, minimum=6)
    padding_x = scaled(theme, 13, minimum=10)
    header_padding = 0
    font_size = max(int(round(10 * theme.scale_percent / 100.0)), 9)
    title_size = max(int(round(17 * theme.scale_percent / 100.0)), 12)
    card_title_size = max(int(round(12 * theme.scale_percent / 100.0)), 10)
    return f"""
    QWidget {{
        color: {colors['ink']};
        font-size: {font_size}pt;
    }}
    QWidget:disabled {{
        color: {colors['disabled_fg']};
    }}
    QToolTip {{
        background: {colors['card']};
        color: {colors['muted']};
        border: 1px solid {colors['border']};
        border-radius: {max(radius - 2, 6)}px;
        padding: {scaled(theme, 6, minimum=4)}px {scaled(theme, 9, minimum=7)}px;
    }}
    QWidget#AppRoot {{
        background: {colors['bg']};
    }}
    QFrame[card='true'] {{
        background: {colors['card']};
        border: 1px solid {colors['border']};
        border-radius: {radius}px;
    }}
    QFrame[card='true'][emphasis='true'] {{
        border: 1px solid {colors['focus']};
    }}
    QLabel[role='appTitle'] {{
        color: {colors['ink']};
        font-size: {max(title_size + 1, 14)}pt;
        font-weight: 700;
    }}
    QLabel[role='title'] {{
        font-size: {title_size}pt;
        font-weight: 700;
    }}
    QLabel[role='subtitle'] {{
        color: {colors['muted']};
    }}
    QLabel[role='guide'] {{
        color: {colors['accent_dark']};
    }}
    QLabel[role='warning'] {{
        color: {colors['danger_dark']};
        font-weight: 600;
    }}
    QLabel[role='warningTitle'] {{
        color: {colors['danger_dark']};
        font-size: {card_title_size}pt;
        font-weight: 700;
    }}
    QLabel[role='cardTitle'] {{
        font-size: {card_title_size}pt;
        font-weight: 600;
    }}
    QLabel[role='muted'] {{
        color: {colors['muted']};
    }}
    QLabel[role='badge'] {{
        background: {colors['accent_soft']};
        color: {colors['accent_dark']};
        border-radius: {max(radius - 2, 6)}px;
        padding: {scaled(theme, 5, minimum=4)}px {scaled(theme, 10, minimum=8)}px;
        font-weight: 600;
    }}
    QLabel[role='versionBadge'] {{
        background: {colors['brand_gold_soft']};
        color: {colors['brand_gold_fg']};
        border: 1px solid {colors['brand_gold']};
        border-radius: {max(radius - 2, 6)}px;
        padding: {scaled(theme, 3, minimum=3)}px {scaled(theme, 8, minimum=6)}px;
        font-weight: 600;
    }}
    QPushButton, QToolButton {{
        border: 1px solid {colors['border']};
        border-radius: {control_radius}px;
        padding: {padding_y}px {padding_x}px;
        background: {colors['card']};
        color: {colors['ink']};
        min-height: {scaled(theme, 20, minimum=18)}px;
    }}
    QPushButton:hover, QToolButton:hover {{
        background: {colors['hover']};
        border-color: {colors['focus']};
    }}
    QPushButton:pressed, QToolButton:pressed {{
        background: {colors['pressed']};
    }}
    QPushButton:focus, QToolButton:focus {{
        border: 2px solid {colors['focus']};
        padding: {max(padding_y - 1, 4)}px {max(padding_x - 1, 8)}px;
    }}
    QPushButton:disabled, QToolButton:disabled {{
        background: {colors['disabled_bg']};
        border-color: {colors['border']};
        color: {colors['disabled_fg']};
    }}
    QPushButton:checked, QToolButton:checked {{
        background: {colors['accent_soft']};
        color: {colors['accent_dark']};
        border-color: {colors['accent']};
        font-weight: 600;
    }}
    QPushButton[variant='secondary'], QToolButton[variant='secondary'] {{
        background: {colors['soft_2']};
        border-color: {colors['border']};
    }}
    QPushButton[variant='ghost'], QToolButton[variant='ghost'] {{
        background: transparent;
        border-color: transparent;
    }}
    QPushButton[variant='ghost']:hover, QToolButton[variant='ghost']:hover {{
        background: {colors['hover']};
        border-color: {colors['border']};
    }}
    QPushButton[variant='primary'] {{
        background: {colors['accent']};
        border-color: {colors['accent']};
        color: {colors['accent_contrast']};
        font-weight: 600;
    }}
    QPushButton[variant='primary']:hover {{
        background: {colors['accent_dark']};
        border-color: {colors['accent_dark']};
    }}
    QPushButton[variant='primary']:pressed {{
        background: {colors['accent_dark']};
        border-color: {colors['focus']};
    }}
    QPushButton[variant='danger'] {{
        background: transparent;
        border-color: {colors['danger']};
        color: {colors['danger']};
        font-weight: 600;
    }}
    QPushButton[variant='danger']:hover {{
        color: {colors['input_bg']};
        background: {colors['danger_dark']};
        border-color: {colors['danger_dark']};
    }}
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit, QTableView, QListView, QTreeView {{
        background: {colors['input_bg']};
        color: {colors['input_fg']};
        border: 1px solid {colors['input_border']};
        border-radius: {control_radius}px;
    }}
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        padding: {scaled(theme, 7, minimum=5)}px;
        min-height: {scaled(theme, 20, minimum=18)}px;
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus, QTextEdit:focus {{
        border: 2px solid {colors['focus']};
    }}
    QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QPlainTextEdit:disabled, QTextEdit:disabled {{
        background: {colors['disabled_bg']};
        color: {colors['disabled_fg']};
    }}
    QComboBox QAbstractItemView {{
        background: {colors['input_bg']};
        color: {colors['input_fg']};
        border: 1px solid {colors['input_border']};
        selection-background-color: {colors['select']};
        selection-color: {colors['ink']};
        outline: none;
    }}
    QComboBox QAbstractItemView::item {{
        background: {colors['input_bg']};
        color: {colors['input_fg']};
        padding: {scaled(theme, 7, minimum=5)}px;
    }}
    QComboBox QAbstractItemView::item:hover {{
        background: {colors['select']};
        color: {colors['ink']};
    }}
    QComboBox QAbstractItemView::item:selected {{
        background: {colors['select']};
        color: {colors['ink']};
    }}
    QPlainTextEdit, QTextEdit#SearchableTextBody {{
        padding: {scaled(theme, 6, minimum=4)}px;
        selection-background-color: {colors['select']};
        selection-color: {colors['ink']};
    }}
    QPlainTextEdit#SearchableTextBody, QTextEdit#SearchableTextBody {{
        padding: {scaled(theme, 14, minimum=10)}px {scaled(theme, 16, minimum=12)}px;
    }}
    QScrollArea {{
        background: transparent;
        border: none;
    }}
    QScrollArea > QWidget > QWidget {{
        background: transparent;
    }}
    QRadioButton::indicator {{
        width: {scaled(theme, 17, minimum=15)}px;
        height: {scaled(theme, 17, minimum=15)}px;
    }}
    QCheckBox:focus, QRadioButton:focus {{
        color: {colors['accent']};
    }}
    QCheckBox, QRadioButton {{
        spacing: {scaled(theme, 7, minimum=5)}px;
    }}
    QGroupBox {{
        border: 1px solid {colors['border']};
        border-radius: {radius}px;
        margin-top: {scaled(theme, 12, minimum=10)}px;
        padding: {scaled(theme, 12, minimum=8)}px {scaled(theme, 10, minimum=8)}px {scaled(theme, 10, minimum=8)}px {scaled(theme, 10, minimum=8)}px;
        font-weight: 600;
    }}
    QGroupBox::title {{
        color: {colors['accent_dark']};
        subcontrol-origin: margin;
        left: {scaled(theme, 10, minimum=8)}px;
        padding: 0px {scaled(theme, 5, minimum=4)}px;
    }}
    QMenu {{
        background: {colors['card']};
        color: {colors['ink']};
        border: 1px solid {colors['border']};
        border-radius: {control_radius}px;
        padding: {scaled(theme, 5, minimum=4)}px;
    }}
    QMenu::item {{
        border-radius: {max(control_radius - 2, 5)}px;
        padding: {scaled(theme, 7, minimum=5)}px {scaled(theme, 18, minimum=14)}px;
    }}
    QMenu::item:selected {{
        background: {colors['accent_soft']};
        color: {colors['accent_dark']};
    }}
    QHeaderView::section {{
        background: {colors['tree_heading_bg']};
        color: {colors['muted']};
        border: none;
        border-bottom: 1px solid {colors['border']};
        border-right: 1px solid {colors['soft']};
        padding: {scaled(theme, 8, minimum=6)}px {scaled(theme, 10, minimum=8)}px;
        font-weight: 600;
    }}
    QTableView {{
        background: {colors['tree_bg']};
        gridline-color: transparent;
        selection-background-color: {colors['select']};
        selection-color: {colors['ink']};
        alternate-background-color: {colors['table_alt']};
        outline: none;
    }}
    QTableView:focus {{
        border: 2px solid {colors['focus']};
    }}
    QTableView::item {{
        padding: {scaled(theme, 7, minimum=5)}px {scaled(theme, 8, minimum=6)}px;
        border-bottom: 1px solid {colors['soft']};
    }}
    QTableView::item:hover {{
        background: {colors['table_hover']};
    }}
    QTableView::item:selected {{
        background: {colors['select']};
        color: {colors['ink']};
    }}
    QTableCornerButton::section {{
        background: {colors['tree_heading_bg']};
        border: none;
        border-bottom: 1px solid {colors['border']};
    }}
    QTabWidget::pane {{
        border: 1px solid {colors['border']};
        background: {colors['card']};
        border-radius: {radius}px;
        top: -1px;
    }}
    QTabBar::tab {{
        background: {colors['soft']};
        color: {colors['ink']};
        border: 1px solid {colors['border']};
        padding: {scaled(theme, 8, minimum=6)}px {scaled(theme, 14, minimum=10)}px;
        border-top-left-radius: {radius}px;
        border-top-right-radius: {radius}px;
        margin-right: 4px;
    }}
    QTabBar::tab:selected {{
        background: {colors['card']};
    }}
    QTabBar::tab:hover:!selected {{
        background: {colors['hover']};
        color: {colors['accent_dark']};
    }}
    QTabBar#PrimaryTabBar::tab {{
        background: transparent;
        color: {colors['muted']};
        border: none;
        border-bottom: 3px solid transparent;
        border-radius: 0px;
        padding: {scaled(theme, 11, minimum=8)}px {scaled(theme, 18, minimum=12)}px;
        margin-right: {scaled(theme, 4, minimum=3)}px;
        font-weight: 600;
    }}
    QTabBar#PrimaryTabBar::tab:selected {{
        color: {colors['accent_dark']};
        background: {colors['accent_soft']};
        border-bottom: 3px solid {colors['accent']};
    }}
    QTabBar#SecondaryTabBar::tab:selected {{
        color: {colors['accent_dark']};
        background: {colors['accent_soft']};
        border-color: {colors['focus']};
        font-weight: 600;
    }}
    QStatusBar {{
        background: {colors['soft_2']};
        border-top: 1px solid {colors['border']};
    }}
    QSplitter::handle {{
        background: {colors['soft']};
    }}
    QSplitter::handle:hover {{
        background: {colors['border']};
    }}
    QScrollBar:vertical {{
        background: {colors['soft_2']};
        width: {scaled(theme, 12, minimum=10)}px;
        margin: 2px;
        border-radius: {max(radius - 4, 4)}px;
    }}
    QScrollBar::handle:vertical {{
        background: {colors['border']};
        border-radius: {max(radius - 4, 4)}px;
        min-height: 24px;
    }}
    QScrollBar:horizontal {{
        background: {colors['soft_2']};
        height: {scaled(theme, 12, minimum=10)}px;
        margin: 2px;
        border-radius: {max(radius - 4, 4)}px;
    }}
    QScrollBar::handle:horizontal {{
        background: {colors['border']};
        border-radius: {max(radius - 4, 4)}px;
        min-width: 24px;
    }}
    QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {{
        background: {colors['focus']};
    }}
    QScrollBar::add-line, QScrollBar::sub-line,
    QScrollBar::add-page, QScrollBar::sub-page {{
        background: transparent;
        border: none;
    }}
    QFrame#HeaderCard {{
        background: {colors['card']};
        border: 1px solid {colors['border']};
        border-left: 3px solid {colors['accent']};
        padding: {header_padding}px;
    }}
    QFrame#ConfigHeaderCard {{
        background: {colors['soft_2']};
        border-left: 3px solid {colors['brand_gold']};
    }}
    QFrame#SearchCard {{
        border-top: 2px solid {colors['accent']};
    }}
    QFrame#ResultsCard {{
        border-top: 2px solid {colors['brand_gold']};
    }}
    QFrame#ActivityLogCard {{
        border-top: 2px solid {colors['border']};
    }}
    QToolButton#HeaderToggleButton {{
        color: {colors['muted']};
        padding-left: {scaled(theme, 9, minimum=7)}px;
        padding-right: {scaled(theme, 9, minimum=7)}px;
    }}
    QLineEdit#QueryInput {{
        padding: {scaled(theme, 10, minimum=8)}px {scaled(theme, 12, minimum=10)}px;
        min-height: {scaled(theme, 24, minimum=22)}px;
        font-size: {max(font_size + 1, 10)}pt;
    }}
    QPushButton#QueryStatusButton {{
        font-weight: 600;
    }}
    QPushButton#QueryStatusButton[mode='idle'] {{
        background: {colors['query_idle_bg']};
        color: {colors['query_idle_fg']};
        border-color: {colors['query_idle_border']};
    }}
    QPushButton#QueryStatusButton[mode='running'] {{
        background: {colors['brand_gold_soft']};
        color: {colors['brand_gold_fg']};
        border-color: {colors['brand_gold']};
    }}
    QPushButton#QueryStatusButton[mode='blocked'], QPushButton#QueryStatusButton[mode='error'] {{
        background: {colors['query_blocked_bg']};
        color: {colors['query_blocked_fg']};
        border-color: {colors['query_blocked_border']};
    }}
    QPushButton#QueryStatusButton[mode='done'] {{
        background: {colors['query_done_bg']};
        color: {colors['query_done_fg']};
        border-color: {colors['query_done_border']};
    }}
    QProgressBar {{
        background: {colors['soft']};
        border: 1px solid {colors['border']};
        border-radius: {max(control_radius - 2, 5)}px;
        text-align: center;
        min-height: {scaled(theme, 16, minimum=14)}px;
    }}
    QProgressBar::chunk {{
        background: {colors['accent']};
        border-radius: {max(control_radius - 3, 4)}px;
    }}
    QProgressBar#QueryProgressBar {{
        background: {colors['soft']};
        border: none;
        border-radius: {scaled(theme, 4, minimum=3)}px;
        min-height: {scaled(theme, 7, minimum=6)}px;
        max-height: {scaled(theme, 8, minimum=6)}px;
    }}
    QProgressBar#QueryProgressBar::chunk {{
        background: {colors['accent']};
        border-radius: {scaled(theme, 4, minimum=3)}px;
    }}
    QFrame#QueryStatusBanner[mode='idle'] {{
        background: {colors['query_idle_bg']};
        border: 1px solid {colors['query_idle_border']};
        border-radius: {radius}px;
    }}
    QFrame#QueryStatusBanner[mode='running'] {{
        background: {colors['query_running_bg']};
        border: 1px solid {colors['query_running_border']};
        border-radius: {radius}px;
    }}
    QFrame#QueryStatusBanner[mode='blocked'] {{
        background: {colors['query_blocked_bg']};
        border: 1px solid {colors['query_blocked_border']};
        border-radius: {radius}px;
    }}
    QFrame#QueryStatusBanner[mode='error'] {{
        background: {colors['query_blocked_bg']};
        border: 1px solid {colors['query_blocked_border']};
        border-radius: {radius}px;
    }}
    QFrame#QueryStatusBanner[mode='done'] {{
        background: {colors['query_done_bg']};
        border: 1px solid {colors['query_done_border']};
        border-radius: {radius}px;
    }}
    QLabel#QueryStatusTitle[mode='idle'], QLabel#QueryStatusDetail[mode='idle'] {{
        color: {colors['query_idle_fg']};
    }}
    QLabel#QueryStatusTitle[mode='running'], QLabel#QueryStatusDetail[mode='running'] {{
        color: {colors['query_running_fg']};
    }}
    QLabel#QueryStatusTitle[mode='blocked'], QLabel#QueryStatusDetail[mode='blocked'] {{
        color: {colors['query_blocked_fg']};
    }}
    QLabel#QueryStatusTitle[mode='error'], QLabel#QueryStatusDetail[mode='error'] {{
        color: {colors['query_blocked_fg']};
    }}
    QLabel#QueryStatusTitle[mode='done'], QLabel#QueryStatusDetail[mode='done'] {{
        color: {colors['query_done_fg']};
    }}
    """
