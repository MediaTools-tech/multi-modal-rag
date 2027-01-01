from __future__ import annotations

import re

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from multimodal_rag.config import Settings, get_settings
from multimodal_rag.gui.theme import get_palette

# Matches bare http(s):// URLs that are not already part of a markdown link.
_BARE_URL_RE = re.compile(r"(?<![\(\[<\"'=])(https?://[^\s<\)\]]+)")

_TRIM_TRAILING = ".,;:!?)]}'\""


def linkify_bare_urls(text: str) -> str:
    """Turn bare https://... URLs into markdown links for clickable QLabel text."""

    def _repl(match: re.Match[str]) -> str:
        url = match.group(1)
        # Avoid double-linking URLs already inside a markdown link destination.
        start = match.start(1)
        prefix = match.string[max(0, start - 1) : start]
        if prefix == "]" and "](" in match.string[max(0, start - 300) : start]:
            return url
        trailing = ""
        while url and url[-1] in _TRIM_TRAILING:
            trailing = url[-1] + trailing
            url = url[:-1]
        if not url:
            return match.group(1)
        return f"[{url}]({url}){trailing}"

    return _BARE_URL_RE.sub(_repl, text)


class ClickableLabel(QLabel):
    clicked = Signal(str)

    def __init__(
        self, text: str, payload: str, color: str, parent: QWidget | None = None
    ) -> None:
        super().__init__(text, parent)
        self.payload = payload
        self.setStyleSheet(f"color: {color}; text-decoration: underline; font-weight: bold;")
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.clicked.emit(self.payload)


class ChatPanel(QWidget):
    query_submitted = Signal(str)
    result_clicked = Signal(object)

    def __init__(
        self, parent: QWidget | None = None, *, settings: Settings | None = None
    ) -> None:
        super().__init__(parent)
        self._loading: QWidget | None = None
        self._active_query_row: QWidget | None = None
        self._scroll_anchor: QWidget | None = None
        self._backend_ready = False
        self._backend_reason = "Waiting for the database and index to load..."
        self._busy = False
        self._busy_reason = "Searching... please wait."
        self._startup_settings = settings
        resolved = settings or get_settings()
        self.palette = get_palette(resolved.GUI_THEME.value)
        self._build()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        top = QHBoxLayout()
        top.addWidget(QLabel("Mode:", self))
        self.mode_combo = QComboBox(self)
        # Display labels describe granularity (what you get back); the stored
        # userData keeps the SearchMode values the backend expects, so labels
        # can be renamed freely without breaking search.
        self.mode_combo.addItem("auto", "auto")
        self.mode_combo.addItem("hybrid", "hybrid")
        self.mode_combo.addItem("summary", "summary")
        self.mode_combo.addItem("chunk", "chunk")
        self.mode_combo.addItem("keyword", "keyword")
        # Default to the .env configured mode so the chat dropdown and the
        # Settings panel stay in sync. Without an embedding engine only
        # keyword retrieval can run, so show that from the start.
        try:
            settings = self._startup_settings or get_settings()
            default_mode = (
                "keyword"
                if settings.EMBEDDING_PROVIDER.value == "NONE"
                else settings.SEARCH_MODE.value
            )
        except Exception:  # noqa: BLE001
            default_mode = "auto"
        idx = self.mode_combo.findData(default_mode)
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)
        self.mode_combo.setToolTip(
            "auto: try chunk first; if retrieval is empty or the answer declines, "
            "retry once with hybrid (provenance shown with the answer).\n"
            "hybrid: chunks + summaries + keywords, fused and reranked (best recall).\n"
            "summary: one file-level match per file (which files are about this?).\n"
            "chunk: passage vector search, no keywords (fast, literal; reranked when enabled).\n"
            "keyword: full-text/BM25 only; no query embedding or reranker. "
            "Optional corpus/synonym expansion (defaults to corpus when unset)."
        )
        top.addWidget(self.mode_combo)
        self.answer_check = QCheckBox("LLM answer", self)
        self.answer_check.setChecked(True)
        self.answer_check.setToolTip(
            "Synthesize a cited answer with the configured text LLM (TEXT_LLM_PROVIDER). "
            "Uncheck for retrieved passages only."
        )
        top.addWidget(self.answer_check)
        top.addStretch()
        layout.addLayout(top)

        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet(
            f"background-color: {self.palette.surface_bg}; border: none; border-radius: 8px;"
        )
        self.scroll_widget = QWidget()
        self.scroll_layout = QVBoxLayout(self.scroll_widget)
        self.scroll_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.scroll_layout.setSpacing(14)
        self.scroll.setWidget(self.scroll_widget)
        layout.addWidget(self.scroll, 1)
        # Anchor each exchange at its question: after the layout pass grows a
        # long answer, keeping the view pinned to the bottom would push the
        # question and the start of the answer out of view. The anchor is
        # re-applied after wrap-height changes instead.
        self.scroll.verticalScrollBar().rangeChanged.connect(self._on_scroll_range_changed)

        bottom = QHBoxLayout()
        self.input = QLineEdit(self)
        self.input.setPlaceholderText("Ask a question about your files... (Enter to send)")
        self.input.returnPressed.connect(self._on_send)
        bottom.addWidget(self.input)
        self.send_btn = QPushButton("Send", self)
        self.send_btn.clicked.connect(self._on_send)
        bottom.addWidget(self.send_btn)
        layout.addLayout(bottom)

        self.set_backend_state(
            False, "Waiting for the database and index to load..."
        )
        self.add_assistant_message(
            "Starting up — connecting to the database and loading the search index. "
            "Questions are enabled as soon as it's ready."
        )

    def set_backend_state(self, ready: bool, reason: str = "") -> None:
        """Gate querying: only enable the input once the backend is usable.

        Prevents the misleading "embedding engine not configured" error when a
        question is sent while the database/index is still loading at startup.
        """
        self._backend_ready = ready
        self._backend_reason = reason or "Waiting for the database and index to load..."
        self._update_query_enabled()

    def set_busy(self, busy: bool, reason: str = "") -> None:
        """Disable input while one search runs, preventing overlapping workers."""
        self._busy = busy
        if busy:
            self._busy_reason = reason or "Searching... please wait."
        self._update_query_enabled()

    def focus_input(self) -> None:
        """Return keyboard focus to the query box after a response."""
        if self.input.isEnabled():
            self.input.setFocus(Qt.FocusReason.OtherFocusReason)

    def _update_query_enabled(self) -> None:
        enabled = self._backend_ready and not self._busy
        self.input.setEnabled(enabled)
        self.send_btn.setEnabled(enabled)
        if self._busy:
            hint = self._busy_reason
        elif not self._backend_ready:
            hint = self._backend_reason
        else:
            hint = ""
        if hint:
            self.input.setPlaceholderText(hint)
            self.input.setToolTip(hint)
        else:
            self.input.setPlaceholderText(
                "Ask a question about your files... (Enter to send)"
            )
            self.input.setToolTip("")

    def _on_send(self) -> None:
        if not self.input.isEnabled() or self._busy:
            return
        text = self.input.text().strip()
        if not text:
            return
        self.input.clear()
        self.add_user_message(text)
        self.query_submitted.emit(text)

    def active_mode(self) -> str:
        data = self.mode_combo.currentData()
        if isinstance(data, str) and data:
            return data
        # Fallback for any combo without userData (never the case above).
        return self.mode_combo.currentText()

    def set_mode(self, mode: str) -> None:
        """Select a mode in the dropdown (used after Settings saves .env)."""
        if not mode:
            return
        idx = self.mode_combo.findData(mode)
        if idx < 0:
            idx = self.mode_combo.findText(mode)
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)

    def apply_theme(self, theme: str) -> None:
        self.palette = get_palette(theme)
        p = self.palette
        self.scroll.setStyleSheet(
            f"background-color: {p.surface_bg}; border: none; border-radius: 8px;"
        )
        for widget in self.scroll_widget.findChildren(QWidget):
            style = widget.property("mrag_style")
            if style == "user_bubble":
                widget.setStyleSheet(
                    f"background-color: {p.user_bubble_bg}; color: {p.user_bubble_text}; "
                    "border-radius: 12px; padding: 10px;"
                )
            elif style == "user_text":
                widget.setStyleSheet(f"color: {p.user_bubble_text};")
            elif style == "assistant_bubble":
                widget.setStyleSheet(
                    f"background-color: {p.assistant_bubble_bg}; "
                    f"color: {p.assistant_bubble_text}; border-radius: 12px; padding: 12px;"
                )
            elif style == "assistant_text":
                widget.setStyleSheet(f"color: {p.assistant_bubble_text};")
            elif style == "muted":
                widget.setStyleSheet(
                    f"color: {p.text_muted}; font-size: 10px; padding-top: 2px;"
                )
            elif style == "card":
                widget.setStyleSheet(
                    f"background-color: {p.card_bg}; border-radius: 6px; padding: 8px;"
                )
            elif style == "badge":
                widget.setStyleSheet(
                    f"background-color: {p.badge_bg}; color: {p.badge_text}; "
                    "border-radius: 4px; padding: 2px 6px; font-size: 10px; font-weight: bold;"
                )
            elif style == "accent_badge":
                widget.setStyleSheet(
                    f"background-color: {p.accent}; color: {p.accent_text}; "
                    "border-radius: 4px; padding: 2px 6px; font-size: 10px; font-weight: bold;"
                )
            elif style == "link":
                widget.setStyleSheet(
                    f"color: {p.link}; text-decoration: underline; font-weight: bold;"
                )
            elif style == "muted_small":
                widget.setStyleSheet(f"color: {p.text_muted}; font-size: 11px;")
            elif style == "link_italic":
                widget.setStyleSheet(f"color: {p.link}; font-style: italic;")

    def answer_enabled(self) -> bool:
        return self.answer_check.isChecked()

    def add_user_message(self, text: str) -> None:
        p = self.palette
        bubble = QFrame()
        bubble.setProperty("mrag_style", "user_bubble")
        bubble.setStyleSheet(
            f"background-color: {p.user_bubble_bg}; color: {p.user_bubble_text}; "
            "border-radius: 12px; padding: 10px;"
        )
        bubble.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        inner = QVBoxLayout(bubble)
        label = QLabel(text)
        label.setProperty("mrag_style", "user_text")
        label.setWordWrap(True)
        # Selectable so the user can copy their own prompt.
        label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        label.setCursor(QCursor(Qt.CursorShape.IBeamCursor))
        label.setStyleSheet(f"color: {p.user_bubble_text};")
        inner.addWidget(label)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addStretch()
        row_layout.addWidget(bubble)
        self.scroll_layout.addWidget(row)
        self._active_query_row = row
        self._scroll_anchor = row
        self._scroll_to_anchor()

    def add_assistant_message(
        self, text: str, results: list | None = None, cited: set[int] | list[int] | None = None
    ) -> None:
        p = self.palette
        bubble = QFrame()
        bubble.setProperty("mrag_style", "assistant_bubble")
        bubble.setStyleSheet(
            f"background-color: {p.assistant_bubble_bg}; "
            f"color: {p.assistant_bubble_text}; border-radius: 12px; padding: 12px;"
        )
        inner = QVBoxLayout(bubble)
        inner.setSpacing(8)

        body = QLabel(linkify_bare_urls(text or "(no answer)"))
        body.setProperty("mrag_style", "assistant_text")
        body.setWordWrap(True)
        body.setTextFormat(Qt.TextFormat.MarkdownText)
        # Selectable + clickable links (was non-interactive, so text behaved like an image).
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        body.setOpenExternalLinks(True)
        body.setStyleSheet(f"color: {p.assistant_bubble_text};")
        inner.addWidget(body)

        items = list(results or [])
        if cited:
            # The passages the answer cites are what the user wants to see.
            # Reranking can still place a keyword-matching but unrelated hit
            # (e.g. a video frame) on top, so surface cited passages first while
            # preserving each card's original [N] citation number. Cited cards
            # follow the answer's mention order (first [3] then [2] -> card [3]
            # first), uncited cards keep rank order after the divider.
            if isinstance(cited, (list, tuple)):
                order: dict = {}
                for idx, rank in enumerate(cited):
                    if rank not in order:
                        order[rank] = idx
                cited_set = set(cited)
                items.sort(
                    key=lambda it: (
                        (0, order.get(it.get("rank"), 10**9))
                        if it.get("rank") in cited_set
                        else (1, it.get("rank") or 0)
                    )
                )
            else:
                items.sort(
                    key=lambda it: (it.get("rank") not in cited, it.get("rank") or 0)
                )
        divider_pending = bool(cited) and any(
            it.get("rank") not in cited for it in items
        )

        for item in items:
            result = item["result"]
            record = result.record
            rank = item.get("rank")
            is_cited = bool(cited and rank in cited)
            if divider_pending and not is_cited:
                divider_pending = False
                divider = QLabel("Other matches (not cited by the answer)")
                divider.setProperty("mrag_style", "muted")
                divider.setStyleSheet(
                    f"color: {p.text_muted}; font-size: 10px; padding-top: 2px;"
                )
                inner.addWidget(divider)
            card = QFrame()
            card.setProperty("mrag_style", "card")
            card.setStyleSheet(
                f"background-color: {p.card_bg}; border-radius: 6px; padding: 8px;"
            )
            card_layout = QVBoxLayout(card)
            card_layout.setSpacing(4)
            header = QHBoxLayout()
            # A cited card shows only its citation number: uncalibrated rerank
            # scores commonly read ~0% for exactly the passages the answer used,
            # so pairing such a score with a "cited by answer" tag is misleading.
            if is_cited:
                badge_text = f"[{item.get('rank', '?')}]"
            else:
                badge_text = (
                    f"[{item.get('rank', '?')}] · "
                    f"{int(max(result.score, 0.0) * 100)}%"
                )
            badge = QLabel(badge_text)
            badge.setProperty("mrag_style", "badge")
            badge.setStyleSheet(
                f"background-color: {p.badge_bg}; color: {p.badge_text}; "
                "border-radius: 4px; padding: 2px 6px; font-size: 10px; font-weight: bold;"
            )
            header.addWidget(badge)
            if is_cited:
                tag = QLabel("cited by answer")
                tag.setProperty("mrag_style", "accent_badge")
                tag.setStyleSheet(
                    f"background-color: {p.accent}; color: {p.accent_text}; "
                    "border-radius: 4px; padding: 2px 6px; font-size: 10px; font-weight: bold;"
                )
                header.addWidget(tag)
            stamp = (
                f" @ {record.timestamp_start:.1f}s"
                if record.timestamp_start is not None
                else ""
            )
            link = ClickableLabel(f"{record.filename}{stamp}", item["key"], p.link)
            link.setProperty("mrag_style", "link")
            link.clicked.connect(lambda key: self.result_clicked.emit(key))
            header.addWidget(link)
            header.addStretch()
            card_layout.addLayout(header)
            snippet = (record.content or "").replace("\n", " ")
            snippet = snippet[:160] + "..." if len(snippet) > 160 else snippet
            snip = QLabel(snippet)
            snip.setProperty("mrag_style", "muted_small")
            snip.setWordWrap(True)
            snip.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
                | Qt.TextInteractionFlag.TextSelectableByKeyboard
            )
            snip.setCursor(QCursor(Qt.CursorShape.IBeamCursor))
            snip.setStyleSheet(f"color: {p.text_muted}; font-size: 11px;")
            card_layout.addWidget(snip)
            inner.addWidget(card)

        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(bubble)
        row_layout.addStretch()
        self.scroll_layout.addWidget(row)
        # Keep the current question visible with the start of its answer.
        self._scroll_anchor = self._active_query_row or row
        self._scroll_to_anchor()

    def show_loading(self) -> None:
        self._loading = QWidget()
        layout = QHBoxLayout(self._loading)
        layout.setContentsMargins(15, 5, 0, 5)
        label = QLabel("Searching...")
        label.setProperty("mrag_style", "link_italic")
        label.setStyleSheet(f"color: {self.palette.link}; font-style: italic;")
        layout.addWidget(label)
        self.scroll_layout.addWidget(self._loading)
        self._scroll_anchor = self._active_query_row or self._loading
        self._scroll_to_anchor()

    def hide_loading(self) -> None:
        if self._loading is not None:
            self.scroll_layout.removeWidget(self._loading)
            self._loading.deleteLater()
            self._loading = None

    def _scroll_to_anchor(self) -> None:
        """Move the viewport so the anchored question (or message) is at the top.

        Qt finalizes wrapped label heights after addWidget returns, so the
        immediate attempt is repeated on the next event-loop turns and again
        from rangeChanged when the scrollable height settles.
        """
        self._apply_scroll_anchor()
        QTimer.singleShot(50, self._apply_scroll_anchor)
        QTimer.singleShot(300, self._apply_scroll_anchor)

    def _apply_scroll_anchor(self) -> None:
        anchor = self._scroll_anchor
        if anchor is None:
            return
        try:
            y = anchor.mapTo(self.scroll_widget, QPoint(0, 0)).y()
        except RuntimeError:
            # The anchor was deleted (e.g. transient loading row).
            self._scroll_anchor = None
            return
        bar = self.scroll.verticalScrollBar()
        bar.setValue(max(bar.minimum(), min(y, bar.maximum())))

    def _on_scroll_range_changed(self) -> None:
        # Fires when wrapped-label heights settle. Re-apply the anchor so a
        # long answer never scrolls its own question out of view.
        self._apply_scroll_anchor()
