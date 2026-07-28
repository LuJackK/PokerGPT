from __future__ import annotations

import json
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import time
import tkinter as tk
from tkinter import filedialog
from typing import Any, Callable

from .engine import ActionType, EngineError
from .harness import PlayHarness, SetupOptions


BG = "#F3F6FA"
PANEL = "#FFFFFF"
PANEL_SOFT = "#EEF3F8"
LINE = "#CCD5DF"
INK = "#152033"
MUTED = "#697386"
MUTED_BRIGHT = "#465166"
FELT = "#A8D997"
FELT_DARK = "#638E5B"
MINT = "#2F8A3B"
GOLD = "#F2C94C"
RED = "#D83A2E"
BLUE = "#1261C9"
FONT = "Segoe UI"
MONO = "Cascadia Mono"
SERIF = "Georgia"


class PokerDesktopApp:
    """Single-process native interface for the local PokerGPT play harness."""

    def __init__(self, root: tk.Tk, harness: PlayHarness | None = None) -> None:
        self.root = root
        self.harness = harness or PlayHarness()
        self.state = self.harness.snapshot()
        self.seat_controllers = ["HUMAN", "BOT", "BOT", "BOT", "BOT", "BOT"]
        self._seat_buttons: list[tk.Button] = []
        self._handoff_prompted_at: int | None = None
        self._table_canvas: tk.Canvas | None = None
        self._table_resize_job: str | None = None
        self._worker_queue: Queue[tuple[str, Any, Callable[[Any], None] | None]] = (
            Queue()
        )
        self._automatic_transition_pending = False
        self._working_status_label: tk.Label | None = None
        self._thinking_seat: int | None = None
        self._notice: str | None = None
        self._bet_value: tk.IntVar | None = None
        self.harness.set_progress_callback(
            lambda seat: self._worker_queue.put(("progress", seat, None))
        )

        self.root.title("PokerGPT Play Harness")
        self.root.configure(bg=BG)
        self.root.geometry("1600x900")
        self.root.minsize(1180, 720)
        self.root.option_add("*Font", (FONT, 10))
        self.root.option_add("*tearOff", False)
        self.root.protocol("WM_DELETE_WINDOW", self.root.destroy)

        self.shell = tk.Frame(root, bg=BG)
        self.shell.pack(fill="both", expand=True)
        self._build_header()
        self.content = tk.Frame(self.shell, bg=BG)
        self.content.pack(fill="both", expand=True)
        self.show_setup()
        self.root.after(40, self._poll_worker)

    def _build_header(self) -> None:
        header = tk.Frame(self.shell, bg=PANEL, height=58)
        header.pack(fill="x")
        header.pack_propagate(False)

        brand = tk.Button(
            header,
            text="♠  PokerGPT Play Harness",
            command=self._home,
            justify="left",
            relief="flat",
            bd=0,
            bg=PANEL,
            activebackground=PANEL_SOFT,
            activeforeground=INK,
            fg=INK,
            font=(FONT, 15, "bold"),
            cursor="hand2",
        )
        brand.pack(side="left", padx=28)

        self.header_status = tk.Label(
            header,
            text="●  LOCAL MODEL · OPEN CARDS",
            bg=PANEL,
            fg=BLUE,
            font=(MONO, 9),
        )
        self.header_status.pack(side="right", padx=28)

        tk.Frame(self.shell, height=1, bg=LINE).pack(fill="x")

    def _clear_content(self) -> None:
        for child in self.content.winfo_children():
            child.destroy()
        self._table_canvas = None

    def _submit_work(
        self,
        operation: Callable[[], Any],
        *,
        label: str,
        on_success: Callable[[Any], None],
        preserve_table: bool = False,
        minimum_ms: int = 0,
    ) -> None:
        if self._automatic_transition_pending:
            return
        self._automatic_transition_pending = True
        if preserve_table and self.state.get("hand_number"):
            self._notice = label
            self.show_table()
        else:
            self._show_working(label)

        def run() -> None:
            started = time.monotonic()
            try:
                result = operation()
            except Exception as exc:  # Presented on the Tk thread below.
                self._worker_queue.put(("error", exc, None))
            else:
                remaining = minimum_ms / 1000 - (time.monotonic() - started)
                if remaining > 0:
                    time.sleep(remaining)
                self._worker_queue.put(("ok", result, on_success))

        Thread(target=run, name="pokergpt-model-worker", daemon=True).start()

    def _poll_worker(self) -> None:
        try:
            kind, payload, callback = self._worker_queue.get_nowait()
        except Empty:
            self.root.after(40, self._poll_worker)
            return
        if kind == "progress":
            self._thinking_seat = int(payload)
            if (
                self._working_status_label is not None
                and self._working_status_label.winfo_exists()
            ):
                self._working_status_label.configure(
                    text=f"Seat {payload} · PokerGPT is thinking…"
                )
        elif kind == "error":
            self._automatic_transition_pending = False
            self._thinking_seat = None
            self._notice = f"Automatic play paused: {payload}"
            self.state = self.harness.snapshot()
            if self.state.get("hand_number"):
                self.show_table()
            else:
                self.show_setup()
        elif callback is not None:
            self._automatic_transition_pending = False
            callback(payload)
        self.root.after(40, self._poll_worker)

    def _show_working(self, label: str) -> None:
        self._clear_content()
        self.header_status.configure(text="MODEL · GETTING READY", fg=BLUE)
        frame = tk.Frame(self.content, bg=BG)
        frame.pack(fill="both", expand=True)
        tk.Label(
            frame,
            text="PokerGPT",
            bg=BG,
            fg=BLUE,
            font=(SERIF, 34),
        ).pack(pady=(210, 12))
        self._working_status_label = tk.Label(
            frame,
            text=label,
            bg=BG,
            fg=INK,
            font=(FONT, 13, "bold"),
        )
        self._working_status_label.pack()
        tk.Label(
            frame,
            text=(
                "The model runs on a background worker. Human controls remain "
                "disabled until the authoritative engine transition completes."
            ),
            bg=BG,
            fg=MUTED,
            wraplength=520,
            justify="center",
            font=(FONT, 9),
        ).pack(pady=10)

    def show_setup(self) -> None:
        self._clear_content()
        self.header_status.configure(text="●  LOCAL MODEL · OPEN CARDS", fg=BLUE)
        page = tk.Frame(self.content, bg=BG)
        page.pack(fill="both", expand=True, padx=48, pady=34)
        page.columnconfigure(0, weight=6)
        page.columnconfigure(1, weight=5)
        page.rowconfigure(0, weight=1)

        intro = tk.Frame(page, bg=BG)
        intro.grid(row=0, column=0, sticky="nsew", padx=(15, 75), pady=60)
        tk.Label(
            intro,
            text="SIX-MAX RESEARCH TABLE",
            bg=BG,
            fg=BLUE,
            font=(FONT, 9, "bold"),
        ).pack(anchor="w")
        tk.Label(
            intro,
            text="Play the model.\nInspect every choice.",
            bg=BG,
            fg=INK,
            justify="left",
            font=(SERIF, 42),
        ).pack(anchor="w", pady=(16, 24))
        tk.Label(
            intro,
            text=(
                "Run an independent 100 BB hand with any mix of humans and "
                "automatic seats. The engine owns the rules; the interface keeps "
                "the reasoning visible."
            ),
            bg=BG,
            fg=MUTED_BRIGHT,
            justify="left",
            wraplength=560,
            font=(FONT, 12),
        ).pack(anchor="w")
        contract = tk.Frame(intro, bg=BG)
        contract.pack(anchor="w", pady=28)
        for label in ("6 SEATS", "100 BB", "0.5 / 1 BLINDS", "NO LIMIT"):
            tk.Label(
                contract,
                text=label,
                bg=PANEL_SOFT,
                fg=MUTED_BRIGHT,
                padx=11,
                pady=6,
                font=(FONT, 8),
            ).pack(side="left", padx=(0, 7))

        panel = tk.Frame(
            page,
            bg=PANEL,
            highlightbackground=LINE,
            highlightthickness=1,
            padx=28,
            pady=24,
        )
        panel.grid(row=0, column=1, sticky="nsew", padx=(0, 15), pady=5)

        top = tk.Frame(panel, bg=PANEL)
        top.pack(fill="x")
        heading = tk.Frame(top, bg=PANEL)
        heading.pack(side="left")
        self._eyebrow(heading, "NEW TABLE").pack(anchor="w")
        tk.Label(
            heading,
            text="Choose your lineup",
            bg=PANEL,
            fg=INK,
            font=(FONT, 17, "bold"),
        ).pack(anchor="w", pady=(0, 2))
        self.count_label = tk.Label(
            top,
            text="1 human",
            bg=PANEL,
            fg=BLUE,
            font=(SERIF, 19),
        )
        self.count_label.pack(side="right")

        self._divider(panel).pack(fill="x", pady=20)
        self._field_label(panel, "Human players").pack(anchor="w")
        self.human_count = tk.IntVar(value=1)
        scale = tk.Scale(
            panel,
            from_=0,
            to=6,
            variable=self.human_count,
            command=self._set_human_count,
            orient="horizontal",
            resolution=1,
            showvalue=False,
            bd=0,
            highlightthickness=0,
            bg=PANEL,
            activebackground=BLUE,
            troughcolor="#D9E2EC",
            fg=INK,
        )
        scale.pack(fill="x", pady=(6, 2))
        ticks = tk.Frame(panel, bg=PANEL)
        ticks.pack(fill="x")
        for index in range(7):
            ticks.columnconfigure(index, weight=1)
            tk.Label(
                ticks,
                text=str(index),
                bg=PANEL,
                fg=MUTED,
                font=(MONO, 8),
            ).grid(row=0, column=index)

        self._field_label(panel, "Seat assignment").pack(anchor="w", pady=(18, 8))
        seats = tk.Frame(panel, bg=PANEL)
        seats.pack(fill="x")
        for column in range(6):
            seats.columnconfigure(column, weight=1)
            button = tk.Button(
                seats,
                command=lambda index=column: self._toggle_seat(index),
                relief="flat",
                bd=0,
                padx=3,
                pady=10,
                cursor="hand2",
                font=(FONT, 8, "bold"),
            )
            button.grid(row=0, column=column, sticky="ew", padx=3)
            self._seat_buttons.append(button)

        form = tk.Frame(panel, bg=PANEL)
        form.pack(fill="x", pady=(22, 0))
        form.columnconfigure(0, weight=1)
        form.columnconfigure(1, weight=1)
        seed_box = tk.Frame(form, bg=PANEL)
        seed_box.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self._field_label(seed_box, "Session seed").pack(anchor="w")
        self.seed_entry = tk.Entry(
            seed_box,
            bg="#F7F9FC",
            fg=INK,
            insertbackground=INK,
            relief="flat",
            bd=0,
            highlightbackground=LINE,
            highlightthickness=1,
            font=(MONO, 10),
        )
        self.seed_entry.insert(0, "1337")
        self.seed_entry.pack(fill="x", ipady=9, pady=(6, 0))

        button_box = tk.Frame(form, bg=PANEL)
        button_box.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        self._field_label(button_box, "Opening button").pack(anchor="w")
        self.button_seat = tk.StringVar(value="Seat 1")
        option = tk.OptionMenu(
            button_box,
            self.button_seat,
            *[f"Seat {seat}" for seat in range(1, 7)],
        )
        option.configure(
            bg="#F7F9FC",
            fg=INK,
            activebackground=PANEL_SOFT,
            activeforeground=INK,
            relief="flat",
            bd=0,
            highlightbackground=LINE,
            highlightthickness=1,
            anchor="w",
        )
        option["menu"].configure(bg=PANEL_SOFT, fg=INK)
        option.pack(fill="x", ipady=4, pady=(6, 0))

        self.fixed_button = tk.BooleanVar(value=False)
        fixed = tk.Checkbutton(
            panel,
            text="Fix dealer button for reproducible hands",
            variable=self.fixed_button,
            bg=PANEL,
            fg=MUTED_BRIGHT,
            activebackground=PANEL,
            activeforeground=INK,
            selectcolor="#F7F9FC",
            font=(FONT, 9),
        )
        fixed.pack(anchor="w", pady=(18, 10))

        self.show_all_cards = tk.BooleanVar(value=True)
        open_cards = tk.Checkbutton(
            panel,
            text="Show every player's hole cards (research table)",
            variable=self.show_all_cards,
            bg=PANEL,
            fg=MUTED_BRIGHT,
            activebackground=PANEL,
            activeforeground=INK,
            selectcolor="#F7F9FC",
            font=(FONT, 9, "bold"),
        )
        open_cards.pack(anchor="w", pady=(0, 10))

        model = tk.Frame(
            panel,
            bg="#F5F8FC",
            highlightbackground=LINE,
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        model.pack(fill="x", pady=(5, 0))
        tk.Label(
            model,
            text="✦",
            bg="#F5F8FC",
            fg=BLUE,
            font=(SERIF, 16),
        ).pack(side="left", padx=(0, 10))
        model_copy = tk.Frame(model, bg="#F5F8FC")
        model_copy.pack(side="left", fill="x", expand=True)
        tk.Label(
            model_copy,
            text="PokerGPT v0.8.1 · seed 1337 · best",
            bg="#F5F8FC",
            fg=INK,
            font=(FONT, 9, "bold"),
        ).pack(anchor="w")
        tk.Label(
            model_copy,
            text="Pinned checkpoint · validated before first bot action",
            bg="#F5F8FC",
            fg=MINT,
            font=(FONT, 8),
        ).pack(anchor="w", pady=(2, 0))

        tk.Label(
            panel,
            text=(
                "Automatic seats share one immutable model. Raw argmax predictions "
                "remain unmasked; any legality repair is shown in the inspector."
            ),
            bg=PANEL,
            fg=MUTED,
            justify="left",
            wraplength=460,
            font=(FONT, 8),
        ).pack(anchor="w", pady=(9, 14))

        self._primary_button(
            panel,
            "DEAL THE FIRST HAND   →",
            self._start_table,
        ).pack(fill="x", ipady=5)
        self._refresh_seat_buttons()

    def _set_human_count(self, value: str) -> None:
        count = int(float(value))
        self.seat_controllers = [
            "HUMAN" if index < count else "BOT" for index in range(6)
        ]
        self._refresh_seat_buttons()

    def _toggle_seat(self, index: int) -> None:
        self.seat_controllers[index] = (
            "BOT" if self.seat_controllers[index] == "HUMAN" else "HUMAN"
        )
        self.human_count.set(
            sum(controller == "HUMAN" for controller in self.seat_controllers)
        )
        self._refresh_seat_buttons()

    def _refresh_seat_buttons(self) -> None:
        if not self._seat_buttons:
            return
        human_count = sum(
            controller == "HUMAN" for controller in self.seat_controllers
        )
        self.count_label.configure(
            text=f"{human_count} human{'s' if human_count != 1 else ''}"
        )
        for index, button in enumerate(self._seat_buttons):
            human = self.seat_controllers[index] == "HUMAN"
            button.configure(
                text=f"{index + 1}\n{'HUMAN' if human else 'GPT'}",
                bg="#E8F4E8" if human else "#E8F1FE",
                activebackground="#DDEEDD" if human else "#D8E8FC",
                fg=MINT if human else BLUE,
                activeforeground=INK,
                highlightbackground="#83B57D" if human else "#7BA9E6",
                highlightthickness=1,
            )

    def _start_table(self) -> None:
        try:
            seed = int(self.seed_entry.get().strip())
            button = int(self.button_seat.get().split()[-1])
            options = SetupOptions(
                human_count=sum(
                    controller == "HUMAN"
                    for controller in self.seat_controllers
                ),
                seat_controllers=tuple(self.seat_controllers),
                random_seed=seed,
                initial_button_seat=button,
                fixed_button=self.fixed_button.get(),
                show_all_cards=self.show_all_cards.get(),
            )
        except (ValueError, TypeError, EngineError) as exc:
            self.header_status.configure(
                text=f"SETUP NEEDS ATTENTION · {exc}", fg=RED
            )
            return

        bot_count = sum(item == "BOT" for item in self.seat_controllers)
        label = (
            "Validating artifacts and loading the pretrained model…"
            if bot_count
            else "Dealing the first hand…"
        )
        self._submit_work(
            lambda: self.harness.setup(options, run_automatic=False),
            label=label,
            on_success=lambda state: self._progression_ready(state, delay_ms=350),
        )

    def _progression_ready(
        self, state: dict[str, Any], *, delay_ms: int = 650
    ) -> None:
        """Render each authoritative turn before advancing the next bot."""
        self.state = state
        self._handoff_prompted_at = None
        self._thinking_seat = None
        self._notice = None
        self.show_table()
        if (
            state.get("status") == "ACTIVE"
            and state.get("actor_seat") is not None
            and next(
                (
                    item["controller"]
                    for item in state.get("controllers", [])
                    if item["seat"] == state["actor_seat"]
                ),
                "HUMAN",
            )
            == "BOT"
        ):
            self._automatic_transition_pending = True
            self.root.after(delay_ms, self._begin_bot_turn)

    def _begin_bot_turn(self) -> None:
        self._automatic_transition_pending = False
        seat = self.state.get("actor_seat")
        if seat is None or self.state.get("status") != "ACTIVE":
            return
        self._thinking_seat = int(seat)
        self._notice = f"Seat {seat} · PokerGPT is thinking…"
        self.show_table()
        self._submit_work(
            self.harness.advance_bot_once,
            label=self._notice,
            on_success=lambda state: self._progression_ready(state, delay_ms=700),
            preserve_table=True,
            minimum_ms=900,
        )

    def show_table(self) -> None:
        self._clear_content()
        checkpoint = self.state.get("checkpoint", {})
        runtime_label = (
            f"{checkpoint.get('device', 'unloaded')} · "
            f"{checkpoint.get('precision', 'unloaded')}"
        )
        self.header_status.configure(
            text=(
                f"●  HAND {self.state['hand_number']} · "
                f"{runtime_label} · "
                f"{'OPEN CARDS' if self.state.get('setup', {}).get('show_all_cards') else 'PASS & PLAY'}"
            ),
            fg=BLUE,
        )

        toolbar = tk.Frame(self.content, bg=PANEL_SOFT, height=48)
        toolbar.pack(fill="x")
        toolbar.pack_propagate(False)
        tk.Label(
            toolbar,
            text=(
                f"LIVE HAND    Hand {self.state['hand_number']}    "
                f"{str(self.state.get('street') or self.state['status']).title()}"
            ),
            bg=PANEL_SOFT,
            fg=INK,
            font=(MONO, 9),
        ).pack(side="left", padx=22)
        self._small_button(toolbar, "DOWNLOAD", self._download_transcript).pack(
            side="right", padx=(6, 22), pady=9
        )
        self._small_button(toolbar, "LEAVE TABLE", self._home).pack(
            side="right", pady=9
        )

        body = tk.Frame(self.content, bg=BG)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)

        self._build_table_panel(body)
        self.root.after_idle(self._maybe_prompt_handoff)

    def _build_feed_panel(self, parent: tk.Frame) -> None:
        panel = tk.Frame(parent, bg=PANEL, padx=16, pady=18)
        panel.grid(row=0, column=0, sticky="nsew")
        self._eyebrow(panel, "PUBLIC RECORD").pack(anchor="w")
        tk.Label(
            panel,
            text="Action feed",
            bg=PANEL,
            fg=INK,
            font=(FONT, 14, "bold"),
        ).pack(anchor="w")
        tk.Frame(panel, bg=LINE, height=1).pack(fill="x", pady=14)
        feed = tk.Text(
            panel,
            bg=PANEL,
            fg=MUTED_BRIGHT,
            relief="flat",
            bd=0,
            wrap="word",
            padx=1,
            pady=2,
            font=(FONT, 9),
            cursor="arrow",
        )
        feed.pack(fill="both", expand=True)
        feed.tag_configure("sequence", foreground=MINT, font=(MONO, 8))
        feed.tag_configure("title", foreground=INK, font=(FONT, 9, "bold"))
        feed.tag_configure("detail", foreground=MUTED, font=(FONT, 8))
        for item in self.state.get("feed", []):
            feed.insert("end", f"E{item['sequence']:02d}  ", "sequence")
            feed.insert("end", f"{item['title']}\n", "title")
            feed.insert("end", f"       {item['detail']}\n\n", "detail")
        feed.configure(state="disabled")
        feed.see("end")

    def _build_table_panel(self, parent: tk.Frame) -> None:
        center = tk.Frame(parent, bg=BG)
        center.grid(row=0, column=0, sticky="nsew")
        center.rowconfigure(0, weight=1)
        center.columnconfigure(0, weight=1)

        canvas = tk.Canvas(
            center,
            bg=BG,
            bd=0,
            highlightthickness=0,
            width=1500,
            height=650,
        )
        canvas.grid(row=0, column=0, sticky="nsew", padx=16, pady=8)
        self._table_canvas = canvas
        canvas.bind("<Configure>", self._schedule_table_draw)

        actions = tk.Frame(
            center,
            bg=PANEL,
            highlightbackground="#B8C3CF",
            highlightthickness=1,
            padx=16,
            pady=10,
        )
        actions.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 8))
        if self.state["status"] == "COMPLETE":
            self._build_result_bar(actions)
        elif self.state.get("legal"):
            self._build_action_bar(actions)
        else:
            actor = self.state.get("actor_seat")
            text = (
                f"Seat {actor} is ready. Cards are visible; choose an action below."
                if self.state.get("handoff_required")
                else self._notice or "Automatic seats are resolving their actions."
            )
            tk.Label(
                actions,
                text=text,
                bg=PANEL,
                fg=MUTED_BRIGHT,
                font=(FONT, 10),
            ).pack(pady=8)

        status = tk.Frame(center, bg=PANEL_SOFT, height=34)
        status.grid(row=2, column=0, sticky="ew")
        status.pack_propagate(False)
        tk.Label(
            status,
            text=(
                "Game: Texas Hold’em (6-Max)     "
                f"Hand: {self.state['hand_number']}     "
                "Blinds: 0.5 / 1 BB     Ante: 0"
            ),
            bg=PANEL_SOFT,
            fg=MUTED_BRIGHT,
            font=(FONT, 9),
        ).pack(side="left", padx=22, pady=7)

    def _build_action_bar(self, parent: tk.Frame) -> None:
        legal = self.state["legal"]
        top = tk.Frame(parent, bg=PANEL)
        top.pack(fill="x")
        copy = tk.Frame(top, bg=PANEL)
        copy.pack(side="left")
        self._eyebrow(copy, "YOUR DECISION").pack(anchor="w")
        tk.Label(
            copy,
            text=f"Current turn: Seat {legal['seat']}",
            bg=PANEL,
            fg=BLUE,
            font=(FONT, 13, "bold"),
        ).pack(anchor="w")
        tk.Label(
            copy,
            text=(
                f"{legal['to_call_bb']} BB to call"
                if legal["to_call"]
                else "No chips to call"
            ),
            bg=PANEL,
            fg=MUTED,
            font=(FONT, 8),
        ).pack(anchor="w", pady=(2, 0))

        buttons = tk.Frame(top, bg=PANEL)
        buttons.pack(side="right")
        for action_name in legal["actions"]:
            action = ActionType(action_name)
            label = action.value.title()
            if action is ActionType.CALL:
                label += f" {legal['to_call_bb']}"
            tk.Button(
                buttons,
                text=label,
                command=lambda selected=action: self._act(selected),
                bg=RED if action is ActionType.FOLD else PANEL_SOFT,
                fg="#FFFFFF" if action is ActionType.FOLD else INK,
                activebackground="#BB2D24" if action is ActionType.FOLD else "#DCE5EF",
                activeforeground="#FFFFFF" if action is ActionType.FOLD else INK,
                relief="flat",
                bd=0,
                highlightbackground="#B7C1CC",
                highlightthickness=1,
                padx=22,
                pady=9,
                cursor="hand2",
                font=(FONT, 9, "bold"),
            ).pack(side="left", padx=4)

        aggressive = any(
            name in (ActionType.BET.value, ActionType.RAISE.value)
            for name in legal["actions"]
        )
        if not aggressive:
            return
        minimum = int(legal["minimum_aggressive_contribution"])
        maximum = int(legal["maximum_aggressive_contribution"])
        initial = min(maximum, max(minimum, int(self.state["pot"])))
        self._bet_value = tk.IntVar(value=initial)
        sizing = tk.Frame(parent, bg=PANEL)
        sizing.pack(fill="x", pady=(10, 0))
        tk.Label(
            sizing,
            text="Bet size",
            bg=PANEL,
            fg=INK,
            font=(FONT, 9, "bold"),
        ).pack(side="left", padx=(0, 8))
        amount = tk.Label(
            sizing,
            text=f"{initial / 100:.2f} BB",
            bg=PANEL_SOFT,
            fg=INK,
            padx=12,
            pady=7,
            font=(MONO, 10, "bold"),
        )
        amount.pack(side="left")

        def changed(raw: str) -> None:
            amount.configure(text=f"{int(float(raw)) / 100:.2f} BB")

        tk.Scale(
            sizing,
            from_=minimum,
            to=maximum,
            variable=self._bet_value,
            command=changed,
            orient="horizontal",
            resolution=1,
            showvalue=False,
            bg=PANEL,
            troughcolor="#C8D1DC",
            activebackground=BLUE,
            highlightthickness=0,
            bd=0,
            length=390,
        ).pack(side="left", fill="x", expand=True, padx=12)
        for label, chips in (
            ("Min", minimum),
            ("½ Pot", min(maximum, max(minimum, self.state["pot"] // 2))),
            ("Pot", initial),
            ("2× Pot", min(maximum, max(minimum, self.state["pot"] * 2))),
            ("All-In", maximum),
        ):
            self._small_button(
                sizing,
                label,
                lambda value=chips: self._bet_value.set(value),
            ).pack(side="left", padx=3)

    def _build_result_bar(self, parent: tk.Frame) -> None:
        awards = self.state.get("awards", [])
        winners = sorted({award["seat"] for award in awards})
        title = (
            f"Seat {winners[0]} wins"
            if len(winners) == 1
            else f"{len(winners)} seats split the pot"
        )
        copy = tk.Frame(parent, bg=PANEL)
        copy.pack(side="left")
        self._eyebrow(copy, "HAND COMPLETE").pack(anchor="w")
        tk.Label(
            copy,
            text=title,
            bg=PANEL,
            fg=INK,
            font=(SERIF, 17),
        ).pack(anchor="w")
        detail = " · ".join(
            f"Seat {award['seat']} +{award['amount_bb']} BB" for award in awards
        )
        tk.Label(
            copy,
            text=f"{detail}  ·  Next hand resets every stack to 100 BB.",
            bg=PANEL,
            fg=MUTED,
            font=(FONT, 8),
        ).pack(anchor="w", pady=(2, 0))
        self._primary_button(parent, "DEAL NEXT HAND   →", self._next_hand).pack(
            side="right"
        )

    def _build_telemetry_panel(self, parent: tk.Frame) -> None:
        panel = tk.Frame(parent, bg=PANEL, padx=16, pady=18)
        panel.grid(row=0, column=2, sticky="nsew")
        self._eyebrow(panel, "DECISION INSPECTOR").pack(anchor="w")
        tk.Label(
            panel,
            text="Model trace",
            bg=PANEL,
            fg=INK,
            font=(FONT, 14, "bold"),
        ).pack(anchor="w")
        tk.Label(
            panel,
            text="LIVE MODEL",
            bg="#231F15",
            fg=GOLD,
            padx=8,
            pady=4,
            font=(FONT, 7, "bold"),
        ).pack(anchor="w", pady=(10, 16))

        decisions = self.state.get("bot_telemetry", [])
        if decisions:
            latest = decisions[-1]
            card = tk.Frame(
                panel,
                bg="#151A18",
                highlightbackground="#273A34",
                highlightthickness=1,
                padx=13,
                pady=13,
            )
            card.pack(fill="x")
            tk.Label(
                card,
                text=f"RAW ARGMAX · SEAT {latest['seat']}",
                bg="#151A18",
                fg=MUTED,
                font=(FONT, 7),
            ).pack(anchor="w")
            tk.Label(
                card,
                text=latest["selected_token"],
                bg="#151A18",
                fg=BLUE,
                font=(MONO, 10, "bold"),
            ).pack(anchor="w", pady=(6, 13))
            for label, value in (
                ("Controller", "PokerGPT v0.8.1"),
                ("Mapped intent", latest["mapped_action"].title()),
                (
                    "Raw legality",
                    "Legal" if latest["raw_legal"] else "Requires repair",
                ),
                (
                    "Executed",
                    (
                        f"{latest['executed_action'].title()} · "
                        f"{latest['executed_contribution'] / 100:.2f} BB"
                        if latest["executed_contribution"]
                        else latest["executed_action"].title()
                    ),
                ),
            ):
                row = tk.Frame(card, bg="#151A18")
                row.pack(fill="x", pady=3)
                tk.Label(
                    row,
                    text=label,
                    bg="#151A18",
                    fg=MUTED,
                    font=(FONT, 8),
                ).pack(side="left")
                tk.Label(
                    row,
                    text=value,
                    bg="#151A18",
                    fg=MINT if label == "Executed" else MUTED_BRIGHT,
                    font=(FONT, 8, "bold"),
                ).pack(side="right")
            probabilities = latest.get("probabilities", {})
            if probabilities:
                tk.Label(
                    card,
                    text="\n".join(
                        f"{token:<22} {float(value):.4f}"
                        for token, value in probabilities.items()
                    ),
                    bg="#151A18",
                    fg=MUTED_BRIGHT,
                    justify="left",
                    anchor="w",
                    font=(MONO, 7),
                ).pack(fill="x", pady=(10, 0))
            sizing = latest.get("sampled_interval")
            if sizing is not None:
                tk.Label(
                    card,
                    text=(
                        f"Range ({sizing['lower_ratio']}, {sizing['upper_ratio']}] "
                        f"· sample {latest.get('sampled_contribution')} chips"
                    ),
                    bg="#151A18",
                    fg=GOLD,
                    wraplength=220,
                    justify="left",
                    font=(FONT, 7),
                ).pack(anchor="w", pady=(8, 0))
            if latest.get("repair_required"):
                tk.Label(
                    card,
                    text=f"Repair: {latest.get('repair_reason')}",
                    bg="#151A18",
                    fg=RED,
                    wraplength=220,
                    justify="left",
                    font=(FONT, 7, "bold"),
                ).pack(anchor="w", pady=(6, 0))
        else:
            tk.Label(
                panel,
                text="◌\n\nNo automatic decision yet",
                bg=PANEL,
                fg=MUTED,
                justify="center",
                font=(FONT, 10),
            ).pack(fill="x", pady=38)

        caveat = tk.Label(
            panel,
            text=(
                "The inspector preserves the full unmasked 13-token distribution, "
                "the deterministic size sample, and any engine-authoritative repair."
            ),
            bg="#181711",
            fg="#8F876E",
            justify="left",
            wraplength=215,
            padx=11,
            pady=10,
            font=(FONT, 8),
        )
        caveat.pack(fill="x", pady=(18, 0))

    def _schedule_table_draw(self, _: tk.Event[Any]) -> None:
        if self._table_resize_job is not None:
            self.root.after_cancel(self._table_resize_job)
        self._table_resize_job = self.root.after(30, self._draw_table)

    def _draw_table(self) -> None:
        canvas = self._table_canvas
        if canvas is None or not canvas.winfo_exists():
            return
        self._table_resize_job = None
        canvas.delete("all")
        # Always draw inside the canvas that Tk actually allocated. Using a
        # larger synthetic minimum here made the lower seats extend beneath the
        # action tray when Windows display scaling reduced the available height.
        width = max(canvas.winfo_width(), 1)
        height = max(canvas.winfo_height(), 1)
        cx, cy = width / 2, height * 0.47
        table_width = min(width * 0.58, 920)
        table_height = min(height * 0.46, 370)
        x1, y1 = cx - table_width / 2, cy - table_height / 2 + 14
        x2, y2 = cx + table_width / 2, cy + table_height / 2 + 14

        canvas.create_oval(
            x1 - 13, y1 - 13, x2 + 13, y2 + 13,
            fill="#4A525B",
            outline="#2E353D",
            width=3,
        )
        canvas.create_oval(
            x1,
            y1,
            x2,
            y2,
            fill=FELT,
            outline=FELT_DARK,
            width=4,
        )
        canvas.create_oval(
            x1 + 18, y1 + 18, x2 - 18, y2 - 18,
            outline="#C4E7BA",
            width=2,
        )
        canvas.create_text(
            cx,
            cy + 85,
            text="POKERGPT · RESEARCH TABLE",
            fill="#5B9C53",
            justify="center",
            font=(FONT, 10, "bold"),
        )
        canvas.create_rectangle(
            cx - 105, cy - 119, cx + 105, cy - 78,
            fill="#F7FBF5", outline="#789C72", width=1,
        )
        canvas.create_text(
            cx,
            cy - 99,
            text=f"Pot: {self.state['pot'] / 100:.2f} BB",
            fill=INK,
            font=(FONT, 14, "bold"),
        )
        self._draw_board(canvas, cx, cy - 23)
        actor = self.state.get("actor_seat")
        if actor is not None:
            canvas.create_rectangle(
                cx - 145, cy + 40, cx + 145, cy + 76,
                fill="#FFE38A", outline="#D6A900", width=1,
            )
            canvas.create_text(
                cx,
                cy + 58,
                text=(
                    f"Seat {actor} · PokerGPT thinking…"
                    if self._thinking_seat == actor
                    else f"Current turn: Seat {actor}"
                ),
                fill="#2C2A23",
                font=(FONT, 10, "bold"),
            )

        side_x = max(142, width * 0.13)
        top_y = 72
        bottom_y = max(top_y + 145, height - 112)
        positions = {
            1: (cx, 70),
            2: (width - side_x, 92),
            3: (width - side_x, height / 2),
            4: (width - side_x, bottom_y),
            5: (side_x, bottom_y),
            6: (side_x, 92),
        }
        for seat in self.state.get("seats", []):
            self._draw_seat(canvas, positions[seat["seat"]], seat)

    def _draw_board(self, canvas: tk.Canvas, cx: float, cy: float) -> None:
        cards = self.state.get("board", [])
        card_width, card_height, gap = 54, 76, 8
        start = cx - (5 * card_width + 4 * gap) / 2
        for index in range(5):
            left = start + index * (card_width + gap)
            if index < len(cards):
                card = cards[index]
                rank, suit, color = self._card_parts(card)
                canvas.create_rectangle(
                    left,
                    cy - card_height / 2,
                    left + card_width,
                    cy + card_height / 2,
                    fill="#F2F0E8",
                    outline="#D8D5CC",
                )
                canvas.create_text(
                    left + card_width / 2,
                    cy,
                    text=f"{rank}\n{suit}",
                    fill=color,
                    justify="center",
                    font=(SERIF, 16, "bold"),
                )
            else:
                canvas.create_rectangle(
                    left,
                    cy - card_height / 2,
                    left + card_width,
                    cy + card_height / 2,
                    outline="#39705E",
                    dash=(3, 3),
                )

    def _draw_seat(
        self,
        canvas: tk.Canvas,
        position: tuple[float, float],
        seat: dict[str, Any],
    ) -> None:
        x, y = position
        width, height = 260, 122
        actor = self.state.get("actor_seat") == seat["seat"]
        folded = seat.get("folded", False)
        outline = BLUE if actor else "#AAB5C1"
        fill = "#FFFFFF" if not folded else "#E9EDF2"
        canvas.create_rectangle(
            x - width / 2,
            y - height / 2,
            x + width / 2,
            y + height / 2,
            fill=fill,
            outline=outline,
            width=3 if actor else 1,
        )
        avatar_fill = MINT if seat["controller"] == "HUMAN" else BLUE
        avatar_fg = "#FFFFFF"
        canvas.create_rectangle(
            x + width / 2 - 69,
            y - height / 2 + 10,
            x + width / 2 - 10,
            y - height / 2 + 34,
            fill=avatar_fill,
            outline=avatar_fill,
        )
        canvas.create_text(
            x + width / 2 - 39,
            y - height / 2 + 22,
            text="Human" if seat["controller"] == "HUMAN" else "PokerGPT",
            fill=avatar_fg,
            font=(FONT, 7, "bold"),
        )
        name = f"Seat {seat['seat']} · {str(seat['position']).replace('_', ' ').title()}"
        status = (
            "Folded"
            if folded
            else "All in"
            if seat.get("all_in")
            else str(seat["position"]).replace("_", " ").title()
        )
        canvas.create_text(
            x - width / 2 + 12,
            y - height / 2 + 20,
            text=name,
            anchor="w",
            fill=MUTED if folded else INK,
            font=(FONT, 10, "bold"),
        )
        canvas.create_text(
            x - width / 2 + 12,
            y - height / 2 + 43,
            text=f"Stack: {seat['stack'] / 100:.2f} BB · {status}",
            anchor="w",
            fill=MUTED,
            font=(FONT, 8),
        )

        marker = ""
        if seat["seat"] == self.state["button_seat"]:
            marker = "D"
        elif seat["position"] == "SMALL_BLIND":
            marker = "SB"
        elif seat["position"] == "BIG_BLIND":
            marker = "BB"
        if marker:
            canvas.create_oval(
                x - width / 2 - 8, y - height / 2 - 8,
                x - width / 2 + 18, y - height / 2 + 18,
                fill=GOLD,
                outline="#241F13",
            )
            canvas.create_text(
                x - width / 2 + 5,
                y - height / 2 + 5,
                text=marker,
                fill="#241A08",
                font=(FONT, 6, "bold"),
            )
        if seat.get("bet"):
            canvas.create_text(
                x,
                y + height / 2 + 12,
                text=f"{seat['bet'] / 100:.2f} BB",
                fill=GOLD,
                font=(MONO, 7, "bold"),
            )
        cards = seat.get("private_cards") or ()
        card_left = x - 46
        for index in range(2):
            left = card_left + index * 51
            canvas.create_rectangle(
                left, y - 4, left + 44, y + 53,
                fill="#FFFFFF" if index < len(cards) else "#2868B7",
                outline="#8793A0",
            )
            if index < len(cards):
                rank, suit, color = self._card_parts(cards[index])
                canvas.create_text(
                    left + 22, y + 24,
                    text=f"{rank}\n{suit}",
                    fill=color,
                    justify="center",
                    font=(SERIF, 12, "bold"),
                )
        if self._thinking_seat == seat["seat"]:
            canvas.create_text(
                x + width / 2 - 12,
                y + height / 2 - 12,
                text="● ● ● thinking",
                anchor="e",
                fill=BLUE,
                font=(FONT, 7, "bold"),
            )

    @staticmethod
    def _card_parts(code: str) -> tuple[str, str, str]:
        rank = code[:-1]
        suit_code = code[-1:].lower()
        suit = {"c": "♣", "d": "♦", "h": "♥", "s": "♠"}.get(
            suit_code, suit_code
        )
        color = "#B53D41" if suit_code in ("d", "h") else "#17201C"
        return rank, suit, color

    def _maybe_prompt_handoff(self) -> None:
        if not self.state.get("handoff_required"):
            return
        sequence = self.state["event_sequence"]
        if self._handoff_prompted_at == sequence:
            return
        self._handoff_prompted_at = sequence
        seat = self.state["actor_seat"]
        try:
            self.state = self.harness.reveal(
                seat=seat,
                expected_event_sequence=sequence,
            )
        except (ValueError, EngineError) as exc:
            self._notice = f"Could not reveal cards: {exc}"
            self.show_table()
            return
        self.show_table()

    def _act(self, action: ActionType) -> None:
        if self._automatic_transition_pending:
            return
        contribution: str | None = None
        if action in (ActionType.BET, ActionType.RAISE):
            if self._bet_value is None:
                self._notice = "Choose a bet size with the inline control."
                self.show_table()
                return
            contribution = f"{self._bet_value.get() / 100:.2f}"
        seat = self.state["actor_seat"]
        sequence = self.state["event_sequence"]

        def completed(state: dict[str, Any]) -> None:
            self._progression_ready(state, delay_ms=700)

        self._submit_work(
            lambda: self.harness.act(
                seat=seat,
                action=action,
                contribution_bb=contribution,
                expected_event_sequence=sequence,
                run_automatic=False,
            ),
            label=f"Seat {seat} · applying {action.value.lower()}…",
            on_success=completed,
            preserve_table=True,
        )

    def _next_hand(self) -> None:
        self._submit_work(
            lambda: self.harness.next_hand(run_automatic=False),
            label="Dealing the next hand…",
            on_success=lambda state: self._progression_ready(state, delay_ms=500),
            preserve_table=True,
        )

    def _download_transcript(self) -> None:
        try:
            transcript = self.harness.public_transcript()
        except (ValueError, EngineError) as exc:
            self._notice = f"Transcript unavailable: {exc}"
            self.show_table()
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save public hand transcript",
            defaultextension=".json",
            initialfile=f"pokergpt-hand-{transcript['hand_number']}.json",
            filetypes=(("JSON transcript", "*.json"), ("All files", "*.*")),
        )
        if not path:
            return
        Path(path).write_text(
            json.dumps(transcript, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _home(self) -> None:
        self.state = self.harness.reset()
        self._handoff_prompted_at = None
        self._seat_buttons.clear()
        self.show_setup()

    @staticmethod
    def _eyebrow(parent: tk.Misc, text: str) -> tk.Label:
        return tk.Label(
            parent,
            text=text,
            bg=parent.cget("bg"),
            fg=BLUE,
            font=(FONT, 8, "bold"),
        )

    @staticmethod
    def _field_label(parent: tk.Misc, text: str) -> tk.Label:
        return tk.Label(
            parent,
            text=text,
            bg=parent.cget("bg"),
            fg=MUTED_BRIGHT,
            font=(FONT, 9),
        )

    @staticmethod
    def _divider(parent: tk.Misc) -> tk.Frame:
        return tk.Frame(parent, bg=LINE, height=1)

    @staticmethod
    def _primary_button(
        parent: tk.Misc,
        text: str,
        command: Callable[[], None],
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=BLUE,
            fg="#FFFFFF",
            activebackground="#0C50AA",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            padx=17,
            pady=9,
            cursor="hand2",
            font=(FONT, 9, "bold"),
        )

    @staticmethod
    def _small_button(
        parent: tk.Misc,
        text: str,
        command: Callable[[], None],
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=PANEL_SOFT,
            fg=INK,
            activebackground="#DCE5EF",
            activeforeground=INK,
            relief="flat",
            bd=0,
            padx=10,
            pady=6,
            cursor="hand2",
            font=(FONT, 8, "bold"),
        )


def launch() -> None:
    root = tk.Tk()
    PokerDesktopApp(root)
    root.mainloop()
