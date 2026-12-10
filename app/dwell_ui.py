"""Componenti UI controllati esclusivamente da Mouse e Tastiera (Menu Home e pulsanti)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from app.hand_tracker import HandData
from app.hud import (
    COLOR_CYAN,
    COLOR_GREEN,
    COLOR_MAGENTA,
    COLOR_MUTED,
    COLOR_ORANGE,
    COLOR_WHITE,
    COLOR_YELLOW,
    draw_panel,
    put_text_centered,
)
from app.sound_engine import SoundEngine


@dataclass
class DwellButton:
    btn_id: str
    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    color: Tuple[int, int, int] = COLOR_CYAN
    subtitle: str = ""
    dwell_sec: float = 0.0
    active: bool = False
    label_scale: float = 0.62


# Stato globale del mouse (aggiornato dal loop SDL2 in main.py)
_MOUSE_POS: Optional[Tuple[int, int]] = None
_MOUSE_CLICK_POS: Optional[Tuple[int, int]] = None


def on_mouse_event(event: int, x: int, y: int, flags: int, param: object) -> None:
    """Aggiorna posizione e click sinistro del mouse."""
    global _MOUSE_POS, _MOUSE_CLICK_POS
    _MOUSE_POS = (x, y)
    if event == cv2.EVENT_LBUTTONDOWN:
        _MOUSE_CLICK_POS = (x, y)


def clear_unhandled_mouse_click() -> None:
    """Azzera eventuali click a vuoto a fine frame."""
    global _MOUSE_CLICK_POS
    _MOUSE_CLICK_POS = None


class DwellController:
    """Gestisce hover e click sinistro del mouse su tutti i pulsanti dell'interfaccia."""

    def __init__(self, sound: SoundEngine) -> None:
        self.sound = sound

    def reset(self) -> None:
        pass

    def update_and_draw(
        self,
        frame: np.ndarray,
        buttons: List[DwellButton],
        hands: List[HandData],
        dt: float,
    ) -> Optional[str]:
        """Disegna i pulsanti e risponde esclusivamente a hover/click del mouse."""
        global _MOUSE_CLICK_POS
        triggered: Optional[str] = None

        for btn in buttons:
            bid = btn.btn_id
            is_hover = (
                _MOUSE_POS is not None
                and btn.x1 <= _MOUSE_POS[0] <= btn.x2
                and btn.y1 <= _MOUSE_POS[1] <= btn.y2
            )
            if (
                _MOUSE_CLICK_POS is not None
                and triggered is None
                and btn.x1 <= _MOUSE_CLICK_POS[0] <= btn.x2
                and btn.y1 <= _MOUSE_CLICK_POS[1] <= btn.y2
            ):
                triggered = bid
                _MOUSE_CLICK_POS = None
                self.sound.play("switch")

            border = COLOR_YELLOW if is_hover else (btn.color if btn.active else (85, 98, 125))
            bg = (34, 48, 72) if is_hover else ((24, 34, 52) if btn.active else (16, 22, 34))

            draw_panel(
                frame,
                btn.x1,
                btn.y1,
                btn.x2,
                btn.y2,
                bg_color=bg,
                border_color=border,
                alpha=0.92 if (is_hover or btn.active) else 0.78,
                thickness=3 if is_hover else (2 if btn.active else 1),
            )

            cx = (btn.x1 + btn.x2) // 2
            cy = (btn.y1 + btn.y2) // 2
            if btn.subtitle:
                put_text_centered(
                    frame,
                    btn.label,
                    (cx, cy - 14),
                    scale=btn.label_scale,
                    color=COLOR_YELLOW if is_hover else btn.color,
                    thickness=2,
                )
                put_text_centered(
                    frame,
                    btn.subtitle,
                    (cx, cy + 20),
                    scale=0.48,
                    color=COLOR_WHITE if is_hover else COLOR_MUTED,
                    thickness=1,
                    shadow=False,
                )
            else:
                put_text_centered(
                    frame,
                    btn.label,
                    (cx, cy),
                    scale=btn.label_scale,
                    color=COLOR_YELLOW if is_hover else (btn.color if btn.active else COLOR_WHITE),
                    thickness=2 if (is_hover or btn.active) else 1,
                    shadow=False,
                )

        return triggered


class HomeMenuScreen:
    """Schermata Home grafica 4x3 (12 card) senza webcam, controllata da Mouse e Tastiera."""

    CARDS = [
        (1, "1 · CYBER SLICE", "Taglia le sfere tech!", COLOR_GREEN),
        (2, "2 · MORRA AI", "Sasso-Carta-Forbici auto", COLOR_MAGENTA),
        (3, "3 · MUSIC STUDIO", "DJ · Piano · Batteria", COLOR_CYAN),
        (4, "4 · STARK HUD", "Finestre stile Iron Man", COLOR_ORANGE),
        (5, "5 · PRESENTI", "Appello AI della classe", COLOR_YELLOW),
        (6, "6 · FACE EMOJI", "Emoji + Photo Booth!", (120, 220, 255)),
        (7, "7 · NEON PONG", "Sfida 1 vs 1 o vs AI", COLOR_CYAN),
        (8, "8 · SUPERPOTERI", "Kamehameha & Repulsor", COLOR_ORANGE),
        (9, "9 · AIR GRAFFITI", "Lavagna Neon in aria", COLOR_MAGENTA),
        (10, "A · CACCIA OGGETTI", "Trova oggetti in 12s!", COLOR_GREEN),
        (11, "B · NEON DRIVE 3D", "Guida 3D col Volante!", COLOR_YELLOW),
        (12, "C · LABIRINTO 3D", "Esplora in 3D Raycasting!", COLOR_MAGENTA),
    ]

    def __init__(self, sound: SoundEngine) -> None:
        self.dwell = DwellController(sound)
        self._t0 = time.perf_counter()

    def reset(self) -> None:
        self.dwell.reset()

    def update_and_draw(
        self,
        frame: np.ndarray,
        hands: List[HandData],
        dt: float,
    ) -> Optional[int]:
        """Disegna il Menu Home su sfondo tech (zero webcam) e rileva click mouse."""
        h, w = frame.shape[:2]
        t = time.perf_counter() - self._t0

        # Sfondo cyber scuro con griglia sottile animata (nessuna webcam nel menu!)
        frame[:] = (18, 14, 10)
        grid_step = 48
        shift = int((t * 16) % grid_step)
        for gx in range(shift, w, grid_step):
            cv2.line(frame, (gx, 66), (gx, h - 38), (28, 34, 48), 1)
        for gy in range(66 + shift, h - 38, grid_step):
            cv2.line(frame, (0, gy), (w, gy), (28, 34, 48), 1)

        cx = w // 2
        put_text_centered(
            frame,
            "LABORATORIO AI · IIS GALILEI - DI PALO",
            (cx, 102),
            scale=0.92,
            color=COLOR_WHITE,
            thickness=2,
        )
        put_text_centered(
            frame,
            "Clicca con il MOUSE su una scheda (oppure premi 1-9, A, B, C) per avviare la webcam!",
            (cx, 132),
            scale=0.52,
            color=COLOR_CYAN,
            thickness=1,
            shadow=False,
        )

        # Griglia 4 x 3 di card
        cols, rows = 4, 3
        margin_x = max(28, int(w * 0.03))
        top_y = 154
        bot_y = h - 50
        gap_x, gap_y = 16, 14
        card_w = (w - 2 * margin_x - (cols - 1) * gap_x) // cols
        card_h = (bot_y - top_y - (rows - 1) * gap_y) // rows

        buttons: List[DwellButton] = []
        for idx, (mode_id, title, sub, col) in enumerate(self.CARDS):
            r = idx // cols
            c = idx % cols
            row_count = min(cols, len(self.CARDS) - r * cols)
            row_offset = (cols - row_count) * (card_w + gap_x) // 2
            x1 = margin_x + row_offset + c * (card_w + gap_x)
            y1 = top_y + r * (card_h + gap_y)
            x2 = x1 + card_w
            y2 = y1 + card_h
            buttons.append(
                DwellButton(
                    btn_id=str(mode_id),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    label=title,
                    subtitle=sub,
                    color=col,
                    active=True,
                    label_scale=0.64,
                )
            )

        hit = self.dwell.update_and_draw(frame, buttons, [], dt)
        if hit is not None:
            return int(hit)
        return None
