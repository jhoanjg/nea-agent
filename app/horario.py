"""Horario hábil del seguimiento (`FOLLOWUP_HORARIO`, p. ej. "08:00-18:00").

El empujón automático solo SALE dentro de ese horario, en la hora del negocio:
uno que cae fuera se corre al siguiente inicio («último mensaje a las 19:00 →
08:00 del día siguiente»). Las respuestas a lo que el lead escribe no pasan
por aquí: contestar nunca es spam.

Todos los días cuentan igual (sábado y domingo también). El inicio entra en
el horario y el fin no: con 08:00-18:00, las 18:00 en punto ya son fuera. Un
horario que cruza la medianoche ("22:00-06:00") también sirve.
"""
from __future__ import annotations

import re
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

Horario = tuple[time, time]

_FORMA = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*$")


def leer_horario(texto: str | None) -> Horario | None:
    """"HH:MM-HH:MM" → (inicio, fin); vacío → None (sin restricción).

    Un valor mal escrito es un ValueError: mejor que Nea no arranque a que
    mande seguimientos a las 3 de la mañana creyendo que hay horario.
    """
    if not texto or not texto.strip():
        return None
    m = _FORMA.match(texto)
    if not m:
        raise ValueError(f"FOLLOWUP_HORARIO {texto!r}: va como HH:MM-HH:MM (p. ej. 08:00-18:00)")
    h1, m1, h2, m2 = (int(g) for g in m.groups())
    try:
        inicio, fin = time(h1, m1), time(h2, m2)
    except ValueError as exc:
        raise ValueError(f"FOLLOWUP_HORARIO {texto!r}: {exc}") from None
    if inicio == fin:
        raise ValueError(f"FOLLOWUP_HORARIO {texto!r}: el inicio y el fin no pueden ser iguales")
    return inicio, fin


def dentro_del_horario(cuando: datetime, horario: Horario | None, tz: ZoneInfo) -> bool:
    if horario is None:
        return True
    inicio, fin = horario
    t = cuando.astimezone(tz).time()
    if inicio < fin:
        return inicio <= t < fin
    return t >= inicio or t < fin  # cruza la medianoche


def al_horario(cuando: datetime, horario: Horario | None, tz: ZoneInfo) -> datetime:
    """`cuando` si cae dentro del horario; si no, el siguiente inicio (en UTC
    si `cuando` venía en UTC: se devuelve en la zona de `cuando`)."""
    if dentro_del_horario(cuando, horario, tz):
        return cuando
    assert horario is not None
    inicio = horario[0]
    local = cuando.astimezone(tz)
    hoy = datetime.combine(local.date(), inicio, tzinfo=tz)
    siguiente = hoy if hoy > local else datetime.combine(
        local.date() + timedelta(days=1), inicio, tzinfo=tz
    )
    return siguiente.astimezone(cuando.tzinfo)
