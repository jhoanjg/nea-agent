"""Horario hábil del seguimiento (`FOLLOWUP_HORARIO`, p. ej. "08:00-18:00").

El empujón automático solo SALE dentro de ese horario, en la hora del negocio,
y la hora la decide `programar_seguimiento` (con 08:00-18:00 y los defaults):

1. última respuesta + `FOLLOWUP_HOURS` si cae dentro (10:00 → 14:00);
2. si cae después del fin del mismo día, se ADELANTA a `FOLLOWUP_CIERRE`
   (17:30) de ese día, si desde la respuesta hay al menos
   `FOLLOWUP_MIN_HORAS` (2 h): 14:00 → 17:30, 15:30 → 17:30;
3. si no alcanza (15:31, 16:30) o la respuesta fue fuera del horario (20:00,
   02:00): a la siguiente `FOLLOWUP_MANANA` (09:00), no al inicio del horario;
4. si esa hora queda después de que cierre la ventana del canal (24 h desde
   el último mensaje del cliente), a la última hora dentro del horario y de
   la ventana que respete el mínimo; si no hay ninguna, no se programa.

Las respuestas a lo que el lead escribe no pasan por aquí: contestar nunca
es spam.

Todos los días cuentan igual (sábado y domingo también). El inicio entra en
el horario y el fin no: con 08:00-18:00, las 18:00 en punto ya son fuera. Un
horario que cruza la medianoche ("22:00-06:00") también sirve.
"""
from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

Horario = tuple[time, time]

_FORMA = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*$")
_HORA = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*$")

# El empujón no se programa al filo de la ventana: el barrido pasa cada
# minuto, pensar tarda, y `windowRemainingMs` se midió al leer el contexto.
MARGEN_VENTANA = timedelta(minutes=15)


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


def leer_hora(texto: str, nombre: str) -> time:
    """"HH:MM" → time. Mal escrita es un ValueError: Nea no arranca."""
    m = _HORA.match(texto or "")
    if not m:
        raise ValueError(f"{nombre} {texto!r}: va como HH:MM (p. ej. 17:30)")
    try:
        return time(int(m.group(1)), int(m.group(2)))
    except ValueError as exc:
        raise ValueError(f"{nombre} {texto!r}: {exc}") from None


def dentro_del_horario(cuando: datetime, horario: Horario | None, tz: ZoneInfo) -> bool:
    if horario is None:
        return True
    inicio, fin = horario
    t = cuando.astimezone(tz).time()
    if inicio < fin:
        return inicio <= t < fin
    return t >= inicio or t < fin  # cruza la medianoche


def _tramo(dia: date, horario: Horario, tz: ZoneInfo) -> tuple[datetime, datetime]:
    """El tramo hábil que EMPIEZA el día `dia` (el fin puede caer al otro)."""
    inicio, fin = horario
    desde = datetime.combine(dia, inicio, tzinfo=tz)
    hasta = datetime.combine(dia if inicio < fin else dia + timedelta(days=1), fin, tzinfo=tz)
    return desde, hasta


def _en_el_tramo(desde: datetime, hasta: datetime, hora: time, tz: ZoneInfo) -> datetime | None:
    """`hora` dentro de [desde, hasta), o None si ese tramo no la contiene."""
    for dia in (desde.date(), hasta.date()):
        t = datetime.combine(dia, hora, tzinfo=tz)
        if desde <= t < hasta:
            return t
    return None


def _tramo_de(
    cuando: datetime, horario: Horario, tz: ZoneInfo
) -> tuple[datetime, datetime] | None:
    """El tramo hábil en que cae `cuando`, o None si cae fuera."""
    local = cuando.astimezone(tz)
    for dia in (local.date(), local.date() - timedelta(days=1)):
        desde, hasta = _tramo(dia, horario, tz)
        if desde <= local < hasta:
            return desde, hasta
    return None


def _siguiente(hora: time, desde: datetime, tz: ZoneInfo) -> datetime:
    """La primera `hora` local en o después de `desde`."""
    local = desde.astimezone(tz)
    t = datetime.combine(local.date(), hora, tzinfo=tz)
    if t >= local:
        return t
    return datetime.combine(local.date() + timedelta(days=1), hora, tzinfo=tz)


def _ultimo_permitido(
    limite: datetime, piso: datetime, horario: Horario, tz: ZoneInfo, cierre: time
) -> datetime | None:
    """La hora más tardía entre `piso` y `limite` que cae dentro del horario
    y no después del cierre de su tramo. None si no hay ninguna."""
    dia = limite.astimezone(tz).date()
    hasta_dia = piso.astimezone(tz).date() - timedelta(days=1)
    while dia >= hasta_dia:
        desde, hasta = _tramo(dia, horario, tz)
        tope = _en_el_tramo(desde, hasta, cierre, tz) or hasta - timedelta(minutes=1)
        t = min(tope, limite)
        if max(desde, piso) <= t < hasta:
            return t
        dia -= timedelta(days=1)
    return None


def programar_seguimiento(
    respuesta: datetime,
    horas: float,
    horario: Horario | None,
    tz: ZoneInfo,
    *,
    cierre: time = time(17, 30),
    minimo_horas: float = 2.0,
    manana: time = time(9, 0),
    ventana_hasta: datetime | None = None,
    ahora: datetime | None = None,
) -> datetime | None:
    """Cuándo sale el seguimiento de un silencio (las reglas, arriba).

    `respuesta` es la última respuesta de Nea; `ventana_hasta`, cuándo cierra
    la ventana del canal (None = sin ventana conocida); `ahora`, para el
    barrido que reprograma: nada queda antes. Devuelve None si no hay ninguna
    hora dentro del horario y de la ventana: ese silencio no tiene empujón.

    Sin horario, como siempre: respuesta + horas, sin más.
    """
    objetivo = respuesta + timedelta(hours=horas)
    if horario is None:
        return objetivo
    ahora = ahora or respuesta
    objetivo = max(objetivo, ahora)
    piso = max(respuesta + timedelta(hours=minimo_horas), ahora)

    elegido: datetime | None
    if dentro_del_horario(objetivo, horario, tz):
        elegido = objetivo  # regla 1
    else:
        elegido = None
        # Regla 2: la respuesta fue en horario y la hora se pasa del fin de
        # ESE día (no de otro: con muchas FOLLOWUP_HOURS que caen en la
        # madrugada siguiente, manda la regla 3).
        tramo = _tramo_de(respuesta, horario, tz)
        if tramo is not None and objetivo.astimezone(tz).date() == tramo[1].date():
            al_cierre = _en_el_tramo(*tramo, cierre, tz)
            if al_cierre is not None and piso <= al_cierre < objetivo:
                elegido = al_cierre
        if elegido is None:  # regla 3
            elegido = _siguiente(manana, objetivo, tz)

    if ventana_hasta is not None:  # regla 4
        limite = ventana_hasta - MARGEN_VENTANA
        if elegido > limite:
            elegido = _ultimo_permitido(limite, piso, horario, tz, cierre)
    if elegido is None:
        return None
    return elegido.astimezone(respuesta.tzinfo)


def cierre_de_ventana(conversacion: dict[str, Any], leido_en: datetime) -> datetime | None:
    """Cuándo cierra la ventana del canal, según `/api/bot/context`.

    `windowRemainingMs` se midió cuando se leyó el contexto (`leido_en`). Un
    canal sin ventana (el CRM manda MAX_SAFE_INTEGER) o un CRM que no la
    manda → None: sin límite, como antes.
    """
    restante = conversacion.get("windowRemainingMs")
    if isinstance(restante, bool) or not isinstance(restante, (int, float)):
        return None
    if restante >= 365 * 24 * 3600 * 1000:
        return None
    return leido_en + timedelta(milliseconds=max(0, restante))
