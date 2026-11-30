"""Horario hábil del seguimiento (FOLLOWUP_HORARIO, app/horario.py).

Las 4 h del seguimiento se respetan, pero el empujón solo SALE dentro del
horario del negocio: fuera, al siguiente inicio. Tanto el que programa el
turno como uno ya programado que el worker encuentra vencido fuera de hora.
"""
from __future__ import annotations

from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

import httpx
import pytest
from pydantic import ValidationError

from app.followup import FollowupWorker
from app.horario import al_horario, dentro_del_horario, leer_horario
from app.llm import LlmReply
from app.main import create_app
from tests.conftest import (
    CRM_CONV_ID,
    CRM_URL,
    IDENTITY,
    crm_context,
    despachar,
    make_ctx,
    make_settings,
    mock_crm_basics,
)

BOGOTA = ZoneInfo("America/Bogota")
HABIL = (time(8, 0), time(18, 0))


def bog(dia: int, hora: int, minuto: int = 0, mes: int = 11) -> datetime:
    """Una hora de Bogotá de 2026 (el 30 de noviembre es lunes), en UTC."""
    return datetime(2026, mes, dia, hora, minuto, tzinfo=BOGOTA).astimezone(UTC)


# --- leer FOLLOWUP_HORARIO --------------------------------------------------


@pytest.mark.parametrize(
    ("texto", "esperado"),
    [
        ("08:00-18:00", HABIL),
        (" 8:00 - 18:30 ", (time(8, 0), time(18, 30))),
        ("22:00-06:00", (time(22, 0), time(6, 0))),
        ("", None),
        ("   ", None),
        (None, None),
    ],
)
def test_leer_horario(texto, esperado):
    assert leer_horario(texto) == esperado


@pytest.mark.parametrize("texto", ["8-18", "08:00", "25:00-18:00", "08:61-18:00", "08:00-08:00", "ocho a seis"])
def test_horario_mal_escrito_no_arranca(texto):
    with pytest.raises(ValueError):
        leer_horario(texto)
    with pytest.raises(ValidationError):
        make_settings(followup_horario=texto)


def test_settings():
    assert make_settings(followup_horario="08:00-18:00").horario_de_seguimiento == HABIL
    assert make_settings(followup_horario="").horario_de_seguimiento is None


def test_el_default_es_horario_habil(monkeypatch):
    from app.config import Settings

    monkeypatch.delenv("FOLLOWUP_HORARIO", raising=False)
    assert Settings(_env_file=None).horario_de_seguimiento == HABIL


# --- la cuenta --------------------------------------------------------------


@pytest.mark.parametrize(
    ("cuando", "esperado"),
    [
        (bog(30, 10), bog(30, 10)),  # dentro: tal cual
        (bog(30, 8), bog(30, 8)),  # el inicio entra
        (bog(30, 17, 59), bog(30, 17, 59)),
        (bog(30, 18), bog(1, 8, mes=12)),  # el fin ya es fuera
        (bog(30, 7, 59), bog(30, 8)),  # madrugada: hoy a las 8
        (bog(30, 0, 0), bog(30, 8)),
        (bog(30, 23, 30), bog(1, 8, mes=12)),
    ],
)
def test_al_horario_bordes(cuando, esperado):
    assert al_horario(cuando, HABIL, BOGOTA) == esperado


def test_los_ejemplos_del_dueno():
    # Último mensaje 19:00 → +4 h = 23:00 → 08:00 del día siguiente.
    assert al_horario(bog(27, 19) + timedelta(hours=4), HABIL, BOGOTA) == bog(28, 8)
    # 16:00 → 20:00 cae fuera → 08:00 del día siguiente.
    assert al_horario(bog(27, 16) + timedelta(hours=4), HABIL, BOGOTA) == bog(28, 8)
    # 10:00 → 14:00, dentro: no se mueve.
    assert al_horario(bog(27, 10) + timedelta(hours=4), HABIL, BOGOTA) == bog(27, 14)


def test_cambio_de_mes_y_fin_de_semana_cuentan_igual():
    # Sábado 28 a las 20:00 → domingo 29 a las 08:00 (el domingo es día hábil).
    assert al_horario(bog(28, 20), HABIL, BOGOTA) == bog(29, 8)
    assert dentro_del_horario(bog(29, 11), HABIL, BOGOTA)
    # Lunes 30 a las 21:00 → martes 1 de diciembre a las 08:00.
    assert al_horario(bog(30, 21), HABIL, BOGOTA) == bog(1, 8, mes=12)


def test_la_hora_es_la_del_negocio_no_la_de_utc():
    # 02:00 UTC del 28 son las 21:00 del 27 en Bogotá: fuera.
    cuando = datetime(2026, 11, 28, 2, tzinfo=UTC)
    assert not dentro_del_horario(cuando, HABIL, BOGOTA)
    assert al_horario(cuando, HABIL, BOGOTA) == bog(28, 8)
    # La misma hora en Tokio son las 11:00: dentro.
    assert dentro_del_horario(cuando, HABIL, ZoneInfo("Asia/Tokyo"))
    # Devuelve en la zona en que entró (UTC aquí: así se guarda).
    assert al_horario(cuando, HABIL, BOGOTA).tzinfo == UTC


def test_horario_que_cruza_la_medianoche():
    noche = (time(22, 0), time(6, 0))
    assert dentro_del_horario(bog(30, 23), noche, BOGOTA)
    assert dentro_del_horario(bog(30, 5, 59), noche, BOGOTA)
    assert al_horario(bog(30, 12), noche, BOGOTA) == bog(30, 22)
    assert al_horario(bog(30, 6), noche, BOGOTA) == bog(30, 22)


def test_sin_horario_no_cambia_nada():
    assert al_horario(bog(30, 3), None, BOGOTA) == bog(30, 3)
    assert dentro_del_horario(bog(30, 3), None, BOGOTA)


# --- el turno lo programa dentro del horario --------------------------------


def _con_zona(contexto: dict, zona: str = "America/Bogota") -> dict:
    contexto["booking"] = {"next": None, "timezone": zona}
    return contexto


async def test_el_turno_programa_al_siguiente_inicio(respx_mock, monkeypatch):
    """16:00 en Bogotá + 4 h = 20:00 → mañana a las 08:00, con la zona que
    manda el CRM (AGENT_TIMEZONE, la de México, es solo el respaldo)."""
    monkeypatch.setattr("app.turn.utcnow", lambda: bog(27, 16))
    ctx = make_ctx(make_settings(followup_horario="08:00-18:00", agent_timezone="America/Mexico_City"))
    rutas = mock_crm_basics(respx_mock)
    rutas["context"].mock(return_value=httpx.Response(200, json=_con_zona(crm_context())))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test"
    ) as client:
        await despachar(client, ctx, esperar=True, text="hola, ¿qué precio tiene?")
    conv = next(iter(ctx.store.conversations.values()))
    assert rutas["messages"].called  # la respuesta normal no se restringe
    assert conv.followup_due_at == bog(28, 8)
    await ctx.crm.aclose()


async def test_el_turno_dentro_del_horario_deja_las_4_horas(respx_mock, monkeypatch):
    monkeypatch.setattr("app.turn.utcnow", lambda: bog(27, 10))
    ctx = make_ctx(make_settings(followup_horario="08:00-18:00", agent_timezone="America/Bogota"))
    mock_crm_basics(respx_mock)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test"
    ) as client:
        await despachar(client, ctx, esperar=True, text="hola")
    conv = next(iter(ctx.store.conversations.values()))
    assert conv.followup_due_at == bog(27, 14)
    await ctx.crm.aclose()


async def test_un_turno_de_noche_si_se_contesta(respx_mock, monkeypatch):
    """Solo el seguimiento tiene horario: al lead que escribe a las 23:00 se
    le contesta en el acto."""
    monkeypatch.setattr("app.turn.utcnow", lambda: bog(27, 23))
    ctx = make_ctx(make_settings(followup_horario="08:00-18:00", agent_timezone="America/Bogota"))
    rutas = mock_crm_basics(respx_mock)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test"
    ) as client:
        await despachar(client, ctx, esperar=True, text="hola, ¿siguen abiertos?")
    assert rutas["messages"].call_count == 1
    conv = next(iter(ctx.store.conversations.values()))
    assert conv.followup_due_at == bog(28, 8)
    await ctx.crm.aclose()


# --- el worker: uno ya programado que vence fuera de hora -------------------


async def _programado(ctx, due: datetime):
    conv = await ctx.store.get_or_create_conversation(IDENTITY)
    await ctx.store.add_message(conv.id, "user", "me interesa, luego te digo")
    await ctx.store.add_message(conv.id, "assistant", "va, ¿mañana o pasado?")
    await ctx.store.update_conversation(
        conv.id, crm_conversation_id=CRM_CONV_ID, greeted=True, followup_due_at=due
    )
    return conv


def _worker_ctx():
    ctx = make_ctx(make_settings(followup_horario="08:00-18:00", agent_timezone="America/Bogota"))
    ctx.llm.replies = [LlmReply(content="¿Seguimos donde nos quedamos? 😊")]
    return ctx


async def test_worker_fuera_de_horario_reprograma_sin_enviar(respx_mock):
    ctx = _worker_ctx()
    # Programado antes del horario (o con otro): vence a las 21:00.
    conv = await _programado(ctx, bog(27, 21))
    respx_mock.get(f"{CRM_URL}/api/bot/context").mock(
        return_value=httpx.Response(200, json=crm_context())
    )
    messages = respx_mock.post(f"{CRM_URL}/api/bot/messages").mock(
        return_value=httpx.Response(200, json={"messageId": "m1"})
    )
    worker = FollowupWorker(ctx)

    await worker.tick(now=bog(27, 21, 1))
    assert messages.call_count == 0
    assert ctx.llm.calls == []  # ni se pensó
    fila = ctx.store.conversations[conv.id]
    assert fila.followup_sent is False  # el claim se libera
    assert fila.followup_due_at == bog(28, 8)

    # De madrugada ya no está vencido: nadie lo toca.
    await worker.tick(now=bog(28, 3))
    assert messages.call_count == 0

    # A las 08:00 sale, una sola vez.
    await worker.tick(now=bog(28, 8))
    await worker.tick(now=bog(28, 8, 1))
    assert messages.call_count == 1
    assert ctx.store.conversations[conv.id].followup_sent is True
    await ctx.crm.aclose()


async def test_worker_usa_la_zona_del_negocio(respx_mock):
    """Las 06:00 UTC son la 01:00 en Bogotá (fuera) aunque AGENT_TIMEZONE
    diga Tokio (15:00, dentro): manda la zona que trae el CRM."""
    ctx = make_ctx(make_settings(followup_horario="08:00-18:00", agent_timezone="Asia/Tokyo"))
    ctx.llm.replies = [LlmReply(content="¿Seguimos?")]
    ahora = datetime(2026, 11, 28, 6, tzinfo=UTC)
    conv = await _programado(ctx, ahora - timedelta(minutes=1))
    respx_mock.get(f"{CRM_URL}/api/bot/context").mock(
        return_value=httpx.Response(200, json=_con_zona(crm_context()))
    )
    messages = respx_mock.post(f"{CRM_URL}/api/bot/messages").mock(
        return_value=httpx.Response(200, json={"messageId": "m1"})
    )
    await FollowupWorker(ctx).tick(now=ahora)
    assert messages.call_count == 0
    assert ctx.store.conversations[conv.id].followup_due_at == bog(28, 8)
    await ctx.crm.aclose()


async def test_worker_dentro_de_horario_envia(respx_mock):
    ctx = _worker_ctx()
    conv = await _programado(ctx, bog(27, 14))
    respx_mock.get(f"{CRM_URL}/api/bot/context").mock(
        return_value=httpx.Response(200, json=crm_context())
    )
    messages = respx_mock.post(f"{CRM_URL}/api/bot/messages").mock(
        return_value=httpx.Response(200, json={"messageId": "m1"})
    )
    await FollowupWorker(ctx).tick(now=bog(27, 14, 1))
    assert messages.call_count == 1
    assert ctx.store.conversations[conv.id].followup_sent is True
    await ctx.crm.aclose()


async def test_worker_ventana_cerrada_se_omite_aunque_sea_fuera_de_horario(respx_mock):
    """Sin plantillas: con la ventana de 24 h cerrada se omite y se consume,
    como siempre. No se reprograma: a las 08:00 seguiría cerrada."""
    ctx = _worker_ctx()
    conv = await _programado(ctx, bog(27, 21))
    respx_mock.get(f"{CRM_URL}/api/bot/context").mock(
        return_value=httpx.Response(200, json=crm_context(window_open=False))
    )
    messages = respx_mock.post(f"{CRM_URL}/api/bot/messages").mock(
        return_value=httpx.Response(200, json={"messageId": "m1"})
    )
    await FollowupWorker(ctx).tick(now=bog(27, 21, 1))
    assert messages.call_count == 0
    assert ctx.store.conversations[conv.id].followup_sent is True
    await ctx.crm.aclose()


async def test_worker_a_las_8_con_la_ventana_ya_cerrada_se_omite(respx_mock):
    ctx = _worker_ctx()
    conv = await _programado(ctx, bog(28, 8))
    respx_mock.get(f"{CRM_URL}/api/bot/context").mock(
        return_value=httpx.Response(200, json=crm_context(window_open=False))
    )
    messages = respx_mock.post(f"{CRM_URL}/api/bot/messages").mock(
        return_value=httpx.Response(200, json={"messageId": "m1"})
    )
    await FollowupWorker(ctx).tick(now=bog(28, 8))
    assert messages.call_count == 0
    assert ctx.store.conversations[conv.id].followup_sent is True
    await ctx.crm.aclose()


async def test_worker_sin_horario_envia_a_cualquier_hora(respx_mock):
    ctx = make_ctx(make_settings(followup_horario="", agent_timezone="America/Bogota"))
    ctx.llm.replies = [LlmReply(content="¿Seguimos?")]
    await _programado(ctx, bog(27, 23))
    respx_mock.get(f"{CRM_URL}/api/bot/context").mock(
        return_value=httpx.Response(200, json=crm_context())
    )
    messages = respx_mock.post(f"{CRM_URL}/api/bot/messages").mock(
        return_value=httpx.Response(200, json={"messageId": "m1"})
    )
    await FollowupWorker(ctx).tick(now=bog(27, 23, 1))
    assert messages.call_count == 1
    await ctx.crm.aclose()
