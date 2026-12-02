"""Horario hábil del seguimiento (FOLLOWUP_HORARIO, app/horario.py).

Las 4 h del seguimiento se respetan dentro del horario del negocio; si se
pasan del fin del día, al cierre (17:30) si quedan 2 h; si no, o si la
respuesta fue fuera de horario, a las 09:00 siguientes; y nunca después de
que cierre la ventana del canal. Tanto el que programa el turno como uno ya
programado que el worker encuentra vencido fuera de hora.
"""
from __future__ import annotations

from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

import httpx
import pytest
from pydantic import ValidationError

from app.followup import FollowupWorker
from app.horario import (
    cierre_de_ventana,
    dentro_del_horario,
    leer_horario,
    programar_seguimiento,
)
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


# --- la cuenta (programar_seguimiento) --------------------------------------


def prog(respuesta, ventana=None, ahora=None, horario=HABIL, horas=4.0):
    return programar_seguimiento(
        respuesta, horas, horario, BOGOTA, ventana_hasta=ventana, ahora=ahora
    )


@pytest.mark.parametrize(
    ("respuesta", "esperado"),
    [
        # 1. Dentro del horario: las 4 h tal cual.
        (bog(30, 10), bog(30, 14)),
        (bog(30, 8), bog(30, 12)),
        (bog(30, 13, 59), bog(30, 17, 59)),
        # 2. Se pasa del fin del día con 2 h o más hasta el cierre: 17:30.
        (bog(30, 14), bog(30, 17, 30)),  # 18:00 en punto ya es fuera
        (bog(30, 15, 30), bog(30, 17, 30)),  # justo 2 h
        # 3. No alcanza el mínimo: mañana a las 09:00 (no a las 08:00).
        (bog(30, 15, 31), bog(1, 9, mes=12)),  # borde: 1 h 59 min
        (bog(30, 16, 30), bog(1, 9, mes=12)),
        (bog(30, 17, 45), bog(1, 9, mes=12)),  # ya pasó el cierre
        # 3. Respuesta fuera del horario: la siguiente 09:00.
        (bog(30, 20), bog(1, 9, mes=12)),  # cambio de mes
        (bog(30, 2), bog(30, 9)),  # madrugada: las 09:00 de ese mismo día
        (bog(30, 18), bog(1, 9, mes=12)),  # el fin ya es fuera
        # Fuera pero las 4 h caen dentro: manda la regla 1.
        (bog(30, 7), bog(30, 11)),
    ],
)
def test_la_tabla_del_dueno(respuesta, esperado):
    assert prog(respuesta) == esperado


def test_muchas_horas_que_caen_en_la_madrugada_siguiente_no_van_al_cierre():
    # 10:00 + 20 h = 06:00 del otro día: no es «pasarse de ESE día».
    assert prog(bog(30, 10), horas=20) == bog(1, 9, mes=12)


def test_la_hora_es_la_del_negocio_no_la_de_utc():
    # 20:00 UTC del 30 son las 15:00 en Bogotá: 4 h → 19:00, fuera → 17:30.
    respuesta = datetime(2026, 11, 30, 20, tzinfo=UTC)
    cuando = prog(respuesta)
    assert cuando == bog(30, 17, 30)
    assert cuando.tzinfo == UTC  # vuelve en la zona en que entró: así se guarda
    # La misma respuesta en Tokio son las 05:00 del 1: 09:00 → dentro.
    tokio = programar_seguimiento(respuesta, 4, HABIL, ZoneInfo("Asia/Tokyo"))
    assert tokio == datetime(2026, 12, 1, 9, tzinfo=ZoneInfo("Asia/Tokyo"))


def test_fin_de_semana_cuenta_igual():
    # Sábado 28 a las 20:00 → domingo 29 a las 09:00.
    assert prog(bog(28, 20)) == bog(29, 9)
    assert dentro_del_horario(bog(29, 11), HABIL, BOGOTA)


# --- 4. la ventana del canal --------------------------------------------------


def test_ventana_que_cierra_antes_de_las_9_y_nada_cabe_no_programa():
    # El cliente escribió el 29 a las 07:00: la ventana cierra el 30 a las
    # 07:00. La respuesta de las 16:30 iría el 30 a las 09:00 (fuera de la
    # ventana) y el 29 ya no cabe el mínimo (17:30 es 1 h después).
    assert prog(bog(29, 16, 30), ventana=bog(30, 7)) is None
    # Respuesta de noche (20:00): el 29 ya no queda nada en horario.
    assert prog(bog(29, 20), ventana=bog(30, 7)) is None


def test_ventana_que_cierra_antes_de_las_9_adelanta_a_la_ultima_hora_posible():
    # Escribió el 29 a las 08:50: la ventana cierra el 30 a las 08:50. Las
    # 09:00 quedan fuera → lo último dentro (con margen de 15 min): 08:35.
    assert prog(bog(29, 16, 30), ventana=bog(30, 8, 50)) == bog(30, 8, 35)
    # Si la ventana cierra antes del inicio del 30, al cierre del 29 cuando
    # el mínimo alcanza: respuesta 07:30 (fuera) con 12 h → 19:30 → 09:00
    # del 30 → fuera de la ventana → 17:30 del 29.
    assert prog(bog(29, 7, 30), ventana=bog(30, 7), horas=12) == bog(29, 17, 30)


def test_ventana_adelanta_dentro_del_mismo_dia():
    # 13:00 + 4 h = 17:00, pero la ventana cierra a las 16:00 → 15:45.
    assert prog(bog(30, 13), ventana=bog(30, 16)) == bog(30, 15, 45)
    # …pero nunca antes del mínimo de 2 h (14:00 → no antes de las 16:00).
    assert prog(bog(30, 14), ventana=bog(30, 16, 10)) is None


def test_ventana_holgada_no_cambia_nada():
    assert prog(bog(30, 16, 30), ventana=bog(1, 16, 30, mes=12)) == bog(1, 9, mes=12)
    assert prog(bog(30, 10), ventana=bog(1, 10, mes=12)) == bog(30, 14)


def test_cierre_de_ventana():
    leido = bog(30, 10)
    assert cierre_de_ventana({"windowRemainingMs": 3_600_000}, leido) == bog(30, 11)
    assert cierre_de_ventana({"windowRemainingMs": 0}, leido) == leido
    # Un canal sin ventana (MAX_SAFE_INTEGER) o un CRM que no la manda: sin límite.
    assert cierre_de_ventana({"windowRemainingMs": 9_007_199_254_740_991}, leido) is None
    assert cierre_de_ventana({"windowOpen": True}, leido) is None
    assert cierre_de_ventana({"windowRemainingMs": None}, leido) is None


# --- el barrido: `ahora` manda --------------------------------------------------


def test_el_barrido_nunca_programa_en_el_pasado():
    # Respuesta del 30 a las 14:00; el barrido lo encuentra a las 18:10
    # (el cierre de las 17:30 ya pasó) → 09:00 del 1.
    assert prog(bog(30, 14), ahora=bog(30, 18, 10)) == bog(1, 9, mes=12)
    # Lo encuentra a las 07:00 del 1 → 09:00 de ese día.
    assert prog(bog(30, 16), ahora=bog(1, 7, mes=12)) == bog(1, 9, mes=12)


def test_horario_que_cruza_la_medianoche():
    noche = (time(22, 0), time(6, 0))
    assert dentro_del_horario(bog(30, 23), noche, BOGOTA)
    assert dentro_del_horario(bog(30, 5, 59), noche, BOGOTA)
    kw = {"cierre": time(5, 30), "manana": time(23, 0)}
    # 23:00 + 4 h = 03:00, dentro.
    assert programar_seguimiento(bog(29, 23), 4, noche, BOGOTA, **kw) == bog(30, 3)
    # 02:00 + 4 h = 06:00 (fin) → al cierre de ese tramo: 05:30.
    assert programar_seguimiento(bog(30, 2), 4, noche, BOGOTA, **kw) == bog(30, 5, 30)
    # Mediodía (fuera) → 23:00.
    assert programar_seguimiento(bog(30, 12), 4, noche, BOGOTA, **kw) == bog(30, 23)


def test_sin_horario_no_cambia_nada():
    # Ni cierre, ni 09:00, ni ventana: como antes.
    assert prog(bog(30, 3), horario=None) == bog(30, 7)
    assert prog(bog(30, 16, 30), horario=None, ventana=bog(30, 17)) == bog(30, 20, 30)
    assert dentro_del_horario(bog(30, 3), None, BOGOTA)


# --- las variables nuevas ------------------------------------------------------


def test_defaults_de_cierre_minimo_y_manana(monkeypatch):
    from app.config import Settings

    for var in ("FOLLOWUP_CIERRE", "FOLLOWUP_MIN_HORAS", "FOLLOWUP_MANANA"):
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert (s.followup_cierre, s.followup_min_horas, s.followup_manana) == ("17:30", 2.0, "09:00")


def test_variables_nuevas_cambian_la_cuenta():
    s = make_settings(
        followup_horario="08:00-18:00",
        followup_cierre="17:00",
        followup_min_horas=1,
        followup_manana="10:00",
    )
    assert s.programar_seguimiento(bog(30, 15, 30), BOGOTA) == bog(30, 17)
    assert s.programar_seguimiento(bog(30, 16, 30), BOGOTA) == bog(1, 10, mes=12)


@pytest.mark.parametrize(
    "malas",
    [
        {"followup_cierre": "5 y media"},
        {"followup_cierre": "25:00"},
        {"followup_manana": "9"},
        {"followup_manana": "07:00"},  # fuera de FOLLOWUP_HORARIO
        {"followup_cierre": "18:00"},  # el fin ya es fuera
        {"followup_min_horas": -1},
    ],
)
def test_variables_nuevas_mal_escritas_no_arrancan(malas):
    with pytest.raises(ValidationError):
        make_settings(followup_horario="08:00-18:00", **malas)


def test_sin_horario_las_horas_no_se_validan_contra_el():
    s = make_settings(followup_horario="", followup_manana="07:00")
    assert s.programar_seguimiento(bog(30, 16), BOGOTA) == bog(30, 20)


# --- el turno lo programa dentro del horario --------------------------------


def _con_zona(contexto: dict, zona: str = "America/Bogota") -> dict:
    contexto["booking"] = {"next": None, "timezone": zona}
    return contexto


async def test_el_turno_programa_al_siguiente_inicio(respx_mock, monkeypatch):
    """16:00 en Bogotá + 4 h = 20:00; al cierre (17:30) solo hay 1 h 30 →
    mañana a las 09:00, con la zona que manda el CRM (AGENT_TIMEZONE, la de
    México, es solo el respaldo)."""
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
    assert conv.followup_due_at == bog(28, 9)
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
    assert conv.followup_due_at == bog(28, 9)
    await ctx.crm.aclose()


async def test_el_turno_de_las_15_va_al_cierre(respx_mock, monkeypatch):
    monkeypatch.setattr("app.turn.utcnow", lambda: bog(27, 15))
    ctx = make_ctx(make_settings(followup_horario="08:00-18:00", agent_timezone="America/Bogota"))
    mock_crm_basics(respx_mock)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test"
    ) as client:
        await despachar(client, ctx, esperar=True, text="hola")
    conv = next(iter(ctx.store.conversations.values()))
    assert conv.followup_due_at == bog(27, 17, 30)
    await ctx.crm.aclose()


@pytest.mark.parametrize(
    ("restante_h", "esperado"),
    [
        (24, bog(28, 9)),  # ventana holgada: las 09:00
        (16.5, bog(28, 8, 15)),  # cierra 08:30 → lo último posible, 08:15
        (14, None),  # cierra 06:00 → ninguna hora: no se programa
    ],
)
async def test_el_turno_respeta_la_ventana_del_contexto(
    respx_mock, monkeypatch, restante_h, esperado
):
    """`windowRemainingMs` de /api/bot/context: respuesta de las 16:00."""
    monkeypatch.setattr("app.turn.utcnow", lambda: bog(27, 16))
    ctx = make_ctx(make_settings(followup_horario="08:00-18:00", agent_timezone="America/Bogota"))
    rutas = mock_crm_basics(respx_mock)
    contexto = crm_context()
    contexto["conversation"]["windowRemainingMs"] = int(restante_h * 3_600_000)
    rutas["context"].mock(return_value=httpx.Response(200, json=contexto))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test"
    ) as client:
        await despachar(client, ctx, esperar=True, text="hola")
    conv = next(iter(ctx.store.conversations.values()))
    assert rutas["messages"].call_count == 1  # la respuesta sale igual
    assert conv.followup_due_at == esperado
    await ctx.crm.aclose()


# --- el worker: uno ya programado que vence fuera de hora -------------------


async def _programado(ctx, due: datetime, respuesta: datetime | None = None):
    """Un seguimiento que vence en `due`; la última respuesta de Nea fue en
    `respuesta` (por defecto, 4 h antes)."""
    conv = await ctx.store.get_or_create_conversation(IDENTITY)
    await ctx.store.add_message(conv.id, "user", "me interesa, luego te digo")
    await ctx.store.add_message(conv.id, "assistant", "va, ¿mañana o pasado?")
    for m in ctx.store.messages:
        m.created_at = respuesta or due - timedelta(hours=4)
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
    # Programado antes del horario (o con otro): vence a las 21:00; la
    # respuesta fue a las 17:00 (el cierre ya pasó) → mañana a las 09:00.
    conv = await _programado(ctx, bog(27, 21), respuesta=bog(27, 17))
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
    assert fila.followup_due_at == bog(28, 9)

    # De madrugada y a las 08:00 ya no está vencido: nadie lo toca.
    await worker.tick(now=bog(28, 3))
    await worker.tick(now=bog(28, 8))
    assert messages.call_count == 0

    # A las 09:00 sale, una sola vez.
    await worker.tick(now=bog(28, 9))
    await worker.tick(now=bog(28, 9, 1))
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
    assert ctx.store.conversations[conv.id].followup_due_at == bog(28, 9)
    await ctx.crm.aclose()


@pytest.mark.parametrize(
    ("restante_h", "esperado"),
    [
        (11.5, bog(28, 8, 16)),  # cierra 08:31 → 08:16, antes de las 09:00
        (10, None),  # cierra 07:01 → ninguna hora posible
    ],
)
async def test_worker_fuera_de_horario_respeta_la_ventana(respx_mock, restante_h, esperado):
    """Lo que el turno haría, el barrido también: misma función."""
    ctx = _worker_ctx()
    conv = await _programado(ctx, bog(27, 21), respuesta=bog(27, 17))
    contexto = crm_context()
    contexto["conversation"]["windowRemainingMs"] = int(restante_h * 3_600_000)
    respx_mock.get(f"{CRM_URL}/api/bot/context").mock(
        return_value=httpx.Response(200, json=contexto)
    )
    messages = respx_mock.post(f"{CRM_URL}/api/bot/messages").mock(
        return_value=httpx.Response(200, json={"messageId": "m1"})
    )
    await FollowupWorker(ctx).tick(now=bog(27, 21, 1))
    assert messages.call_count == 0
    fila = ctx.store.conversations[conv.id]
    if esperado is None:
        assert fila.followup_sent is True  # omitido y consumido: a lo sumo uno
    else:
        assert fila.followup_sent is False
        assert fila.followup_due_at == esperado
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
