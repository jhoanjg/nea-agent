"""UN seguimiento por cada silencio del cliente, no uno por conversación.

Bug de producción: `followup_sent` se ponía TRUE una vez y solo lo limpiaba el
/reset de pruebas, y tras un handoff la fase quedaba `cerrada` aunque el CRM
le devolviera la conversación a la IA. Resultado: un seguimiento en toda la
vida de la conversación.
"""
from __future__ import annotations

from datetime import timedelta

from app.followup import FollowupWorker
from app.llm import LlmReply, ToolCall
from app.state import utcnow
from tests.conftest import despachar, mock_crm_basics

_wamids = iter(range(1, 10**6))


async def _cliente_escribe(client, ctx, text: str, prueba: bool = False) -> None:
    await despachar(
        client, ctx, esperar=True, text=text, wamid=f"wamid.s{next(_wamids)}", prueba=prueba
    )


def _conv(ctx):
    return next(iter(ctx.store.conversations.values()))


async def _vencer_y_barrer(ctx) -> None:
    """Las FOLLOWUP_HOURS ya pasaron: el worker barre."""
    conv = _conv(ctx)
    if conv.followup_due_at is not None:
        conv.followup_due_at = utcnow() - timedelta(minutes=1)
    await FollowupWorker(ctx).tick()


async def test_segundo_silencio_tras_respuesta_del_cliente_tiene_su_seguimiento(
    ctx, client, respx_mock
):
    routes = mock_crm_basics(respx_mock)
    await _cliente_escribe(client, ctx, "hola, ¿qué precio tiene?")
    assert _conv(ctx).followup_due_at is not None
    enviados = routes["messages"].call_count

    await _vencer_y_barrer(ctx)
    assert routes["messages"].call_count == enviados + 1  # primer seguimiento
    assert _conv(ctx).followup_sent is True

    # El cliente contesta: silencio nuevo tras la respuesta de Sofía.
    await _cliente_escribe(client, ctx, "ah ok, déjame ver con mi esposa")
    conv = _conv(ctx)
    assert conv.followup_sent is False
    assert conv.followup_due_at is not None
    enviados = routes["messages"].call_count

    await _vencer_y_barrer(ctx)
    assert routes["messages"].call_count == enviados + 1  # segundo seguimiento
    assert _conv(ctx).followup_sent is True


async def test_sin_respuesta_del_cliente_no_hay_segundo_seguimiento(
    ctx, client, respx_mock
):
    routes = mock_crm_basics(respx_mock)
    await _cliente_escribe(client, ctx, "hola")
    await _vencer_y_barrer(ctx)
    enviados = routes["messages"].call_count

    # Ni barridos sucesivos ni un due_at fantasma sacan otro.
    await _vencer_y_barrer(ctx)
    _conv(ctx).followup_due_at = utcnow() - timedelta(minutes=1)
    await _vencer_y_barrer(ctx)
    assert routes["messages"].call_count == enviados


async def test_un_turno_del_laboratorio_no_abre_otro_seguimiento(
    ctx, client, respx_mock
):
    routes = mock_crm_basics(respx_mock)
    await _cliente_escribe(client, ctx, "hola")
    await _vencer_y_barrer(ctx)

    await _cliente_escribe(client, ctx, "probando desde el laboratorio", prueba=True)
    assert _conv(ctx).followup_sent is True
    enviados = routes["messages"].call_count
    await _vencer_y_barrer(ctx)
    assert routes["messages"].call_count == enviados


async def test_tras_handoff_y_vuelta_de_la_ia_se_reprograma(ctx, client, respx_mock):
    routes = mock_crm_basics(respx_mock)
    await _cliente_escribe(client, ctx, "hola")
    await _vencer_y_barrer(ctx)  # seguimiento de ayer temprano

    ctx.llm.replies = [
        LlmReply(
            content=None,
            tool_calls=[ToolCall(id="h1", name="handoff", arguments={"reason": "pidió humano"})],
        ),
        LlmReply(content="Va, te paso con el equipo."),
    ]
    await _cliente_escribe(client, ctx, "¿tienen el iPhone 15? quiero hablar con alguien")
    conv = _conv(ctx)
    assert conv.phase == "cerrada"
    assert conv.cerrada_por == "handoff:cliente"
    assert conv.followup_due_at is None

    # El equipo atendió y el CRM reactivó la IA (aiEnabled true, sin handoff).
    await _cliente_escribe(client, ctx, "gracias, ¿y en qué colores lo tienen?")
    conv = _conv(ctx)
    assert conv.phase == "descubrimiento"
    assert conv.cerrada_por is None
    assert conv.followup_sent is False
    assert conv.followup_due_at is not None
    enviados = routes["messages"].call_count

    await _vencer_y_barrer(ctx)
    assert routes["messages"].call_count == enviados + 1


async def test_la_hostilidad_no_se_reabre_con_la_vuelta_de_la_ia(ctx, client, respx_mock):
    mock_crm_basics(respx_mock)
    ctx.llm.replies = [
        LlmReply(
            content=None,
            tool_calls=[ToolCall(id="h1", name="handoff", arguments={"reason": "hostilidad"})],
        ),
        LlmReply(content="Entendido. Aquí lo dejamos."),
    ]
    await _cliente_escribe(client, ctx, "eres un inútil")
    assert _conv(ctx).cerrada_por == "handoff:hostilidad"

    await _cliente_escribe(client, ctx, "¿entonces qué?")
    conv = _conv(ctx)
    assert conv.phase == "cerrada"
    assert conv.cerrada_por == "handoff:hostilidad"


async def test_cierres_que_no_son_handoff_no_se_reabren(ctx, client, respx_mock):
    """Cita, route_out y conversaciones cerradas antes de 010 siguen cerradas."""
    routes = mock_crm_basics(respx_mock)
    await _cliente_escribe(client, ctx, "hola")
    conv = _conv(ctx)
    for motivo in ("booked", "route_out", None):
        await ctx.store.update_conversation(
            conv.id, phase="cerrada", cerrada_por=motivo, followup_due_at=None
        )
        await _cliente_escribe(client, ctx, "una duda más")
        assert _conv(ctx).phase == "cerrada", motivo
        enviados = routes["messages"].call_count
        await _vencer_y_barrer(ctx)
        assert routes["messages"].call_count == enviados, motivo  # sin seguimiento


async def test_el_cierre_sin_rumbo_no_se_reabre_por_esto(ctx, client, respx_mock):
    routes = mock_crm_basics(respx_mock)
    await _cliente_escribe(client, ctx, "hola")
    conv = _conv(ctx)
    await ctx.store.update_conversation(
        conv.id,
        phase="cerrada",
        cerrada_por="sin_rumbo",
        stalled_at=utcnow(),
        followup_due_at=None,
    )
    enviados = routes["messages"].call_count

    await _cliente_escribe(client, ctx, "ok")  # relleno: el gate 1.5 calla
    conv = _conv(ctx)
    assert routes["messages"].call_count == enviados
    assert conv.phase == "cerrada"
    assert conv.stalled_at is not None
    assert conv.followup_due_at is None
