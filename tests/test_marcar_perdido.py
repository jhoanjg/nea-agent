"""Contrato «cliente perdido con motivo» (Vocero ↔ Nea, 2026-12-01).

`marcar_perdido(motivo)` existe solo si el contexto trae `lead.lostStages`, el
perfil trae etiquetas y la clave `etapa` está encendida. Llama
`POST /api/bot/stage` con la primera etapa perdida y el motivo (una etiqueta
del perfil, enum cerrado). Un 409/422 no se reintenta.
"""
from __future__ import annotations

import json

import httpx
import pytest

from app.llm import LlmReply, ToolCall
from app.main import create_app
from app.profile import BusinessProfile
from app.tools import CLAVE_DE_HERRAMIENTA, etapas_perdidas
from tests.conftest import (
    CRM_CONV_ID,
    CRM_URL,
    crm_context,
    despachar,
    make_ctx,
    mock_crm_basics,
)

PERDIDAS = [{"id": "st_perdido", "name": "Perdido"}, {"id": "st_desc", "name": "Descartado"}]
ETIQUETAS = [
    {"name": "Perdido: Precio", "description": "le pareció caro"},
    {"name": "Perdido: Compró en otro lado", "description": ""},
]


class _Perfil:
    def __init__(self, perfil: BusinessProfile) -> None:
        self._p = perfil

    async def get(self) -> BusinessProfile:
        return self._p


def _con_perdidas(respx_mock, perdidas=PERDIDAS):
    rutas = mock_crm_basics(respx_mock)
    contexto = crm_context()
    if perdidas is not None:
        contexto["lead"]["lostStages"] = perdidas
    rutas["context"].mock(return_value=httpx.Response(200, json=contexto))
    return rutas


def _ctx(**perfil):
    ctx = make_ctx()
    ctx.profile = _Perfil(BusinessProfile(agent_name="Sofi", **{"labels": ETIQUETAS, **perfil}))
    return ctx


async def _turno(ctx, texto="gracias, pero ya lo compré en otro lado"):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test"
    ) as client:
        await despachar(client, ctx, esperar=True, text=texto)


def _ofrecidas(ctx, ronda=0):
    return {t["function"]["name"]: t for t in ctx.llm.calls[ronda]["tools"] or []}


def _resultado(ctx, ronda):
    for m in ctx.llm.calls[ronda]["messages"]:
        if m.get("role") == "tool":
            return json.loads(m["content"])
    raise AssertionError("sin resultado")


def _marca(motivo, id_="t1"):
    return LlmReply(
        content=None,
        tool_calls=[ToolCall(id=id_, name="marcar_perdido", arguments={"motivo": motivo})],
    )


def _conv(ctx):
    return next(iter(ctx.store.conversations.values()))


def test_etapas_perdidas_del_contexto():
    assert etapas_perdidas({"lead": {"lostStages": PERDIDAS}}) == PERDIDAS
    assert etapas_perdidas({"lead": {"nextStages": PERDIDAS}}) == []
    assert etapas_perdidas({"lead": {"lostStages": [{"id": "x"}, {"name": "y"}, "z"]}}) == []
    assert etapas_perdidas(None) == []


def test_es_de_la_clave_etapa():
    assert CLAVE_DE_HERRAMIENTA["marcar_perdido"] == "etapa"


async def test_marca_perdido_con_la_primera_etapa_y_el_motivo(respx_mock):
    ctx = _ctx()
    rutas = _con_perdidas(respx_mock)
    stage = respx_mock.post(f"{CRM_URL}/api/bot/stage").mock(
        return_value=httpx.Response(
            200, json={"ok": True, "changed": True, "lead": {"id": "ld_1", "stageName": "Perdido"}}
        )
    )
    ctx.llm.replies = [
        _marca("perdido: compró en otro lado"),
        LlmReply(content="¡Qué bueno que ya lo resolviste! Aquí estamos si algún día lo necesitas."),
    ]
    await _turno(ctx)

    fn = _ofrecidas(ctx)["marcar_perdido"]["function"]
    assert fn["parameters"]["properties"]["motivo"]["enum"] == [e["name"] for e in ETIQUETAS]
    assert fn["parameters"]["required"] == ["motivo"]
    assert json.loads(stage.calls[0].request.content) == {
        "conversationId": CRM_CONV_ID,
        "stage": "st_perdido",
        "motivo": "Perdido: Compró en otro lado",
    }
    assert rutas["messages"].call_count == 1  # sigue respondiendo
    assert rutas["handoff"].call_count == 0  # perdido no es traspaso
    conv = _conv(ctx)
    assert conv.phase == "cerrada" and conv.cerrada_por == "perdido"
    assert conv.followup_due_at is None  # a quien ya dijo que no, no se le persigue
    sistema = ctx.llm.calls[0]["messages"][0]["content"]
    assert "Cliente perdido (marcar_perdido)" in sistema
    assert "NUNCA por un silencio" in sistema


@pytest.mark.parametrize(
    "perdidas,perfil",
    [
        (None, {}),  # CRM viejo: sin lostStages
        ([], {}),  # el negocio no tiene etapas perdidas
        (PERDIDAS, {"labels": []}),  # sin etiquetas: no hay motivo que dar
        (PERDIDAS, {"tools": frozenset({"ficha", "escalar"})}),  # `etapa` apagada
    ],
)
async def test_sin_lo_necesario_no_existe(respx_mock, perdidas, perfil):
    ctx = _ctx(**perfil)
    _con_perdidas(respx_mock, perdidas)
    await _turno(ctx)
    assert "marcar_perdido" not in _ofrecidas(ctx)
    assert "marcar_perdido" not in ctx.llm.calls[0]["messages"][0]["content"]


@pytest.mark.parametrize(
    "status,codigo",
    [
        (422, "motivo_requerido"),
        (422, "etiqueta_desconocida"),
        (409, "herramienta_apagada"),
        (409, "ai_paused"),
    ],
)
async def test_409_y_422_no_se_reintentan(respx_mock, status, codigo):
    ctx = _ctx()
    rutas = _con_perdidas(respx_mock)
    stage = respx_mock.post(f"{CRM_URL}/api/bot/stage").mock(
        return_value=httpx.Response(status, json={"error": {"code": codigo, "message": "no"}})
    )
    ctx.llm.replies = [
        _marca("Perdido: Precio"),
        _marca("Perdido: Precio", id_="t2"),  # insiste: ya no existe
        LlmReply(content="Entiendo, gracias por avisarme. Aquí estoy si cambias de idea."),
    ]
    await _turno(ctx, "está muy caro, ya no lo quiero")
    assert stage.call_count == 1
    res = _resultado(ctx, 1)
    assert res["ok"] is False and res["error"] == codigo
    assert "marcar_perdido" not in _ofrecidas(ctx, 1)
    assert rutas["messages"].call_count == 1
    assert _conv(ctx).phase != "cerrada"  # no quedó perdido: sigue el seguimiento
    assert _conv(ctx).followup_due_at is not None


async def test_un_motivo_fuera_de_la_lista_ni_llega_al_crm(respx_mock):
    ctx = _ctx()
    _con_perdidas(respx_mock)
    stage = respx_mock.post(f"{CRM_URL}/api/bot/stage").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    ctx.llm.replies = [_marca("No le gustó"), LlmReply(content="Entiendo, gracias por decirme.")]
    await _turno(ctx)
    assert stage.call_count == 0
    assert _resultado(ctx, 1)["error"] == "motivo_desconocido"


async def test_move_stage_de_siempre_no_manda_motivo(respx_mock):
    """La llave `motivo` solo viaja con marcar_perdido."""
    ctx = _ctx()
    rutas = _con_perdidas(respx_mock)
    contexto = crm_context()
    contexto["lead"]["nextStages"] = [{"id": "st_calif", "name": "Calificado"}]
    contexto["lead"]["lostStages"] = PERDIDAS
    rutas["context"].mock(return_value=httpx.Response(200, json=contexto))
    stage = respx_mock.post(f"{CRM_URL}/api/bot/stage").mock(
        return_value=httpx.Response(200, json={"ok": True, "lead": {"stageName": "Calificado"}})
    )
    ctx.llm.replies = [
        LlmReply(
            content=None,
            tool_calls=[ToolCall(id="t1", name="move_stage", arguments={"etapa": "Calificado"})],
        ),
        LlmReply(content="¡Perfecto! ¿Para cuántas personas sería?"),
    ]
    await _turno(ctx, "lo quiero para mi negocio")
    assert json.loads(stage.calls[0].request.content) == {
        "conversationId": CRM_CONV_ID,
        "stage": "Calificado",
    }
