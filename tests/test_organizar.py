"""087 F2 — Nea etiqueta y pasa a un equipo (`POST /api/bot/labels|team`).

`etiquetar_conversacion` y `asignar_equipo` existen solo con la clave
`organizar` encendida, un CRM que tenga esas rutas y etiquetas o equipos en el
perfil. Los nombres van en un enum cerrado. Un 409/422 del CRM no se
reintenta: la herramienta sale del resto del turno.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx
import pytest

from app.crm_brains import BrainsCrmClient
from app.llm import LlmReply, ToolCall
from app.main import create_app
from app.profile import BusinessProfile, profile_from_payload
from app.prompt import build_system_prompt
from app.state import Conversation
from app.tools import CLAVE_DE_HERRAMIENTA, organizar_disponible
from tests.conftest import CRM_CONV_ID, CRM_URL, despachar, make_ctx, mock_crm_basics

ETIQUETAS = [
    {"name": "Interesado", "description": "pidió precio o quiere avanzar"},
    {"name": "Mayorista", "description": ""},
]
EQUIPOS = [
    {"name": "Ventas", "description": "precios y pedidos"},
    {"name": "Soporte", "description": "garantías"},
]


class _Perfil:
    def __init__(self, perfil: BusinessProfile) -> None:
        self._p = perfil

    async def get(self) -> BusinessProfile:
        return self._p


def _perfil(**kw):
    base = {"agent_name": "Sofi", "labels": ETIQUETAS, "teams": EQUIPOS}
    base.update(kw)
    return BusinessProfile(**base)


def _ofrecidas(ctx, ronda=0):
    return {t["function"]["name"]: t for t in ctx.llm.calls[ronda]["tools"] or []}


def _resultado(ctx, ronda, nombre):
    """Lo que la herramienta le devolvió al modelo, visto en la ronda siguiente."""
    for m in ctx.llm.calls[ronda]["messages"]:
        if m.get("role") == "tool" and m.get("name", nombre) == nombre:
            return json.loads(m["content"])
    raise AssertionError(f"sin resultado de {nombre}")


async def _turno(ctx, texto="¿cuánto cuesta por mayoreo?"):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test"
    ) as client:
        await despachar(client, ctx, esperar=True, text=texto)


def _llama(nombre, args, id_="t1"):
    return LlmReply(content=None, tool_calls=[ToolCall(id=id_, name=nombre, arguments=args)])


def test_el_perfil_lee_labels_y_teams_tolerante():
    p = profile_from_payload(
        {
            "profile": {},
            "labels": [
                {"name": " Interesado ", "description": "cuándo"},
                {"name": "Interesado"},
                {"name": ""},
                "x",
                {"description": "sin nombre"},
            ],
            "teams": [{"name": "Ventas", "description": None}],
        },
        "Nea",
    )
    assert p.labels == [{"name": "Interesado", "description": "cuándo"}]
    assert p.teams == [{"name": "Ventas", "description": ""}]
    viejo = profile_from_payload({"profile": {}}, "Nea")
    assert viejo.labels == [] and viejo.teams == []


def test_son_de_la_clave_organizar():
    assert CLAVE_DE_HERRAMIENTA["etiquetar_conversacion"] == "organizar"
    assert CLAVE_DE_HERRAMIENTA["asignar_equipo"] == "organizar"


async def test_cloud_no_las_ofrece():
    crm = BrainsCrmClient("http://crm.test", "s", "org")
    assert organizar_disponible(_perfil(), crm) == ([], [])
    await crm._http.aclose()


async def test_encendida_se_ofrecen_con_enum_y_el_cuerpo_es_exacto(respx_mock):
    ctx = make_ctx()
    ctx.profile = _Perfil(_perfil(tools=frozenset({"organizar", "escalar"})))
    mock_crm_basics(respx_mock)
    labels = respx_mock.post(f"{CRM_URL}/api/bot/labels").mock(
        return_value=httpx.Response(
            200, json={"ok": True, "changed": True, "labels": ["Interesado", "Mayorista"]}
        )
    )
    team = respx_mock.post(f"{CRM_URL}/api/bot/team").mock(
        return_value=httpx.Response(200, json={"ok": True, "changed": True, "team": {"name": "Ventas"}})
    )
    ctx.llm.replies = [
        LlmReply(
            content=None,
            tool_calls=[
                ToolCall(
                    id="t1",
                    name="etiquetar_conversacion",
                    arguments={"add": ["interesado", "Mayorista"], "remove": []},
                ),
                ToolCall(id="t2", name="asignar_equipo", arguments={"team": "Ventas"}),
            ],
        ),
        LlmReply(content="¡Claro! Por mayoreo manejamos precio especial. ¿Cuántas piezas?"),
    ]
    await _turno(ctx)

    tools = _ofrecidas(ctx)
    etiquetar = tools["etiquetar_conversacion"]["function"]["parameters"]["properties"]
    assert etiquetar["add"]["items"]["enum"] == ["Interesado", "Mayorista"]
    assert etiquetar["remove"]["items"]["enum"] == ["Interesado", "Mayorista"]
    equipo = tools["asignar_equipo"]["function"]["parameters"]
    assert equipo["properties"]["team"]["enum"] == ["Ventas", "Soporte"]
    assert equipo["required"] == ["team"]
    # El cuerpo exacto: nombres canónicos, sin la lista vacía.
    assert json.loads(labels.calls[0].request.content) == {
        "conversationId": CRM_CONV_ID,
        "add": ["Interesado", "Mayorista"],
    }
    assert json.loads(team.calls[0].request.content) == {
        "conversationId": CRM_CONV_ID,
        "team": "Ventas",
    }
    sistema = ctx.llm.calls[0]["messages"][0]["content"]
    assert "Etiquetas del negocio (etiquetar_conversacion)" in sistema
    assert "«Ventas» (precios y pedidos)" in sistema


async def test_apagada_o_sin_etiquetas_no_existen(respx_mock):
    mock_crm_basics(respx_mock)
    for perfil in (
        _perfil(tools=frozenset({"ficha", "escalar"})),  # clave apagada
        BusinessProfile(agent_name="Sofi"),  # CRM viejo: sin labels ni teams
    ):
        ctx = make_ctx()
        ctx.profile = _Perfil(perfil)
        await _turno(ctx)
        tools = _ofrecidas(ctx)
        assert "etiquetar_conversacion" not in tools
        assert "asignar_equipo" not in tools
        assert "Etiquetas del negocio" not in ctx.llm.calls[0]["messages"][0]["content"]


async def test_solo_equipos_ofrece_solo_asignar(respx_mock):
    ctx = make_ctx()
    ctx.profile = _Perfil(_perfil(labels=[]))
    mock_crm_basics(respx_mock)
    await _turno(ctx)
    tools = _ofrecidas(ctx)
    assert "asignar_equipo" in tools and "etiquetar_conversacion" not in tools


async def test_un_nombre_fuera_de_la_lista_ni_llega_al_crm(respx_mock):
    ctx = make_ctx()
    ctx.profile = _Perfil(_perfil())
    mock_crm_basics(respx_mock)
    labels = respx_mock.post(f"{CRM_URL}/api/bot/labels").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    ctx.llm.replies = [
        _llama("etiquetar_conversacion", {"add": ["VIP"]}),
        LlmReply(content="Con gusto, ¿cuántas piezas?"),
    ]
    await _turno(ctx)
    assert labels.call_count == 0
    res = _resultado(ctx, 1, "etiquetar_conversacion")
    assert res["error"] == "etiqueta_desconocida"
    assert res["validas"] == ["Interesado", "Mayorista"]


async def test_409_herramienta_apagada_no_se_reintenta_y_salen_las_dos(respx_mock):
    ctx = make_ctx()
    ctx.profile = _Perfil(_perfil())
    rutas = mock_crm_basics(respx_mock)
    labels = respx_mock.post(f"{CRM_URL}/api/bot/labels").mock(
        return_value=httpx.Response(
            409, json={"error": {"code": "herramienta_apagada", "message": "organizar apagada"}}
        )
    )
    ctx.llm.replies = [
        _llama("etiquetar_conversacion", {"add": ["Interesado"]}),
        # El modelo insiste: la herramienta ya no existe y el CRM no se toca.
        _llama("etiquetar_conversacion", {"add": ["Interesado"]}, id_="t2"),
        LlmReply(content="¡Claro! ¿Cuántas piezas necesitas?"),
    ]
    await _turno(ctx)
    assert labels.call_count == 1
    res = _resultado(ctx, 1, "etiquetar_conversacion")
    assert res["ok"] is False and res["error"] == "herramienta_apagada"
    assert "no lo reintentes" in res["detalle"]
    ronda2 = _ofrecidas(ctx, 1)
    assert "etiquetar_conversacion" not in ronda2 and "asignar_equipo" not in ronda2
    assert rutas["messages"].call_count == 1  # el cliente igual recibe respuesta


@pytest.mark.parametrize("status,codigo", [(409, "ai_paused"), (422, "equipo_desconocido")])
async def test_409_ai_paused_y_422_en_team_no_se_reintentan(respx_mock, status, codigo):
    ctx = make_ctx()
    ctx.profile = _Perfil(_perfil())
    rutas = mock_crm_basics(respx_mock)
    team = respx_mock.post(f"{CRM_URL}/api/bot/team").mock(
        return_value=httpx.Response(
            status, json={"error": {"code": codigo, "message": "Equipos: Ventas, Soporte"}}
        )
    )
    ctx.llm.replies = [
        _llama("asignar_equipo", {"team": "Soporte"}),
        _llama("asignar_equipo", {"team": "Ventas"}, id_="t2"),
        LlmReply(content="Te ayudo con eso, ¿qué modelo es?"),
    ]
    await _turno(ctx)
    assert team.call_count == 1, codigo
    assert _resultado(ctx, 1, "asignar_equipo")["error"] == codigo
    ronda2 = _ofrecidas(ctx, 1)
    assert "asignar_equipo" not in ronda2, codigo
    # Etiquetar sigue: solo `herramienta_apagada` apaga las dos.
    assert "etiquetar_conversacion" in ronda2, codigo
    assert rutas["messages"].call_count == 1
    await ctx.crm.aclose()


def test_el_prompt_sin_listas_no_cambia():
    conv = Conversation(id=1, wa_identity="x", greeted=True)
    perfil = BusinessProfile(agent_name="Sofi")
    ahora = datetime(2026, 12, 1, 15, 0, tzinfo=UTC)
    base = build_system_prompt(profile=perfil, context={}, conv=conv, now=ahora)
    vacio = build_system_prompt(
        profile=perfil,
        context={},
        conv=conv,
        now=ahora,
        etiquetas=[],
        equipos=[],
        motivos_perdido=[],
    )
    assert base == vacio
