"""Enviar los archivos del negocio (imágenes y PDF que el dueño subió al CRM).

`GET /api/bot/profile` trae `archivos` ({id, nombre, descripcion, tipo}); la
herramienta `enviar_archivo` existe solo con archivos, la clave `archivos`
encendida y un CRM que sepa mandarlos (cloud no). El archivo sale por
`POST /api/bot/messages` con `archivoId` y `text` opcional de pie de foto.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from app import tools as tools_mod
from app.crm import CrmConflict
from app.crm_brains import BrainsCrmClient, _perfil_desde_contexto
from app.ensayo import CrmDeEnsayo
from app.llm import LlmReply, ToolCall
from app.main import create_app
from app.profile import BusinessProfile, ProfileProvider, profile_from_payload
from app.prompt import _lineas_archivos
from app.sender import SenderWorker
from app.state import MemoryStore, utcnow
from app.tools import (
    CLAVE_DE_HERRAMIENTA,
    archivos_disponibles,
    con_enviar_archivo,
)
from tests.conftest import (
    CRM_CONV_ID,
    CRM_URL,
    IDENTITY,
    despachar,
    make_ctx,
    mock_crm_basics,
)

MENU = {
    "id": "ar_menu",
    "nombre": "Menú de temporada",
    "descripcion": "Cuando pregunten qué platillos hay o por el menú",
    "tipo": "documento",
}
FACHADA = {
    "id": "ar_fachada",
    "nombre": "Foto de la fachada",
    "descripcion": "Cuando pregunten cómo encontrar el local",
    "tipo": "imagen",
}


def _nombres(schemas):
    return {t["function"]["name"] for t in schemas or []}


def _perfil(archivos=None, tools=None):
    payload = {"profile": {"name": "Sofi"}}
    if tools is not None:
        payload["profile"]["tools"] = tools
    if archivos is not None:
        payload["archivos"] = archivos
    return payload


def _con_perfil(respx_mock, ctx, archivos=None, tools=None):
    """Las rutas de siempre + el perfil del CRM, leído por el ProfileProvider real."""
    rutas = mock_crm_basics(respx_mock)
    rutas["profile"] = respx_mock.get(f"{CRM_URL}/api/bot/profile").mock(
        return_value=httpx.Response(200, json=_perfil(archivos, tools))
    )
    ctx.profile = ProfileProvider(ctx.crm, ttl=0)
    return rutas


def _cuerpos(ruta):
    return [json.loads(c.request.content) for c in ruta.calls]


def _de_archivo(ruta):
    return [b for b in _cuerpos(ruta) if "archivoId" in b]


def _manda(archivo_id, **extra):
    return LlmReply(
        content=None,
        tool_calls=[
            ToolCall(id="a", name="enviar_archivo", arguments={"archivo_id": archivo_id, **extra})
        ],
    )


def _resultado(ctx, llamada=1):
    """Lo que la herramienta le contestó al modelo (último mensaje `tool`)."""
    tool = [m for m in ctx.llm.calls[llamada]["messages"] if m.get("role") == "tool"][-1]
    return json.loads(tool["content"])


async def _turno(ctx, texto="hola", **kw):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test"
    ) as client:
        await despachar(client, ctx, esperar=True, text=texto, **kw)


async def _conv(ctx):
    return await ctx.store.get_or_create_conversation(IDENTITY)


@pytest.fixture
def sin_esperas(monkeypatch):
    async def instantaneo(_s):
        return None

    monkeypatch.setattr(tools_mod, "asyncio", SimpleNamespace(sleep=instantaneo))


# ------------------------------------------------------------ el perfil


def test_el_perfil_lee_archivos():
    p = profile_from_payload(_perfil([MENU, FACHADA]), "Nea")
    assert p.archivos == [MENU, FACHADA]


def test_un_crm_viejo_no_trae_archivos():
    assert profile_from_payload(_perfil(), "Nea").archivos == []
    assert profile_from_payload(_perfil([]), "Nea").archivos == []
    assert BusinessProfile().archivos == []


def test_lo_mal_formado_se_descarta():
    raros = [
        "ar_x",
        {"id": "", "nombre": "Sin id", "tipo": "imagen"},
        {"id": "ar_1", "tipo": "imagen"},
        {"id": "ar_2", "nombre": "Video", "tipo": "video"},
        {"id": "ar_3", "nombre": "  Lista  ", "tipo": "documento", "descripcion": 7},
        {"id": "ar_3", "nombre": "Repetido", "tipo": "documento"},
    ]
    assert profile_from_payload(_perfil(raros), "Nea").archivos == [
        {"id": "ar_3", "nombre": "Lista", "descripcion": "", "tipo": "documento"}
    ]
    assert profile_from_payload({"profile": {}, "archivos": {"id": "ar_1"}}, "Nea").archivos == []


# ------------------------------------------------------------ cuándo se ofrece


def test_la_herramienta_es_de_la_clave_archivos():
    assert CLAVE_DE_HERRAMIENTA["enviar_archivo"] == "archivos"


def test_solo_con_archivos_y_la_clave_encendida():
    crm = make_ctx().crm
    assert archivos_disponibles(BusinessProfile(), crm) == []
    assert archivos_disponibles(BusinessProfile(archivos=[MENU]), crm) == [MENU]
    encendida = BusinessProfile(archivos=[MENU], tools=frozenset({"archivos"}))
    assert archivos_disponibles(encendida, crm) == [MENU]
    apagada = BusinessProfile(archivos=[MENU], tools=frozenset({"ficha", "escalar"}))
    assert archivos_disponibles(apagada, crm) == []


def test_cloud_y_el_ensayo_no_los_ofrecen():
    perfil = BusinessProfile(archivos=[MENU])
    brains = BrainsCrmClient(CRM_URL, "secreto", "org")
    assert archivos_disponibles(perfil, brains) == []
    ensayo = CrmDeEnsayo({"conversation": {"id": "cv"}}, brains, [])
    assert archivos_disponibles(perfil, ensayo) == []
    assert _perfil_desde_contexto({"agent": {}, "archivos": [MENU]})["archivos"] == []


async def test_cloud_no_manda_archivos_ni_por_error(respx_mock):
    brains = BrainsCrmClient(CRM_URL, "secreto", "org")
    with pytest.raises(CrmConflict) as exc:
        await brains.send_file("cv_1", "ar_menu", "hola")
    assert exc.value.code == "canal_sin_archivos"
    assert not respx_mock.calls


def test_el_esquema_lista_solo_los_ids_del_perfil():
    [schema] = con_enviar_archivo([], [MENU, FACHADA], ["ar_fachada"])
    f = schema["function"]
    assert f["name"] == "enviar_archivo"
    assert f["parameters"]["properties"]["archivo_id"]["enum"] == ["ar_menu", "ar_fachada"]
    assert f["parameters"]["required"] == ["archivo_id"]
    assert "ar_menu: Menú de temporada (PDF) — Cuando pregunten qué platillos" in f["description"]
    assert "ar_fachada: Foto de la fachada (imagen)" in f["description"]
    assert "[ya enviado]" in f["description"]
    assert con_enviar_archivo([], []) == []


def test_la_seccion_del_prompt():
    assert _lineas_archivos([], []) == []
    [seccion] = _lineas_archivos([MENU, FACHADA], ["ar_menu"])
    assert "ARCHIVOS QUE PUEDES ENVIAR" in seccion
    assert "«Menú de temporada» (PDF, id ar_menu): Cuando pregunten" in seccion
    assert "«Foto de la fachada» (imagen, id ar_fachada)" in seccion
    assert seccion.count("YA SE LO ENVIASTE") == 1
    assert "Nunca inventes" in seccion
    assert "No mandes el mismo archivo dos veces" in seccion


async def test_sin_archivos_el_turno_es_el_de_siempre(respx_mock):
    ctx = make_ctx()
    _con_perfil(respx_mock, ctx)
    await _turno(ctx)
    llamada = ctx.llm.calls[0]
    assert "enviar_archivo" not in _nombres(llamada["tools"])
    assert "ARCHIVOS QUE PUEDES ENVIAR" not in llamada["messages"][0]["content"]


async def test_con_la_clave_apagada_no_se_ofrece(respx_mock):
    ctx = make_ctx()
    _con_perfil(respx_mock, ctx, [MENU], tools=["ficha", "agendar", "escalar"])
    await _turno(ctx)
    llamada = ctx.llm.calls[0]
    assert "enviar_archivo" not in _nombres(llamada["tools"])
    assert "ARCHIVOS QUE PUEDES ENVIAR" not in llamada["messages"][0]["content"]


# ------------------------------------------------------------ el envío


async def test_manda_el_archivo_con_su_pie_de_foto(respx_mock):
    ctx = make_ctx()
    rutas = _con_perfil(respx_mock, ctx, [MENU, FACHADA], tools=["ficha", "archivos", "escalar"])
    ctx.llm.replies = [
        _manda("ar_menu", texto="Aquí va el **menú** 👇"),
        LlmReply(content="¿Se te antoja algo en especial?"),
    ]
    await _turno(ctx, "qué platillos tienen?")

    primera = ctx.llm.calls[0]
    assert "enviar_archivo" in _nombres(primera["tools"])
    assert "ARCHIVOS QUE PUEDES ENVIAR" in primera["messages"][0]["content"]
    # El cuerpo exacto del contrato; el pie de foto ya en formato WhatsApp.
    assert _cuerpos(rutas["messages"]) == [
        {"conversationId": CRM_CONV_ID, "archivoId": "ar_menu", "text": "Aquí va el *menú* 👇"},
        {"conversationId": CRM_CONV_ID, "text": "¿Se te antoja algo en especial?"},
    ]
    assert _resultado(ctx)["ok"] is True
    conv = await _conv(ctx)
    assert conv.archivos_enviados == ["ar_menu"]
    historial = [m.content for m in await ctx.store.recent_messages(conv.id, 10)]
    assert historial[-2:] == ["Aquí va el *menú* 👇", "¿Se te antoja algo en especial?"]


async def test_sin_texto_la_llave_no_viaja(respx_mock):
    ctx = make_ctx()
    rutas = _con_perfil(respx_mock, ctx, [FACHADA])
    ctx.llm.replies = [_manda("ar_fachada"), LlmReply(content="Así se ve el local 😊")]
    await _turno(ctx, "cómo encuentro el local?")
    assert _de_archivo(rutas["messages"]) == [{"conversationId": CRM_CONV_ID, "archivoId": "ar_fachada"}]


async def test_un_id_inventado_no_llega_al_crm(respx_mock):
    ctx = make_ctx()
    rutas = _con_perfil(respx_mock, ctx, [MENU])
    ctx.llm.replies = [
        _manda("ar_catalogo_2027"),
        LlmReply(content="Te cuento por aquí lo que tenemos."),
    ]
    await _turno(ctx, "mándame el catálogo")
    assert _de_archivo(rutas["messages"]) == []
    r = _resultado(ctx)
    assert r["error"] == "archivo_desconocido"
    assert r["archivos"] == [{"id": "ar_menu", "nombre": "Menú de temporada"}]
    assert (await _conv(ctx)).archivos_enviados == []


async def test_por_su_nombre_exacto_se_resuelve_al_id(respx_mock):
    ctx = make_ctx()
    rutas = _con_perfil(respx_mock, ctx, [MENU])
    ctx.llm.replies = [_manda("menu de temporada"), LlmReply(content="Ahí lo tienes")]
    await _turno(ctx, "el menú?")
    assert _de_archivo(rutas["messages"]) == [{"conversationId": CRM_CONV_ID, "archivoId": "ar_menu"}]


@pytest.mark.parametrize(
    "status, codigo, desaparece",
    [
        (404, "archivo_no_encontrado", False),
        (409, "canal_sin_archivos", True),
        (409, "herramienta_apagada", True),
        (409, "window_closed", False),
    ],
)
async def test_un_no_del_crm_no_se_reintenta_y_el_modelo_sigue(respx_mock, status, codigo, desaparece):
    ctx = make_ctx()
    rutas = _con_perfil(respx_mock, ctx, [MENU])

    def responder(request):
        if "archivoId" in json.loads(request.content):
            return httpx.Response(status, json={"error": {"code": codigo, "message": "no"}})
        return httpx.Response(200, json={"messageId": "msg_1"})

    rutas["messages"].mock(side_effect=responder)
    ctx.llm.replies = [_manda("ar_menu"), LlmReply(content="Te paso los platillos por aquí: …")]
    await _turno(ctx, "el menú?")

    assert len(_de_archivo(rutas["messages"])) == 1  # sin reintento
    r = _resultado(ctx)
    assert r["ok"] is False and r["error"] == codigo
    assert "NO digas que se lo mandaste" in r["detalle"]
    # La ronda siguiente ya no la ofrece si el CRM dijo que aquí no se puede.
    assert ("enviar_archivo" not in _nombres(ctx.llm.calls[1]["tools"])) is desaparece
    assert (await _conv(ctx)).archivos_enviados == []
    assert not rutas["handoff"].called
    if codigo != "window_closed":
        assert {"conversationId": CRM_CONV_ID, "text": "Te paso los platillos por aquí: …"} in _cuerpos(
            rutas["messages"]
        )


async def test_no_manda_dos_veces_el_mismo_archivo(respx_mock):
    ctx = make_ctx()
    rutas = _con_perfil(respx_mock, ctx, [MENU])
    ctx.llm.replies = [_manda("ar_menu"), LlmReply(content="Ahí va el menú")]
    await _turno(ctx, "el menú?", wamid="wamid.a")
    assert len(_de_archivo(rutas["messages"])) == 1

    ctx.llm.calls.clear()
    ctx.llm.replies = [_manda("ar_menu"), LlmReply(content="Te lo mandé más arriba 👆")]
    await _turno(ctx, "y los precios?", wamid="wamid.b")
    assert len(_de_archivo(rutas["messages"])) == 1
    assert _resultado(ctx)["error"] == "ya_enviado"
    assert "YA SE LO ENVIASTE" in ctx.llm.calls[0]["messages"][0]["content"]
    assert "[ya enviado]" in ctx.llm.calls[0]["tools"][-1]["function"]["description"]


async def test_si_el_cliente_lo_pide_se_reenvia(respx_mock):
    ctx = make_ctx()
    rutas = _con_perfil(respx_mock, ctx, [MENU])
    conv = await _conv(ctx)
    await ctx.store.update_conversation(conv.id, archivos_enviados=["ar_menu"])
    ctx.llm.replies = [_manda("ar_menu", reenviar=True), LlmReply(content="Listo, otra vez 😊")]
    await _turno(ctx, "me lo vuelves a mandar? lo borré")
    assert len(_de_archivo(rutas["messages"])) == 1
    assert (await _conv(ctx)).archivos_enviados == ["ar_menu"]


async def test_ni_con_reenviar_dos_veces_en_el_mismo_turno(respx_mock):
    ctx = make_ctx()
    rutas = _con_perfil(respx_mock, ctx, [MENU])
    ctx.llm.replies = [
        _manda("ar_menu"),
        _manda("ar_menu", reenviar=True),
        LlmReply(content="Ahí lo tienes"),
    ]
    await _turno(ctx, "el menú?")
    assert len(_de_archivo(rutas["messages"])) == 1
    assert _resultado(ctx, 2)["error"] == "ya_enviado"


async def test_el_pie_de_foto_no_se_repite_como_respuesta(respx_mock):
    ctx = make_ctx()
    rutas = _con_perfil(respx_mock, ctx, [MENU])
    ctx.llm.replies = [_manda("ar_menu", texto="Este es el menú"), LlmReply(content="Este es el menú")]
    await _turno(ctx, "el menú?")
    assert _cuerpos(rutas["messages"]) == [
        {"conversationId": CRM_CONV_ID, "archivoId": "ar_menu", "text": "Este es el menú"}
    ]
    assert not rutas["handoff"].called


async def test_un_archivo_enviado_ya_es_respuesta(respx_mock):
    """Sin texto después del archivo no hay corrección ni acuse de traspaso."""
    ctx = make_ctx()
    rutas = _con_perfil(respx_mock, ctx, [MENU])
    ctx.llm.replies = [_manda("ar_menu", texto="Aquí está 👇"), LlmReply(content="")]
    await _turno(ctx, "el menú?")
    assert len(ctx.llm.calls) == 2  # no se pidió corregir
    assert len(_cuerpos(rutas["messages"])) == 1
    assert not rutas["handoff"].called


async def test_la_red_caida_va_a_la_cola_y_sale_despues(respx_mock, sin_esperas):
    ctx = make_ctx()
    rutas = _con_perfil(respx_mock, ctx, [MENU])
    caido = {"si": True}

    def responder(request):
        if "archivoId" in json.loads(request.content) and caido["si"]:
            raise httpx.ConnectError("sin red")
        return httpx.Response(200, json={"messageId": "msg_1"})

    rutas["messages"].mock(side_effect=responder)
    ctx.llm.replies = [_manda("ar_menu", texto="El menú 👇"), LlmReply(content="Te llega en un momento")]
    await _turno(ctx, "el menú?")

    assert len(_de_archivo(rutas["messages"])) == tools_mod.INTENTOS_ARCHIVO
    r = _resultado(ctx)
    assert r["ok"] is True and r["en_cola"] is True
    [pendiente] = ctx.store.pending_sends.values()
    assert (pendiente.archivo_id, pendiente.content) == ("ar_menu", "El menú 👇")
    conv = await _conv(ctx)
    assert conv.archivos_enviados == ["ar_menu"]  # no se manda otra vez desde el turno

    caido["si"] = False
    await SenderWorker(ctx).tick(now=utcnow())
    assert _de_archivo(rutas["messages"])[-1] == {
        "conversationId": CRM_CONV_ID,
        "archivoId": "ar_menu",
        "text": "El menú 👇",
    }
    assert pendiente.delivered_at is not None
    historial = [m.content for m in await ctx.store.recent_messages(conv.id, 10)]
    assert historial[-1] == "El menú 👇"


async def test_un_no_en_la_cola_abandona_sin_reintentar(respx_mock):
    ctx = make_ctx()
    rutas = mock_crm_basics(respx_mock)
    rutas["messages"].mock(
        return_value=httpx.Response(409, json={"error": {"code": "herramienta_apagada"}})
    )
    conv = await _conv(ctx)
    pid = await ctx.store.enqueue_pending_send(conv.id, CRM_CONV_ID, "", archivo_id="ar_menu")
    await SenderWorker(ctx).tick(now=utcnow())
    assert _cuerpos(rutas["messages"]) == [{"conversationId": CRM_CONV_ID, "archivoId": "ar_menu"}]
    assert ctx.store.pending_sends[pid].abandoned_at is not None


async def test_el_reset_olvida_lo_enviado():
    store = MemoryStore()
    conv = await store.get_or_create_conversation(IDENTITY)
    await store.update_conversation(conv.id, archivos_enviados=["ar_menu"])
    await store.reset_conversation(conv.id)
    assert conv.archivos_enviados == []


async def test_el_laboratorio_manda_por_el_crm_como_siempre(respx_mock):
    """`conversation.test` (033): el CRM guarda sin enviar; Nea no distingue."""
    ctx = make_ctx()
    rutas = _con_perfil(respx_mock, ctx, [MENU])
    ctx.llm.replies = [_manda("ar_menu"), LlmReply(content="Ahí va")]
    await _turno(ctx, "el menú?", prueba=True)
    assert _de_archivo(rutas["messages"]) == [{"conversationId": CRM_CONV_ID, "archivoId": "ar_menu"}]
