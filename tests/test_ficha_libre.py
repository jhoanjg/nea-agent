"""update_ficha con claves libres.

La ficha del CRM (`PUT /api/bot/ficha`) acepta cualquier clave: cada negocio
califica distinto. El schema viejo solo listaba claves de un negocio B2B, y en
producción (gpt-4.1 por el CRM, una tienda de celulares cuyas instrucciones
pedían nombre, municipio, forma_pago...) el modelo nunca llamó la herramienta
y la ficha quedó vacía. Las claves del negocio van en `campos`, se aplanan y
se limpian antes de llegar al CRM.
"""
from __future__ import annotations

import json
import math
from typing import Any

import httpx
import pytest

from app.llm import LlmReply, ToolCall
from app.main import create_app
from app.profile import BusinessProfile
from app.prompt import build_system_prompt
from app.stall import FICHA_CIERRE
from app.state import Conversation
from app.tools import (
    AGENDA_V2_SCHEMAS,
    MAX_CAMPOS_FICHA,
    MAX_VALOR_FICHA,
    MOVE_STAGE_SCHEMA,
    TOOL_SCHEMAS,
    ToolRuntime,
    clave_ficha,
    limpiar_ficha,
)
from tests.conftest import (
    CRM_CONV_ID,
    CRM_URL,
    IDENTITY,
    crm_context,
    despachar,
    make_ctx,
    mock_crm_basics,
)

CAMPOS_DEL_NEGOCIO = {
    "nombre": "Laura Gómez",
    "municipio": "Bello",
    "celular_interes": "iPhone 13 128 GB",
    "forma_pago": "crédito",
    "documento": "1037654321",
    "ocupacion": "enfermera",
    "reportado": False,
    "referido": "su prima",
}


def _update_ficha() -> dict[str, Any]:
    return next(t for t in TOOL_SCHEMAS if t["function"]["name"] == "update_ficha")["function"]


# --- schema -----------------------------------------------------------------


def test_el_schema_ofrece_campos_libres_y_conserva_las_viejas():
    fn = _update_ficha()
    params = fn["parameters"]
    campos = params["properties"]["campos"]
    assert campos["type"] == "object"
    assert campos["additionalProperties"] == {"type": "string"}
    assert params["additionalProperties"] == {"type": "string"}
    # Compatibilidad: las propiedades de siempre siguen ahí.
    for vieja in ("rubro", "rol", "tamano_aprox", "geo", "calificado", "resultado", "notas"):
        assert vieja in params["properties"], vieja
    assert "required" not in params
    for pista in ("snake_case", "instrucciones del negocio", "campos", "MISMO TURNO"):
        assert pista in fn["description"], pista


def _tipos(nodo: Any) -> list[Any]:
    if isinstance(nodo, dict):
        propios = [nodo["type"]] if "type" in nodo else []
        return propios + [t for v in nodo.values() for t in _tipos(v)]
    if isinstance(nodo, list):
        return [t for v in nodo for t in _tipos(v)]
    return []


def test_ningun_schema_usa_type_en_lista():
    """El modelo puede ser de cualquier proveedor (OpenRouter): un `type` en
    lista es lo que un schema estilo Gemini rechaza, y sería un 400 en todos
    los turnos."""
    todos = TOOL_SCHEMAS + AGENDA_V2_SCHEMAS + [MOVE_STAGE_SCHEMA]
    assert all(isinstance(t, str) for t in _tipos(todos))


# --- aplanado y limpieza ----------------------------------------------------


def test_campos_se_aplana_tal_cual():
    ficha, descartadas = limpiar_ficha({"campos": dict(CAMPOS_DEL_NEGOCIO)})
    assert ficha == CAMPOS_DEL_NEGOCIO
    assert descartadas == []


def test_campos_junto_a_propiedades_sueltas_y_extra():
    ficha, _ = limpiar_ficha(
        {"notas": "pregunta por cuotas", "municipio": "Envigado", "campos": {"forma_pago": "contado"}}
    )
    assert ficha == {"notas": "pregunta por cuotas", "municipio": "Envigado", "forma_pago": "contado"}


@pytest.mark.parametrize(
    "campos",
    [
        '{"municipio": "Itagüí", "forma_pago": "crédito"}',
        [{"clave": "municipio", "valor": "Itagüí"}, {"clave": "forma_pago", "valor": "crédito"}],
        [{"key": "municipio", "value": "Itagüí"}, {"key": "forma_pago", "value": "crédito"}],
    ],
)
def test_campos_en_las_formas_en_que_derivan_los_modelos(campos):
    ficha, descartadas = limpiar_ficha({"campos": campos})
    assert ficha == {"municipio": "Itagüí", "forma_pago": "crédito"}
    assert descartadas == []


def test_un_objeto_anidado_tambien_se_aplana():
    ficha, _ = limpiar_ficha({"ficha": {"nombre": "Ana"}})
    assert ficha == {"nombre": "Ana"}


def test_campos_ilegible_se_descarta():
    ficha, descartadas = limpiar_ficha({"campos": "municipio=Bello", "nombre": "Ana"})
    assert ficha == {"nombre": "Ana"}
    assert descartadas == ["campos"]


@pytest.mark.parametrize(
    ("cruda", "limpia"),
    [
        ("forma_pago", "forma_pago"),
        ("FormaPago", "forma_pago"),
        ("celularInteres", "celular_interes"),
        ("Forma de pago", "forma_de_pago"),
        ("  municipio ", "municipio"),
        ("tamaño", "tamano"),
        ("ocupación", "ocupacion"),
        ("forma-pago", "forma_pago"),
        ("", None),
        ("123", None),
        ("2do_celular", None),
        ("!!!", None),
        ("x" * 41, None),
        (7, None),
    ],
)
def test_claves_a_snake_case_corto(cruda, limpia):
    assert clave_ficha(cruda) == limpia


def test_valores_escalares_y_acotados():
    ficha, descartadas = limpiar_ficha(
        {
            "campos": {
                "reportado": False,
                "edad": 31,
                "cuota": 120.5,
                "colores": ["negro", "azul"],
                "notas": "  x" + "y" * 600,
                "raro": {"a": 1},
                "infinito": math.inf,
                "vacio": "   ",
                "nulo": None,
            }
        }
    )
    assert ficha["reportado"] is False
    assert ficha["edad"] == 31 and ficha["cuota"] == 120.5
    assert ficha["colores"] == "negro, azul"
    assert len(ficha["notas"]) == MAX_VALOR_FICHA and ficha["notas"].startswith("xy")
    assert set(ficha) == {"reportado", "edad", "cuota", "colores", "notas"}
    # "" y None no cuentan como descarte: es lo que el modelo no llenó.
    assert sorted(descartadas) == ["infinito", "raro"]


def test_el_modelo_no_escribe_el_candado_de_cierre():
    ficha, descartadas = limpiar_ficha({"campos": {FICHA_CIERRE: "2026-11-30", "nombre": "Ana"}})
    assert ficha == {"nombre": "Ana"}
    assert descartadas == [FICHA_CIERRE]


def test_tope_de_campos_por_llamada():
    muchos = {f"campo_{i}": str(i) for i in range(MAX_CAMPOS_FICHA + 5)}
    ficha, descartadas = limpiar_ficha({"campos": muchos})
    assert len(ficha) == MAX_CAMPOS_FICHA
    assert len(descartadas) == 5


# --- hasta el CRM -----------------------------------------------------------


@pytest.fixture
async def runtime_y_ctx():
    ctx = make_ctx()
    conv = await ctx.store.get_or_create_conversation(IDENTITY)
    yield ToolRuntime(ctx, conv, CRM_CONV_ID), ctx
    await ctx.crm.aclose()


async def test_las_claves_libres_llegan_al_crm_tal_cual(runtime_y_ctx, respx_mock):
    runtime, _ = runtime_y_ctx
    ruta = respx_mock.put(f"{CRM_URL}/api/bot/ficha").mock(
        return_value=httpx.Response(200, json={"ficha": {}, "stageMoved": False})
    )
    result = await runtime.execute("update_ficha", {"campos": dict(CAMPOS_DEL_NEGOCIO)})
    assert result["ok"] is True
    assert result["guardado"] == sorted(CAMPOS_DEL_NEGOCIO)
    assert "descartadas" not in result
    body = json.loads(ruta.calls[0].request.content)
    assert body == {"conversationId": CRM_CONV_ID, "ficha": CAMPOS_DEL_NEGOCIO}


async def test_claves_extra_en_el_primer_nivel_tambien_llegan(runtime_y_ctx, respx_mock):
    runtime, _ = runtime_y_ctx
    ruta = respx_mock.put(f"{CRM_URL}/api/bot/ficha").mock(return_value=httpx.Response(200, json={}))
    await runtime.execute("update_ficha", {"municipio": "Bello", "celular_interes": "Moto G84"})
    assert json.loads(ruta.calls[0].request.content)["ficha"] == {
        "municipio": "Bello",
        "celular_interes": "Moto G84",
    }


async def test_nada_valido_no_llama_al_crm_y_le_dice_al_modelo(runtime_y_ctx, respx_mock):
    runtime, _ = runtime_y_ctx
    ruta = respx_mock.put(f"{CRM_URL}/api/bot/ficha").mock(return_value=httpx.Response(200, json={}))
    result = await runtime.execute("update_ficha", {"campos": {"???": "x", "datos": {"a": {"b": 1}}}})
    assert result["ok"] is False and result["error"] == "sin_campos_validos"
    assert result["descartadas"]
    assert not ruta.called


async def test_sin_nada_que_guardar_no_es_error(runtime_y_ctx, respx_mock):
    runtime, _ = runtime_y_ctx
    ruta = respx_mock.put(f"{CRM_URL}/api/bot/ficha").mock(return_value=httpx.Response(200, json={}))
    result = await runtime.execute("update_ficha", {"rubro": "", "notas": None})
    assert result == {"ok": True, "nota": "sin campos nuevos"}
    assert not ruta.called


async def test_un_turno_que_guarda_campos_del_negocio(respx_mock):
    """La cadena del turno: el modelo ve `campos` en la herramienta, la llama
    con las claves del negocio y el CRM recibe esas claves."""
    ctx = make_ctx()
    rutas = mock_crm_basics(respx_mock)
    ctx.llm.replies = [
        LlmReply(
            content=None,
            tool_calls=[
                ToolCall(
                    id="f",
                    name="update_ficha",
                    arguments={"campos": {"municipio": "Bello", "celular_interes": "iPhone 13"}},
                )
            ],
        ),
        LlmReply(content="¡Buena elección! ¿Lo pagarías de contado o a crédito?"),
    ]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test"
    ) as client:
        await despachar(client, ctx, esperar=True, text="soy de Bello y quiero el iPhone 13")

    herramientas = {t["function"]["name"]: t["function"] for t in ctx.llm.calls[0]["tools"]}
    assert "campos" in herramientas["update_ficha"]["parameters"]["properties"]
    cuerpos = [json.loads(c.request.content) for c in rutas["ficha"].calls]
    assert {"conversationId": CRM_CONV_ID, "ficha": {"municipio": "Bello", "celular_interes": "iPhone 13"}} in cuerpos
    assert rutas["messages"].called
    await ctx.crm.aclose()


# --- prompt -----------------------------------------------------------------


def test_el_prompt_pide_la_ficha_en_el_mismo_turno_con_las_claves_del_negocio():
    prompt = build_system_prompt(
        profile=BusinessProfile(agent_name="Sofi"),
        context=crm_context(),
        conv=Conversation(id=1, wa_identity="5215550000000"),
    )
    linea = next(l for l in prompt.splitlines() if l.startswith("- update_ficha:"))
    for pista in ("MISMO TURNO", "campos", "instrucciones del negocio", "snake_case"):
        assert pista in linea, pista
    # Sin claves de un negocio en el chasis.
    for ajena in ("celular", "municipio", "rubro"):
        assert ajena not in linea, ajena
