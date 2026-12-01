"""Herramientas del LLM: update_ficha, move_stage, propose_slots, book_session, route_out, handoff.

Solo se reserva lo que se ofreció, y **quien manda sobre eso es el CRM**:
Vocero guarda la oferta contra la conversación y rechaza cualquier otro
instante. La tabla `offered_slots` de Nea es un ESPEJO de esa oferta, no una
segunda fuente de verdad: sirve para etiquetar con el día en palabras y para
frenar una alucinación antes de gastar un viaje de red. Si el CRM dice que un
horario no se ofreció, el espejo está viejo y se resincroniza con lo que él
mande.

Un fallo del CRM dentro de una tool regresa `{"ok": false, ...}` al LLM —
nunca tumba el turno.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from datetime import date, datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from app.crm import (
    AgendaUnavailable,
    CrmConflict,
    CrmError,
    SlotNotOffered,
    SlotTaken,
)
from app.dias import nombra_un_dia
from app.profile import BusinessProfile
from app.stall import FICHA_CIERRE
from app.state import AppContext, Conversation, OfferedSlot

logger = logging.getLogger("nea.tools")

# Cuántos huecos quedan RESERVABLES tras un propose_slots. El agente muestra 3
# a la vez (regla del prompt), pero guardar solo 3 lo dejaba sin nada que
# ofrecer cuando el lead pedía otro día: el catálogo reservable es más ancho
# que el menú que se enseña.
MAX_OFFERED = 12
# Con `fecha`, el CRM ofrece TODAS las horas de ese día (hasta 24). El espejo
# tiene que guardarlas todas: si guardara 12, Nea rechazaría por su cuenta la
# hora 13 que el CRM sí ofreció.
MAX_OFFERED_DIA = 24
# Reparto pedido al CRM: hasta 3 huecos por día, en 5 días distintos.
OFFER_PER_DAY = 3
OFFER_DAYS = 5

# La ficha del CRM acepta claves libres (vocero-crm `server/bot/ficha.ts`):
# cada negocio califica distinto. El schema viejo solo listaba claves de un
# negocio B2B (rubro, rol, tamano_aprox...), y con instrucciones que pedían
# `municipio` o `forma_pago` gpt-4.1 nunca llamó update_ficha: no veía dónde
# poner esos datos. `campos` es el lugar explícito para las claves libres
# (los modelos OpenAI casi nunca mandan claves que el schema no declara,
# aunque `additionalProperties` las permita); las fijas quedan por
# compatibilidad. Todo se aplana y se limpia en `limpiar_ficha`.
# El valor se anuncia como `string` y no como `["string", "number",
# "boolean"]`: el modelo puede ser de cualquier proveedor (OpenRouter), y
# un `type` en lista es justo lo que un schema estilo Gemini rechaza — un 400
# en TODOS los turnos. Números y booleanos se aceptan igual al limpiar.
FICHA_VALOR = {"type": "string"}
# Las cotas del CRM son 40 claves, 60 caracteres por clave y 500 por valor;
# aquí un poco más cortas, que una clave de la ficha es un nombre de campo.
MAX_CLAVE_FICHA = 40
MAX_VALOR_FICHA = 500
MAX_CAMPOS_FICHA = 25

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "update_ficha",
            "description": (
                "Guarda o actualiza la ficha del lead en el CRM (merge: solo los "
                "campos que mandes). Llámala EN EL MISMO TURNO en que el lead te "
                "da un dato nuevo, junto con tu respuesta. Los datos van en "
                "`campos`, con claves libres en snake_case: usa EXACTAMENTE las "
                "claves que piden las instrucciones del negocio (p. ej. si piden "
                "guardar «forma de pago», la clave es forma_pago); si no dicen "
                "ninguna, inventa una corta y clara. Valores: texto breve, número "
                "o true/false. Las demás propiedades son opcionales y solo si "
                "aplican al negocio."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": FICHA_VALOR,
                "properties": {
                    "campos": {
                        "type": "object",
                        "description": (
                            "Los datos del lead: {clave_snake_case: valor}. "
                            "Ejemplo: {\"nombre\": \"Ana\", \"ciudad\": \"Cali\"}"
                        ),
                        "additionalProperties": FICHA_VALOR,
                    },
                    "rubro": {"type": "string"},
                    "rol": {
                        "type": "string",
                        "description": "dueno | hijo_del_dueno | empleado | otro",
                    },
                    "tamano_aprox": {"type": "string"},
                    "sistemas": {"type": "string"},
                    "dolor_principal": {"type": "string"},
                    "geo": {"type": "string"},
                    "calificado": {"type": "boolean"},
                    "resultado": {
                        "type": "string",
                        "description": "agendo | dio_diy | handoff | sin_respuesta",
                    },
                    "notas": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_slots",
            "description": (
                "Consulta la disponibilidad real de la agenda del negocio. Sin "
                "fecha te regresa un REPARTO: unas horas de cada uno de los "
                "próximos días, con su día en palabras (hoy/mañana/nombre del "
                "día). Con fecha te regresa TODAS las horas libres de ese día, "
                "o por qué no hay (cerrado, lleno, aún sin agenda). Si el lead "
                "pide un día u hora que no viene en el reparto, consúltalo con "
                "fecha antes de contestar. SOLO los horarios de la última "
                "consulta con resultados serán reservables."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "profesional": {
                        "type": "string",
                        "description": (
                            "Opcional, solo si el negocio tiene PROFESIONALES "
                            "en el contexto: el nombre de con quién quiere el "
                            "lead. Sin él te doy los horarios de todos, cada "
                            "uno dice con quién es."
                        ),
                    },
                    "fecha": {
                        "type": "string",
                        "description": (
                            "Opcional, y SOLO si el lead nombró un día (\"el "
                            "jueves\", \"mañana\", \"el 20\"). En AAAA-MM-DD, "
                            "calculado con la fecha de hoy del contexto (\"el "
                            "jueves de la próxima semana\" → su fecha). Si solo "
                            "pregunta cuándo se puede, va SIN fecha: el reparto "
                            "ya empieza hoy."
                        ),
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_session",
            "description": (
                "Reserva la cita en uno de los horarios previamente ofrecidos. "
                "start_utc debe ser EXACTAMENTE el start_utc de un slot ofrecido "
                "en esta conversación. Llámala SOLO después de haber nombrado el "
                "día completo y de que el lead lo aceptara sin ambigüedad."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_utc": {
                        "type": "string",
                        "description": "ISO 8601 UTC del slot elegido, tal cual se ofreció",
                    },
                    "dia_confirmado": {
                        "type": "string",
                        "description": (
                            "Lo que el lead escribió para aceptar ESE día concreto. "
                            "Si no puedes citarlo, todavía no confirmó: pregunta "
                            "en vez de reservar."
                        ),
                    },
                },
                "required": ["start_utc", "dia_confirmado"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reschedule_session",
            "description": (
                "Mueve la cita YA agendada del lead a otro horario ofrecido. "
                "Mismo protocolo que book_session: primero propose_slots, luego "
                "confirmas el día completo, y hasta entonces mueves."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_utc": {
                        "type": "string",
                        "description": "ISO 8601 UTC del nuevo slot, tal cual se ofreció",
                    },
                    "dia_confirmado": {
                        "type": "string",
                        "description": "Lo que el lead escribió para aceptar ESE día",
                    },
                },
                "required": ["start_utc", "dia_confirmado"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "route_out",
            "description": (
                "Marca al lead como no calificado (hoy). Después despídete con "
                "honestidad, compartiendo los recursos alternativos del negocio "
                "si existen, puerta abierta."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "handoff",
            "description": (
                "Pasa la conversación a un humano del negocio y pausa la IA. Tu "
                "mensaje de despedida se envía ANTES de la pausa — salvo en el "
                "handoff por hostilidad, donde cierras sobrio sin anunciarlo."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Motivo breve (p.ej. 'pidió humano', 'duda fuera del conocimiento')",
                    }
                },
            },
        },
    },
]


# 038 — Mover al lead de etapa. No va en TOOL_SCHEMAS: solo existe cuando el
# contexto del turno trae `lead.nextStages` con algo (un CRM sin
# `POST /api/bot/stage`, como cloud o un raíz anterior, no manda la llave), y
# así el modelo no puede pedir una etapa que el CRM no le dio.
MOVE_STAGE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "move_stage",
        "description": (
            "Avanza al lead en el pipeline del negocio. Llámala en el MISMO "
            "turno en que contestas (junto con tus otras herramientas) en "
            "cuanto el lead dijo qué necesita o para qué lo quiere, o pidió "
            "avanzar: precio, contratar, empezar, agendar o una cita. No la "
            "llames por un saludo, un «ok» ni una duda suelta sin intención. "
            "Solo a una de las etapas que el contexto dice que puedes usar: la "
            "que por su nombre mejor describa dónde va el lead. Es interno: no "
            "se lo anuncies al lead."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "etapa": {
                    "type": "string",
                    "description": "Nombre de la etapa, tal cual aparece en el contexto",
                }
            },
            "required": ["etapa"],
        },
    },
}


def profesionales_del_contexto(context: dict[str, Any] | None) -> list[dict[str, str]]:
    """vocero-cloud 233: los profesionales de `booking.agendas`; vacía con una sola agenda."""
    booking = (context or {}).get("booking")
    crudas = booking.get("agendas") if isinstance(booking, dict) else None
    if not isinstance(crudas, list):
        return []
    out: list[dict[str, str]] = []
    for a in crudas:
        if not isinstance(a, dict):
            continue
        id_, name = a.get("id"), a.get("name")
        if isinstance(id_, str) and id_ and isinstance(name, str) and name.strip():
            desc = a.get("description")
            out.append({"id": id_, "name": name.strip(), "description": desc.strip() if isinstance(desc, str) else ""})
    return out


# vocerocrm-cloud 243 — Fuentes de consulta: el catálogo o la lista de precios
# del negocio, que no cabe en el conocimiento. El CRM las manda en
# `sources` del contexto (solo las encendidas); sin ellas la herramienta no
# existe y el turno es el de siempre.
MAX_CONSULTAS_FUENTE = 3


def fuentes_del_contexto(context: dict[str, Any] | None) -> list[dict[str, str]]:
    """`sources` del contexto: `[{id, name, whenToUse, ifNotFound}]`."""
    crudas = (context or {}).get("sources")
    if not isinstance(crudas, list):
        return []
    out: list[dict[str, str]] = []
    for f in crudas:
        if not isinstance(f, dict):
            continue
        id_, name = f.get("id"), f.get("name")
        if not (isinstance(id_, str) and id_ and isinstance(name, str) and name.strip()):
            continue
        cuando = f.get("whenToUse")
        si_no = f.get("ifNotFound")
        out.append(
            {
                "id": id_,
                "name": name.strip(),
                "whenToUse": cuando.strip() if isinstance(cuando, str) else "",
                "ifNotFound": si_no if si_no in ("say", "handoff") else "say",
            }
        )
    return out


def schema_consultar_fuente(fuentes: list[dict[str, str]]) -> dict[str, Any]:
    lista = "\n".join(
        f"- {f['id']}: {f['name']}" + (f" — {f['whenToUse']}" if f["whenToUse"] else "")
        for f in fuentes
    )
    return {
        "type": "function",
        "function": {
            "name": "consultar_fuente",
            "description": (
                "Busca en una fuente de consulta del negocio (su catálogo, lista "
                "de precios o existencias) y devuelve lo que encontró. Úsala ANTES "
                "de contestar si el cliente pregunta si tienen algo, su precio o "
                "sus datos y la fuente lo cubre: lo que no está en la fuente no lo "
                "afirmes. Fuentes:\n" + lista
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "fuente": {
                        "type": "string",
                        "enum": [f["id"] for f in fuentes],
                        "description": "El id de la fuente",
                    },
                    "consulta": {
                        "type": "string",
                        "description": (
                            "SOLO el nombre, modelo o código de lo que pide, como "
                            "aparecería en la fuente: sin «tienen», «precio de» ni "
                            "saludos. Si la fuente está en otro idioma (p. ej. "
                            "nombres de juegos en inglés), tradúcelo: «pokemon "
                            "amarillo» → «pokemon yellow». Respeta los números: "
                            "«metal slug 6»."
                        ),
                    },
                },
                "required": ["fuente", "consulta"],
            },
        },
    }


def con_consultar_fuente(
    schemas: list[dict[str, Any]], fuentes: list[dict[str, str]]
) -> list[dict[str, Any]]:
    """El catálogo del turno más `consultar_fuente` si el negocio tiene fuentes."""
    return schemas + [schema_consultar_fuente(fuentes)] if fuentes else schemas


# Archivos del negocio (imágenes y PDF que el dueño subió al CRM). El perfil
# los manda en `archivos`; sin ellos, con la clave `archivos` apagada o contra
# un CRM que no sabe mandarlos (cloud), la herramienta no existe.
MAX_ARCHIVOS_POR_TURNO = 3
MAX_PIE_DE_FOTO = 1000  # WhatsApp corta el pie de foto en 1024
INTENTOS_ARCHIVO = 3  # backoff 1 s, 2 s; después, la cola de pending_send
NOMBRE_TIPO = {"imagen": "imagen", "documento": "PDF"}


def archivos_disponibles(profile: Any, crm: Any) -> list[dict[str, str]]:
    """Los archivos que se le ofrecen al modelo en ESTE turno (o ninguno)."""
    archivos = list(getattr(profile, "archivos", None) or [])
    permite = getattr(profile, "permite", None)
    if not archivos or (callable(permite) and not permite("archivos")):
        return []
    # `is True`: un doble de pruebas que contesta cualquier atributo no cuenta.
    if getattr(crm, "supports_archivos", False) is not True:
        return []
    return archivos


def schema_enviar_archivo(
    archivos: list[dict[str, str]], enviados: list[str] | None = None
) -> dict[str, Any]:
    ya = set(enviados or [])
    lista = "\n".join(
        f"- {a['id']}: {a['nombre']} ({NOMBRE_TIPO.get(a['tipo'], a['tipo'])})"
        + (f" — {a['descripcion']}" if a["descripcion"] else "")
        + (" [ya enviado]" if a["id"] in ya else "")
        for a in archivos
    )
    return {
        "type": "function",
        "function": {
            "name": "enviar_archivo",
            "description": (
                "Le manda al cliente, por este chat, uno de los archivos que el "
                "negocio subió (imagen o PDF). Úsala solo cuando la descripción "
                "del archivo lo indique o el cliente lo pida. No existe otro "
                "archivo que los de esta lista. Archivos:\n" + lista
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "archivo_id": {
                        "type": "string",
                        "enum": [a["id"] for a in archivos],
                        "description": "El id del archivo, tal cual aparece en la lista",
                    },
                    "texto": {
                        "type": "string",
                        "description": (
                            "Opcional: una línea breve que acompaña al archivo (pie "
                            "de foto). No repitas después este mismo texto."
                        ),
                    },
                    "reenviar": {
                        "type": "boolean",
                        "description": (
                            "true SOLO si el cliente pidió que le vuelvas a mandar "
                            "un archivo que ya se le envió"
                        ),
                    },
                },
                "required": ["archivo_id"],
            },
        },
    }


def con_enviar_archivo(
    schemas: list[dict[str, Any]],
    archivos: list[dict[str, str]],
    enviados: list[str] | None = None,
) -> list[dict[str, Any]]:
    """El catálogo del turno más `enviar_archivo` si hay archivos que mandar."""
    return schemas + [schema_enviar_archivo(archivos, enviados)] if archivos else schemas


def _sin_acentos(texto: str) -> str:
    import unicodedata

    return "".join(
        c for c in unicodedata.normalize("NFD", texto.casefold()) if unicodedata.category(c) != "Mn"
    )


# 087 F2 — Organizar: etiquetar y pasar a un equipo. Solo con la clave
# `organizar` encendida, un CRM que tenga las rutas (`supports_organizar`) y
# etiquetas o equipos en el perfil. Los nombres van como `enum`: el modelo no
# puede pedir uno que el negocio no tiene (el CRM nunca crea ninguno).
def organizar_disponible(
    profile: Any, crm: Any
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """(etiquetas, equipos) que se le ofrecen al modelo en ESTE turno."""
    permite = getattr(profile, "permite", None)
    if callable(permite) and not permite("organizar"):
        return [], []
    # `is True`: un doble de pruebas que contesta cualquier atributo no cuenta.
    if getattr(crm, "supports_organizar", False) is not True:
        return [], []
    return list(getattr(profile, "labels", None) or []), list(
        getattr(profile, "teams", None) or []
    )


def _lista_nombrada(items: list[dict[str, str]]) -> str:
    return "\n".join(
        f"- {x['name']}" + (f" — {x['description']}" if x["description"] else "")
        for x in items
    )


def schema_etiquetar(etiquetas: list[dict[str, str]]) -> dict[str, Any]:
    nombres = {"type": "string", "enum": [e["name"] for e in etiquetas]}
    return {
        "type": "function",
        "function": {
            "name": "etiquetar_conversacion",
            "description": (
                "Pone o quita etiquetas del negocio a esta conversación. Solo las "
                "de la lista; nunca inventes una. Es interno: no se lo anuncies "
                "al cliente. Etiquetas:\n" + _lista_nombrada(etiquetas)
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "add": {
                        "type": "array",
                        "items": nombres,
                        "description": "Nombres de etiquetas a poner",
                    },
                    "remove": {
                        "type": "array",
                        "items": dict(nombres),
                        "description": "Nombres de etiquetas a quitar",
                    },
                },
                "additionalProperties": False,
            },
        },
    }


def schema_asignar_equipo(equipos: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "asignar_equipo",
            "description": (
                "Pasa esta conversación al equipo del negocio que corresponde. Si "
                "vas a pasarla a una persona, hazlo ANTES de escalar (handoff). Es "
                "interno: no se lo anuncies al cliente. Equipos:\n"
                + _lista_nombrada(equipos)
            ),
            "parameters": {
                "type": "object",
                "required": ["team"],
                "properties": {
                    "team": {
                        "type": "string",
                        "enum": [e["name"] for e in equipos],
                        "description": "Nombre del equipo, tal como viene en la lista",
                    }
                },
                "additionalProperties": False,
            },
        },
    }


def con_organizar(
    schemas: list[dict[str, Any]],
    etiquetas: list[dict[str, str]],
    equipos: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """El catálogo del turno más las herramientas de organizar que apliquen."""
    extra = ([schema_etiquetar(etiquetas)] if etiquetas else []) + (
        [schema_asignar_equipo(equipos)] if equipos else []
    )
    return schemas + extra


# Contrato «cliente perdido con motivo» — `lead.lostStages` del contexto
# (etapas kind "lost") y el motivo como etiqueta del negocio. Con la clave
# `etapa`, como move_stage. Un CRM viejo no manda `lostStages` (o el perfil no
# trae etiquetas): la herramienta no existe.
def etapas_perdidas(context: dict[str, Any] | None) -> list[dict[str, str]]:
    """`lead.lostStages` del contexto: `[{id, name}]`; vacía si no vienen."""
    lead = (context or {}).get("lead") or {}
    crudas = lead.get("lostStages") if isinstance(lead, dict) else None
    if not isinstance(crudas, list):
        return []
    out: list[dict[str, str]] = []
    for e in crudas:
        if not isinstance(e, dict):
            continue
        id_, name = e.get("id"), e.get("name")
        if isinstance(id_, str) and id_.strip() and isinstance(name, str) and name.strip():
            out.append({"id": id_.strip(), "name": name.strip()})
    return out


def perdido_disponible(
    context: dict[str, Any] | None, profile: Any
) -> tuple[dict[str, str] | None, list[dict[str, str]]]:
    """(la etapa perdida —la primera—, los motivos) o (None, []) si no aplica."""
    perdidas = etapas_perdidas(context)
    motivos = list(getattr(profile, "labels", None) or [])
    permite = getattr(profile, "permite", None)
    if not perdidas or not motivos or (callable(permite) and not permite("etapa")):
        return None, []
    return perdidas[0], motivos


def schema_marcar_perdido(motivos: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "marcar_perdido",
            "description": (
                "Marca al cliente como perdido en el pipeline del negocio, con el "
                "motivo. Úsala SOLO cuando el cliente dijo claramente que ya no "
                "quiere, que ya compró o que no puede. NUNCA por un silencio, por "
                "dudar, por «lo pienso» ni por pedir tiempo. Es interna: no la "
                "anuncies, y sigue respondiendo con amabilidad. Motivos:\n"
                + _lista_nombrada(motivos)
            ),
            "parameters": {
                "type": "object",
                "required": ["motivo"],
                "properties": {
                    "motivo": {
                        "type": "string",
                        "enum": [m["name"] for m in motivos],
                        "description": "La etiqueta que mejor explica por qué, tal cual en la lista",
                    }
                },
                "additionalProperties": False,
            },
        },
    }


def con_marcar_perdido(
    schemas: list[dict[str, Any]], motivos: list[dict[str, str]]
) -> list[dict[str, Any]]:
    return schemas + [schema_marcar_perdido(motivos)] if motivos else schemas


def _nombre_de(valor: Any, items: list[dict[str, str]]) -> str | None:
    """El nombre canónico de la lista (sin distinguir mayúsculas ni acentos)."""
    if not isinstance(valor, str) or not valor.strip():
        return None
    buscado = _sin_acentos(valor.strip())
    for x in items:
        if _sin_acentos(x["name"]) == buscado:
            return x["name"]
    return None


def resolver_profesional(valor: Any, profesionales: list[dict[str, str]]) -> dict[str, str] | None:
    """El profesional que pidió el modelo, por id o por nombre («Dra. Pérez», «perez»)."""
    if not isinstance(valor, str) or not valor.strip():
        return None
    v = valor.strip()
    for p in profesionales:
        if p["id"] == v:
            return p
    buscado = _sin_acentos(v).replace(".", "").strip()
    exactos = [p for p in profesionales if _sin_acentos(p["name"]).replace(".", "").strip() == buscado]
    if len(exactos) == 1:
        return exactos[0]
    parciales = [p for p in profesionales if buscado and buscado in _sin_acentos(p["name"]).replace(".", "")]
    return parciales[0] if len(parciales) == 1 else None


def etapas_siguientes(context: dict[str, Any] | None) -> list[str]:
    """Los nombres de `lead.nextStages` del contexto (038); vacía si no vienen."""
    lead = (context or {}).get("lead") or {}
    crudas = lead.get("nextStages")
    if not isinstance(crudas, list):
        return []
    return [
        e["name"].strip()
        for e in crudas
        if isinstance(e, dict) and isinstance(e.get("name"), str) and e["name"].strip()
    ]


_CLAVE_FICHA = re.compile(r"^[a-z][a-z0-9_]*$")


def clave_ficha(cruda: Any) -> str | None:
    """La clave en snake_case corto («FormaPago», «forma de pago» →
    forma_pago / forma_de_pago), o None si no hay con qué hacer una."""
    if not isinstance(cruda, str):
        return None
    k = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", cruda.strip())
    k = re.sub(r"[^a-z0-9]+", "_", _sin_acentos(k)).strip("_")
    if not k or len(k) > MAX_CLAVE_FICHA or not _CLAVE_FICHA.match(k):
        return None
    return k


def valor_ficha(valor: Any) -> str | int | float | bool | None:
    """Un escalar acotado, o None si el valor no se guarda."""
    if isinstance(valor, bool):
        return valor
    if isinstance(valor, (int, float)):
        return valor if math.isfinite(valor) else None
    if isinstance(valor, list) and all(
        isinstance(x, (str, int, float, bool)) for x in valor
    ):
        valor = ", ".join(str(x).strip() for x in valor if str(x).strip())
    if isinstance(valor, str):
        return valor.strip()[:MAX_VALOR_FICHA] or None
    return None


def _campos_sueltos(campos: Any) -> dict[str, Any] | None:
    """`campos` como dict: tal cual, en JSON de texto o como lista de
    `{clave, valor}` (la forma en que algunos modelos llenan un mapa)."""
    if isinstance(campos, str):
        try:
            campos = json.loads(campos)
        except ValueError:
            return None
    if isinstance(campos, dict):
        return campos
    if isinstance(campos, list):
        out: dict[str, Any] = {}
        for item in campos:
            if not isinstance(item, dict):
                return None
            clave = item.get("clave", item.get("key"))
            if not isinstance(clave, str):
                return None
            out[clave] = item.get("valor", item.get("value"))
        return out
    return None


def limpiar_ficha(args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Los argumentos de update_ficha → (parche para el CRM, claves descartadas).

    Aplana `campos` (y cualquier objeto de primer nivel, p. ej. un `ficha`
    anidado) sobre las propiedades sueltas. Claves a snake_case corto,
    valores escalares acotados, a lo más MAX_CAMPOS_FICHA. Un `None` o un
    "" no cuentan como descarte: es la propiedad que el modelo no llenó (y
    en el CRM el "" tampoco borra). La clave
    del candado de cierre no la escribe el modelo.
    """
    crudos: list[tuple[Any, Any]] = []
    descartadas: list[str] = []
    for k, v in args.items():
        anidados = _campos_sueltos(v) if k == "campos" or isinstance(v, dict) else None
        if anidados is not None:
            crudos.extend(anidados.items())
        elif k == "campos" and v is not None:
            descartadas.append("campos")
        else:
            crudos.append((k, v))
    ficha: dict[str, Any] = {}
    for k, v in crudos:
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        clave, valor = clave_ficha(k), valor_ficha(v)
        if (
            clave is None
            or valor is None
            or clave == FICHA_CIERRE
            or (clave not in ficha and len(ficha) >= MAX_CAMPOS_FICHA)
        ):
            descartadas.append(str(k)[:MAX_CLAVE_FICHA])
            continue
        ficha[clave] = valor
    return ficha, descartadas


def con_mover_etapa(schemas: list[dict[str, Any]], etapas: list[str]) -> list[dict[str, Any]]:
    """El catálogo del turno más `move_stage` si hay a dónde mover.

    Con las etapas como `enum` (igual que `consultar_fuente` con sus fuentes):
    el modelo ve en la herramienta misma a dónde puede mover, en vez de
    tener que cruzarla con una línea del contexto, y no escribe una etapa que
    el CRM le rechace.
    """
    if not etapas:
        return schemas
    fn = MOVE_STAGE_SCHEMA["function"]
    etapa = {**fn["parameters"]["properties"]["etapa"], "enum": list(etapas)}
    schema = {
        "type": "function",
        "function": {
            **fn,
            "parameters": {**fn["parameters"], "properties": {"etapa": etapa}},
        },
    }
    return schemas + [schema]


# Recordatorios de la cita: SOLO los manda la agenda v2 de Vocero Cloud. El
# CRM raíz no tiene recordatorios, y con este campo obligatorio en su
# book_session el modelo, para llenarlo, le preguntaba al lead «¿te mando un
# recordatorio antes de la sesión?» — una promesa que nadie iba a cumplir
# (e2e contra raíz, escenario 4). Sin la capacidad, el campo no existe.
RECORDATORIOS_ACEPTADOS = {
    "type": "boolean",
    "description": (
        "true SOLO si el lead autorizó explícitamente recibir "
        "recordatorios de ESTA cita. Reservar o confirmar el "
        "horario no implica permiso. Si no lo dijo o lo rechazó, false."
    ),
}

AGENDA_V2_SCHEMAS = [
    {"type": "function", "function": {"name": "list_bookings", "description": "Consulta las citas activas de esta conversación. Muestra sus etiquetas y pide elegir y confirmar antes de mover o cancelar. Nunca inventes una selección.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "cancel_session", "description": "Cancela la cita seleccionada SOLO después de confirmación explícita del cliente. Usa el selectionToken devuelto por list_bookings.", "parameters": {"type": "object", "properties": {"selection_token": {"type": "string"}, "confirmation": {"type": "boolean"}}, "required": ["selection_token", "confirmation"]}}},
]

# Herramientas que solo tienen sentido si el CRM agenda.
AGENDA_TOOLS = frozenset({"propose_slots", "book_session", "reschedule_session"})

# 034 — De qué clave del catálogo del CRM es cada herramienta. Una que no esté
# aquí no se puede apagar desde el CRM.
CLAVE_DE_HERRAMIENTA = {
    "update_ficha": "ficha",
    "move_stage": "etapa",
    "propose_slots": "agendar",
    "book_session": "agendar",
    "list_bookings": "agendar",
    "cancel_session": "agendar",
    "coordination_consent": "agendar",
    "reschedule_session": "reprogramar",
    "route_out": "salida",
    "handoff": "escalar",
    "enviar_archivo": "archivos",
    "etiquetar_conversacion": "organizar",
    "asignar_equipo": "organizar",
    "marcar_perdido": "etapa",
}


def solo_encendidas(schemas: list[dict[str, Any]], profile: Any) -> list[dict[str, Any]]:
    """Las herramientas que el perfil deja encendidas (034)."""
    permite = getattr(profile, "permite", None)
    if not callable(permite):
        return schemas
    return [
        t
        for t in schemas
        if permite(CLAVE_DE_HERRAMIENTA.get(t.get("function", {}).get("name", ""), "escalar"))
    ]


def tool_schemas(agenda_enabled: bool = True, agenda_v2: bool = False, coordination: bool = False) -> list[dict[str, Any]]:
    """El catálogo que se le ofrece al modelo en ESTE turno.

    Contra un CRM sin agenda no se le enseñan las herramientas de agendar: si
    se le enseñan, las llama, fallan todas y el lead recibe evasivas en vez de
    un handoff limpio. Que no exista la herramienta es más claro que pedirle al
    prompt que se acuerde de no usarla.
    """
    if agenda_enabled:
        if agenda_v2:
            import copy
            schemas = copy.deepcopy(TOOL_SCHEMAS)
            for tool in schemas:
                if tool["function"]["name"] == "book_session":
                    params = tool["function"]["parameters"]
                    params["properties"]["recordatorios_aceptados"] = dict(RECORDATORIOS_ACEPTADOS)
                    params["required"].append("recordatorios_aceptados")
                if tool["function"]["name"] == "reschedule_session":
                    params = tool["function"]["parameters"]
                    params["properties"]["selection_token"] = {"type": "string", "description": "Token de list_bookings de la cita elegida y confirmada por el cliente"}
                    params["required"].append("selection_token")
            return schemas + AGENDA_V2_SCHEMAS + ([{"type": "function", "function": {"name": "coordination_consent", "description": "Registra consentimiento EXPLÍCITO para un único recordatorio de coordinación tras 24 horas sin reservar. Nunca deduzcas consentimiento por pedir una cita. consent=false si rechaza seguimiento. Solo tras ofrecer horarios.", "parameters": {"type": "object", "properties": {"consent": {"type": "boolean"}}, "required": ["consent"]}}}] if coordination else [])
        return TOOL_SCHEMAS
    return [
        t
        for t in TOOL_SCHEMAS
        if t.get("function", {}).get("name") not in AGENDA_TOOLS
    ]


def _meeting(result: dict[str, Any]) -> tuple[str | None, bool]:
    """Enlace de la reunión y si el CRM lo dejó pendiente.

    Vocero devuelve `meetingLink` desde que la entrega de la reunión es un
    conector (puede ser Zoom, Google Meet o la sala fija del negocio); antes
    era `zoomJoinUrl`, y ese nombre se sigue aceptando para no romper un CRM
    viejo. Leer solo el viejo hacía que el enlace llegara SIEMPRE vacío contra
    un Vocero actual: la cita se creaba bien y el lead se quedaba sin por dónde
    entrar.

    `linkPending` es lo que evita prometer de más: la cita existe pero el
    proveedor todavía no entregó el enlace, así que se confirma la cita y se
    dice que el enlace llega en un momento.
    """
    link = result.get("meetingLink") or result.get("zoomJoinUrl")
    pending = bool(result.get("linkPending"))
    return (str(link) if link else None), pending


def _iso_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_utc(value: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except (TypeError, ValueError, AttributeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _label_of(raw: dict[str, Any], start: datetime) -> str:
    """Etiqueta con el día en palabras: "hoy viernes 7 de agosto, 10:30".

    La corta del CRM ("vie 7 ago, 10:30") se presta a que el lead entienda
    otro día: basta que conteste "10:30, de mañana" a una oferta de HOY para
    agendar mal. Si el CRM no manda `dayLabel` (respuestas sin reparto, p. ej.
    las alternativas de un slot_taken), se cae a la corta.
    """
    day_label = str(raw.get("dayLabel") or "").strip()
    time = str(raw.get("time") or "").strip()
    if day_label and time:
        # vocero-cloud 233: con varios profesionales, el horario dice con
        # quién es. Sin esto el lead acepta «el martes a las 10» sin saber
        # con quién, y se presenta a otra consulta.
        agenda = raw.get("agenda")
        nombre = agenda.get("name") if isinstance(agenda, dict) else None
        con = f" con {nombre.strip()}" if isinstance(nombre, str) and nombre.strip() else ""
        return f"{day_label}, {time}{con}"
    return str(raw.get("label") or _iso_z(start))


def _fecha_pedida(value: Any) -> str | None:
    """AAAA-MM-DD válida, o None. El modelo a veces manda "jueves" o "17/09"."""
    texto = str(value or "").strip()
    try:
        return date.fromisoformat(texto).isoformat() if len(texto) == 10 else None
    except ValueError:
        return None


def _cobertura(query: dict[str, Any] | None) -> dict[str, Any]:
    """Qué decirle al modelo de lo que NO viene en el reparto.

    Antes se le decía "esta es TODA la agenda: los días que no aparecen NO
    tienen agenda". No era cierto —el reparto son unas horas de unos cuantos
    días— y en Tobaxis sonó así: "la próxima semana jueves o viernes ya no
    tienen agenda" (no se habían consultado) y "el jueves a las 11 no hay"
    (solo veía las 3 primeras horas del día).
    """
    base = (
        "Ofrécele máximo 3, con su etiqueta tal cual (día incluido), los que "
        "embonen con lo que pidió. Esta lista es un REPARTO, no toda la agenda: "
        "si pide un día u hora que no ves aquí, llama propose_slots con "
        "fecha=AAAA-MM-DD ANTES de contestarle. Nunca digas que un día u hora "
        "no tiene agenda sin haber consultado ese día."
    )
    if not query:
        return {"instrucciones": base}
    out: dict[str, Any] = {"instrucciones": base}
    if query.get("coveredUntil"):
        out["revisado_hasta"] = query["coveredUntil"]
        out["instrucciones"] += (
            f" Los días posteriores al {query['coveredUntil']} NO se revisaron."
        )
    if query.get("perDay"):
        out["instrucciones"] += (
            f" De cada día solo ves hasta {query['perDay']} horas; puede haber más."
        )
    if query.get("horizonEnd"):
        out["se_agenda_hasta"] = query["horizonEnd"]
    return out


def _slots_from_payload(
    conversation_id: int,
    raw_slots: list[dict[str, Any]],
    limit: int = MAX_OFFERED,
) -> list[OfferedSlot]:
    """Convierte slots del CRM ({startUtc,endUtc,label}) a OfferedSlot, tolerante."""
    out: list[OfferedSlot] = []
    for raw in raw_slots[:limit]:
        start = _parse_utc(str(raw.get("startUtc") or ""))
        if start is None:
            continue
        end = _parse_utc(str(raw.get("endUtc") or "")) if raw.get("endUtc") else None
        out.append(
            OfferedSlot(
                conversation_id=conversation_id,
                start_utc=start,
                end_utc=end,
                label=_label_of(raw, start),
            )
        )
    return out


def _zona_del_negocio(ctx: AppContext) -> ZoneInfo:
    """La zona de AGENT_TIMEZONE, o CDMX si no es válida.

    Es el respaldo: el turno le pasa a `ToolRuntime` la zona que el CRM manda
    para ese negocio (`zona_del_negocio`, app/prompt.py).
    """
    try:
        return ZoneInfo(getattr(ctx.settings, "agent_timezone", "") or "America/Mexico_City")
    except Exception:
        return ZoneInfo("America/Mexico_City")


def _slots_for_llm(slots: list[OfferedSlot]) -> list[dict[str, str]]:
    return [{"start_utc": _iso_z(s.start_utc), "label": s.label} for s in slots]


class ToolRuntime:
    """Ejecuta las tool-calls de UN turno y acumula sus efectos."""

    def __init__(
        self,
        ctx: AppContext,
        conv: Conversation,
        crm_conversation_id: str,
        profile: BusinessProfile | None = None,
        tz: ZoneInfo | None = None,
        conversacion_reciente: str | None = None,
        etapas: list[str] | None = None,
        profesionales: list[dict[str, str]] | None = None,
        fuentes: list[dict[str, str]] | None = None,
        archivos: list[dict[str, str]] | None = None,
        etiquetas: list[dict[str, str]] | None = None,
        equipos: list[dict[str, str]] | None = None,
        perdida: dict[str, str] | None = None,
        motivos_perdido: list[dict[str, str]] | None = None,
    ) -> None:
        self._ctx = ctx
        # 087 F2 — etiquetas y equipos que puede usar (`organizar_disponible`).
        # Un 409/422 del CRM vacía la lista: la herramienta desaparece del
        # resto del turno y no se reintenta.
        self.etiquetas: list[dict[str, str]] = list(etiquetas or [])
        self.equipos: list[dict[str, str]] = list(equipos or [])
        # Contrato «cliente perdido»: la etapa perdida (la primera de
        # `lead.lostStages`) y los motivos (etiquetas del perfil).
        self.perdida: dict[str, str] | None = perdida
        self.motivos_perdido: list[dict[str, str]] = list(motivos_perdido or []) if perdida else []
        # Efecto observable: el motivo con el que se marcó perdido.
        self.marcado_perdido: str | None = None
        # Los archivos del negocio que puede mandar (`archivos` del perfil, ya
        # filtrados por `archivos_disponibles`). Si el CRM dice que por aquí no
        # se puede, se vacía y la herramienta desaparece del resto del turno.
        self.archivos: list[dict[str, str]] = list(archivos or [])
        # Lo que salió en este turno: ids y pies de foto (turn.py no repite un
        # pie de foto como respuesta, y un archivo enviado ya es respuesta).
        self.archivos_enviados: list[str] = []
        self.pies_de_foto: list[str] = []
        # vocerocrm-cloud 243 — dónde puede buscar (`sources` del contexto).
        self.fuentes: list[dict[str, str]] = list(fuentes or [])
        self.consultas_fuente = 0
        # Una consulta sin resultado con «si no encuentra: pasar al equipo»
        # (o una fuente que no respondió) deja aquí el traspaso pendiente;
        # otra consulta que sí encuentra lo quita. turn.py lo vuelve handoff
        # si el modelo no lo hizo: esa regla es del dueño, no del modelo.
        self.fuente_pide_equipo: str | None = None
        # vocero-cloud 233 — con quién se puede agendar (`booking.agendas`).
        self.profesionales: list[dict[str, str]] = list(profesionales or [])
        # 038 — A qué etapas puede mover al lead (`lead.nextStages`).
        self.etapas: list[str] = list(etapas or [])
        # Lo último que se dijo en la conversación (app/dias.py). None ⇒ no
        # se sabe, y la fecha del modelo pasa sin revisar.
        self._conversacion_reciente = conversacion_reciente
        self._conv = conv
        self._crm_conv_id = crm_conversation_id
        self._profile = profile or BusinessProfile()
        self._tz = tz or _zona_del_negocio(ctx)
        # Efectos observables por turn.py:
        self.handoff_reason: str | None = None  # se ejecuta DESPUÉS de la despedida
        self.booked = False
        self.booking_confirmation: dict[str, Any] | None = None
        self.routed_out = False
        self.proposed = False
        self.etapa_movida: str | None = None

    async def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "coordination_consent" and getattr(self._ctx.crm, "supports_coordination", False):
                if not isinstance(args.get("consent"), bool):
                    return {"ok": False, "error": "explicit_consent_required"}
                return await self._ctx.crm.set_coordination_consent(self._crm_conv_id, args["consent"])
            if name == "list_bookings" and getattr(self._ctx.crm, "supports_agenda_v2", False):
                return {"ok": True, "bookings": await self._ctx.crm.list_bookings(self._crm_conv_id)}
            if name == "cancel_session" and getattr(self._ctx.crm, "supports_agenda_v2", False):
                if args.get("confirmation") is not True or not args.get("selection_token"):
                    return {"ok": False, "error": "confirmation_required"}
                return await self._ctx.crm.cancel_booking(self._crm_conv_id, str(args["selection_token"]), True)
            if name == "update_ficha":
                return await self._update_ficha(args)
            if name == "move_stage":
                return await self._move_stage(args)
            if name == "propose_slots":
                return await self._propose_slots(args)
            if name == "book_session":
                return await self._book_session(args)
            if name == "reschedule_session":
                return await self._reschedule_session(args)
            if name == "route_out":
                return await self._route_out()
            if name == "handoff":
                return self._handoff(args)
            if name == "consultar_fuente" and self.fuentes:
                return await self._consultar_fuente(args)
            if name == "enviar_archivo":
                return await self._enviar_archivo(args)
            if name == "etiquetar_conversacion" and self.etiquetas:
                return await self._etiquetar(args)
            if name == "asignar_equipo" and self.equipos:
                return await self._asignar_equipo(args)
            if name == "marcar_perdido" and self.motivos_perdido:
                return await self._marcar_perdido(args)
            logger.warning("tools: herramienta desconocida %r", name)
            return {"ok": False, "error": f"herramienta desconocida: {name}"}
        except CrmError as exc:
            logger.warning("tools: %s falló contra el CRM: %s", name, exc)
            return {
                "ok": False,
                "error": "crm_error",
                "detalle": "no pude completar la acción; continúa la conversación o haz handoff",
            }

    async def _update_ficha(self, args: dict[str, Any]) -> dict[str, Any]:
        # Tolera el drift del LLM: se guarda lo que se entienda y se le dice
        # qué no, para que lo corrija en la siguiente llamada.
        ficha, descartadas = limpiar_ficha(args)
        if not ficha:
            if descartadas:
                return {
                    "ok": False,
                    "error": "sin_campos_validos",
                    "descartadas": descartadas,
                    "detalle": (
                        "manda los datos en `campos` con claves snake_case "
                        "y valores de texto, número o true/false"
                    ),
                }
            return {"ok": True, "nota": "sin campos nuevos"}
        await self._ctx.crm.put_ficha(self._crm_conv_id, ficha)
        out: dict[str, Any] = {"ok": True, "guardado": sorted(ficha)}
        if descartadas:
            out["descartadas"] = descartadas
        return out

    async def _move_stage(self, args: dict[str, Any]) -> dict[str, Any]:
        etapa = str(args.get("etapa") or "").strip()
        if not etapa:
            return {"ok": False, "error": "falta_etapa", "etapas": self.etapas}
        try:
            data = await self._ctx.crm.move_stage(self._crm_conv_id, etapa)
        except CrmConflict as exc:
            # El CRM manda la regla (solo hacia adelante, herramienta
            # encendida): su mensaje dice a dónde sí, y con eso se corrige.
            error = exc.payload.get("error")
            detalle = error.get("message") if isinstance(error, dict) else None
            return {"ok": False, "error": exc.code, "detalle": detalle or "no se movió"}
        movida = ((data or {}).get("lead") or {}).get("stageName") or etapa
        self.etapa_movida = movida
        return {"ok": True, "etapa": movida, "nota": "hecho; no se lo anuncies al lead"}

    def _no_reintentes(self, exc: CrmConflict, organizar: bool = True) -> dict[str, Any]:
        """Un "no" del CRM (409/422): se le dice al modelo y no se reintenta."""
        error = exc.payload.get("error")
        detalle = error.get("message") if isinstance(error, dict) else None
        if organizar and exc.code == "herramienta_apagada":
            # Apagada en el CRM: las dos de organizar dejan de existir en
            # este turno (el perfil se relee con su TTL).
            self.etiquetas, self.equipos = [], []
        return {
            "ok": False,
            "error": exc.code,
            "detalle": (detalle or "no se pudo")
            + " — no lo reintentes; sigue la conversación sin mencionarlo",
        }

    async def _etiquetar(self, args: dict[str, Any]) -> dict[str, Any]:
        def pedidos(clave: str) -> tuple[list[str], list[str]]:
            crudos = args.get(clave)
            if isinstance(crudos, str):
                crudos = [crudos]
            if not isinstance(crudos, list):
                return [], []
            buenos: list[str] = []
            malos: list[str] = []
            for c in crudos:
                nombre = _nombre_de(c, self.etiquetas)
                if nombre is None:
                    malos.append(str(c)[:100])
                elif nombre not in buenos:
                    buenos.append(nombre)
            return buenos, malos

        add, malos_add = pedidos("add")
        remove, malos_remove = pedidos("remove")
        desconocidas = malos_add + malos_remove
        if desconocidas or not (add or remove):
            # Ni se llama al CRM: el enum es la lista entera.
            return {
                "ok": False,
                "error": "etiqueta_desconocida" if desconocidas else "sin_etiquetas",
                "desconocidas": desconocidas,
                "validas": [e["name"] for e in self.etiquetas],
            }
        try:
            data = await self._ctx.crm.post_labels(self._crm_conv_id, add=add, remove=remove)
        except CrmConflict as exc:
            self.etiquetas = []
            return self._no_reintentes(exc)
        return {
            "ok": True,
            "etiquetas": (data or {}).get("labels"),
            "nota": "hecho; no se lo anuncies al cliente",
        }

    async def _asignar_equipo(self, args: dict[str, Any]) -> dict[str, Any]:
        equipo = _nombre_de(args.get("team"), self.equipos)
        if equipo is None:
            return {
                "ok": False,
                "error": "equipo_desconocido",
                "validos": [e["name"] for e in self.equipos],
            }
        try:
            data = await self._ctx.crm.post_team(self._crm_conv_id, equipo)
        except CrmConflict as exc:
            self.equipos = []
            return self._no_reintentes(exc)
        nombre = ((data or {}).get("team") or {}).get("name") or equipo
        return {"ok": True, "equipo": nombre, "nota": "hecho; no se lo anuncies al cliente"}

    async def _marcar_perdido(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.marcado_perdido is not None:
            return {"ok": True, "nota": "ya estaba marcado en este turno"}
        motivo = _nombre_de(args.get("motivo"), self.motivos_perdido)
        if motivo is None or self.perdida is None:
            return {
                "ok": False,
                "error": "motivo_desconocido",
                "validos": [m["name"] for m in self.motivos_perdido],
            }
        try:
            data = await self._ctx.crm.move_stage(
                self._crm_conv_id, self.perdida["id"], motivo=motivo
            )
        except CrmConflict as exc:
            self.motivos_perdido = []
            return self._no_reintentes(exc, organizar=False)
        self.marcado_perdido = motivo
        self.etapa_movida = ((data or {}).get("lead") or {}).get("stageName") or self.perdida["name"]
        return {
            "ok": True,
            "etapa": self.etapa_movida,
            "nota": "hecho; no se lo anuncies y sigue respondiendo con amabilidad, sin presionar",
        }

    async def _propose_slots(self, args: dict[str, Any]) -> dict[str, Any]:
        fecha = _fecha_pedida(args.get("fecha"))
        if args.get("fecha") and fecha is None:
            return {
                "ok": False,
                "error": "fecha_invalida",
                "detalle": "fecha va como AAAA-MM-DD (p. ej. 2026-09-17); vuelve a llamar",
            }
        profesional = resolver_profesional(args.get("profesional"), self.profesionales)
        if args.get("profesional") and self.profesionales and profesional is None:
            return {
                "ok": False,
                "error": "profesional_desconocido",
                "detalle": "usa el nombre o el id de uno de estos, o llama sin profesional para ver a todos",
                "profesionales": [{"id": p["id"], "nombre": p["name"]} for p in self.profesionales],
            }
        fecha_ignorada: str | None = None
        if (
            fecha
            and self._conversacion_reciente is not None
            and not nombra_un_dia(self._conversacion_reciente)
        ):
            # Nadie nombró un día: el reparto empieza hoy. Ver app/dias.py.
            logger.info(
                "tools: propose_slots con fecha=%s sin que el lead nombrara un "
                "día — consulto el reparto",
                fecha,
            )
            fecha_ignorada, fecha = fecha, None
        # La conversación va SIEMPRE: es contra ella que el CRM registra la
        # oferta, y sin ella no hay nada reservable después.
        try:
            consulta = await self._ctx.crm.consultar_huecos(
                self._crm_conv_id,
                date=fecha,
                limit=MAX_OFFERED,
                per_day=OFFER_PER_DAY,
                days=OFFER_DAYS,
                **({"agenda_id": profesional["id"]} if profesional else {}),
            )
        except AgendaUnavailable:
            return self._sin_agenda()
        query = consulta.get("query") if isinstance(consulta.get("query"), dict) else None
        if fecha:
            return await self._huecos_del_dia(fecha, consulta["slots"], query)

        slots = _slots_from_payload(self._conv.id, consulta["slots"])
        if not slots:
            return {
                "ok": False,
                "error": "sin_disponibilidad",
                "detalle": "no hay horarios abiertos; ofrece handoff para coordinar directo",
            }
        await self._ctx.store.replace_offered_slots(self._conv.id, slots)
        self.proposed = True
        resultado = {
            "ok": True,
            "slots": _slots_for_llm(slots),
            "dias_con_agenda": sorted(
                {s.label.rsplit(",", 1)[0].strip() for s in slots}
            ),
            **_cobertura(query),
        }
        if fecha_ignorada:
            resultado["fecha_no_consultada"] = fecha_ignorada
            resultado["instrucciones"] = (
                f"No consulté el {fecha_ignorada}: el lead no pidió un día. Este "
                "es el reparto desde HOY. Ofrécele los más próximos, empezando "
                "por hoy si hay. " + resultado["instrucciones"]
            )
        return resultado

    async def _huecos_del_dia(
        self, fecha: str, raw: list[dict[str, Any]], query: dict[str, Any] | None
    ) -> dict[str, Any]:
        """Un día concreto: todas sus horas, o por qué no hay ninguna.

        Un CRM que no conoce `date` la ignora y devuelve el reparto de
        siempre; eso se nota porque no regresa `query.date`. Entonces el día
        NO se consultó, y decirle al lead "ese día no hay" sería mentirle.
        """
        if not query or query.get("date") != fecha:
            return await self._dia_no_consultado(fecha, raw)
        status = query.get("status")
        slots = _slots_from_payload(self._conv.id, raw, limit=MAX_OFFERED_DIA)
        if status == "available" and slots:
            horas = [s.label.rsplit(",", 1)[-1].strip() for s in slots]
            await self._ctx.store.replace_offered_slots(self._conv.id, slots)
            self.proposed = True
            return {
                "ok": True,
                "fecha": fecha,
                # La lista corta de horas va aparte a propósito: en la
                # autoprueba, con las 11:00 dentro de `slots`, el modelo
                # contestó "a las 11 no tengo espacio". Leer "11:00" en una
                # lista de horas no se presta a esa confusión.
                "horas_libres": horas,
                "slots": _slots_for_llm(slots),
                "instrucciones": (
                    f"horas libres del {fecha} (hora del negocio): "
                    f"{', '.join(horas)}. Si la hora que pidió ESTÁ en esa "
                    "lista, SÍ está libre: ofrécesela. Si no está, dilo y "
                    "ofrécele las más cercanas de esa lista, con su etiqueta tal "
                    "cual. Máximo 3. Para reservar usa el start_utc del slot "
                    "(viene en UTC, no se lo digas al lead)."
                ),
            }
        # Sin horas ese día. La oferta anterior se conserva (igual que en el
        # CRM): lo que ya se le ofreció sigue siendo reservable.
        motivo = {
            "closed": f"el {fecha} el negocio no abre",
            "full": f"el {fecha} ya no quedan horarios libres",
            "past": f"el {fecha} ya pasó; confirma qué día quiso decir",
            "beyond_horizon": (
                f"todavía no se abre agenda para el {fecha} (se agenda hasta el "
                f"{query.get('horizonEnd')}). Dilo así — no es que esté lleno — y "
                "ofrécele lo más lejano que sí haya o que te escriba más cerca de la fecha"
            ),
        }.get(str(status), f"el {fecha} no tiene horarios libres")
        return {
            "ok": False,
            "error": "dia_sin_horarios",
            "fecha": fecha,
            "estado": status,
            "detalle": (
                f"{motivo}. Díselo derecho y ofrécele otro día — NUNCA acomodes "
                "su petición en otro día como si fuera lo mismo."
            ),
        }

    async def _dia_no_consultado(
        self, fecha: str, raw: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """El CRM ignoró `fecha` (un raíz de antes de la consulta por día).

        Contestó con el reparto de siempre —unas horas de unos cuantos días—
        y lo registró como la oferta de esta conversación. En el e2e contra
        raíz, con solo las mañanas a la vista, el agente le dijo al lead
        «mañana solo tengo por la mañana»: eso no lo sabe nadie. Se le da lo
        que SÍ ve, dicho como lo que es (una parte), y el espejo queda igual
        que la oferta que el CRM acaba de registrar.
        """
        tz = self._tz
        del_dia: list[OfferedSlot] = []
        otros: list[OfferedSlot] = []
        for crudo in raw[:MAX_OFFERED]:
            convertido = _slots_from_payload(self._conv.id, [crudo])
            if not convertido:
                continue
            slot = convertido[0]
            dia = str(crudo.get("dayIso") or "") or slot.start_utc.astimezone(tz).strftime("%Y-%m-%d")
            (del_dia if dia == fecha else otros).append(slot)
        slots = del_dia + otros
        if not slots:
            return {
                "ok": False,
                "error": "consulta_por_dia_no_disponible",
                "fecha": fecha,
                "detalle": (
                    f"No pude revisar el {fecha} y ahora no veo horarios. NO digas "
                    "que ese día no hay agenda ni que está lleno: no lo sabes. "
                    "Ofrécele que el equipo le confirme el horario (handoff)."
                ),
            }
        await self._ctx.store.replace_offered_slots(self._conv.id, slots)
        self.proposed = True
        if del_dia:
            horas = [s.label.rsplit(",", 1)[-1].strip() for s in del_dia]
            visto = (
                f"Del {fecha} veo {', '.join(horas)}, pero son solo ALGUNAS horas: "
                "puede haber más libres ese día que no veo. "
            )
        else:
            horas = []
            visto = (
                f"Del {fecha} no veo ninguna hora en esta lista, y eso NO quiere "
                "decir que no haya. "
            )
        return {
            "ok": True,
            "fecha": fecha,
            "consulta_por_dia": "no_disponible",
            "horas_que_veo_de_ese_dia": horas,
            "slots": _slots_for_llm(slots),
            "instrucciones": (
                f"No pude revisar el {fecha} completo: solo veo unas horas "
                "sueltas de unos cuantos días, NO toda la agenda. "
                + visto
                + "Dile qué horarios SÍ ves (máximo 3, con su etiqueta tal cual; "
                "primero los de ese día) y pregúntale si le acomoda alguno. Si "
                "pidió una hora o una franja que no está en la lista (la tarde, "
                "por ejemplo), NO des a entender que ese día no la hay —ni «solo "
                "hay en la mañana», ni «¿prefieres otro día para la tarde?»—: "
                "ofrécele que el equipo le confirme esa hora (handoff) o revisar "
                "otro día. NUNCA digas que ese día solo hay mañana o tarde, que a "
                "cierta hora no hay, ni que está lleno: no lo sabes."
            ),
        }

    async def _resolve_offered(
        self, args: dict[str, Any], accion: str
    ) -> tuple[OfferedSlot | None, dict[str, Any] | None]:
        """Slot elegido, o el error listo para devolverle al LLM.

        Validación server-side por epoch exacto: solo lo ofrecido es reservable.
        """
        wanted = _parse_utc(str(args.get("start_utc") or ""))
        offered = await self._ctx.store.get_offered_slots(self._conv.id)
        if wanted is None:
            return None, {
                "ok": False,
                "error": "start_utc_invalido",
                "slots_ofrecidos": _slots_for_llm(offered),
            }
        chosen = next(
            (
                s
                for s in offered
                if int(s.start_utc.timestamp()) == int(wanted.timestamp())
            ),
            None,
        )
        if chosen is None:
            logger.info(
                "tools: %s rechazado — %s no está entre los ofrecidos",
                accion,
                args.get("start_utc"),
            )
            return None, {
                "ok": False,
                "error": "slot_no_ofrecido",
                "detalle": "solo puedes agendar un horario que ya ofreciste",
                "slots_ofrecidos": _slots_for_llm(offered),
            }
        # Deja rastro de sobre qué frase del lead se tomó la decisión: cuando
        # una cita sale mal, esto dice si hubo confirmación o se asumió.
        logger.info(
            "tools: %s a %s (el lead confirmó con: %r)",
            accion,
            chosen.label,
            str(args.get("dia_confirmado") or "")[:120],
        )
        return chosen, None

    def _sin_agenda(self) -> dict[str, Any]:
        """Este CRM no tiene agenda: dejar de prometer citas, no reintentar.

        No es para siempre. La bandera AGENDA se enciende y se apaga en el CRM
        sin avisarle a Nea: se apaga en este turno y en la sonda, que vuelve a
        preguntar cuando vence su TTL (app/agenda.py). Antes se quedaba
        apagada hasta reiniciar el proceso. Solo llega aquí el 404 VACÍO de la
        bandera; el que trae el sobre de error del CRM es un fallo normal de
        la petición (ver `_agenda_apagada` en app/crm.py).
        """
        self._ctx.agenda_enabled = False
        sonda = getattr(self._ctx, "agenda_sonda", None)
        if sonda is not None:
            sonda.marcar_apagada()
        logger.info(
            "tools: el CRM no expone agenda — agendamiento desactivado hasta la próxima sonda"
        )
        return {
            "ok": False,
            "error": "sin_agenda",
            "detalle": (
                "este negocio no agenda por aquí; no ofrezcas horarios ni "
                "prometas cita — resuelve lo que puedas y haz handoff"
            ),
        }

    async def _resync_offer(
        self, exc: SlotNotOffered, accion: str
    ) -> dict[str, Any]:
        """El CRM no reconoce ese horario: su lista manda, la nuestra se tira.

        Pasa cuando el espejo local quedó viejo — por ejemplo si el CRM
        reemplazó la oferta por su cuenta. Antes esto caía en el `except
        CrmError` genérico y el agente solo decía "no pude"; ahora vuelve a
        ofrecer lo que el CRM sí tiene registrado.
        """
        fresh = _slots_from_payload(self._conv.id, exc.slots)
        await self._ctx.store.replace_offered_slots(self._conv.id, fresh)
        logger.info(
            "tools: %s rechazado por el CRM (no ofrecido) — oferta resincronizada a %d",
            accion,
            len(fresh),
        )
        if not fresh:
            return {
                "ok": False,
                "error": "slot_no_ofrecido",
                "detalle": (
                    "el CRM no tiene horarios ofrecidos en esta conversación; "
                    "vuelve a llamar propose_slots antes de agendar"
                ),
            }
        return {
            "ok": False,
            "error": "slot_no_ofrecido",
            "detalle": (
                "ese horario ya no está ofrecido; ofrécele estos, que son los "
                "que el negocio tiene reservados para esta conversación"
            ),
            "slots": _slots_for_llm(fresh),
        }

    async def _book_session(self, args: dict[str, Any]) -> dict[str, Any]:
        chosen, error = await self._resolve_offered(args, "book_session")
        if error is not None or chosen is None:
            return error or {"ok": False, "error": "slot_no_ofrecido"}
        try:
            consent = args.get("recordatorios_aceptados") is True
            if getattr(self._ctx.crm, "supports_agenda_v2", False):
                result = await self._ctx.crm.create_booking(
                    self._crm_conv_id, _iso_z(chosen.start_utc), reminder_consent=consent
                )
            else:
                result = await self._ctx.crm.create_booking(
                    self._crm_conv_id, _iso_z(chosen.start_utc)
                )
        except SlotTaken as exc:
            # El slot se ocupó entre oferta y elección: alternativas frescas.
            fresh = _slots_from_payload(self._conv.id, exc.slots)
            await self._ctx.store.replace_offered_slots(self._conv.id, fresh)
            return {
                "ok": False,
                "error": "slot_taken",
                "detalle": "ese horario se acaba de ocupar; discúlpate breve y ofrece estas alternativas",
                "slots": _slots_for_llm(fresh),
            }
        except SlotNotOffered as exc:
            return await self._resync_offer(exc, "book_session")
        except AgendaUnavailable:
            return self._sin_agenda()
        await self._ctx.store.clear_offered_slots(self._conv.id)
        self.booked = True
        meeting_url, link_pending = _meeting(result)
        self.booking_confirmation = {
            "label": chosen.label or result.get("label"),
            "meeting_url": meeting_url,
            "link_pending": link_pending,
            "reminder_consent": bool(result.get("reminderConsent", False)),
        }
        try:
            await self._ctx.crm.put_ficha(
                self._crm_conv_id, {"calificado": True, "resultado": "agendo"}
            )
        except CrmError as exc:  # best-effort: la cita ya existe
            logger.warning("tools: no pude actualizar ficha tras booking: %s", exc)
        return {
            "ok": True,
            # La etiqueta del slot ofrecido trae el día en palabras; la del
            # CRM es la corta. Se repite ESTA para que el lead lea el día.
            "label": chosen.label or result.get("label"),
            "meeting_url": meeting_url,
            "enlace_pendiente": link_pending,
            "recordatorios_activados": bool(result.get("reminderConsent", False)),
            "instrucciones": (
                "confirma el día COMPLETO y la hora tal cual dice label, "
                "comparte meeting_url si viene y menciona lo que el negocio "
                "pida para llegar preparado. Si enlace_pendiente es true, la "
                "cita SÍ quedó: di que el enlace le llega por aquí en un "
                "momento, no prometas uno que no tienes"
            ),
        }

    def finalize_reply(self, text: str) -> str:
        """Booking confirmation is authoritative, not left to model wording.

        El enlace se nombra neutro: la reunión la entrega un conector (Zoom,
        Google Meet o la sala fija del negocio) y ninguno de los dos CRM dice
        cuál — `/api/bot/bookings` manda `meetingLink` a secas y
        `/api/brains/agenda/book` tampoco trae el proveedor del enlace (los
        `deliveryStates` del contrato v2 son la sincronización con calendario
        y Zoom, no de dónde es el enlace). Decir "Zoom" a quien le llegó un
        Meet es justo la clase de dato inventado que el agente no dice.
        """
        data = self.booking_confirmation
        if not data:
            return text
        label = data.get("label") or "el horario acordado"
        parts = [f"Listo, tu cita quedó confirmada para {label}."]
        if data.get("meeting_url"):
            parts.append(f"Enlace de la reunión: {data['meeting_url']}")
        elif data.get("link_pending"):
            parts.append("El enlace de la videollamada te llegará por aquí en un momento.")
        if data.get("reminder_consent"):
            parts.append("También quedaron activados los recordatorios que autorizaste.")
        return "\n\n".join(parts)

    async def _reschedule_session(self, args: dict[str, Any]) -> dict[str, Any]:
        chosen, error = await self._resolve_offered(args, "reschedule_session")
        if error is not None or chosen is None:
            return error or {"ok": False, "error": "slot_no_ofrecido"}
        try:
            if getattr(self._ctx.crm, "supports_agenda_v2", False):
                if not args.get("selection_token"):
                    return {"ok": False, "error": "selection_required", "detalle": "consulta list_bookings y pide elegir la cita antes de mover"}
                result = await self._ctx.crm.reschedule_booking(self._crm_conv_id, _iso_z(chosen.start_utc), selection_token=str(args["selection_token"]))
            else:
                result = await self._ctx.crm.reschedule_booking(self._crm_conv_id, _iso_z(chosen.start_utc))
        except SlotTaken as exc:
            fresh = _slots_from_payload(self._conv.id, exc.slots)
            await self._ctx.store.replace_offered_slots(self._conv.id, fresh)
            return {
                "ok": False,
                "error": "slot_taken",
                "detalle": "ese horario se acaba de ocupar; discúlpate breve y ofrece estas alternativas",
                "slots": _slots_for_llm(fresh),
            }
        except SlotNotOffered as exc:
            return await self._resync_offer(exc, "reschedule_session")
        except AgendaUnavailable:
            return self._sin_agenda()
        except CrmConflict as exc:
            if exc.code == "no_booking":
                return {
                    "ok": False,
                    "error": "sin_cita",
                    "detalle": "el lead no tiene cita por delante; usa book_session",
                }
            raise
        await self._ctx.store.clear_offered_slots(self._conv.id)
        self.booked = True
        return {
            "ok": True,
            "label": chosen.label or result.get("label"),
            "meeting_url": _meeting(result)[0],
            "enlace_pendiente": _meeting(result)[1],
            "instrucciones": (
                "confirma que quedó movida, con el día COMPLETO y la hora tal "
                "cual dice label; el link de la videollamada sigue siendo el "
                "mismo salvo que aquí venga otro"
            ),
        }

    async def _route_out(self) -> dict[str, Any]:
        # "dio_diy" es el valor del enum `resultado` en el gateway del CRM
        # (006); el nombre de la herramienta es genérico, el cable no cambia.
        await self._ctx.crm.put_ficha(
            self._crm_conv_id, {"calificado": False, "resultado": "dio_diy"}
        )
        self.routed_out = True
        out: dict[str, Any] = {"ok": True}
        if self._profile.resources:
            out["recursos"] = self._profile.resources
            out["instrucciones"] = "comparte estos recursos al despedirte, puerta abierta"
        return out

    async def _consultar_fuente(self, args: dict[str, Any]) -> dict[str, Any]:
        """vocerocrm-cloud 243 — `POST /api/brains/fuentes/buscar`.

        El resultado va con una indicación corta de qué hacer, porque lo que
        se le pide al modelo depende de la regla del dueño (`ifNotFound`).
        Si la fuente no responde, el modelo NO puede decir que algo no
        existe: no lo consultó.
        """
        fuente = next((f for f in self.fuentes if f["id"] == args.get("fuente")), None)
        if fuente is None:
            return {
                "ok": False,
                "error": "fuente_desconocida",
                "fuentes": [f["id"] for f in self.fuentes],
            }
        consulta = str(args.get("consulta") or "").strip()[:200]
        if not consulta:
            return {"ok": False, "error": "consulta_vacia", "detalle": "manda el nombre de lo que pide el cliente"}
        if self.consultas_fuente >= MAX_CONSULTAS_FUENTE:
            return {
                "ok": False,
                "error": "limite_de_consultas",
                "detalle": "ya buscaste varias veces en este turno: contesta con lo que encontraste o pasa al equipo",
            }
        self.consultas_fuente += 1
        buscar = getattr(self._ctx.crm, "buscar_en_fuente", None)
        try:
            if buscar is None:
                raise CrmError("este CRM no tiene fuentes")
            r = await buscar(self._crm_conv_id, fuente["id"], consulta)
        except CrmError as exc:
            logger.warning("consultar_fuente %s: la fuente no respondió: %s", fuente["id"], exc)
            self.fuente_pide_equipo = "modelo"
            return {
                "ok": False,
                "error": "fuente_no_disponible",
                "detalle": (
                    "la fuente no respondió. NO digas que lo tienen ni que no lo "
                    "tienen: dile al cliente con naturalidad que lo confirmas con "
                    "el equipo y llama handoff."
                ),
            }
        if not isinstance(r, dict):
            r = {}
        encontrados = r.get("found")
        if isinstance(encontrados, list) and encontrados:
            self.fuente_pide_equipo = None
            r["indicacion"] = "contesta con estos datos y nada más; no agregues lo que no viene aquí"
        elif fuente["ifNotFound"] == "handoff":
            self.fuente_pide_equipo = "modelo"
            r["indicacion"] = (
                "no apareció en la fuente. Dile al cliente que no lo encontraste "
                "en el catálogo y que lo confirmas con el equipo, y llama handoff. "
                "NO digas que no lo tienen ni que no existe: lo decide el equipo."
            )
        else:
            r["indicacion"] = (
                "no está en la fuente: dile al cliente que no lo tienen, sin "
                "«probablemente». Si hay `similar`, puedes ofrecerlos como "
                "alternativa, aclarando que no son lo que pidió. Si crees que lo "
                "escribió distinto, puedes buscar una variante una vez más."
            )
        return r

    def _archivo_pedido(self, valor: Any) -> dict[str, str] | None:
        """El archivo de la lista por su id (o por su nombre exacto, si el
        modelo mandó el nombre). Nunca uno que no esté en el perfil."""
        if not isinstance(valor, str) or not valor.strip():
            return None
        v = valor.strip()
        for a in self.archivos:
            if a["id"] == v:
                return a
        por_nombre = [a for a in self.archivos if _sin_acentos(a["nombre"]) == _sin_acentos(v)]
        return por_nombre[0] if len(por_nombre) == 1 else None

    async def _enviar_archivo(self, args: dict[str, Any]) -> dict[str, Any]:
        """`POST /api/bot/messages` con `archivoId` (+ `text` de pie de foto).

        Se valida aquí, antes de cualquier viaje: un id que no está en el
        perfil no sale nunca, ni uno ya enviado sin que el cliente lo pida. Un
        "no" del CRM vuelve al modelo con el motivo para que siga con texto;
        la red caída se reintenta y, agotada, va a la cola de pending_send.
        """
        if not self.archivos:
            return {
                "ok": False,
                "error": "sin_archivos",
                "detalle": "aquí no se pueden mandar archivos: contesta con texto",
            }
        archivo = self._archivo_pedido(args.get("archivo_id"))
        if archivo is None:
            logger.warning("enviar_archivo: id fuera del perfil %r — rechazado", args.get("archivo_id"))
            return {
                "ok": False,
                "error": "archivo_desconocido",
                "detalle": "ese archivo no existe; solo puedes mandar uno de estos",
                "archivos": [{"id": a["id"], "nombre": a["nombre"]} for a in self.archivos],
            }
        ya = archivo["id"] in self._conv.archivos_enviados or archivo["id"] in self.archivos_enviados
        if ya and (archivo["id"] in self.archivos_enviados or args.get("reenviar") is not True):
            return {
                "ok": False,
                "error": "ya_enviado",
                "detalle": (
                    f"«{archivo['nombre']}» ya se le envió en esta conversación. No lo "
                    "mandes otra vez salvo que el cliente lo pida (reenviar=true); "
                    "si hace falta, recuérdale que ya lo tiene más arriba en el chat."
                ),
            }
        if len(self.archivos_enviados) >= MAX_ARCHIVOS_POR_TURNO:
            return {
                "ok": False,
                "error": "limite_de_archivos",
                "detalle": "ya mandaste varios archivos en este mensaje: contesta con texto",
            }
        from app.formato import a_whatsapp

        crudo = args.get("texto")
        texto = a_whatsapp(crudo.strip())[:MAX_PIE_DE_FOTO] if isinstance(crudo, str) and crudo.strip() else None
        estado = await self._mandar_archivo(archivo["id"], texto)
        if isinstance(estado, CrmConflict):
            return self._archivo_rechazado(archivo, estado)
        # Enviado o en cola: cuenta como mandado (la cola lo entrega sola, y
        # mandarlo otra vez desde el turno sería duplicárselo al cliente).
        self.archivos_enviados.append(archivo["id"])
        if archivo["id"] not in self._conv.archivos_enviados:
            self._conv.archivos_enviados = [*self._conv.archivos_enviados, archivo["id"]]
            await self._ctx.store.update_conversation(
                self._conv.id, archivos_enviados=list(self._conv.archivos_enviados)
            )
        if texto:
            self.pies_de_foto.append(texto)
            if estado == "enviado":
                await self._ctx.store.add_message(self._conv.id, "assistant", texto)
        if estado == "encolado":
            return {
                "ok": True,
                "en_cola": True,
                "detalle": (
                    f"«{archivo['nombre']}» no salió todavía; se reintenta solo. No lo "
                    "vuelvas a mandar: dile que le llega en un momento."
                ),
            }
        return {
            "ok": True,
            "enviado": archivo["nombre"],
            "detalle": (
                "el archivo ya le llegó"
                + (" con tu texto de pie de foto: no lo repitas" if texto else "")
                + ". Si hace falta, sigue con una línea breve; si no, no escribas nada más."
            ),
        }

    async def _mandar_archivo(self, archivo_id: str, texto: str | None) -> str | CrmConflict:
        """«enviado», «encolado» o el `CrmConflict` con el "no" del CRM."""
        for intento in range(INTENTOS_ARCHIVO):
            try:
                await self._ctx.crm.send_file(self._crm_conv_id, archivo_id, texto)
                return "enviado"
            except CrmConflict as exc:
                return exc
            except CrmError as exc:
                logger.warning("enviar_archivo %s falló (intento %d): %s", archivo_id, intento + 1, exc)
                if intento < INTENTOS_ARCHIVO - 1:
                    await asyncio.sleep(2.0**intento)
        org_id, org_slug = self._ctx.organizacion or ("", "")
        despacho_de = getattr(self._ctx.crm, "despacho_de", None)
        pending_id = await self._ctx.store.enqueue_pending_send(
            self._conv.id,
            self._crm_conv_id,
            texto or "",
            org_id,
            org_slug,
            despacho_de(self._crm_conv_id) if callable(despacho_de) else "",
            archivo_id=archivo_id,
        )
        logger.error("enviar_archivo %s agotó reintentos — encolado como pending_send %d", archivo_id, pending_id)
        return "encolado"

    def _archivo_rechazado(self, archivo: dict[str, str], exc: CrmConflict) -> dict[str, Any]:
        """Un "no" del CRM: no se reintenta, y el modelo sigue con texto."""
        logger.info("enviar_archivo %s: el CRM dijo que no (%s)", archivo["id"], exc.code)
        if exc.code in ("canal_sin_archivos", "herramienta_apagada"):
            # No va a cambiar en este turno: la herramienta deja de ofrecerse.
            self.archivos = []
        detalle = {
            "archivo_no_encontrado": "ese archivo ya no está disponible en el negocio",
            "canal_sin_archivos": "por este canal no se pueden mandar archivos",
            "herramienta_apagada": "el negocio apagó el envío de archivos",
        }.get(exc.code, "el archivo no se pudo mandar")
        return {
            "ok": False,
            "error": exc.code,
            "detalle": (
                f"{detalle}. NO digas que se lo mandaste: dale la información por "
                "texto si la tienes, o dile con naturalidad que por aquí no se lo "
                "puedes mandar."
            ),
        }

    def _handoff(self, args: dict[str, Any]) -> dict[str, Any]:
        self.handoff_reason = str(args.get("reason") or "lead_request")
        return {
            "ok": True,
            "nota": (
                "el pase a humano se ejecutará después de tu mensaje de despedida"
            ),
        }
