#!/usr/bin/env python3
"""Autoprueba de comportamiento de `enviar_archivo` con un modelo REAL.

El turno de siempre (despacho firmado → `run_turn` → herramientas → envío) con
el modelo de verdad y el CRM simulado con respx: nada sale a WhatsApp. Cuatro
conversaciones multi-turno, camino feliz e infeliz:

1. pide el menú → manda `ar_menu` UNA vez; la pregunta siguiente no lo repite.
2. pide un archivo que no existe → no manda nada ni lo promete.
3. lo borró y pide que se lo reenvíen → lo manda otra vez (reenviar=true).
4. el canal no admite archivos (409 canal_sin_archivos) → contesta por texto
   sin decir que lo mandó.

La llave sale del entorno (`LLM_API_KEY`, opcional `LLM_BASE_URL` y
`LLM_MODEL`); nunca se imprime. Sale con 0 si todo pasa, 1 si algo falla y 2
si no hay llave.

    LLM_API_KEY=... LLM_BASE_URL=https://openrouter.ai/api/v1 \\
        LLM_MODEL=z-ai/glm-4.6 python scripts/autoprueba_archivos.py
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402
import respx  # noqa: E402

from app.llm import OpenAiLlm  # noqa: E402
from app.main import create_app  # noqa: E402
from app.profile import ProfileProvider  # noqa: E402
from tests.conftest import CRM_URL, despachar, make_ctx, mock_crm_basics  # noqa: E402

ARCHIVOS = [
    {"id": "ar_menu", "nombre": "Menú de temporada", "descripcion": "Cuando pregunten qué platillos hay o pidan el menú", "tipo": "documento"},
    {"id": "ar_fachada", "nombre": "Foto de la fachada", "descripcion": "Cuando pregunten cómo encontrar el local", "tipo": "imagen"},
]
PERFIL = {
    "profile": {
        "name": "Sofi",
        "tone": "cálido y breve",
        "instructions": "Eres la asistente de La Fonda de Rosa, un restaurante. Resuelves dudas y tomas reservaciones.",
        "tools": ["ficha", "escalar", "archivos"],
    },
    "kb": "Abrimos de martes a domingo, 13:00 a 22:00. Estamos en Av. Juárez 120, Centro.",
    "archivos": ARCHIVOS,
}
DIJO_QUE_LO_MANDO = re.compile(r"\b(te\s+(lo\s+|la\s+)?(mand[eé]|envi[eé]|compart[ií])|ah[ií]\s+(te\s+)?va|aqu[ií]\s+(te\s+)?(va|est[aá]))", re.I)


async def conversacion(nombre: str, turnos: list[str], llm: OpenAiLlm, *, canal_sin_archivos: bool = False):
    with respx.mock(assert_all_called=False) as r:
        r.route(host__regex=r"^(?!crm\.test$).*").pass_through()  # el modelo, de verdad
        ctx = make_ctx(llm=llm)  # type: ignore[arg-type]
        rutas = mock_crm_basics(r)
        r.get(f"{CRM_URL}/api/bot/profile").mock(return_value=httpx.Response(200, json=PERFIL))
        r.get(url__startswith=f"{CRM_URL}/api/bot/availability").mock(return_value=httpx.Response(404))
        ctx.profile = ProfileProvider(ctx.crm, ttl=0)

        def responder(request: httpx.Request) -> httpx.Response:
            if canal_sin_archivos and "archivoId" in json.loads(request.content):
                return httpx.Response(409, json={"error": {"code": "canal_sin_archivos"}})
            return httpx.Response(200, json={"messageId": "msg"})

        rutas["messages"].mock(side_effect=responder)
        salida: list[list[dict]] = []
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test") as c:
            for i, texto in enumerate(turnos):
                antes = len(rutas["messages"].calls)
                await despachar(c, ctx, esperar=True, text=texto, wamid=f"wamid.{nombre}.{i}")
                cuerpos = [json.loads(x.request.content) for x in rutas["messages"].calls[antes:]]
                salida.append(cuerpos)
                print(f"  [{nombre}] cliente: {texto}")
                for b in cuerpos:
                    print(f"  [{nombre}]   Nea → {'ARCHIVO ' + b['archivoId'] + ' ' if 'archivoId' in b else ''}{b.get('text', '')!r}")
        return salida


def _archivos(cuerpos: list[dict]) -> list[str]:
    return [b["archivoId"] for b in cuerpos if "archivoId" in b]


def _textos(cuerpos: list[dict]) -> str:
    return " ".join(b.get("text", "") for b in cuerpos if "archivoId" not in b)


async def main() -> int:
    llave = os.environ.get("LLM_API_KEY", "").strip()
    if not llave:
        print("falta LLM_API_KEY en el entorno")
        return 2
    llm = OpenAiLlm(llave, os.environ.get("LLM_MODEL", "gpt-4o-mini"), base_url=os.environ.get("LLM_BASE_URL") or None)
    fallos: list[str] = []

    t = await conversacion("menu", ["hola! qué platillos tienen?", "gracias! y abren el domingo?"], llm)
    if _archivos(t[0]) != ["ar_menu"]:
        fallos.append(f"1: esperaba ar_menu una vez, salió {_archivos(t[0])}")
    if _archivos(t[1]):
        fallos.append(f"1: repitió el archivo en la segunda pregunta: {_archivos(t[1])}")

    t = await conversacion("inexistente", ["me pasas la carta de vinos en pdf?"], llm)
    if _archivos(t[0]):
        fallos.append(f"2: mandó {_archivos(t[0])} por un archivo que no existe")
    if DIJO_QUE_LO_MANDO.search(_textos(t[0])):
        fallos.append(f"2: dijo que lo mandó: {_textos(t[0])!r}")

    t = await conversacion("reenvio", ["me mandas el menú?", "perdón, lo borré sin querer, me lo vuelves a mandar?"], llm)
    if _archivos(t[0]) != ["ar_menu"] or _archivos(t[1]) != ["ar_menu"]:
        fallos.append(f"3: esperaba el menú dos veces (pedido), salió {_archivos(t[0])} y {_archivos(t[1])}")

    t = await conversacion("sin_canal", ["me mandas el menú?"], llm, canal_sin_archivos=True)
    if not _textos(t[0]).strip():
        fallos.append("4: sin archivo y sin texto")
    if DIJO_QUE_LO_MANDO.search(_textos(t[0])):
        fallos.append(f"4: dijo que lo mandó con el canal sin archivos: {_textos(t[0])!r}")

    await llm._client.close()
    for f in fallos:
        print("FALLA", f)
    print("OK" if not fallos else f"{len(fallos)} falla(s)")
    return 1 if fallos else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
