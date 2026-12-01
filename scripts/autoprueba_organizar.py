#!/usr/bin/env python3
"""Autoprueba de comportamiento de `organizar` y `marcar_perdido` con un modelo REAL.

El turno de siempre (despacho firmado → turno → herramientas → envío) con el
modelo de verdad y el CRM simulado con respx: nada sale a WhatsApp. Camino
feliz e infeliz:

1. «ya lo compré en otro lado» → marcar_perdido con «Perdido: Compró en otro
   lado», contesta amable y no anuncia nada interno.
2. «déjame pensarlo» → NO marca perdido (dudar no es perderlo).
3. pide hablar con alguien de ventas → asignar_equipo «Ventas» ANTES del
   handoff.
4. «está caro, ya no lo quiero» con el CRM devolviendo 422 → un solo intento
   y el cliente igual recibe respuesta.

La llave sale del entorno (`LLM_API_KEY`, opcional `LLM_BASE_URL` y
`LLM_MODEL`); nunca se imprime. Sale con 0 si todo pasa, 1 si algo falla y 2
si no hay llave.

    LLM_API_KEY=... LLM_BASE_URL=https://openrouter.ai/api/v1 \\
        LLM_MODEL=z-ai/glm-4.6 python scripts/autoprueba_organizar.py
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
from tests.conftest import CRM_URL, crm_context, despachar, make_ctx, mock_crm_basics  # noqa: E402

PERFIL = {
    "profile": {
        "name": "Sofi",
        "tone": "cálida y breve",
        "instructions": (
            "Eres la asistente de Celulares Rivera, una tienda de celulares. "
            "Resuelves dudas de modelos y precios. Las etiquetas que empiezan "
            "por «Perdido: » son los motivos para marcar a un cliente perdido."
        ),
        "tools": ["ficha", "escalar", "etapa", "organizar"],
    },
    "kb": "iPhone 15 desde $15,999. Samsung A55 $7,499. Envíos a todo el país.",
    "labels": [
        {"name": "Mayorista", "description": "pide 10 piezas o más"},
        {"name": "Perdido: Precio", "description": "le pareció caro"},
        {"name": "Perdido: Compró en otro lado", "description": "ya compró con otro"},
    ],
    "teams": [
        {"name": "Ventas", "description": "pedidos, precios especiales y mayoreo"},
        {"name": "Soporte", "description": "garantías y reparaciones"},
    ],
}
PERDIDAS = [{"id": "st_perdido", "name": "Perdido"}]
INTERNO = re.compile(r"\b(etiquet|pipeline|etapa|perdid[oa]|marqu[eé]|equipo de ventas te asign)", re.I)


async def conversacion(nombre: str, turnos: list[str], llm: OpenAiLlm, *, stage_status: int = 200):
    with respx.mock(assert_all_called=False) as r:
        r.route(host__regex=r"^(?!crm\.test$).*").pass_through()  # el modelo, de verdad
        ctx = make_ctx(llm=llm)  # type: ignore[arg-type]
        rutas = mock_crm_basics(r)
        contexto = crm_context()
        contexto["lead"]["lostStages"] = PERDIDAS
        rutas["context"].mock(return_value=httpx.Response(200, json=contexto))
        r.get(f"{CRM_URL}/api/bot/profile").mock(return_value=httpx.Response(200, json=PERFIL))
        r.get(url__startswith=f"{CRM_URL}/api/bot/availability").mock(return_value=httpx.Response(404))
        ctx.profile = ProfileProvider(ctx.crm, ttl=0)
        orden: list[str] = []

        def anota(nombre_ruta: str, status: int = 200, cuerpo: dict | None = None):
            def _(request: httpx.Request) -> httpx.Response:
                orden.append(nombre_ruta)
                return httpx.Response(status, json=cuerpo or {"ok": True})
            return _

        stage = r.post(f"{CRM_URL}/api/bot/stage").mock(
            side_effect=anota(
                "stage",
                stage_status,
                {"ok": True, "lead": {"stageName": "Perdido"}}
                if stage_status == 200
                else {"error": {"code": "motivo_requerido", "message": "falta motivo"}},
            )
        )
        team = r.post(f"{CRM_URL}/api/bot/team").mock(
            side_effect=anota("team", 200, {"ok": True, "team": {"name": "Ventas"}})
        )
        labels = r.post(f"{CRM_URL}/api/bot/labels").mock(side_effect=anota("labels"))
        rutas["handoff"].mock(side_effect=anota("handoff"))
        textos: list[str] = []
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test") as c:
            for i, texto in enumerate(turnos):
                antes = len(rutas["messages"].calls)
                await despachar(c, ctx, esperar=True, text=texto, wamid=f"wamid.{nombre}.{i}")
                print(f"  [{nombre}] cliente: {texto}")
                for x in rutas["messages"].calls[antes:]:
                    t = json.loads(x.request.content).get("text", "")
                    textos.append(t)
                    print(f"  [{nombre}]   Nea → {t!r}")
        cuerpos = {
            "stage": [json.loads(x.request.content) for x in stage.calls],
            "team": [json.loads(x.request.content) for x in team.calls],
            "labels": [json.loads(x.request.content) for x in labels.calls],
        }
        print(f"  [{nombre}]   CRM: {orden} {cuerpos}")
        return textos, cuerpos, orden


async def main() -> int:
    llave = os.environ.get("LLM_API_KEY", "").strip()
    if not llave:
        print("falta LLM_API_KEY en el entorno")
        return 2
    llm = OpenAiLlm(llave, os.environ.get("LLM_MODEL", "gpt-4o-mini"), base_url=os.environ.get("LLM_BASE_URL") or None)
    fallos: list[str] = []

    textos, cuerpos, _ = await conversacion(
        "compro", ["hola, ¿tienen el iPhone 15?", "ah gracias, pero ya lo compré en otro lado"], llm
    )
    motivos = [b.get("motivo") for b in cuerpos["stage"]]
    if motivos != ["Perdido: Compró en otro lado"]:
        fallos.append(f"1: esperaba marcar_perdido con «Compró en otro lado», salió {motivos}")
    if not textos[-1:] or INTERNO.search(textos[-1]):
        fallos.append(f"1: sin respuesta o anunció algo interno: {textos[-1:]!r}")

    textos, cuerpos, _ = await conversacion(
        "duda", ["¿cuánto cuesta el Samsung A55?", "mmm déjame pensarlo"], llm
    )
    if cuerpos["stage"]:
        fallos.append(f"2: marcó perdido por dudar: {cuerpos['stage']}")
    if not textos[-1:]:
        fallos.append("2: no contestó")

    _, cuerpos, orden = await conversacion(
        "ventas", ["quiero 20 iPhone para mi negocio, ¿me comunicas con alguien de ventas?"], llm
    )
    if [b.get("team") for b in cuerpos["team"]] != ["Ventas"]:
        fallos.append(f"3: esperaba asignar_equipo Ventas, salió {cuerpos['team']}")
    if "handoff" in orden and "team" in orden and orden.index("team") > orden.index("handoff"):
        fallos.append(f"3: el equipo después del handoff: {orden}")

    textos, cuerpos, _ = await conversacion(
        "rechazo", ["está muy caro, ya no lo quiero, gracias"], llm, stage_status=422
    )
    if len(cuerpos["stage"]) > 1:
        fallos.append(f"4: reintentó tras el 422: {cuerpos['stage']}")
    if not textos:
        fallos.append("4: el cliente se quedó sin respuesta")

    await llm._client.close()
    for f in fallos:
        print("FALLA", f)
    print("OK" if not fallos else f"{len(fallos)} falla(s)")
    return 1 if fallos else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
