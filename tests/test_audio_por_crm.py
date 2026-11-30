"""Notas de voz pensando por el CRM (y con proveedor propio).

En producción (nov-2026) toda nota de voz de WhatsApp fallaba pensando por el
CRM con OpenAI: el audio (ogg/opus) iba como `input_audio` dentro de un chat,
y OpenAI ahí solo acepta wav/mp3 — y gpt-4o-mini no oye. Los modelos de
transcripción (whisper-1, gpt-4o-mini-transcribe…) van ahora SIEMPRE por el
endpoint `audio/transcriptions`, multipart, que el proxy del CRM reenvía a
OpenAI tal cual. Solo los demás modelos viajan dentro del chat.
"""
from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import httpx
import pytest

from app import llm as llm_mod
from app import main
from app.config import MODELO_QUE_OYE
from app.llm import LlmExhausted, LlmPorElCrm, OpenAiLlm, es_modelo_de_transcripcion
from app.profile import ProfileProvider
from app.state import InboundMessage
from app.turn import run_turn
from tests.conftest import CRM_URL, IDENTITY, make_ctx, make_settings, mock_crm_basics

CHAT = f"{CRM_URL}/api/bot/llm/chat/completions"
TRANSCRIBIR = f"{CRM_URL}/api/bot/llm/audio/transcriptions"
OGG = b"OggS\x00\x02nota-de-voz-falsa"


def _perfil(model: str | None) -> dict:
    llm = {"path": "/api/bot/llm", "model": model} if model else None
    return {"profile": {"name": "Sofía"}, "kb": "", "resources": [], "llm": llm}


def _chat(texto: str) -> dict:
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 0,
        "model": "x",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": texto},
            }
        ],
    }


@pytest.fixture
def sin_backoff(monkeypatch):
    async def instantaneo(_segundos: float) -> None:
        return None

    monkeypatch.setattr(llm_mod, "asyncio", SimpleNamespace(sleep=instantaneo))


# ── Qué es un modelo de transcripción ─────────────────────────────────────


@pytest.mark.parametrize(
    "modelo",
    ["whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe", "whisper-large-v3",
     " GPT-4o-Mini-Transcribe ", "algo-nuevo-transcribe"],
)
def test_son_de_transcripcion(modelo):
    assert es_modelo_de_transcripcion(modelo)


@pytest.mark.parametrize(
    "modelo",
    ["", "gpt-4o-mini", "gpt-4o-mini-audio-preview", MODELO_QUE_OYE,
     "google/gemini-2.5-flash", "transcribe-raro"],
)
def test_no_son_de_transcripcion(modelo):
    assert not es_modelo_de_transcripcion(modelo)


# ── Qué camino toma OpenAiLlm ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "transcribe,base_url,por_chat",
    [
        ("whisper-1", None, False),
        ("gpt-4o-mini-transcribe", None, False),
        # Con base_url (el CRM, un proxy propio): el modelo de transcripción
        # sigue yendo al endpoint; el que no lo es, por el chat.
        ("whisper-1", "https://crm.test/api/bot/llm", False),
        ("gpt-4o-mini-transcribe", "https://crm.test/api/bot/llm", False),
        ("gpt-4o-mini-audio-preview", "https://crm.test/api/bot/llm", True),
        ("google/gemini-2.5-flash", "https://openrouter.ai/api/v1", True),
    ],
)
def test_el_camino_lo_decide_el_modelo(transcribe, base_url, por_chat):
    llm = OpenAiLlm("k", "gpt-4o-mini", transcribe_model=transcribe, base_url=base_url)
    assert llm._audio_por_chat is por_chat


# ── Pensando por el CRM ───────────────────────────────────────────────────


async def _transcribir_por_el_crm(respx_mock, settings, modelo_del_perfil):
    respx_mock.get(f"{CRM_URL}/api/bot/profile").mock(
        return_value=httpx.Response(200, json=_perfil(modelo_del_perfil))
    )
    ctx = make_ctx(settings)
    llm = main._llm_del_arranque(ctx.settings, ProfileProvider(ctx.crm))
    assert isinstance(llm, LlmPorElCrm)
    try:
        return await llm.transcribe(OGG, "audio/ogg", filename="nota-de-voz.ogg")
    finally:
        await ctx.crm.aclose()


@pytest.mark.parametrize("modelo", ["whisper-1", "gpt-4o-mini-transcribe"])
async def test_por_el_crm_con_openai_va_por_el_endpoint_multipart(respx_mock, modelo):
    transcribir = respx_mock.post(TRANSCRIBIR).mock(
        return_value=httpx.Response(200, json={"text": "quiero agendar el martes"})
    )
    chat = respx_mock.post(CHAT).mock(return_value=httpx.Response(200, json=_chat("x")))
    settings = make_settings(llm_api_key="", llm_transcribe_model=modelo)

    texto = await _transcribir_por_el_crm(respx_mock, settings, "gpt-4o-mini")

    assert texto == "quiero agendar el martes"
    assert chat.call_count == 0  # el audio NO viaja dentro de un chat
    pedido = transcribir.calls[0].request
    assert pedido.headers["authorization"] == f"Bearer {settings.crm_bot_api_key}"
    assert pedido.headers["content-type"].startswith("multipart/form-data; boundary=")
    cuerpo = pedido.content
    # El binario va TAL CUAL (nada de base64), con su nombre y su tipo: OpenAI
    # deduce el formato de la extensión.
    assert OGG in cuerpo
    assert b'name="file"; filename="nota-de-voz.ogg"' in cuerpo
    assert b"Content-Type: audio/ogg" in cuerpo
    assert b'name="model"\r\n\r\n' + modelo.encode() in cuerpo
    assert b'name="language"\r\n\r\nes' in cuerpo


async def test_por_el_crm_sin_modelo_en_el_perfil_usa_el_endpoint(respx_mock):
    """Sin `llm` en el perfil piensa con LLM_MODEL (gpt-4o-mini por defecto)."""
    transcribir = respx_mock.post(TRANSCRIBIR).mock(
        return_value=httpx.Response(200, json={"text": "hola"})
    )
    settings = make_settings(llm_api_key="", llm_model="gpt-4o-mini")
    assert await _transcribir_por_el_crm(respx_mock, settings, None) == "hola"
    assert transcribir.call_count == 1


async def test_por_el_crm_con_openrouter_se_oye_por_chat(respx_mock):
    """OpenRouter no tiene endpoint de transcripción: MODELO_QUE_OYE por chat."""
    transcribir = respx_mock.post(TRANSCRIBIR).mock(return_value=httpx.Response(404))
    chat = respx_mock.post(CHAT).mock(
        return_value=httpx.Response(200, json=_chat("precio del curso"))
    )
    settings = make_settings(llm_api_key="", llm_transcribe_model="gpt-4o-mini-transcribe")

    texto = await _transcribir_por_el_crm(respx_mock, settings, "z-ai/glm-5.3")

    assert texto == "precio del curso"
    assert transcribir.call_count == 0
    enviado = json.loads(chat.calls[0].request.content)
    assert enviado["model"] == MODELO_QUE_OYE
    assert any(p["type"] == "input_audio" for p in enviado["messages"][0]["content"])


async def test_por_el_crm_un_modelo_que_oye_va_por_chat(respx_mock):
    chat = respx_mock.post(CHAT).mock(return_value=httpx.Response(200, json=_chat("hola")))
    settings = make_settings(llm_api_key="", llm_transcribe_model="google/gemini-2.5-flash")
    assert await _transcribir_por_el_crm(respx_mock, settings, "z-ai/glm-5.3") == "hola"
    assert json.loads(chat.calls[0].request.content)["model"] == "google/gemini-2.5-flash"


async def test_por_el_crm_el_endpoint_caido_degrada(sin_backoff, respx_mock):
    """Un CRM viejo sin el reenvío del endpoint: LlmExhausted, no un texto roto."""
    transcribir = respx_mock.post(TRANSCRIBIR).mock(
        return_value=httpx.Response(404, json={"error": {"code": "not_found"}})
    )
    with pytest.raises(LlmExhausted):
        await _transcribir_por_el_crm(
            respx_mock, make_settings(llm_api_key=""), "gpt-4o-mini"
        )
    assert transcribir.call_count == 2


# ── Con llave propia y LLM_BASE_URL ───────────────────────────────────────


async def test_proxy_propio_con_modelo_de_transcripcion_usa_el_endpoint(respx_mock):
    ruta = respx_mock.post("https://proxy.test/v1/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "buenas"})
    )
    s = make_settings(
        llm_api_key="sk-propia",
        llm_base_url="https://proxy.test/v1",
        llm_transcribe_model="gpt-4o-mini-transcribe",
    )
    assert s.modelo_de_transcripcion == "gpt-4o-mini-transcribe"
    llm = main._llm_del_arranque(s, None)
    assert await llm.transcribe(OGG, "audio/ogg") == "buenas"
    assert ruta.calls[0].request.headers["authorization"] == "Bearer sk-propia"


# ── El camino por chat: un rechazo del formato se dice en el log ──────────


async def test_ogg_rechazado_por_chat_lo_dice_el_log(sin_backoff, respx_mock, caplog):
    respx_mock.post("https://prov.test/chat/completions").mock(
        return_value=httpx.Response(
            400,
            json={"error": {"message": "Invalid value: 'ogg'. Supported: wav, mp3",
                            "type": "invalid_request_error"}},
        )
    )
    llm = OpenAiLlm("k", "gpt-4o-mini", transcribe_model="gpt-4o-mini-audio-preview",
                    base_url="https://prov.test")
    with caplog.at_level(logging.WARNING, logger="nea.llm"), pytest.raises(LlmExhausted):
        await llm.transcribe(OGG, "audio/ogg; codecs=opus")
    explicacion = [r.getMessage() for r in caplog.records if "wav y mp3" in r.getMessage()]
    assert explicacion and "ogg" in explicacion[0]
    assert "gpt-4o-mini-transcribe" in explicacion[0]


async def test_mp3_rechazado_no_culpa_al_formato(sin_backoff, respx_mock, caplog):
    respx_mock.post("https://prov.test/chat/completions").mock(
        return_value=httpx.Response(400, json={"error": {"message": "otra cosa"}})
    )
    llm = OpenAiLlm("k", "m", transcribe_model="oye", base_url="https://prov.test")
    with caplog.at_level(logging.WARNING, logger="nea.llm"), pytest.raises(LlmExhausted):
        await llm.transcribe(b"ID3", "audio/mpeg")
    assert not [r for r in caplog.records if "wav y mp3" in r.getMessage()]


# ── El turno entero: la nota de voz llega como texto al modelo ────────────


async def test_turno_con_nota_de_voz_por_el_crm(respx_mock):
    rutas = mock_crm_basics(respx_mock)
    rutas["media"].mock(
        return_value=httpx.Response(
            200, content=OGG, headers={"content-type": "audio/ogg; codecs=opus"}
        )
    )
    respx_mock.get(f"{CRM_URL}/api/bot/profile").mock(
        return_value=httpx.Response(200, json=_perfil("gpt-4o-mini"))
    )
    transcribir = respx_mock.post(TRANSCRIBIR).mock(
        return_value=httpx.Response(200, json={"text": "¿cuánto cuesta la consulta?"})
    )
    chat = respx_mock.post(CHAT).mock(
        return_value=httpx.Response(200, json=_chat("La consulta cuesta lo que diga el negocio."))
    )
    ctx = make_ctx(make_settings(llm_api_key="", llm_transcribe_model="gpt-4o-mini-transcribe"))
    ctx.profile = ProfileProvider(ctx.crm)
    ctx.llm = main._llm_del_arranque(ctx.settings, ctx.profile)
    try:
        await run_turn(
            ctx,
            IDENTITY,
            [
                InboundMessage(
                    wa_message_id="wamid.voz",
                    identity=IDENTITY,
                    type="audio",
                    media_id="media-1",
                    media_mime="audio/ogg; codecs=opus",
                    media_voice=True,
                )
            ],
        )
    finally:
        await ctx.crm.aclose()

    assert transcribir.call_count == 1
    assert b'filename="nota-de-voz.ogg"' in transcribir.calls[0].request.content
    # El modelo que conversa recibe la transcripción, no el audio.
    conversacion = json.dumps(
        json.loads(chat.calls[0].request.content)["messages"], ensure_ascii=False
    )
    assert "cuánto cuesta la consulta" in conversacion
    assert "input_audio" not in conversacion
    assert rutas["messages"].call_count >= 1
    assert rutas["handoff"].call_count == 0
