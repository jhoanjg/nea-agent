# Informe: enviar archivos del negocio (`enviar_archivo`)

Rama `feat/enviar-archivo` (sin push y sin tocar `main`). Commits: `de9f01f`…`034de0a` y el de este informe.

## Qué hace

- **Perfil** (`app/profile.py`): `BusinessProfile.archivos` sale de la llave
  `archivos` de `GET /api/bot/profile`. Si la llave falta o no es lista, queda
  vacía. Se descartan las entradas sin `id`, sin `nombre`, con un `tipo` que no
  sea `imagen`/`documento` o con un id repetido.
- **CRM** (`app/crm.py`): `send_file(conversationId, archivoId, text?)` →
  `POST /api/bot/messages`. Si no hay texto, la llave `text` no viaja. Un 200 o
  201 es éxito. Un 404 se vuelve `CrmConflict("archivo_no_encontrado")` (o el
  código que venga en el sobre), y los 409 y demás 4xx se vuelven
  `CrmConflict(código)`: ninguno se reintenta. Red, 5xx y 429 dan
  `CrmUnreachable`.
- **Herramienta** (`app/tools.py`): `enviar_archivo(archivo_id, texto?, reenviar?)`,
  con la clave `archivos` en `CLAVE_DE_HERRAMIENTA`. Se ofrece solo si se
  cumplen tres cosas: el perfil trae archivos, `permite("archivos")` y el CRM
  tiene `supports_archivos is True`. El `enum` lista solo los ids del perfil y
  la descripción muestra nombre, tipo, cuándo usarlo y `[ya enviado]`.
  - El id se valida antes de cualquier viaje al CRM. También se acepta el
    nombre exacto, que se resuelve al id real. Un id inventado devuelve
    `archivo_desconocido` sin llamar al CRM.
  - Un archivo ya enviado en la conversación devuelve `ya_enviado`, salvo con
    `reenviar=true`. En el mismo turno no se repite nunca.
  - Tope de 3 archivos por turno. El pie de foto pasa por `a_whatsapp` y se
    corta a 1000 caracteres.
  - Ante un «no» del CRM, el modelo recibe el motivo y la indicación «NO digas
    que se lo mandaste». Con `canal_sin_archivos` o `herramienta_apagada` la
    herramienta desaparece en el resto del turno.
  - Con la red caída hace 3 intentos (1 s y 2 s de espera) y luego encola en
    `pending_send` con `archivo_id`. El SenderWorker lo entrega con `send_file`.
- **Turno** (`app/turn.py`): un archivo enviado cuenta como respuesta, así que
  un texto final vacío no dispara corrección ni acuse. Si el texto final es
  igual al pie de foto, no se manda.
- **Prompt** (`app/prompt.py`, sin datos de ningún negocio): la sección
  «ARCHIVOS QUE PUEDES ENVIAR» lista cada archivo con nombre, tipo y
  descripción, y marca «YA SE LO ENVIASTE» en los que ya salieron. Sus reglas:
  - mandar un archivo solo cuando su descripción lo indique o el cliente lo pida;
  - no inventar archivos;
  - no repetir uno salvo que lo pidan;
  - acompañarlo de un texto breve;
  - no decir que se envió si la herramienta no respondió ok.

  Sin archivos, el prompt no cambia. No se relajó ningún NUNCA.
- **Estado**: migración aditiva `009_archivos.sql`, con
  `bot_conversation.archivos_enviados TEXT[]` y `pending_send.archivo_id TEXT`.
  `/reset` vacía la lista.
- **Cloud y ensayo**: no se ofrece. `BrainsCrmClient.supports_archivos = False`,
  `_perfil_desde_contexto` deja `archivos: []` y `send_file` en cloud rechaza
  sin hacer HTTP. `CrmDeEnsayo` lo declara de forma explícita (su
  `__getattr__` revienta) y trae un `send_file` simulado (evento `file`) por si
  cloud lo ofrece más adelante. El Laboratorio de la raíz (`conversation.test`)
  manda por el CRM como siempre, y es el CRM quien guarda sin enviar.

## Suposiciones sobre el contrato

1. `reenviar` (booleano opcional) es interno de Nea y no viaja al CRM. Lo
   agregué para poder cumplir «salvo que lo pidan».
2. No mando `dispatchId`/`dropIfSuperseded` en la raíz: el `send_message` de
   texto de la raíz tampoco los manda. Solo los manda cloud, que aquí no aplica.
3. Un 2xx con archivo se toma como entregado. Un 401 o 403 se trata como fallo
   genérico (se reintenta y se encola), igual que el texto.
4. Un 404 con cuerpo vacío también se lee como `archivo_no_encontrado`.
5. En el perfil, un `tipo` distinto de `imagen`/`documento` descarta el archivo.
6. Un archivo encolado cuenta como enviado al encolarlo, para que no se
   duplique. Si la cola lo abandona (409 o 24 h), queda marcado igual.

## Verificación

- `pytest`: 675 pasan, 31 se saltan y 1 falla. La falla es
  `test_pdf_parser_isolated_valid_and_corrupt`, que ya fallaba antes del cambio
  en este entorno y no tiene relación con él.
- `tests/test_archivos.py` (28 pruebas) cubre el parseo con y sin `archivos`,
  la herramienta ausente sin archivos, con la clave apagada y en cloud o
  ensayo, el id inventado sin llamada al CRM, los cuerpos exactos, 404 y los
  tres 409, que no se duplique, el reenvío, el pie de foto que no se repite, la
  cola y el SenderWorker, `/reset` y el Laboratorio.
- `tests/test_pg_store.py` corrió contra un Postgres real (base desechable,
  31/31), con un viaje nuevo de ida y vuelta de las columnas de la 009.
- mypy y ruff no dan ningún error nuevo frente a la base. El repo no fija
  linter.
- **Pendiente: prueba de comportamiento con el modelo real.** En este entorno
  no hay llave ni proxy de LLM. `scripts/autoprueba_archivos.py` deja listas
  4 conversaciones multi-turno (camino feliz e infeliz). Comprobé el arnés con
  un LLM falso; falta correrlo con `LLM_API_KEY`.
- Idea que no implementé: un candado para «te mandé el PDF» cuando no se llamó
  la herramienta, análogo a `afirma_agendado`.
- `.env.example` no cambia porque no hay variables nuevas.
