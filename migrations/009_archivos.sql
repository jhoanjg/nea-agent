-- 009_archivos.sql — los archivos del negocio que el agente manda (imágenes y
-- PDF que el dueño subió al CRM; herramienta `enviar_archivo`).
--
-- `archivos_enviados`: los ids que ya salieron en esta conversación. El agente
-- no manda dos veces el mismo salvo que el cliente lo pida, y eso no se le
-- puede dejar a la memoria del modelo: el historial que ve es una ventana.
-- Se vacía con el /reset de pruebas, como el resto del estado.
--
-- `pending_send.archivo_id`: un archivo que no salió en el turno (red caída)
-- entra a la misma cola de «jamás se descarta» que el texto. Cadena vacía = un
-- mensaje de texto, que es todo lo que había antes; `content` es entonces el
-- pie de foto (o vacío). Idempotente.

ALTER TABLE bot_conversation
  ADD COLUMN IF NOT EXISTS archivos_enviados TEXT[] NOT NULL DEFAULT '{}';

ALTER TABLE pending_send
  ADD COLUMN IF NOT EXISTS archivo_id TEXT NOT NULL DEFAULT '';
