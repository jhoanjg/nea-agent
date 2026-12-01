-- 010_cerrada_por.sql — por qué quedó `cerrada` la conversación.
-- Valores: 'handoff:<motivo del catálogo del CRM>' (cliente, modelo, error,
-- hostilidad…), 'handoff:sin_respuesta', 'booked', 'route_out', 'sin_rumbo'.
-- NULL = abierta, o cerrada antes de esta migración (motivo desconocido).
-- Sirve para una sola cosa: cuando el CRM le devuelve la conversación a la IA
-- tras un handoff, la fase vuelve a descubrimiento y el seguimiento funciona
-- otra vez. Una cerrada por hostilidad, cita, route_out o sin rumbo no se
-- reabre por esto. Idempotente.

ALTER TABLE bot_conversation
  ADD COLUMN IF NOT EXISTS cerrada_por TEXT;
