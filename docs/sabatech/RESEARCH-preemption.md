# Investigación: preempción en el motor ninfer (30-nov-2026)

Contexto: en producción CONFIG E se observó decode de 0,6-2 tok/s mientras una lane
prefilla un prompt de 200K tokens (~4 min de prefill). El contrato actual del motor es
FIFO sin preempción (docs/maintainer/concurrent-inference-architecture.md §2.4). Este
documento resume el mapeo del scheduler y los tres diseños evaluados.

## Hallazgo central

**El interleave (diseño A) YA ESTÁ IMPLEMENTADO**: flag experimental
`--prefill-decode-rounds N` (1..64, default 1; `include/ninfer/types.h:163-165`,
`serve_options.cpp:295-298`, doc §7.3). El bucle del executor
(`concurrent_executor.h:1271-1283`) alterna: N decode-rounds de TODAS las lanes
ready entre cada chunk de prefill de 2048 tokens.

Con N=1: chunk de prefill ~2,4 s de GPU vs decode-round de ~30-60 ms → duty cycle de
decode ~2% → 0,6-2 tok/s agregados durante prefills largos. Exactamente el síntoma
observado en producción. **No es falta de preempción: es el default del interleave.**

## Los tres diseños evaluados

| Diseño | Esfuerzo | Efecto sobre el síntoma | Veredicto |
|---|---|---|---|
| **A. Interleave** (`--prefill-decode-rounds N`) | **Cero código** — flag existente, cubierto por tests (`test_concurrent_executor.cpp:713-800`) y bench (`bench_concurrency.cpp:72,256`), declarado experimental en §7.3 | Decode fluye durante prefills largos (N rondas por chunk); el TTFT del prompt grande crece proporcionalmente | **RECOMENDADO** — cualificar en producción con N=8-16 |
| B. Suspensión mid-prefill (checkpoint + liberación de páginas + resume) | Alto: todas las piezas existen separadas (`PrefixCheckpoint` GDN+hidden, `export_pages`/`import_page_prefix`, `trim/cancel_unmapped_entitlement`) pero nadie las ha combinado mid-flight; requiere nuevo `ReusePath::ResumePrefill`, lease `RequestMemory` por-lane, re-contabilidad de admission (`admission_policy.h:44-70`) y reescritura de §2.4/§2.5 (que prohíben preempción explícitamente) | Aislaría TTFT de prefills encolados entre sí | Diseño futuro solo si A no basta |
| C. Prioridad en ingress FIFO | Bajo-medio (campo de prioridad en `Request`, reordenar `try_admit_one:940` + backfill 1009-1069, contratos §2.9/§5.1/§5.3) | **No resuelve el síntoma**: la cola ordena ADMISIONES; el hambre es decode-vs-prefill dentro de la GPU | Descartado para este caso |

## Recomendación operativa

1. Añadir `--prefill-decode-rounds 8` (o 16) al unit de producción y medir: el decode
   deja de morirse durante los prefills de 100-205K de las sesiones agénticas; el coste
   es el TTFT del prompt largo (~+N×30-60 ms por chunk de 2048 → +3-8% por N=8).
2. Declarar el valor elegido en el doc de arquitectura tras cualificar (§7.3 ya lo
   marca experimental).
3. (B) queda como línea de diseño si además se quiere proteger el TTFT entre prefills
   grandes encolados entre sí; requiere reescribir §2.4/§2.5 y validación de
   recomputación exacta del sufijo.

## Detalle del mapeo (referencias)

- Bucle del executor: `src/runtime/engine/concurrent_executor.h:1241-1316`; decisión
  prefill/decode: 1271-1283; un solo prefill-owner: `prefill_lane_` (1335, §2.5).
- Chunked prefill: `program_impl.h:2749-3060`; quantum en 2842-2845; cursor 2918.
- Checkpoints mid-prefill (GDN+hidden, condicionados): 2846-2864, 2924-2930;
  presupuesto 2 GiB/lane en `program.h:140` + `request_plan_impl.h:120-123`.
- Archivo KV completo solo post-completion (`retained`): `archive_prefix` 1428-1500;
  restore exacto 1502-1552.
- Liberación de páginas mid-flight es mecánicamente posible
  (`trim_pages`/`cancel_unmapped_entitlement`, paged_kv_cache.cpp:413-443) pero la
  contabilidad de admission está congelada (executor:355, 892; ~600-649).
- Ingress FIFO: `pending_` deque (executor:1331), cabeza en `try_admit_one:940`; único
  bypass = protected-head backfill (`admission_policy.h:13-17`).

## Observación de producción (30-nov noche)

Bajo carga agéntica real (prompts de 107K-205K con tool_calls), el prefix-cache del
perfil QUASAR restauró 204.501 tokens en una petición (`restore_prefix_checkpoint`,
TTFT 91 s frente a ~4 min de prefill frío). Además, con `--volta-fast-decode` activo
se observaron activaciones de checkpoint (`restore_prefix_checkpoint` y
`restore_response_checkpoint`) que no aparecen con la flag apagada — interacción a
aislar con un experimento de un solo arranque.

## Decisión de producción (30-nov noche, orden Joker)

`--prefill-decode-rounds 8` aplicado al unit de producción CONFIG E tras el incidente
de hambre de decode con prefills agénticos de 107K-205K. Pendiente de cualificación
con la matriz del harness en la siguiente ventana de medida.
