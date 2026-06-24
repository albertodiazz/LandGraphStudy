# Control de tokens en LangGraph

## Objetivo

El control de tokens nos permite llevar un registro del consumo del modelo para evitar sobrepasar límites como:

* Requests por segundo.
* Tokens permitidos por minuto.
* Costos excesivos por llamadas repetidas al modelo.
* Errores por rate limit, como respuestas HTTP `429`.

Este control es especialmente útil cuando el grafo usa herramientas mediante MCP, porque el flujo puede requerir varias llamadas al modelo en una misma ejecución.

---

## Contexto

En un agente con herramientas, el modelo no siempre responde directamente al usuario.

El flujo normal puede ser:

1. El usuario envía una instrucción.
2. El modelo analiza si necesita usar una herramienta.
3. Si necesita una herramienta, genera un `tool_call`.
4. El nodo de herramientas ejecuta la acción.
5. El resultado de la herramienta vuelve al modelo como `ToolMessage`.
6. El modelo genera una respuesta final.

Esto significa que una sola petición del usuario puede generar más de una llamada al LLM.

Ejemplo:

```text
Usuario
  ↓
llm_call
  ↓
tool_node
  ↓
llm_call
  ↓
Respuesta final
```

Por eso es importante controlar el consumo antes y después de llamar al modelo.

---

## Flujo general

```mermaid
graph TD
    A[__start__] --> B(prepare_input)
    B --> C(token_gate)
    C --> D(llm_call)
    D --> E(token_accounting)
    E --> G{should_continue}
    G -->|Sin tool calls| Z[__end__]
    G -->|Con tool calls| F(tool_node)
    F --> C
```

---

## Responsabilidad de cada nodo

### `prepare_input`

Prepara el mensaje inicial del usuario y lo agrega al historial como `HumanMessage`.

Este nodo ayuda a mantener un orden válido de mensajes para el modelo.

También evita errores donde el historial termina con un mensaje del asistente y se intenta volver a llamar al modelo sin haber agregado un nuevo mensaje del usuario o una respuesta de herramienta.

Ejemplo de error que ayuda a prevenir:

```text
Expected last role User or Tool but got assistant
```

Responsabilidades:

* Leer el input del usuario.
* Convertirlo en `HumanMessage`.
* Agregarlo al estado del grafo.
* Evitar duplicar el mismo mensaje dentro de la misma ejecución.

---

### `token_gate`

Valida si es seguro hacer una nueva llamada al modelo.

Este nodo se ejecuta antes de `llm_call`.

Como todavía no se conoce el consumo real de la próxima llamada, `token_gate` puede usar una estimación de tokens basada en:

* Historial actual.
* Longitud del prompt.
* Resultados previos de herramientas.
* Tokens máximos esperados para la respuesta.

Si el consumo estimado supera el límite configurado para la ventana actual, el nodo espera antes de continuar.

Responsabilidades:

* Revisar los tokens usados en la ventana actual.
* Estimar el consumo de la siguiente llamada.
* Decidir si se debe esperar.
* Continuar hacia `llm_call` cuando haya capacidad disponible.

Ejemplo conceptual:

```text
Si tokens_usados + tokens_estimados > limite_por_minuto:
    esperar hasta que la ventana libere capacidad
```

---

### `llm_call`

Ejecuta la llamada al modelo.

Este nodo recibe el historial de mensajes y llama al LLM con las herramientas disponibles.

El modelo puede hacer una de dos cosas:

1. Responder directamente al usuario.
2. Solicitar la ejecución de una herramienta mediante `tool_calls`.

Responsabilidades:

* Cargar o reutilizar las herramientas MCP.
* Asociar las herramientas al modelo.
* Enviar el historial al LLM.
* Capturar errores de la API.
* Devolver el mensaje generado por el modelo.

También es recomendable manejar errores como:

* `429`: límite de uso o demasiadas solicitudes.
* `400`: error en el orden de mensajes.
* Errores de conexión.
* Errores inesperados.

---

### `token_accounting`

Registra el consumo real de tokens después de `llm_call`.

Este nodo se ejecuta después de recibir una respuesta del modelo.

A diferencia de `token_gate`, aquí ya no se trabaja con estimaciones, sino con el consumo real reportado por el proveedor del modelo.

Responsabilidades:

* Leer `usage_metadata` del mensaje generado por el modelo.
* Registrar tokens de entrada.
* Registrar tokens de salida.
* Registrar tokens totales.
* Actualizar el consumo acumulado de la ventana actual.
* Guardar métricas en el estado del grafo.

Ejemplo de datos que puede registrar:

```text
input_tokens: 1200
output_tokens: 350
total_tokens: 1550
token_window_used: 8200
```

---

### `should_continue`

Decide si el flujo debe continuar hacia `tool_node` o terminar.

Este nodo revisa el último mensaje generado por el modelo.

Si el último mensaje contiene `tool_calls`, el flujo continúa hacia `tool_node`.

Si no contiene `tool_calls`, el flujo termina en `__end__`.

Responsabilidades:

* Revisar el último mensaje del historial.
* Detectar si existen llamadas a herramientas.
* Enviar el flujo a `tool_node` o a `END`.

Ejemplo conceptual:

```python
if last_message.tool_calls:
    return "tool_node"

return END
```

---

### `tool_node`

Ejecuta las herramientas solicitadas por el modelo mediante MCP.

Este nodo no llama directamente al LLM, por lo tanto no consume tokens de Mistral por sí mismo.

Sin embargo, los resultados de las herramientas se agregan al historial como `ToolMessage`.

Eso significa que, aunque `tool_node` no consuma tokens directamente, sus resultados sí pueden aumentar el consumo en la siguiente llamada a `llm_call`.

Responsabilidades:

* Leer los `tool_calls` generados por el modelo.
* Buscar la herramienta correspondiente.
* Ejecutar la herramienta mediante MCP.
* Convertir el resultado en `ToolMessage`.
* Agregar el resultado al historial.
