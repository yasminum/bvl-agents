# PLAN MAESTRO & AUDITORÍA ADVERSARIAL: ENJAMBRE CUANTITATIVO BVL

---

## 1. RESUMEN EJECUTIVO & TAXONOMÍA DEL SISTEMA

El sistema implementa una **Arquitectura Multi-Agente Asimétrica y Adversarial** para la toma de decisiones sistemáticas (COMPRAR, VENDER, HOLD) en la **Bolsa de Valores de Lima (BVL)**. Combina un motor determinista de extracción de mercado (*Data Steward*), dos analistas generativos divergentes (*Technical* y *Macro/News*), un censor adversarial estricto (*Adversarial Critic / Red Team*) y un ejecutor con guardrail de liquidez (*Portfolio Manager*).

```mermaid
flowchart TD
    subgraph Data Layer [Capa Determinista - Cero LLM]
        DS[Data Steward] -->|yfinance / Yahoo API| MKT[Tickers BVL .LM: ALICORC1, BACKUSI1, BVN, CREDITC1, SCCO]
        MKT --> DS
        DS -->|Fallback sintético si falla red| GBM[Geometric Brownian Motion Calibrado]
        DS -->|Snapshot Estandarizado| BUS((Message Bus / Context))
    end

    subgraph Debate Layer [Capa Cognitiva Heterogénea]
        BUS --> TA[Technical Analyst<br/>RSI14, MACD, SMA50/200]
        BUS --> NA[Macro & News Analyst<br/>PEN/USD, Cobre, SMV, Noticias]
        TA -->|Tesis Técnica| CRIT[Adversarial Critic / Red Team]
        NA -->|Tesis Contextual| CRIT
        CRIT -->|Ataques Lógicos & RTR Score| PM[Portfolio Manager]
    end

    subgraph Execution & Audit [Capa de Mitigación de Riesgos]
        PM -->|Consenso o Fallback| DEC{¿Fallo o Discrepancia?}
        DEC -->|Sí| GR[Guardrail Activo: HOLD Obligatorio]
        DEC -->|No| SIG[Señal: COMPRAR / VENDER / HOLD]
        GR --> LOG[Auditoría: Linear GraphQL + CSV Local]
        SIG --> LOG
        SIG --> BT[Backtest Engine: Comisión SAB 0.8% + CAVALI]
    end
```

---

## 2. REVISIÓN ADVERSARIAL ARCHIVO POR ARCHIVO (FILES & IMPACT AUDIT)

A continuación se audita cada archivo existente en la base de código contra principios cuantitativos de primer orden.

| Archivo | Rol Actual | Vulnerabilidad Detectada (Red Team) | Mitigación Implementada / Propuesta |
| :--- | :--- | :--- | :--- |
| `data/steward.py` | Extracción de datos e indicadores técnicos. | **Riesgo de Liquidez y Asincronía:** Los cierres `.LM` en Yahoo Finance a menudo presentan desfases de liquidación o falta de volumen diario. No filtra por *Average Daily Volume (ADV)*. | Agregar filtro de liquidez mínima (ej. ADV > S/ 50,000). Si no hay volumen, forzar spread artificial del 1.5%. |
| `agents/roles.py` | Definición de prompts y esquemas JSON. | **Sesgo de Anclaje y Alucinación:** El `news_analyst` sin feed RAG en vivo tiende a declarar neutralidad o asumir correlaciones lineales simples (ej. "cobre sube = mineras suben"). | Inyectar prompt de penalización severa por inferencia sin fuente explícita. El analista macro debe declarar "HECHO AUSENTE" si el snapshot no trae noticias validadas. |
| `agents/gemini_client.py` | Cliente HTTP puro para Google AI Studio. | **Rate Limit HTTP 429 & Parsing Failure:** Falla ante caídas intermitentes de red si no hay reintento exponencial con jitter. | Implementar backoff exponencial (20s, 60s) y límite de seguridad `GEMINI_MAX_CALLS` para blindar la cuota gratuita. |
| `agents/offline_brain.py` | Motor determinista sin API para pruebas. | **Sobreajuste Heurístico:** Reglas rígidas de RSI (<40 compra, >68 venta) no reflejan mercados con tendencia fuerte (*trend-following regime*). | Incorporar validación de régimen de mercado: en tendencia alcista (SMA50 > SMA200), RSI sobrecomprado no es señal de venta sino de momentum. |
| `backtest/engine.py` | Simulación vectorial de retornos y comisiones. | **Look-Ahead Bias & Slippage Omisión:** Usa el precio de cierre de la misma barra para ejecutar, lo cual es irrealizable en subasta de cierre BVL. | Ejecutar al precio de apertura del día siguiente ($t+1$) o aplicar *half-spread penalty* (0.3% adicional). |
| `reporting/linear_reporter.py` | Auditoría de decisiones vía Linear GraphQL. | **Dependencia Bloqueante:** Si falla la mutación GraphQL por timeout o token inválido, podría interrumpir el pipeline. | Aislar la llamada en bloque `try/except` desacoplado que caiga de inmediato al CSV local sin arrojar excepción. |
| `main.py` & `demo_backtest.py` | Orquestación CLI y visualización. | **Ausencia de Interfaz Ejecutiva:** Los ejecutivos y compradores de PoC rechazan interfaces de consola negra (`CMD`). | Implementar `app_dashboard.py` (Streamlit / Generative UI) con panel en vivo, velas, métricas y burbujas de debate. |

---

## 3. LAS TRES ITERACIONES ADVERSARIALES SISTEMÁTICAS

### Iteración 1: Fricción Cuantitativa, Microestructura y Liquidez BVL

> [!WARNING]
> **Ataque de la Realidad Cuantitativa:**
> La BVL no es el NYSE ni el Nasdaq. Es un mercado de frontera/emergente caracterizado por:
> 1. **Iliquidez Extrema:** Solo 5 a 8 acciones mueven el 85% del volumen diario (Credicorp, Southern Copper, Ferreyros, Alicorp, Volcan, BVN).
> 2. **Spreads Bid-Ask Gigantescos:** Frecuentemente entre 0.8% y 2.5% en acciones secundarias.
> 3. **Estructura de Comisiones Letal:**
>    - Comisión SAB: 0.25% - 0.75% por tramo.
>    - Contribución BVL: 0.0075%.
>    - Fondo de Garantía y CAVALI: ~0.05%.
>    - Retención SMV e IGV (18%) sobre comisiones.
>    - **Costo total ida y vuelta (round-trip): ~1.6% a 2.2%**.

* **Resultado del Ataque:** Si el enjambre opera con alta rotación (*high turnover*), las comisiones devorarán el 100% del alfa.
* **Solución Sistémica en el Código:**
  - `long_only=True` obligatorio (las ventas en corto en la BVL requieren préstamo de valores casi inexistente para minoristas).
  - Penalización por cambio de posición: el Portfolio Manager solo cambia de posición si el diferencial de confianza es superior a 25 puntos y el retorno proyectado supera 3 veces el costo de transacción ($E[R] > 3 \times C_{sab}$).
  - Frecuencia rebalanceada: decisiones mensuales o trimestrales, reduciendo el turnover anual a menos de 4 operaciones por ticker.

---

### Iteración 2: Topología Multi-Agente, Antialucinación y Fusión Heterogénea

> [!CAUTION]
> **Ataque de Colusión y Alucinación LLM:**
> 1. **Pensamiento de Grupo (Groupthink):** Cuando múltiples agentes dialogan secuencialmente, el segundo tiende a alinearse cortésmente con el primero (*sycophancy bias*).
> 2. **Invención Numérica:** Los LLMs sin restricciones alucinan soportes, PER ratios o precios objetivos inexistentes para justificar una tesis.

* **Estructura Adversarial de Ruptura (Red Team Protocol):**
  - **Aislamiento de Entradas:** Ni el *Technical Analyst* ni el *News Analyst* ven las salidas del otro. Producen tesis de manera aislada y paralela.
  - **Función de Pérdida del Censor:** El *Adversarial Critic* tiene como único objetivo desmantelar las tesis previas. Si el analista técnico usa un solo oscilador sin confirmación de volumen, el crítico penaliza el RTR (*Real-Time Robustness*) a menos de 40/100.
  - **Guardrail Automático de Liquidez (HOLD Fallback):** Si el RTR cae por debajo de 40, o si hay contradicción entre técnico y macro sin resolución concluyente, el Portfolio Manager ejecuta **HOLD por diseño**. Proteger el capital es prioritario frente a operar sin convicción.

---

### Iteración 3: Viabilidad Comercial del PoC en 1 Día (Venta & Demostración)

> [!IMPORTANT]
> **Ataque de Adopción Comercial:**
> Los fondos de inversión, *family offices* peruanas o clientes corporativos no compran código suelto ni promesas teóricas. Si la demo requiere configurar entornos complejos de terminal o esperar 45 segundos por pantalla, la venta fracasa en los primeros 3 minutos.

* **Estrategia de Demostración Inmediata (Zero-Cost / High-Impact):**
  - **Modo Offline Determinista:** Permite grabar videos y ejecutar la demo en vivo ante el cliente con **cero latencia**, **cero riesgo de caída de API** y **cero consumo de cuota**.
  - **Modo Live con Gemini Flash:** Para demostrar que el enjambre piensa autónomamente frente a preguntas ad-hoc del cliente.
  - **Dashboard Visual Reactivo (`app_dashboard.py`):** Interfaz en Streamlit con diseño oscuro institucional, gráficos interactivos de velas y panel de debate estilo chatroom de agentes.

---

## 4. MATRIZ DE HERRAMIENTAS: PAGO VS GRATUITAS (OPTIMIZACIÓN MÁXIMA)

El usuario cuenta con suscripciones activas y acceso a múltiples plataformas. Esta es la asignación óptima de roles para costo y eficiencia:

| Herramienta / Modelo | Estado Actual | Rol Óptimo en el Proyecto | Costo Marginal |
| :--- | :--- | :--- | :--- |
| **Google Antigravity** | De Pago / Pro | **IDE & Orquestador Central:** Edición, terminal, swarm management, control de git y generación de UI visual. | \$0 adicional |
| **Gemini 2.5 / 1.5 Flash** (Google AI Studio) | Gratuito (API Key) | **Motor de Inferencia del Enjambre:** 15 RPM, 1500 RPD gratuitos. Procesa los 4 roles de debate en tiempo real sin gastar un centavo. | \$0.00 |
| **Claude (Sonnet 3.7 / Opus)** | De Pago (\$20) | **Comité de Inversiones / CIO Supremo:** Se reserva para emitir el dictamen mensual consolidado del portafolio o auditoría de prompts. | Ya cubierto |
| **Kimi 3 (Moonshot AI)** | De Pago | **Analista Macro & Extracción de Hechos de Importancia (SMV):** Su ventana de contexto masivo y razonamiento largo lo hacen ideal para procesar memorias anuales completas de BVL y notas de estados financieros. | Ya cubierto |
| **GLM (Zhipu AI)** | De Pago / Muy Barato | **Agente Secundario de Sentimiento & Cobertura Masiva:** Análisis de noticias de fuentes peruanas (Gestión, Semana Económica, BCR). | Fracciones de centavo |
| **Linear** | Plan Free | **Registro Inmutable de Auditoría:** Cada decisión genera un *Issue* con su debate, métricas y nivel de confianza. | \$0.00 |
| **Yahoo Finance (`yfinance`)** | Gratuito | **Alimentación de Tickers `.LM`:** Precios históricos y diarios de acciones líquidas peruanas. | \$0.00 |
| **Streamlit / Dashboard Local** | Gratuito | **Interfaz Gráfica de Venta (PoC):** Permite correr el sistema en `localhost:8501` con control total. | \$0.00 |

### ¿Qué son Mesh y Buzz en este contexto?
- **Agentic Mesh (Malla de Agentes):** Es el protocolo de interconexión donde agentes con diferentes modelos (Claude para estrategia, Kimi para lectura de balances, Gemini Flash para velocidad) dialogan mediante interfaces estandarizadas (JSON-RPC o REST) sin acoplamiento rígido.
- **Message Buzz / Event Bus:** Es el canal de eventos (implementado localmente con colas en memoria o WebSockets) que emite cada argumento del debate en vivo hacia la pantalla del cliente mientras se genera.

---

## 5. GUION COMERCIAL DE VENTA (5 MINUTOS ANTE INVERSIONISTAS / CLIENTES)

* **Minuto 0:00 - 1:00 (El Problema):**
  *"Gestionar capital en la Bolsa de Valores de Lima es ineficiente: los analistas humanos sufren sesgos emocionales, la liquidez es baja y los costos de transacción perdonan poco. Si un gestor opera sin disciplina, las comisiones de la SAB destruyen el retorno."*
* **Minuto 1:00 - 2:00 (La Solución - El Enjambre):**
  *"Hemos construido el primer Enjambre Cuantitativo Multi-Agente para la BVL. No es un simple bot de indicadores. Son 5 agentes con roles especializados: un Data Steward que audita la calidad de los datos, analistas técnicos y macro que compiten entre sí, y un Auditor Adversarial (Red Team) cuyo único trabajo es destruir las tesis débiles antes de arriesgar un solo sol."*
* **Minuto 2:00 - 3:30 (Demostración en Vivo en `app_dashboard.py`):**
  *(Mostrar la pantalla del Dashboard)*
  *"Observen Alicorp (ALICORC1.LM). El analista técnico propone compra por RSI bajo. Inmediatamente el Adversarial Critic contraataca: 'Alerta: divergencia bajista con respecto a la media de 200 días y falta confirmación de volumen institucional'. El Portfolio Manager evalúa la crítica y activa el guardrail de seguridad: ejecuta HOLD. Cero operaciones impulsivas. Cero capital destruido."*
* **Minuto 3:30 - 4:15 (Trazabilidad & Compliance):**
  *"Cada segundo de debate y cada número queda registrado en Linear y en CSV inmutable. Auditoría de grado institucional lista para el comité de riesgos."*
* **Minuto 4:15 - 5:00 (Cierre y Llamado a la Acción):**
  *"El sistema está operativo hoy mismo. Podemos conectar este enjambre a las carteras de su SAB o family office para generar alertas de rebalanceo semanal con costo de infraestructura cercano a cero."*

---

## 6. CRONOGRAMA DE EJECUCIÓN EN 1 DÍA (0 A VENTA)

```
09:00 - 10:30 | INFRAESTRUCTURA Y ENTORNO
  ├── Activar virtualenv (.venv) en Antigravity
  ├── Instalar requirements (yfinance, pandas, streamlit, requests)
  └── Validar conectividad de tickers BVL (.LM)

10:30 - 12:30 | CALIBRACIÓN DEL MOTOR Y GUARDRAILS
  ├── Ejecutar main.py --offline para verificar tubería sin latencia
  ├── Configurar GEMINI_API_KEY en .env para modo en vivo
  └── Probar el Red Team y el guardrail de HOLD ante datos inconsistentes

12:30 - 14:00 | ALMUERZO & REVISIÓN ADVERSARIAL
  └── Simulación de escenarios de estrés (COVID crash, crisis política PEN/USD)

14:00 - 16:30 | DESPLIEGUE DEL DASHBOARD VISUAL
  ├── Levantar app_dashboard.py en Streamlit (.venv\Scripts\streamlit run app_dashboard.py)
  ├── Ajustar sliders de comisiones SAB (0.8%)
  └── Generar capturas de curvas de equity y debate de agentes

16:30 - 18:00 | EMPAQUETADO COMERCIAL & DEMO REHEARSAL
  ├── Simulación del pitch de 5 minutos
  ├── Exportación del log de auditoría a CSV y Linear
  └── Presentación final lista para clientes
```
