# Resumen técnico — Fase 3: Modelado y simulación del AC-30 modificado con nano-SiO2 (NIC-12)

> Archivo generado automáticamente por `simulacion_ac30_sio2.py`. Todas las cifras de este documento
> provienen de la ejecución del script; si se modifica un parámetro, vuelva a ejecutar el script.

## 1. Metodología (texto para el informe)

**Herramienta.** La simulación se implementó en Python 3 (NumPy, SciPy, Pandas y Matplotlib). El código
separa explícitamente cada parámetro en tres categorías: *dato publicado* (extraído de la matriz PRISMA,
Tabla 4 de la Fase 2, o de la línea base local), *parámetro derivado* (calculado a partir de datos publicados)
y *supuesto de diseño* (valor necesario sin fuente en los documentos del proyecto, que debe calibrarse con
ensayos del AC-30 nicaragüense). La tabla de trazabilidad completa se presenta en la Sección 5.

**Condición térmica.** Se adoptó la temperatura máxima del aire de Chinandega (38.3 °C; Castillo Peralta, 2023)
y la temperatura de pavimento a 20 mm derivada con el modelo SHRP/Superpave (61.0 °C; Huber, 1994). Las curvas
reológicas se evaluaron entre 55 °C y 75 °C.

**Módulo 1 — Reología Superpave con efecto de nanoescala.** La línea base del ligante se ancló en dos datos
publicados: G*/sen δ = 1.10 kPa a 64 °C (control VG-30 de Bhat & Mir, 2019, equivalente al AC-30) y la
viscosidad absoluta del AC-30 local a 60 °C, η0 = 300 Pa·s (Carrillo González & Chávez Chávez, 2017). A partir de
esta última se derivó Jnr3.2(60 °C) = t_carga/η0 = 3.33 kPa⁻¹, válido para un ligante
prácticamente newtoniano a esa temperatura. La dependencia térmica se modeló con un decaimiento exponencial
(β = ln2/6 °C⁻¹, supuesto: G*/sen δ se reduce a la mitad por grado PG). El efecto de la SiO2 se descompuso en:
(i) un refuerzo hidrodinámico volumétrico (Einstein, 1 + 2.5φv), y (ii) una rigidización interfacial
proporcional al área superficial efectiva A = φ·[(1−p)·S(d) + p·S(D_agl)], con S(d) = 6/(ρd). Para 15 nm,
S = 182 m²/g, coherente con el área BET publicada de 180–200 m²/g (Cheraghian et al., 2021;
Taherkhani & Afroozi, 2017). La fracción aglomerada p(φ) sigue una función logística centrada en 5.0 %
(Chen et al., 2021; Ezzat et al., 2016), con un ancho w = 0.757 % derivado como el que lleva el máximo de desempeño a la menor dosis
posible (4.02 %). Con el 50 % de aglomeración fijado en 5.0 %, ningún ancho coloca el pico por debajo de
≈4 %, por lo que el modelo reproduce el límite superior del óptimo publicado (3.0–4.0 %). Los coeficientes interfaciales
(k_G = 1.203e-03, k_J = 1.166e-03) se calibraron **únicamente** con Bhat & Mir (2019), el estudio con ligante más
equivalente al AC-30, y los demás estudios se reservaron para la validación.

**Módulo 2 — Deformación permanente viscoelástica.** Se empleó el modelo de Burgers de cuatro elementos
(Maxwell + Kelvin-Voigt; Alhelyani & Zhang, 2023), integrado numéricamente (SciPy, `solve_ivp`, LSODA) en dos
escalas: (2A) en el *ligante* se simuló el ensayo MSCR (AASHTO T 350; 10 ciclos de 1 s de carga a 3.2 kPa
y 9 s de recuperación) a 61 °C, con η1 = 1/Jnr3.2 y con E2, η2 derivados para que el módulo de pérdida del
Burgers reproduzca el G*/sen δ del Módulo 1; (2B) en la *mezcla*, bajo pulsos haversine de 0.1 s
(eje de 80 kN, presión de contacto de 0.70 MPa, 10 Hz) con 0.9 s de reposo. En los escenarios modificados,
η1 se escaló en proporción inversa a la reducción de Jnr3.2 y E1 en proporción al aumento de G*/sen δ. La
deformación viscosa del primer ciclo define el coeficiente *a* de la ley potencial ε_p = a·N^b (Kumar, 2025),
con b = 0.4 (supuesto) y b = 1 como cota conservadora (acumulación lineal del Burgers). La escala
absoluta se normalizó de modo que la línea base alcance la rodera terminal (12.5 mm en una carpeta de 50 mm)
con 10⁶ ESAL, de forma que los resultados se interpretan **en términos relativos** a la línea base.

**Validación.** (a) Validación independiente (hold-out): con el modelo calibrado solo con E01 se predijeron
los resultados de Cheraghian et al. (2021), Mohammed & Abed (2023), Sukhija et al. (2021) y Chen et al.
(2021, rueda de Hamburgo). (b) Validación cruzada *leave-one-out* sobre los 6 puntos con SiO2 como único
modificador. Los estudios híbridos (Kaur, 2022, con Sasobit; Lushinga et al., 2022, con caucho) se
graficaron como fuera del dominio y no entran en las métricas. Se reportan el MAPE, el R² y el RMSE.

**Análisis técnico-económico.** El sobrecosto por tonelada de mezcla se calculó como
kg_SiO2/t × precio + costo de dispersión, con un contenido de ligante del 5.5 %. El indicador de
costo-efectividad es el costo por ESAL relativo a la línea base, (C_mod/C_base)/(vida relativa), junto con
el precio de equilibrio de la SiO2 a partir del cual la modificación deja de ser rentable.

## 2. Resultados (texto para el informe)

**Reología a 61 °C.** El AC-30 sin modificar presenta G*/sen δ = 1.56 kPa y
Jnr3.2 = 3.74 kPa⁻¹ (nivel de tránsito S (estándar) según AASHTO M 332), con una
temperatura crítica continua de 64.8 °C (PG 64). Con 3.0 % de nano-SiO2 de 15 nm,
G*/sen δ sube a 2.60 kPa (+67 %) y Jnr3.2 baja a 1.99 kPa⁻¹
(-47 %), con lo que el ligante pasa al nivel H (pesado). Con 4.0 % los valores son
2.76 kPa (+77 %) y 1.82 kPa⁻¹ (-51 %). La temperatura crítica
continua se desplaza +4.5 °C (3 %) y +5.0 °C (4 %). Esto queda cerca del salto de un grado PG que reportan Bhat & Mir (2019) y
Fini et al. (2016), pero no lo alcanza con el valor de control central (1.1 kPa). Con la cota superior publicada
(1.2 kPa), la dosis de 3 % alcanza 70.0 °C. La simulación MSCR del Burgers reproduce
Jnr3.2 (1.98 kPa⁻¹ a 3 %) y muestra un aumento de la recuperación %R de
13.1 % a 16.3 %, cualitativamente coherente con Sukhija et al. (2021).

**Efecto de nanoescala.** Con la misma dosis de 3 %, la SiO2 micrométrica (1 µm, S = 2.7 m²/g)
solo aumenta G*/sen δ en +4.6 %, frente a +67 % para 15 nm (S = 182 m²/g). Casi toda la
mejora proviene del término interfacial (área superficial), no del volumétrico. El máximo de desempeño
se ubica en 4.02 %; entre 3 % y 4 % la ganancia adicional es de solo 10 puntos. Con 6 % la fracción aglomerada llega a 79 % y la mejora cae a
+39 % en G*/sen δ y -30 % en Jnr3.2.

**Ahuellamiento a 61 °C.** Para el mismo tránsito de referencia (10⁶ ESAL), la profundidad de rodera
disminuye 47 % con 3 % de nano-SiO2, 51 % con 4 %, 4 % con SiO2 micrométrica
y solo 30 % con 6 % aglomerado. La vida útil relativa por criterio de ahuellamiento
es de 4.8× (3 %) y 6.0× (4 %) con b = 0.4, y de 1.88× y 2.05× con la
cota lineal conservadora (b = 1). La predicción de reducción de rodera para las condiciones de Chen et al. (2021)
(4 %, 20 nm) es -42 %, frente al −38 % medido en la rueda de Hamburgo.
Es decir, el escalamiento directo ligante→mezcla sobrestima ligeramente el beneficio en mezcla.

**Validación.** Validación independiente (n = 4): MAPE = 9.4 %,
R² = 0.986, RMSE = 6.8 puntos porcentuales. Validación cruzada LOO (n = 6): MAPE = 9.1 %,
R² = 0.988, RMSE = 6.1 pp. El R² está inflado porque los datos combinan cambios positivos (G*/sen δ)
y negativos (Jnr, rodera); el MAPE es la métrica más informativa.

**Costo.** Con un precio base de 10 USD/kg, la dosis de 3 % requiere 1.65 kg de SiO2 por tonelada
de mezcla. El sobrecosto es de 18.0 USD/t (+15 %), unos 7,720 USD por km-carril de carpeta de
50 mm (429 t/km). Con 4 % el sobrecosto es de 23.5 USD/t (+20 %). El costo por ESAL relativo es
0.24 (3 %, b = 0.4) y 0.61 con la cota lineal: en ambos casos es menor que 1, así que la modificación
resulta costo-efectiva frente al criterio de ahuellamiento. El precio de equilibrio de la SiO2 (cota lineal, 3 %) es de
63 USD/kg.

**Limitaciones.** (1) β, los parámetros de Burgers de la mezcla, b y los costos son supuestos de diseño: deben
calibrarse con DSR/MSCR y ensayos de carga repetida del AC-30 local. (2) Se supone que la mejora relativa
es independiente de la temperatura y del envejecimiento (no se simula RTFO/PAV; el umbral de 2.2 kPa se
muestra solo como referencia). (3) La vida útil relativa considera solo el ahuellamiento; la fatiga y el
envejecimiento la limitarán. (4) Los puntos de validación son pocos (n = 4 a 6).

## 3. Tablas numéricas — escenarios a 61 °C

| Escenario | SiO2_% | d_nm | G*/senδ_61C_kPa | G*/senδ_64C_kPa | Jnr3.2_61C_1/kPa | Jnr3.2_MSCR_sim_61C | %R_MSCR_sim_61C | Nivel_transito_M332_61C | Tc_PG_continua_C | Grado_PG_sup | Rodera_Nref_mm | Reduccion_rodera_% | Vida_relativa_b0.40 | Vida_relativa_lineal_b1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 · AC-30 convencional (0 %) | 0 | 15 | 1.556 | 1.1 | 3.741 | 3.721 | 13.1 | S (estándar) | 64.8 | PG 64 | 12.5 | 0 | 1 | 1 |
| E2a · 3.0 % nano-SiO2 15 nm | 3 | 15 | 2.599 | 1.838 | 1.994 | 1.982 | 16.3 | H (pesado) | 69.3 | PG 64 | 6.66 | 46.7 | 4.83 | 1.88 |
| E2b · 4.0 % nano-SiO2 15 nm | 4 | 15 | 2.76 | 1.952 | 1.823 | 1.812 | 17.1 | H (pesado) | 69.8 | PG 64 | 6.09 | 51.3 | 6.03 | 2.05 |
| E2c · 3.0 % SiO2 micrométrica 1 µm | 3 | 1,000 | 1.627 | 1.15 | 3.578 | 3.559 | 13 | S (estándar) | 65.2 | PG 64 | 11.95 | 4.4 | 1.12 | 1.05 |
| E3 · 6.0 % nano-SiO2 aglomerada | 6 | 15 | 2.155 | 1.524 | 2.628 | 2.614 | 13.8 | S (estándar) | 67.6 | PG 64 | 8.78 | 29.7 | 2.42 | 1.42 |

### Sensibilidad de la vida útil relativa al exponente b

| b | E2a · 3.0 % nano-SiO2 15 nm | E2b · 4.0 % nano-SiO2 15 nm | E2c · 3.0 % SiO2 micrométrica 1 µm | E3 · 6.0 % nano-SiO2 aglomerada |
|---|---|---|---|---|
| 0.25 | 12.39 | 17.78 | 1.2 | 4.09 |
| 0.3 | 8.15 | 11 | 1.16 | 3.24 |
| 0.35 | 6.04 | 7.81 | 1.14 | 2.74 |
| 0.4 | 4.82 | 6.04 | 1.12 | 2.41 |
| 0.45 | 4.05 | 4.95 | 1.11 | 2.19 |
| 0.5 | 3.52 | 4.22 | 1.09 | 2.02 |
| 1 | 1.88 | 2.05 | 1.05 | 1.42 |

## 4. Validación

| ID | Estudio | Propiedad | Dosis_pct | d_nm | T_C | Observado_pct | Predicho_pct | Error_rel_pct | Uso | Nota |
|---|---|---|---|---|---|---|---|---|---|---|
| E01 | Bhat & Mir (2019) | ΔG*/senδ | 3 | 17.5 | 64 | 58 | 58 | -0 | Calibración | VG-30 PG 64-22 ≈ AC-30 |
| E01 | Bhat & Mir (2019) | ΔJnr3.2 | 3 | 17.5 | 64 | -42 | -42 | 0 | Calibración | VG-30 PG 64-22 ≈ AC-30 |
| E03 | Cheraghian et al. (2021) | ΔG*/senδ | 2.5 | 12 | 58 | 83 | 70.9 | -14.7 | Validación independiente | 1.12→2.05 kPa; óptimo 2–3 % (se usa 2.5 %, barra 2–3 %) |
| E04 | Sukhija et al. (2021) | ΔJnr3.2 | 3 | 15 | 64 | -49 | -46.7 | 4.7 | Validación independiente | VG-30/VG-40 |
| E08 | Mohammed & Abed (2023) | ΔG*/senδ | 4 | 25 | 64 | 52 | 48.5 | -6.8 | Validación independiente | Pen 40/50; T no reportada en la matriz (se asume 64 °C) |
| E02 | Chen et al. (2021) | Δ rodera (mezcla) | 4 | 20 | 60 | -38 | -42.4 | -11.6 | Validación independiente | Rueda de Hamburgo (mezcla) |
| E06 | Kaur (2022) | ΔG*/senδ | 3 | 20 | 64 | 65 | 51.2 | -21.2 | Fuera de dominio (híbrido) | Híbrido con Sasobit |
| E07 | Lushinga et al. (2022) | ΔJnr3.2 | 2 | 22.5 | 70 | -54 | -26 | 51.9 | Fuera de dominio (híbrido) | Híbrido con caucho |

**Validación cruzada LOO**

| ID | tipo | obs | pred |
|---|---|---|---|
| E01 | G | 58 | 66.2 |
| E01 | J | -42 | -41.1 |
| E03 | G | 83 | 73 |
| E04 | J | -49 | -44.4 |
| E08 | G | 52 | 53.2 |
| E02 | R | -38 | -43.5 |

## 4b. Análisis técnico-económico (precio base de SiO2)

| Escenario | Precio_SiO2 | USD_kg | kg_SiO2_por_t | Sobrecosto_USD_t | Sobrecosto_pct | Sobrecosto_USD_km_carril | Criterio_vida | Vida_relativa | Costo_por_ESAL_relativo | Precio_equilibrio_USD_kg |
|---|---|---|---|---|---|---|---|---|---|---|
| E2a · 3.0 % nano-SiO2 15 nm | base | 10 | 1.65 | 18 | 15 | 7,720 | ley potencial b=0.40 | 4.83 | 0.238 | 277.6 |
| E2a · 3.0 % nano-SiO2 15 nm | base | 10 | 1.65 | 18 | 15 | 7,720 | Burgers lineal b=1 (conservador) | 1.88 | 0.612 | 63.1 |
| E2b · 4.0 % nano-SiO2 15 nm | base | 10 | 2.2 | 23.5 | 19.6 | 1.008e+04 | ley potencial b=0.40 | 6.03 | 0.198 | 273.7 |
| E2b · 4.0 % nano-SiO2 15 nm | base | 10 | 2.2 | 23.5 | 19.6 | 1.008e+04 | Burgers lineal b=1 (conservador) | 2.05 | 0.583 | 56.6 |

Sensibilidad completa al precio (bajo/base/alto): `resultados_simulacion/analisis_economico.csv`.

## 5. Tabla de trazabilidad de parámetros

| Simbolo | Parametro | Valor | Unidad | Clasificacion | Fuente |
|---|---|---|---|---|---|
| T_aire | Temperatura máxima del aire, Chinandega (norma 1971-2015) | 38.3 | °C | [DATO PUBLICADO] | Castillo Peralta (2023), datos INETER |
| T_pav | Temperatura crítica de pavimento a 20 mm | 61 | °C | [PARÁMETRO DERIVADO] | Modelo SHRP/Superpave (Huber, 1994) aplicado a T_aire |
| η0(60 °C) | Viscosidad absoluta del AC-30 a 60 °C | 300 | Pa·s | [DATO PUBLICADO] | Carrillo González & Chávez Chávez (2017) |
| G*/senδ(64 °C) | Factor de ahuellamiento del ligante control (VG-30, PG 64-22) | 1.1 | kPa | [DATO PUBLICADO] | Bhat & Mir (2019); rango 1.0–1.2 kPa (Tabla B3) -> punto medio |
| β | Susceptibilidad térmica: ln(G*/senδ) decrece β por °C (≈ ½ por grado PG de 6 °C) | 0.1155 | 1/°C | [SUPUESTO DE DISEÑO] | Regla empírica Superpave; calibrar con barrido DSR del AC-30 local |
| ω | Frecuencia angular del ensayo DSR | 10 | rad/s | [DATO PUBLICADO] | AASHTO T 315 |
| τ_MSCR | Esfuerzo de corte MSCR | 3.2 | kPa | [DATO PUBLICADO] | AASHTO T 350 |
| G*/senδ_mín,orig | Umbral ligante original | 1 | kPa | [DATO PUBLICADO] | AASHTO M 320 |
| G*/senδ_mín,RTFO | Umbral residuo RTFO | 2.2 | kPa | [DATO PUBLICADO] | AASHTO M 320 |
| Jnr3.2,máx | Límites de Jnr3.2 por nivel de tránsito S/H/V | 4.5 / 2.0 / 1.0 | 1/kPa | [DATO PUBLICADO] | AASHTO M 332 (norma de referencia, complementa T 350) |
| d | Diámetro de la nanopartícula de diseño | 15 | nm | [DATO PUBLICADO] | Sukhija et al. (2021); rango 15–20 nm en E01, E05, E14, E15 |
| S_BET | Área superficial específica reportada | 180–200 | m²/g | [DATO PUBLICADO] | Cheraghian et al. (2021); Taherkhani & Afroozi (2017) |
| ρ_SiO2 | Densidad de la sílice amorfa | 2.2 | g/cm³ | [SUPUESTO DE DISEÑO] | Valor de manual para sílice amorfa |
| ρ_b | Densidad del ligante AC-30 | 1.03 | g/cm³ | [SUPUESTO DE DISEÑO] | Valor típico de ligante |
| D_agl | Diámetro equivalente de los aglomerados | 1,000 | nm | [SUPUESTO DE DISEÑO] | ‘Aglomerados micrométricos’ (Chen et al., 2021): se toma 1 µm |
| φ_opt | Dosis óptima (consenso de la síntesis) | 3.0–4.0 | % peso | [DATO PUBLICADO] | E01–E15: 9 estudios 3.0 %, 4 estudios 4.0 % |
| φ_agl | Dosis con 50 % de la sílice aglomerada | 5 | % peso | [PARÁMETRO DERIVADO] | Límite inferior del umbral publicado 5–6 % (Chen et al., 2021; Ezzat et al., 2016) |
| P | Carga por eje simple equivalente (ESAL) | 80 | kN | [SUPUESTO DE DISEÑO] | Normativa estándar de tránsito pesado (Tabla B3; Huang, 2004) |
| f | Frecuencia del pulso de carga | 10 | Hz | [SUPUESTO DE DISEÑO] | Tabla B3 del proyecto |
| t_p | Duración del pulso haversine = 1/f | 0.1 | s | [PARÁMETRO DERIVADO] | 1/f |
| t_r | Reposo entre pulsos (protocolo de carga repetida 0.1/0.9 s) | 0.9 | s | [SUPUESTO DE DISEÑO] | Protocolo típico de ensayo de deformación repetida |
| p | Presión de contacto llanta-pavimento (eje 80 kN, ruedas duales de 20 kN) | 0.7 | MPa | [SUPUESTO DE DISEÑO] | Valor típico de diseño (Huang, 2004) |
| E1,mix | Módulo elástico instantáneo (Maxwell) de la mezcla a 61 °C | 200 | MPa | [SUPUESTO DE DISEÑO] | Orden de magnitud de mezclas densas a alta T (Alhelyani & Zhang, 2023) |
| E2,mix | Módulo retardado (Kelvin-Voigt) de la mezcla a 61 °C | 50 | MPa | [SUPUESTO DE DISEÑO] | Ídem |
| η2,mix | Viscosidad del Kelvin-Voigt de la mezcla | 5 | MPa·s | [SUPUESTO DE DISEÑO] | Ídem (tiempo de retardo η2/E2 = 0.1 s) |
| b | Exponente de la ley potencial ε_p = a·N^b | 0.4 | - | [SUPUESTO DE DISEÑO] | Rango típico 0.2–0.5 en ensayos de carga repetida (Kumar, 2025); se hace sensibilidad |
| h_AC | Espesor de carpeta asfáltica | 50 | mm | [SUPUESTO DE DISEÑO] | Carpeta típica de 5 cm |
| RD_lim | Profundidad de rodera terminal | 12.5 | mm | [SUPUESTO DE DISEÑO] | Criterio usual de rehabilitación |
| N_ref | Tránsito de diseño (ESAL) en que la línea base llega a RD_lim | 1e+06 | ciclos | [SUPUESTO DE DISEÑO] | Condición de referencia normalizada (Tabla B3: escala 10^3–10^6) |
| G1,b | Módulo instantáneo (Maxwell) del ligante a 61 °C | 50 | kPa | [SUPUESTO DE DISEÑO] | Orden de magnitud; no afecta Jnr ni G*/senδ (solo δ y %R) |
| τ2,b | Tiempo de retardo Kelvin-Voigt del ligante | 0.1 | s | [SUPUESTO DE DISEÑO] | Se fija ωτ2 = 1 (máxima contribución al módulo de pérdida) |
| P_b | Contenido de ligante en la mezcla | 5.5 | % peso mezcla | [SUPUESTO DE DISEÑO] | Valor típico de diseño Marshall |
| C_SiO2 | Precio de nano-SiO2 grado industrial (escenario base) | 10 | USD/kg | [SUPUESTO DE DISEÑO] | Cotizar localmente; sensibilidad 5–30 USD/kg |
| C_mix | Costo de mezcla asfáltica colocada (AC-30) | 120 | USD/t | [SUPUESTO DE DISEÑO] | Orden de magnitud regional; actualizar con precios MTI/FOMAV |
| C_disp | Sobrecosto de dispersión por cizalla alta (4000 rpm, 160 °C, 60 min) | 1.5 | USD/t mezcla | [SUPUESTO DE DISEÑO] | Energía + tiempo de planta |
| ρ_mix | Densidad de mezcla compactada | 2.35 | t/m³ | [SUPUESTO DE DISEÑO] | Valor típico |
| w_carril | Ancho de carril | 3.65 | m | [SUPUESTO DE DISEÑO] | Carril estándar |
| ΔG*/senδ E01 | Bhat & Mir (2019): 3.0 % SiO2, 17.5 nm, 64 °C | 58 | % | [DATO PUBLICADO] | Tabla 4 (Fase 2). VG-30 PG 64-22 ≈ AC-30 |
| ΔJnr3.2 E01 | Bhat & Mir (2019): 3.0 % SiO2, 17.5 nm, 64 °C | -42 | % | [DATO PUBLICADO] | Tabla 4 (Fase 2). VG-30 PG 64-22 ≈ AC-30 |
| ΔG*/senδ E03 | Cheraghian et al. (2021): 2.5 % SiO2, 12.0 nm, 58 °C | 83 | % | [DATO PUBLICADO] | Tabla 4 (Fase 2). 1.12→2.05 kPa; óptimo 2–3 % (se usa 2.5 %, barra 2–3 %) |
| ΔJnr3.2 E04 | Sukhija et al. (2021): 3.0 % SiO2, 15.0 nm, 64 °C | -49 | % | [DATO PUBLICADO] | Tabla 4 (Fase 2). VG-30/VG-40 |
| ΔG*/senδ E08 | Mohammed & Abed (2023): 4.0 % SiO2, 25.0 nm, 64 °C | 52 | % | [DATO PUBLICADO] | Tabla 4 (Fase 2). Pen 40/50; T no reportada en la matriz (se asume 64 °C) |
| Δ rodera E02 | Chen et al. (2021): 4.0 % SiO2, 20.0 nm, 60 °C | -38 | % | [DATO PUBLICADO] | Tabla 4 (Fase 2). Rueda de Hamburgo (mezcla) |
| ΔG*/senδ E06 | Kaur (2022): 3.0 % SiO2, 20.0 nm, 64 °C | 65 | % | [DATO PUBLICADO] | Tabla 4 (Fase 2). Híbrido con Sasobit |
| ΔJnr3.2 E07 | Lushinga et al. (2022): 2.0 % SiO2, 22.5 nm, 70 °C | -54 | % | [DATO PUBLICADO] | Tabla 4 (Fase 2). Híbrido con caucho |
| k_G | Coeficiente de rigidización interfacial (G*/senδ) | 0.001203 | g/m² por % | [PARÁMETRO DERIVADO] | Calibrado con E01 (Bhat & Mir, 2019: +58 % a 3 %) |
| k_J | Coeficiente de reducción interfacial de Jnr3.2 | 0.001166 | g/m² por % | [PARÁMETRO DERIVADO] | Calibrado con E01 (Bhat & Mir, 2019: −42 % a 3 %) |
| w_agl | Ancho de la transición de aglomeración | 0.7569 | % peso | [PARÁMETRO DERIVADO] | Derivado: w que minimiza la dosis del pico de desempeño (pico ≈ 4 %, dentro del óptimo publicado 3–4 %) |
| S(15 nm) | Área específica geométrica a 15 nm | 181.8 | m²/g | [PARÁMETRO DERIVADO] | S = 6/(ρ·d); contraste con BET publicada 180–200 m²/g |
| η1,mix | Viscosidad irrecuperable efectiva de la mezcla base a 61 °C | 35.17 | MPa·s | [PARÁMETRO DERIVADO] | De RD(N_ref) = RD_lim con a = ∫σdt/η1 (deformación viscosa del 1.er ciclo) |

## 6. Archivos generados

- `resultados_simulacion/fig1_reologia_temperatura_dosis.png`
- `resultados_simulacion/fig2_efecto_nanoescala_aglomeracion.png`
- `resultados_simulacion/fig3_ahuellamiento_burgers.png`
- `resultados_simulacion/fig4_validacion_experimental.png`
- `tablas_resultados.csv` (escenarios), `resultados_simulacion/trazabilidad_parametros.csv`,
  `resultados_simulacion/validacion.csv`, `resultados_simulacion/analisis_economico.csv`
