# -*- coding: utf-8 -*-
"""
=============================================================================
 Simulación termomecánica del cemento asfáltico AC-30 modificado con
 nanopartículas de SiO2 para mitigar el ahuellamiento en el corredor vial
 León-Chinandega (NIC-12, Nicaragua) — Fase 3 (Modelado y simulación)
=============================================================================
Universidad Tecnológica La Salle (ULSA), León — Nanotecnología, 2026.

Estructura del script
---------------------
  0. Parámetros y trazabilidad ([DATO PUBLICADO] / [PARÁMETRO DERIVADO] /
     [SUPUESTO DE DISEÑO]).
  1. Módulo 1 — Reología Superpave a alta temperatura (55–75 °C):
     G*/sen δ y Jnr3.2 en función de T, dosis φ y diámetro d de la SiO2,
     con rigidización interfacial ∝ área superficial específica (BET) y
     penalización por aglomeración (φ ≥ 5 %).
  2. Módulo 2 — Deformación permanente viscoelástica (61 °C):
     2A. Burgers (4 elementos) a escala de ligante -> simulación MSCR
         (AASHTO T 350) -> Jnr3.2 y %R.
     2B. Burgers a escala de mezcla bajo pulsos haversine (eje 80 kN, 10 Hz)
         + ley potencial ε_p = a·N^b -> profundidad de rodera.
  3. Escenarios comparativos (0 %, 3–4 % nano, 3 % micro, 6 % aglomerado)
     y validación (hold-out independiente + validación cruzada LOO).
  4. Análisis técnico-económico.
  5. Figuras (300 dpi), tablas CSV y resumen Markdown.

Regla metodológica: ninguna cifra se introduce sin etiqueta. Las cifras de
la revisión PRISMA (Tabla 4 de la Fase 2 / Tabla B2 del proyecto) se usan
como DATO PUBLICADO; las que no existen en los documentos se declaran como
SUPUESTO DE DISEÑO y deben calibrarse con ensayos del AC-30 local.

Ejecución:  python simulacion_ac30_sio2.py
Requiere:   numpy, scipy, pandas, matplotlib
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# Rutas de salida
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "resultados_simulacion")
os.makedirs(OUT_DIR, exist_ok=True)

# =============================================================================
# 0. PARÁMETROS Y TRAZABILIDAD
# =============================================================================
PUB, DER, SUP = "[DATO PUBLICADO]", "[PARÁMETRO DERIVADO]", "[SUPUESTO DE DISEÑO]"
TRAZABILIDAD: list[dict] = []


def registrar(simbolo, descripcion, valor, unidad, clase, fuente):
    """Registra un parámetro en la tabla de trazabilidad y devuelve su valor."""
    TRAZABILIDAD.append(dict(Simbolo=simbolo, Parametro=descripcion,
                             Valor=valor, Unidad=unidad, Clasificacion=clase,
                             Fuente=fuente))
    return valor


# --- Contexto climático local -------------------------------------------------
T_AIRE = registrar("T_aire", "Temperatura máxima del aire, Chinandega (norma 1971-2015)",
                   38.3, "°C", PUB, "Castillo Peralta (2023), datos INETER")
T_PAV = registrar("T_pav", "Temperatura crítica de pavimento a 20 mm", 61.0, "°C", DER,
                  "Modelo SHRP/Superpave (Huber, 1994) aplicado a T_aire")

# --- Línea base del ligante --------------------------------------------------
ETA0_60 = registrar("η0(60 °C)", "Viscosidad absoluta del AC-30 a 60 °C", 300.0, "Pa·s", PUB,
                    "Carrillo González & Chávez Chávez (2017)")
G_SIN_64_RANGO = (1.0, 1.2)
G_SIN_64 = registrar("G*/senδ(64 °C)", "Factor de ahuellamiento del ligante control (VG-30, PG 64-22)",
                     float(np.mean(G_SIN_64_RANGO)), "kPa", PUB,
                     "Bhat & Mir (2019); rango 1.0–1.2 kPa (Tabla B3) -> punto medio")
BETA = registrar("β", "Susceptibilidad térmica: ln(G*/senδ) decrece β por °C (≈ ½ por grado PG de 6 °C)",
                 round(np.log(2) / 6.0, 4), "1/°C", SUP,
                 "Regla empírica Superpave; calibrar con barrido DSR del AC-30 local")
OMEGA = registrar("ω", "Frecuencia angular del ensayo DSR", 10.0, "rad/s", PUB, "AASHTO T 315")
TAU_MSCR = registrar("τ_MSCR", "Esfuerzo de corte MSCR", 3.2, "kPa", PUB, "AASHTO T 350")

# --- Umbrales normativos ------------------------------------------------------
UMBRAL_ORIG = registrar("G*/senδ_mín,orig", "Umbral ligante original", 1.0, "kPa", PUB, "AASHTO M 320")
UMBRAL_RTFO = registrar("G*/senδ_mín,RTFO", "Umbral residuo RTFO", 2.2, "kPa", PUB, "AASHTO M 320")
JNR_LIM = {"S (estándar)": 4.5, "H (pesado)": 2.0, "V (muy pesado)": 1.0}
registrar("Jnr3.2,máx", "Límites de Jnr3.2 por nivel de tránsito S/H/V", "4.5 / 2.0 / 1.0", "1/kPa",
          PUB, "AASHTO M 332 (norma de referencia, complementa T 350)")

# --- Nanopartícula (PRISMA) ---------------------------------------------------
D_NANO = registrar("d", "Diámetro de la nanopartícula de diseño", 15.0, "nm", PUB,
                   "Sukhija et al. (2021); rango 15–20 nm en E01, E05, E14, E15")
S_BET_PUB = registrar("S_BET", "Área superficial específica reportada", "180–200", "m²/g", PUB,
                      "Cheraghian et al. (2021); Taherkhani & Afroozi (2017)")
RHO_SIO2 = registrar("ρ_SiO2", "Densidad de la sílice amorfa", 2.20, "g/cm³", SUP,
                     "Valor de manual para sílice amorfa")
RHO_BIN = registrar("ρ_b", "Densidad del ligante AC-30", 1.03, "g/cm³", SUP, "Valor típico de ligante")
D_AGL = registrar("D_agl", "Diámetro equivalente de los aglomerados", 1000.0, "nm", SUP,
                  "‘Aglomerados micrométricos’ (Chen et al., 2021): se toma 1 µm")
PHI_OPT = registrar("φ_opt", "Dosis óptima (consenso de la síntesis)", "3.0–4.0", "% peso", PUB,
                    "E01–E15: 9 estudios 3.0 %, 4 estudios 4.0 %")
PHI_AGL50 = registrar("φ_agl", "Dosis con 50 % de la sílice aglomerada", 5.0, "% peso", DER,
                      "Límite inferior del umbral publicado 5–6 % (Chen et al., 2021; Ezzat et al., 2016)")

# --- Carga y mezcla (Módulo 2B) ----------------------------------------------
P_EJE = registrar("P", "Carga por eje simple equivalente (ESAL)", 80.0, "kN", SUP,
                  "Normativa estándar de tránsito pesado (Tabla B3; Huang, 2004)")
F_CARGA = registrar("f", "Frecuencia del pulso de carga", 10.0, "Hz", SUP, "Tabla B3 del proyecto")
T_PULSO = registrar("t_p", "Duración del pulso haversine = 1/f", 1.0 / F_CARGA, "s", DER, "1/f")
T_REPOSO = registrar("t_r", "Reposo entre pulsos (protocolo de carga repetida 0.1/0.9 s)", 0.9, "s",
                     SUP, "Protocolo típico de ensayo de deformación repetida")
P_CONTACTO = registrar("p", "Presión de contacto llanta-pavimento (eje 80 kN, ruedas duales de 20 kN)",
                       0.70, "MPa", SUP, "Valor típico de diseño (Huang, 2004)")
E1_MIX = registrar("E1,mix", "Módulo elástico instantáneo (Maxwell) de la mezcla a 61 °C", 200.0,
                   "MPa", SUP, "Orden de magnitud de mezclas densas a alta T (Alhelyani & Zhang, 2023)")
E2_MIX = registrar("E2,mix", "Módulo retardado (Kelvin-Voigt) de la mezcla a 61 °C", 50.0, "MPa",
                   SUP, "Ídem")
ETA2_MIX = registrar("η2,mix", "Viscosidad del Kelvin-Voigt de la mezcla", 5.0, "MPa·s", SUP,
                     "Ídem (tiempo de retardo η2/E2 = 0.1 s)")
B_EXP = registrar("b", "Exponente de la ley potencial ε_p = a·N^b", 0.40, "-", SUP,
                  "Rango típico 0.2–0.5 en ensayos de carga repetida (Kumar, 2025); se hace sensibilidad")
H_AC = registrar("h_AC", "Espesor de carpeta asfáltica", 50.0, "mm", SUP, "Carpeta típica de 5 cm")
RD_LIM = registrar("RD_lim", "Profundidad de rodera terminal", 12.5, "mm", SUP,
                   "Criterio usual de rehabilitación")
N_REF = registrar("N_ref", "Tránsito de diseño (ESAL) en que la línea base llega a RD_lim", 1.0e6,
                  "ciclos", SUP, "Condición de referencia normalizada (Tabla B3: escala 10^3–10^6)")

# --- Burgers del ligante (Módulo 2A) -----------------------------------------
G1_BIN = registrar("G1,b", "Módulo instantáneo (Maxwell) del ligante a 61 °C", 50.0, "kPa", SUP,
                   "Orden de magnitud; no afecta Jnr ni G*/senδ (solo δ y %R)")
TAU2_BIN = registrar("τ2,b", "Tiempo de retardo Kelvin-Voigt del ligante", 1.0 / OMEGA, "s", SUP,
                     "Se fija ωτ2 = 1 (máxima contribución al módulo de pérdida)")

# --- Economía ----------------------------------------------------------------
REGISTRO_ECON = dict(
    contenido_ligante=registrar("P_b", "Contenido de ligante en la mezcla", 5.5, "% peso mezcla", SUP,
                                "Valor típico de diseño Marshall"),
    precio_sio2=registrar("C_SiO2", "Precio de nano-SiO2 grado industrial (escenario base)", 10.0,
                          "USD/kg", SUP, "Cotizar localmente; sensibilidad 5–30 USD/kg"),
    precio_sio2_rango=(5.0, 30.0),
    costo_mezcla=registrar("C_mix", "Costo de mezcla asfáltica colocada (AC-30)", 120.0, "USD/t", SUP,
                           "Orden de magnitud regional; actualizar con precios MTI/FOMAV"),
    costo_dispersion=registrar("C_disp", "Sobrecosto de dispersión por cizalla alta (4000 rpm, 160 °C, 60 min)",
                               1.5, "USD/t mezcla", SUP, "Energía + tiempo de planta"),
    densidad_mezcla=registrar("ρ_mix", "Densidad de mezcla compactada", 2.35, "t/m³", SUP, "Valor típico"),
    ancho_carril=registrar("w_carril", "Ancho de carril", 3.65, "m", SUP, "Carril estándar"),
)

# --- Datos experimentales de la matriz PRISMA (Tabla 4 / B2) -----------------
# tipo: 'G' = cambio % en G*/senδ; 'J' = cambio % en Jnr3.2; 'R' = cambio % rodera (mezcla)
DATOS_EXP = pd.DataFrame([
    # id,  estudio,                    tipo, dosis, d(nm), T(°C), cambio %, hibrido, nota
    ("E01", "Bhat & Mir (2019)",         "G", 3.0, 17.5, 64, +58.0, False, "VG-30 PG 64-22 ≈ AC-30"),
    ("E01", "Bhat & Mir (2019)",         "J", 3.0, 17.5, 64, -42.0, False, "VG-30 PG 64-22 ≈ AC-30"),
    ("E03", "Cheraghian et al. (2021)",  "G", 2.5, 12.0, 58, (2.05 / 1.12 - 1) * 100, False,
     "1.12→2.05 kPa; óptimo 2–3 % (se usa 2.5 %, barra 2–3 %)"),
    ("E04", "Sukhija et al. (2021)",     "J", 3.0, 15.0, 64, -49.0, False, "VG-30/VG-40"),
    ("E08", "Mohammed & Abed (2023)",    "G", 4.0, 25.0, 64, +52.0, False, "Pen 40/50; T no reportada en la matriz (se asume 64 °C)"),
    ("E02", "Chen et al. (2021)",        "R", 4.0, 20.0, 60, -38.0, False, "Rueda de Hamburgo (mezcla)"),
    ("E06", "Kaur (2022)",               "G", 3.0, 20.0, 64, +65.0, True,  "Híbrido con Sasobit"),
    ("E07", "Lushinga et al. (2022)",    "J", 2.0, 22.5, 70, -54.0, True,  "Híbrido con caucho"),
], columns=["id", "estudio", "tipo", "dosis", "d_nm", "T", "cambio_pct", "hibrido", "nota"])

for _, r in DATOS_EXP.iterrows():
    etiqueta = {"G": "ΔG*/senδ", "J": "ΔJnr3.2", "R": "Δ rodera"}[r.tipo]
    registrar(f"{etiqueta} {r.id}", f"{r.estudio}: {r.dosis} % SiO2, {r.d_nm} nm, {r['T']} °C",
              round(r.cambio_pct, 1), "%", PUB, f"Tabla 4 (Fase 2). {r.nota}")


# =============================================================================
# 1. MÓDULO 1 — REOLOGÍA SUPERPAVE CON EFECTO DE NANOESCALA
# =============================================================================
def area_especifica(d_nm: float | np.ndarray) -> np.ndarray:
    """Área superficial específica geométrica de esferas, S = 6/(ρ·d)  [m²/g]."""
    return 6.0 / (RHO_SIO2 * 1e6 * np.asarray(d_nm, float) * 1e-9)  # ρ en g/m³, d en m


def fraccion_volumetrica(phi_pct):
    """Convierte % en peso de SiO2 (respecto al ligante) a fracción volumétrica."""
    w = np.asarray(phi_pct, float) / 100.0
    return (w / RHO_SIO2) / (w / RHO_SIO2 + (1.0 - w) / RHO_BIN)


def fraccion_aglomerada(phi_pct, w_agl):
    """Fracción de la sílice aglomerada (logística centrada en φ_agl)."""
    return 1.0 / (1.0 + np.exp(-(np.asarray(phi_pct, float) - PHI_AGL50) / w_agl))


def area_interfacial(phi_pct, d_nm, w_agl):
    """Área interfacial efectiva sílice–betún por unidad de masa de ligante [m²/g ×(%)].

    A_eff = φ·[(1 − p_agl)·S(d) + p_agl·S(D_agl)]
    La parte dispersa aporta toda su área BET; la aglomerada solo el área
    externa de los cúmulos micrométricos.
    """
    phi = np.asarray(phi_pct, float)
    p = fraccion_aglomerada(phi, w_agl)
    return phi * ((1.0 - p) * area_especifica(d_nm) + p * area_especifica(D_AGL))


def razon_G(phi_pct, d_nm, k_G, w_agl):
    """Razón G*/senδ(modificado)/G*/senδ(control), independiente de T.

    = (1 + 2.5·φ_v)            -> refuerzo hidrodinámico volumétrico (Einstein)
    × (1 + k_G·A_eff)          -> rigidización interfacial (adsorción de fracciones
                                  ligeras sobre grupos silanol), ∝ área BET
    """
    return (1.0 + 2.5 * fraccion_volumetrica(phi_pct)) * (1.0 + k_G * area_interfacial(phi_pct, d_nm, w_agl))


def razon_Jnr(phi_pct, d_nm, k_J, w_agl):
    """Razón Jnr3.2(modificado)/Jnr3.2(control) = exp(−k_J·A_eff)/(1 + 2.5·φ_v)."""
    return np.exp(-k_J * area_interfacial(phi_pct, d_nm, w_agl)) / (1.0 + 2.5 * fraccion_volumetrica(phi_pct))


def G_sin_base(T):
    """G*/senδ del AC-30 sin modificar [kPa] (anclado a 64 °C, decaimiento exponencial)."""
    return G_SIN_64 * np.exp(-BETA * (np.asarray(T, float) - 64.0))


def Jnr_base(T):
    """Jnr3.2 del AC-30 sin modificar [1/kPa].

    En el MSCR el ligante se carga 1 s; a 60 °C el AC-30 es esencialmente
    newtoniano, por lo que la deformación no recuperable es τ·t/η0 y
    Jnr = t_carga/η0 = 1 s / 0.300 kPa·s = 3.33 1/kPa  [PARÁMETRO DERIVADO].
    """
    return (1.0 / (ETA0_60 / 1000.0)) * np.exp(BETA * (np.asarray(T, float) - 60.0))


def temperatura_critica(razon, G_ref=G_SIN_64):
    """Temperatura continua en que G*/senδ = 1.0 kPa (grado PG superior continuo)."""
    return 64.0 + np.log(G_ref * razon / UMBRAL_ORIG) / BETA


def grado_PG(Tc):
    return int(np.floor((Tc - 52.0) / 6.0) * 6 + 52)


# --- Calibración (solo con E01, el ligante más equivalente al AC-30) ---------
def dosis_pico(k_G: float, w: float, d_nm: float = D_NANO) -> float:
    """Dosis (%) en que la razón G*/senδ alcanza su máximo."""
    return minimize_scalar(lambda x: -razon_G(x, d_nm, k_G, w), bounds=(1.0, 6.5), method="bounded").x


def derivar_w_agl(k_G: float) -> float:
    """Deriva el ancho w de la logística de aglomeración.

    Con el 50 % de aglomeración fijado en 5.0 % (dato publicado), el máximo de
    desempeño no puede caer por debajo de ≈4 %. Se toma el w que minimiza la dosis del
    pico, es decir, la forma que mejor reproduce el óptimo publicado (3–4 %).
    """
    return minimize_scalar(lambda w: dosis_pico(k_G, w), bounds=(0.2, 1.5), method="bounded",
                           options={"xatol": 1e-6}).x


def calibrar(puntos_G: pd.DataFrame, puntos_J: pd.DataFrame, n_iter: int = 30):
    """Ajusta k_G y k_J por mínimos cuadrados (en escala de razón) e itera con w."""
    k_G, k_J, w = 1e-3, 1e-3, 0.5
    for _ in range(n_iter):
        def errG(k):
            return sum((razon_G(r.dosis, r.d_nm, k, w) - (1 + r.cambio_pct / 100)) ** 2 for r in puntos_G.itertuples())
        def errJ(k):
            return sum((razon_Jnr(r.dosis, r.d_nm, k, w) - (1 + r.cambio_pct / 100)) ** 2 for r in puntos_J.itertuples())
        k_G = minimize_scalar(errG, bounds=(1e-6, 1e-2), method="bounded", options={"xatol": 1e-10}).x
        k_J = minimize_scalar(errJ, bounds=(1e-6, 1e-2), method="bounded", options={"xatol": 1e-10}).x
        w_new = derivar_w_agl(k_G)
        if abs(w_new - w) < 1e-8:
            break
        w = w_new
    return k_G, k_J, w


SIO2_ONLY = DATOS_EXP[~DATOS_EXP.hibrido]
CAL_G = SIO2_ONLY[(SIO2_ONLY.id == "E01") & (SIO2_ONLY.tipo == "G")]
CAL_J = SIO2_ONLY[(SIO2_ONLY.id == "E01") & (SIO2_ONLY.tipo == "J")]
K_G, K_J, W_AGL = calibrar(CAL_G, CAL_J)
registrar("k_G", "Coeficiente de rigidización interfacial (G*/senδ)", round(K_G, 6), "g/m² por %", DER,
          "Calibrado con E01 (Bhat & Mir, 2019: +58 % a 3 %)")
registrar("k_J", "Coeficiente de reducción interfacial de Jnr3.2", round(K_J, 6), "g/m² por %", DER,
          "Calibrado con E01 (Bhat & Mir, 2019: −42 % a 3 %)")
registrar("w_agl", "Ancho de la transición de aglomeración", round(W_AGL, 4), "% peso", DER,
          "Derivado: w que minimiza la dosis del pico de desempeño (pico ≈ 4 %, dentro del óptimo publicado 3–4 %)")
registrar("S(15 nm)", "Área específica geométrica a 15 nm", round(float(area_especifica(15)), 1), "m²/g", DER,
          "S = 6/(ρ·d); contraste con BET publicada 180–200 m²/g")


# =============================================================================
# 2A. MÓDULO 2 — BURGERS DEL LIGANTE: SIMULACIÓN MSCR (AASHTO T 350)
# =============================================================================
@dataclass
class Burgers:
    """Modelo de Burgers: Maxwell (E1, η1) en serie con Kelvin-Voigt (E2, η2).

    ε(t) bajo σ0 constante:  σ0/E1 + σ0·t/η1 + (σ0/E2)·(1 − exp(−E2·t/η2))
    Forma diferencial usada para cargas arbitrarias σ(t):
        dε_v/dt  = σ/η1                    (flujo viscoso irrecuperable)
        dε_ke/dt = (σ − E2·ε_ke)/η2       (deformación retardada recuperable)
        ε        = σ/E1 + ε_v + ε_ke
    """
    E1: float
    eta1: float
    E2: float
    eta2: float

    def simular(self, sigma, t_fin, n_puntos=4000, t_eval=None):
        def rhs(t, y):
            s = sigma(t)
            return [s / self.eta1, (s - self.E2 * y[1]) / self.eta2]
        if t_eval is None:
            t_eval = np.linspace(0.0, t_fin, n_puntos)
        sol = solve_ivp(rhs, (0.0, t_fin), [0.0, 0.0], t_eval=t_eval, method="LSODA",
                        max_step=min(0.01, t_fin / 200), rtol=1e-8, atol=1e-12)
        s = np.array([sigma(t) for t in sol.t])
        eps = s / self.E1 + sol.y[0] + sol.y[1]
        return sol.t, eps, sol.y[0], sol.y[1]

    def G_sin_delta(self, w):
        """1/J''(ω) — factor de ahuellamiento del modelo (G*/senδ = 1/J'')."""
        return 1.0 / (1.0 / (w * self.eta1) + w * self.eta2 / (self.E2 ** 2 + (w * self.eta2) ** 2))


def burgers_ligante(rG: float, rJ: float, T=T_PAV) -> Burgers:
    """Parámetros de Burgers del ligante (kPa, kPa·s) coherentes con el Módulo 1.

    η1 = t_carga/Jnr  (Jnr del Módulo 1)       -> escalado por la reducción de Jnr3.2
    E1 = G1,b·rG                               -> escalado por el aumento de G*/senδ
    E2, η2 (τ2 fijo) se derivan para que 1/J''(10 rad/s) = G*/senδ del Módulo 1.
    """
    eta1 = 1.0 / (Jnr_base(T) * rJ)
    J2_obj = 1.0 / (G_sin_base(T) * rG) - 1.0 / (OMEGA * eta1)
    if J2_obj <= 0:
        raise ValueError("Incoherencia Jnr–G*/senδ: el Kelvin-Voigt necesitaría compliancia negativa")
    wt = OMEGA * TAU2_BIN
    E2 = wt / (J2_obj * (1.0 + wt ** 2))
    return Burgers(E1=G1_BIN * rG, eta1=eta1, E2=E2, eta2=E2 * TAU2_BIN)


def simular_mscr(modelo: Burgers, tau=TAU_MSCR, n_ciclos=10):
    """MSCR: 10 ciclos de 1 s de carga + 9 s de reposo a τ = 3.2 kPa."""
    sigma = lambda t: tau if (t % 10.0) < 1.0 else 0.0
    t_eval = np.arange(0.0, 10.0 * n_ciclos + 1e-9, 0.005)
    t, eps, ev, eke = modelo.simular(sigma, 10.0 * n_ciclos, t_eval=t_eval)
    jnr, rec = [], []
    for c in range(n_ciclos):
        i0 = np.searchsorted(t, 10.0 * c)
        i1 = np.searchsorted(t, 10.0 * c + 1.0) - 1
        i10 = np.searchsorted(t, 10.0 * (c + 1)) - 1
        e0, e1, e10 = eps[i0], eps[i1] + tau / modelo.E1, eps[i10]  # e1: pico (antes de la descarga)
        jnr.append((e10 - e0) / tau)
        rec.append(100.0 * (e1 - e10) / (e1 - e0))
    return float(np.mean(jnr)), float(np.mean(rec)), (t, eps)


# =============================================================================
# 2B. MÓDULO 2 — BURGERS DE LA MEZCLA + LEY POTENCIAL (61 °C, 80 kN, 10 Hz)
# =============================================================================
def pulso_haversine(t):
    """Esfuerzo vertical [MPa]: pulso haversine de 0.1 s cada 1.0 s."""
    tc = t % (T_PULSO + T_REPOSO)
    return P_CONTACTO * np.sin(np.pi * tc / T_PULSO) ** 2 if tc < T_PULSO else 0.0


IMPULSO = P_CONTACTO * T_PULSO / 2.0  # ∫σ dt de un pulso haversine [MPa·s]
# η1 de la mezcla base derivado de la condición de referencia: RD(N_ref) = RD_lim
EPS_REF = RD_LIM / H_AC
A0 = EPS_REF / N_REF ** B_EXP
ETA1_MIX0 = registrar("η1,mix", "Viscosidad irrecuperable efectiva de la mezcla base a 61 °C",
                      round(IMPULSO / A0, 3), "MPa·s", DER,
                      "De RD(N_ref) = RD_lim con a = ∫σdt/η1 (deformación viscosa del 1.er ciclo)")


def burgers_mezcla(rG: float, rJ: float) -> Burgers:
    """Burgers de la mezcla: η1 ∝ 1/Jnr del ligante; E1 ∝ G*/senδ (proporcionalidad directa)."""
    return Burgers(E1=E1_MIX * rG, eta1=ETA1_MIX0 / rJ, E2=E2_MIX, eta2=ETA2_MIX)


def coeficiente_a(modelo: Burgers) -> float:
    """a = deformación permanente tras el 1.er ciclo, obtenida integrando la EDO de Burgers."""
    t, eps, ev, eke = modelo.simular(pulso_haversine, T_PULSO + T_REPOSO, n_puntos=2001)
    return float(ev[-1])


def deformacion_permanente(a, N, b=B_EXP):
    return a * np.asarray(N, float) ** b


def vida_relativa(rJ, b=B_EXP):
    """N_f(mod)/N_f(base) para alcanzar la misma rodera: (a0/a)^(1/b) = (1/rJ)^(1/b)."""
    return (1.0 / rJ) ** (1.0 / b)


# =============================================================================
# 3. ESCENARIOS
# =============================================================================
ESCENARIOS = [
    # nombre,                          φ,   d (nm),  grupo
    ("E1 · AC-30 convencional (0 %)",   0.0, D_NANO, "Escenario 1"),
    ("E2a · 3.0 % nano-SiO2 15 nm",      3.0, D_NANO, "Escenario 2"),
    ("E2b · 4.0 % nano-SiO2 15 nm",      4.0, D_NANO, "Escenario 2"),
    ("E2c · 3.0 % SiO2 micrométrica 1 µm", 3.0, 1000.0, "Escenario 2 (referencia micro)"),
    ("E3 · 6.0 % nano-SiO2 aglomerada",  6.0, D_NANO, "Escenario 3"),
]
COLORES = {  # paleta categórica fija (orden fijo, nunca ciclado)
    ESCENARIOS[0][0]: "#4a4a4a",
    ESCENARIOS[1][0]: "#257de0",
    ESCENARIOS[2][0]: "#00b894",
    ESCENARIOS[3][0]: "#f2a600",
    ESCENARIOS[4][0]: "#f47230",
}


def evaluar_escenarios():
    filas, modelos = [], {}
    a_base = None
    for nombre, phi, d, grupo in ESCENARIOS:
        rG = float(razon_G(phi, d, K_G, W_AGL))
        rJ = float(razon_Jnr(phi, d, K_J, W_AGL))
        G61 = float(G_sin_base(T_PAV) * rG)
        J61 = float(Jnr_base(T_PAV) * rJ)
        G64 = float(G_sin_base(64) * rG)
        J64 = float(Jnr_base(64) * rJ)
        Tc = float(temperatura_critica(rG))
        mb = burgers_ligante(rG, rJ)
        jnr_sim, R_sim, _ = simular_mscr(mb)
        mm = burgers_mezcla(rG, rJ)
        a = coeficiente_a(mm)
        if a_base is None:
            a_base = a
        eps_ref = float(deformacion_permanente(a, N_REF))
        rd = eps_ref * H_AC
        nivel = next((k for k, v in sorted(JNR_LIM.items(), key=lambda kv: kv[1]) if J61 <= v), "No cumple S")
        filas.append({
            "Escenario": nombre, "Grupo": grupo, "SiO2_%": phi, "d_nm": d,
            "S_m2_g": round(float(area_especifica(d)), 1),
            "Frac_aglomerada_%": round(100 * float(fraccion_aglomerada(phi, W_AGL)) if phi > 0 else 0.0, 1),
            "Area_interfacial": round(float(area_interfacial(phi, d, W_AGL)), 1),
            "Razon_G": round(rG, 3), "Razon_Jnr": round(rJ, 3),
            "G*/senδ_61C_kPa": round(G61, 3), "G*/senδ_64C_kPa": round(G64, 3),
            "Jnr3.2_61C_1/kPa": round(J61, 3), "Jnr3.2_64C_1/kPa": round(J64, 3),
            "Jnr3.2_MSCR_sim_61C": round(jnr_sim, 3), "%R_MSCR_sim_61C": round(R_sim, 1),
            "Nivel_transito_M332_61C": nivel,
            "Tc_PG_continua_C": round(Tc, 1), "Grado_PG_sup": f"PG {grado_PG(Tc)}",
            "a_ley_potencial": a, "eps_p_Nref_microstrain": round(eps_ref * 1e6, 0),
            "Rodera_Nref_mm": round(rd, 2),
            "Reduccion_rodera_%": round(100 * (1 - a / a_base), 1),
            "Vida_relativa_b0.40": round(float(vida_relativa(rJ)), 2),
            "Vida_relativa_lineal_b1": round(float(vida_relativa(rJ, 1.0)), 2),
        })
        modelos[nombre] = (mb, mm, rG, rJ)
    return pd.DataFrame(filas), modelos


# =============================================================================
# 3b. VALIDACIÓN
# =============================================================================
def predecir(fila, k_G, k_J, w):
    if fila.tipo == "G":
        return 100 * (razon_G(fila.dosis, fila.d_nm, k_G, w) - 1)
    # 'J' y 'R': la rodera escala con a ∝ 1/η1 ∝ Jnr (proporcionalidad directa)
    return 100 * (razon_Jnr(fila.dosis, fila.d_nm, k_J, w) - 1)


def metricas(y_obs, y_pred):
    y_obs, y_pred = np.asarray(y_obs, float), np.asarray(y_pred, float)
    mape = float(np.mean(np.abs((y_pred - y_obs) / y_obs)) * 100)
    r2 = float(1 - np.sum((y_obs - y_pred) ** 2) / np.sum((y_obs - y_obs.mean()) ** 2))
    rmse = float(np.sqrt(np.mean((y_obs - y_pred) ** 2)))
    return mape, r2, rmse


def validar():
    # (a) Hold-out independiente: calibrado solo con E01; se predicen los demás
    filas = []
    for r in DATOS_EXP.itertuples():
        pred = float(predecir(r, K_G, K_J, W_AGL))
        rango = None
        if r.id == "E03":  # óptimo reportado 2–3 % -> barra de incertidumbre
            rango = (float(100 * (razon_G(2.0, r.d_nm, K_G, W_AGL) - 1)),
                     float(100 * (razon_G(3.0, r.d_nm, K_G, W_AGL) - 1)))
        uso = "Calibración" if r.id == "E01" else ("Fuera de dominio (híbrido)" if r.hibrido else "Validación independiente")
        filas.append(dict(ID=r.id, Estudio=r.estudio, Propiedad={"G": "ΔG*/senδ", "J": "ΔJnr3.2", "R": "Δ rodera (mezcla)"}[r.tipo],
                          Dosis_pct=r.dosis, d_nm=r.d_nm, T_C=r.T, Observado_pct=round(r.cambio_pct, 1),
                          Predicho_pct=round(pred, 1), Error_rel_pct=round(100 * (pred - r.cambio_pct) / abs(r.cambio_pct), 1),
                          Uso=uso, Rango_pred=rango, Nota=r.nota))
    tabla = pd.DataFrame(filas)
    val = tabla[tabla.Uso == "Validación independiente"]
    m_hold = metricas(val.Observado_pct, val.Predicho_pct)

    # (b) Validación cruzada Leave-One-Out sobre los 6 puntos SiO2-solo
    loo = []
    pts = SIO2_ONLY.reset_index(drop=True)
    for i, r in pts.iterrows():
        resto = pts.drop(i)
        cg = resto[resto.tipo == "G"]
        cj = resto[resto.tipo.isin(["J", "R"])]
        kG, kJ, w = calibrar(cg, cj, n_iter=15)
        loo.append(dict(ID=r.id, tipo=r.tipo, obs=r.cambio_pct, pred=float(predecir(r, kG, kJ, w))))
    loo = pd.DataFrame(loo)
    m_loo = metricas(loo.obs, loo.pred)
    return tabla, m_hold, loo, m_loo


# =============================================================================
# 4. ANÁLISIS TÉCNICO-ECONÓMICO
# =============================================================================
def analisis_economico(df_esc: pd.DataFrame):
    e = REGISTRO_ECON
    t_km = e["ancho_carril"] * H_AC / 1000 * 1000 * e["densidad_mezcla"]  # t por km-carril
    filas = []
    base = df_esc.iloc[0]
    for _, r in df_esc.iterrows():
        if r["SiO2_%"] == 0:
            continue
        kg_sio2 = 1000 * e["contenido_ligante"] / 100 * r["SiO2_%"] / 100  # kg SiO2 por t de mezcla
        for etiqueta, precio in [("bajo", e["precio_sio2_rango"][0]), ("base", e["precio_sio2"]),
                                 ("alto", e["precio_sio2_rango"][1])]:
            sobrecosto = kg_sio2 * precio + e["costo_dispersion"]
            costo_rel = (e["costo_mezcla"] + sobrecosto) / e["costo_mezcla"]
            for modo, vida in [("ley potencial b=0.40", r["Vida_relativa_b0.40"]),
                               ("Burgers lineal b=1 (conservador)", r["Vida_relativa_lineal_b1"])]:
                filas.append(dict(
                    Escenario=r["Escenario"], Precio_SiO2=etiqueta, USD_kg=precio,
                    kg_SiO2_por_t=round(kg_sio2, 2), Sobrecosto_USD_t=round(sobrecosto, 2),
                    Sobrecosto_pct=round(100 * (costo_rel - 1), 1),
                    Sobrecosto_USD_km_carril=round(sobrecosto * t_km, 0),
                    Reduccion_rodera_pct=r["Reduccion_rodera_%"], Criterio_vida=modo,
                    Vida_relativa=vida,
                    Costo_por_ESAL_relativo=round(costo_rel / vida, 3),
                    Precio_equilibrio_USD_kg=round((e["costo_mezcla"] * (vida - 1) - e["costo_dispersion"]) / kg_sio2, 1),
                ))
    return pd.DataFrame(filas), t_km


# =============================================================================
# 5. FIGURAS
# =============================================================================
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5,
    "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8a8a8a", "axes.linewidth": 0.8, "grid.color": "#e3e3e3",
    "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 300,
    "xtick.color": "#4a4a4a", "ytick.color": "#4a4a4a", "axes.labelcolor": "#222222",
})
TXT2 = "#6b6b6b"
DOSIS_FIG1 = [0, 2, 3, 4, 6]
COL_DOSIS = {0: "#4a4a4a", 2: "#84b9f3", 3: "#257de0", 4: "#00b894", 6: "#f47230"}


def fig1_reologia():
    T = np.linspace(55, 75, 201)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for phi in DOSIS_FIG1:
        rG = razon_G(phi, D_NANO, K_G, W_AGL)
        rJ = razon_Jnr(phi, D_NANO, K_J, W_AGL)
        lab = "AC-30 sin modificar" if phi == 0 else f"{phi:.0f} % SiO2 (15 nm)"
        ax1.semilogy(T, G_sin_base(T) * rG, color=COL_DOSIS[phi], lw=2, label=lab,
                     ls="--" if phi == 6 else "-")
        ax2.semilogy(T, Jnr_base(T) * rJ, color=COL_DOSIS[phi], lw=2, label=lab,
                     ls="--" if phi == 6 else "-")
    for ax in (ax1, ax2):
        ax.axvline(T_PAV, color="#b0b0b0", lw=1, ls=":")
        ax.grid(True, which="major")
        ax.set_xlabel("Temperatura (°C)")
        ax.set_xlim(55, 75)
    ax1.axhline(UMBRAL_ORIG, color="#222222", lw=1)
    ax1.axhline(UMBRAL_RTFO, color="#222222", lw=1, ls="-.")
    ax1.text(75, UMBRAL_ORIG * 1.04, "AASHTO M 320: ≥ 1.0 kPa (original)", ha="right", va="bottom", fontsize=8, color="#222222")
    ax1.text(55.2, UMBRAL_RTFO * 0.93, "≥ 2.2 kPa (residuo RTFO, referencia)", ha="left", va="top", fontsize=8, color="#222222")
    ax1.text(T_PAV + 0.3, 6.6, f"T_pav = {T_PAV:.0f} °C\n(NIC-12, 20 mm)", fontsize=8, color=TXT2)
    ax1.set_ylabel("G*/sen δ (kPa)  — escala log")
    ax1.set_title("(a) Factor de ahuellamiento (DSR, 10 rad/s)", loc="left")
    ax1.set_ylim(0.3, 8)
    for nombre, v in JNR_LIM.items():
        ax2.axhline(v, color="#222222", lw=1, ls="-." if v < 4 else "-")
        ax2.text(74.8, v * 0.95, f"AASHTO M 332 {nombre}: ≤ {v}", fontsize=8, color="#222222", va="top", ha="right")
    ax2.set_ylabel("Jnr3.2 (1/kPa)  — escala log")
    ax2.set_title("(b) Compliancia no recuperable (MSCR, 3.2 kPa)", loc="left")
    ax2.set_ylim(0.6, 30)
    ax1.legend(loc="lower left", fontsize=8.5)
    from matplotlib.ticker import FuncFormatter, FixedLocator
    ax1.yaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2, 3, 5, 8]))
    ax2.yaxis.set_major_locator(FixedLocator([1, 2, 3, 5, 10, 20, 30]))
    for ax in (ax1, ax2):
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    fig.suptitle("Fig. 1 — Reología Superpave del AC-30 con nano-SiO2 en función de T y dosis (modelo)",
                 fontsize=11, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Modelo calibrado con Bhat & Mir (2019); línea base: G*/senδ(64 °C)=1.1 kPa (PRISMA) y η0(60 °C)=300 Pa·s "
             "(Carrillo & Chávez, 2017). Línea discontinua: 6 % con aglomeración.", fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(os.path.join(OUT_DIR, "fig1_reologia_temperatura_dosis.png"))
    plt.close(fig)


def fig2_nanoescala():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    # (a) Sensibilidad al diámetro a 3 %
    d = np.logspace(np.log10(10), np.log10(1000), 300)
    ax1.semilogx(d, 100 * (razon_G(3.0, d, K_G, W_AGL) - 1), color="#257de0", lw=2, label="Aumento de G*/sen δ")
    ax1.semilogx(d, -100 * (razon_Jnr(3.0, d, K_J, W_AGL) - 1), color="#00b894", lw=2, label="Reducción de Jnr3.2")
    for dd, lab in [(15, "15 nm"), (100, "100 nm"), (1000, "1 µm")]:
        g = 100 * (razon_G(3.0, dd, K_G, W_AGL) - 1)
        j = -100 * (razon_Jnr(3.0, dd, K_J, W_AGL) - 1)
        ax1.plot([dd, dd], [g, j], "o", color="#222222", ms=6, zorder=5, mfc="white", mew=1.5)
        ax1.annotate(f"{lab}\nS={area_especifica(dd):.0f} m²/g\n+{g:.0f} % / −{j:.0f} %",
                     (dd, max(g, j)), xytext=(0, 10), textcoords="offset points",
                     ha="center" if dd < 1000 else "right", fontsize=8, color="#222222")
    ax1.set_xlabel("Diámetro de partícula d (nm) — escala log")
    ax1.set_ylabel("Mejora respecto al AC-30 base (%)")
    ax1.set_title("(a) Efecto del tamaño a 3.0 % en peso", loc="left")
    ax1.set_ylim(0, 115)
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8.5)
    # (b) Curva de eficiencia vs dosis
    phi = np.linspace(0, 7, 351)
    for dd, col, lab in [(15, "#257de0", "15 nm (nano)"), (100, "#00b894", "100 nm"), (1000, "#f2a600", "1 µm (micro)")]:
        ax2.plot(phi, 100 * (razon_G(phi, dd, K_G, W_AGL) - 1), color=col, lw=2, label=f"ΔG*/senδ — {lab}")
    ax2.plot(phi, -100 * (razon_Jnr(phi, 15, K_J, W_AGL) - 1), color="#257de0", lw=1.6, ls="--",
             label="−ΔJnr3.2 — 15 nm")
    ax2.plot(phi, 100 * (1 - fraccion_aglomerada(phi, W_AGL)), color="#9c9c9c", lw=1.2, ls=":",
             label="Fracción bien dispersa (%)")
    ax2.axvspan(3.0, 4.0, color="#257de0", alpha=0.08, lw=0)
    ax2.axvspan(5.0, 7.0, color="#f47230", alpha=0.08, lw=0)
    ax2.text(3.5, 104, "Óptimo publicado\n3–4 %", ha="center", fontsize=8, color="#222222")
    ax2.text(6.0, 104, "Aglomeración\n(≥ 5 %)", ha="center", fontsize=8, color="#222222")
    gpk = razon_G(phi, 15, K_G, W_AGL)
    ipk = int(np.argmax(gpk))
    ax2.plot(phi[ipk], 100 * (gpk[ipk] - 1), "o", color="#257de0", ms=7, mec="white", mew=1.5, zorder=5)
    ax2.annotate(f"Pico: {phi[ipk]:.2f} %", (phi[ipk], 100 * (gpk[ipk] - 1)), xytext=(-8, 8),
                 textcoords="offset points", ha="right", fontsize=8)
    g6 = 100 * (razon_G(6.0, 15, K_G, W_AGL) - 1)
    ax2.plot(6.0, g6, "o", color="#f47230", ms=7, mec="white", mew=1.5, zorder=5)
    ax2.annotate(f"6 %: +{g6:.0f} %", (6.0, g6), xytext=(6, 6), textcoords="offset points", fontsize=8)
    ax2.set_xlabel("Dosis de SiO2 φ (% en peso del ligante)")
    ax2.set_ylabel("Mejora (%) / fracción dispersa (%)")
    ax2.set_title("(b) Eficiencia vs. dosis: pico óptimo y caída por aglomeración", loc="left")
    ax2.set_xlim(0, 7)
    ax2.set_ylim(0, 115)
    ax2.grid(True)
    ax2.legend(loc="center left", fontsize=7.8, bbox_to_anchor=(0.0, 0.62))
    fig.suptitle("Fig. 2 — Efecto de nanoescala (área superficial específica) y penalización por aglomeración",
                 fontsize=11, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Rigidización interfacial ∝ φ_dispersa·S(d), S = 6/(ρd). Aglomeración: logística centrada en 5.0 % "
             "(Chen et al., 2021; Ezzat et al., 2016). Mejoras independientes de T (supuesto).", fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(os.path.join(OUT_DIR, "fig2_efecto_nanoescala_aglomeracion.png"))
    plt.close(fig)


def fig3_ahuellamiento(df_esc, modelos):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    N = np.logspace(0, 6.5, 300)
    for r in df_esc.itertuples():
        nombre = r.Escenario
        rd = deformacion_permanente(r.a_ley_potencial, N) * H_AC
        ax1.loglog(N, rd, color=COLORES[nombre], lw=2, label=nombre,
                   ls="--" if "aglomerada" in nombre else (":" if "micro" in nombre else "-"))
    ax1.axhline(RD_LIM, color="#222222", lw=1)
    ax1.text(1.3, RD_LIM * 1.08, f"Rodera terminal {RD_LIM} mm", fontsize=8)
    ax1.axvline(N_REF, color="#b0b0b0", lw=1, ls=":")
    ax1.text(N_REF * 0.9, 0.012, "N de diseño\n(10⁶ ESAL)", ha="right", fontsize=8, color=TXT2)
    ax1.set_xlabel("Ciclos de carga N (ejes equivalentes de 80 kN)")
    ax1.set_ylabel("Profundidad de rodera (mm) — escala log")
    ax1.set_title(f"(a) Ley potencial ε_p = a·N^b (b = {B_EXP}), 61 °C", loc="left")
    ax1.set_ylim(0.01, 40)
    ax1.grid(True, which="major")
    ax1.legend(loc="lower right", fontsize=8, bbox_to_anchor=(0.98, 0.10))
    sec = ax1.secondary_yaxis("right", functions=(lambda mm: mm / H_AC * 1e6, lambda me: me * H_AC / 1e6))
    sec.set_ylabel("ε_p (microdeformación)")
    # (b) Respuesta Burgers en los primeros 5 pulsos
    finales = []
    for nombre, (mb, mm, rG, rJ) in modelos.items():
        t, eps, ev, eke = mm.simular(pulso_haversine, 5.0, n_puntos=5001)
        ax2.plot(t, eps * 1e6, color=COLORES[nombre], lw=1.6,
                 ls="--" if "aglomerada" in nombre else (":" if "micro" in nombre else "-"))
        finales.append([eps[-1] * 1e6, ev[-1] * 1e6])
    # etiquetas de deformación permanente (viscosa) acumulada, separadas para no superponerse
    finales.sort(key=lambda v: v[0])
    y_prev = -1e9
    for y, ev_f in finales:
        y_lab = max(y, y_prev + 420)
        ax2.text(5.05, y_lab, f"{ev_f:,.0f} µε", fontsize=7.5, va="center", color="#222222")
        y_prev = y_lab
    ax2.text(5.05, max(v[0] for v in finales) + 1500, "ε viscosa (5 ciclos)", fontsize=7.5, color=TXT2)
    ax2.set_xlabel("Tiempo (s)")
    ax2.set_ylabel("Deformación total ε (microdeformación)")
    ax2.set_title("(b) Burgers: 5 pulsos haversine 0.1 s (80 kN, 10 Hz)", loc="left")
    ax2.set_xlim(0, 5.6)
    ax2.grid(True)
    fig.suptitle("Fig. 3 — Deformación permanente acumulada a 61 °C: Escenarios 1, 2 y 3",
                 fontsize=11, x=0.01, ha="left")
    fig.text(0.01, 0.005, "η1 de la mezcla escalado con la reducción de Jnr3.2 del ligante; E1 con el aumento de G*/senδ. "
             "Escala absoluta normalizada: la línea base alcanza 12.5 mm a 10⁶ ESAL (supuesto).", fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(os.path.join(OUT_DIR, "fig3_ahuellamiento_burgers.png"))
    plt.close(fig)


def fig4_validacion(tabla, m_hold, loo, m_loo):
    fig, ax = plt.subplots(figsize=(6.6, 6.0))
    lim = (-70, 100)
    ax.plot(lim, lim, color="#9c9c9c", lw=1)
    xx = np.array(lim)
    ax.fill_between(xx, xx - 0.2 * np.abs(xx), xx + 0.2 * np.abs(xx), color="#9c9c9c", alpha=0.10, lw=0,
                    label="±20 %")
    estilo = {"Calibración": dict(marker="s", color="#4a4a4a"),
              "Validación independiente": dict(marker="o", color="#257de0"),
              "Fuera de dominio (híbrido)": dict(marker="D", color="#c4c4c4")}
    usados = set()
    for r in tabla.itertuples():
        st = estilo[r.Uso]
        lab = r.Uso if r.Uso not in usados else None
        usados.add(r.Uso)
        if r.Rango_pred is not None:
            ax.plot([r.Observado_pct] * 2, r.Rango_pred, color=st["color"], lw=1.5)
        ax.plot(r.Observado_pct, r.Predicho_pct, ls="none", ms=9, mec="white", mew=1.5, label=lab, **st)
        off = {("E01", "ΔJnr3.2"): (-8, 10, "right"), ("E02", "Δ rodera (mezcla)"): (8, 6, "left"), ("E06", "ΔG*/senδ"): (8, 4, "left")}
        dx, dy, ha = off.get((r.ID, r.Propiedad), (4, -12, "left"))
        ax.annotate(f"{r.ID} {r.Propiedad}", (r.Observado_pct, r.Predicho_pct), xytext=(dx, dy), ha=ha,
                    textcoords="offset points", fontsize=7.5, color="#222222")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.axhline(0, color="#d0d0d0", lw=0.8)
    ax.axvline(0, color="#d0d0d0", lw=0.8)
    ax.set_xlabel("Cambio experimental respecto al control (%) — literatura PRISMA")
    ax.set_ylabel("Cambio predicho por el modelo (%)")
    ax.set_title("Fig. 4 — Gráfico de paridad: modelo vs. estudios incluidos", loc="left")
    ax.grid(True)
    ax.text(-66, 92, f"Validación independiente (n={int((tabla.Uso=='Validación independiente').sum())}):\n"
                     f"  MAPE = {m_hold[0]:.1f} %   R² = {m_hold[1]:.3f}   RMSE = {m_hold[2]:.1f} pp\n"
                     f"Validación cruzada LOO (n={len(loo)}):\n"
                     f"  MAPE = {m_loo[0]:.1f} %   R² = {m_loo[1]:.3f}   RMSE = {m_loo[2]:.1f} pp",
            fontsize=8, va="top", family="DejaVu Sans Mono",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#d0d0d0"))
    ax.legend(loc="lower right", fontsize=8)
    fig.text(0.01, 0.005, "R² sobre datos de signo mixto (G↑, Jnr↓) está inflado: interpretar junto a MAPE. "
             "Barra en E03: predicción a 2–3 %.", fontsize=7, color=TXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(OUT_DIR, "fig4_validacion_experimental.png"))
    plt.close(fig)


# =============================================================================
# 6. RESUMEN MARKDOWN
# =============================================================================
def md_tabla(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(v) else (f"{v:,.4g}" if isinstance(v, float) else str(v))
                                     for v in r.values) + " |")
    return "\n".join(out)


def escribir_resumen(df_esc, tabla_val, m_hold, loo, m_loo, df_econ, t_km, sens_b):
    base = df_esc.iloc[0]
    s3 = df_esc.iloc[1]
    s4 = df_esc.iloc[2]
    mic = df_esc.iloc[3]
    s6 = df_esc.iloc[4]
    econ3 = df_econ[(df_econ.Escenario == s3.Escenario) & (df_econ.Precio_SiO2 == "base")]
    econ4 = df_econ[(df_econ.Escenario == s4.Escenario) & (df_econ.Precio_SiO2 == "base")]
    t_cols = ["Escenario", "SiO2_%", "d_nm", "G*/senδ_61C_kPa", "G*/senδ_64C_kPa", "Jnr3.2_61C_1/kPa",
              "Jnr3.2_MSCR_sim_61C", "%R_MSCR_sim_61C", "Nivel_transito_M332_61C", "Tc_PG_continua_C",
              "Grado_PG_sup", "Rodera_Nref_mm", "Reduccion_rodera_%", "Vida_relativa_b0.40", "Vida_relativa_lineal_b1"]
    econ_cols = ["Escenario", "Precio_SiO2", "USD_kg", "kg_SiO2_por_t", "Sobrecosto_USD_t", "Sobrecosto_pct",
                 "Sobrecosto_USD_km_carril", "Criterio_vida", "Vida_relativa", "Costo_por_ESAL_relativo",
                 "Precio_equilibrio_USD_kg"]
    econ_md = df_econ[df_econ.Escenario.isin([s3.Escenario, s4.Escenario])][econ_cols]
    val_md = tabla_val.drop(columns=["Rango_pred"])
    traz = pd.DataFrame(TRAZABILIDAD)

    texto = f"""# Resumen técnico — Fase 3: Modelado y simulación del AC-30 modificado con nano-SiO2 (NIC-12)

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
publicados: G*/sen δ = {G_SIN_64:.2f} kPa a 64 °C (control VG-30 de Bhat & Mir, 2019, equivalente al AC-30) y la
viscosidad absoluta del AC-30 local a 60 °C, η0 = 300 Pa·s (Carrillo González & Chávez Chávez, 2017). A partir de
esta última se derivó Jnr3.2(60 °C) = t_carga/η0 = {Jnr_base(60):.2f} kPa⁻¹, válido para un ligante
prácticamente newtoniano a esa temperatura. La dependencia térmica se modeló con un decaimiento exponencial
(β = ln2/6 °C⁻¹, supuesto: G*/sen δ se reduce a la mitad por grado PG). El efecto de la SiO2 se descompuso en:
(i) un refuerzo hidrodinámico volumétrico (Einstein, 1 + 2.5φv), y (ii) una rigidización interfacial
proporcional al área superficial efectiva A = φ·[(1−p)·S(d) + p·S(D_agl)], con S(d) = 6/(ρd). Para 15 nm,
S = {area_especifica(15):.0f} m²/g, coherente con el área BET publicada de 180–200 m²/g (Cheraghian et al., 2021;
Taherkhani & Afroozi, 2017). La fracción aglomerada p(φ) sigue una función logística centrada en 5.0 %
(Chen et al., 2021; Ezzat et al., 2016), con un ancho w = {W_AGL:.3f} % derivado como el que lleva el máximo de desempeño a la menor dosis
posible ({dosis_pico(K_G, W_AGL):.2f} %). Con el 50 % de aglomeración fijado en 5.0 %, ningún ancho coloca el pico por debajo de
≈4 %, por lo que el modelo reproduce el límite superior del óptimo publicado (3.0–4.0 %). Los coeficientes interfaciales
(k_G = {K_G:.3e}, k_J = {K_J:.3e}) se calibraron **únicamente** con Bhat & Mir (2019), el estudio con ligante más
equivalente al AC-30, y los demás estudios se reservaron para la validación.

**Módulo 2 — Deformación permanente viscoelástica.** Se empleó el modelo de Burgers de cuatro elementos
(Maxwell + Kelvin-Voigt; Alhelyani & Zhang, 2023), integrado numéricamente (SciPy, `solve_ivp`, LSODA) en dos
escalas: (2A) en el *ligante* se simuló el ensayo MSCR (AASHTO T 350; 10 ciclos de 1 s de carga a 3.2 kPa
y 9 s de recuperación) a 61 °C, con η1 = 1/Jnr3.2 y con E2, η2 derivados para que el módulo de pérdida del
Burgers reproduzca el G*/sen δ del Módulo 1; (2B) en la *mezcla*, bajo pulsos haversine de 0.1 s
(eje de 80 kN, presión de contacto de 0.70 MPa, 10 Hz) con 0.9 s de reposo. En los escenarios modificados,
η1 se escaló en proporción inversa a la reducción de Jnr3.2 y E1 en proporción al aumento de G*/sen δ. La
deformación viscosa del primer ciclo define el coeficiente *a* de la ley potencial ε_p = a·N^b (Kumar, 2025),
con b = {B_EXP} (supuesto) y b = 1 como cota conservadora (acumulación lineal del Burgers). La escala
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

**Reología a 61 °C.** El AC-30 sin modificar presenta G*/sen δ = {base['G*/senδ_61C_kPa']:.2f} kPa y
Jnr3.2 = {base['Jnr3.2_61C_1/kPa']:.2f} kPa⁻¹ (nivel de tránsito {base['Nivel_transito_M332_61C']} según AASHTO M 332), con una
temperatura crítica continua de {base['Tc_PG_continua_C']:.1f} °C ({base['Grado_PG_sup']}). Con 3.0 % de nano-SiO2 de 15 nm,
G*/sen δ sube a {s3['G*/senδ_61C_kPa']:.2f} kPa (+{100*(s3.Razon_G-1):.0f} %) y Jnr3.2 baja a {s3['Jnr3.2_61C_1/kPa']:.2f} kPa⁻¹
({100*(s3.Razon_Jnr-1):.0f} %), con lo que el ligante pasa al nivel {s3['Nivel_transito_M332_61C']}. Con 4.0 % los valores son
{s4['G*/senδ_61C_kPa']:.2f} kPa (+{100*(s4.Razon_G-1):.0f} %) y {s4['Jnr3.2_61C_1/kPa']:.2f} kPa⁻¹ ({100*(s4.Razon_Jnr-1):.0f} %). La temperatura crítica
continua se desplaza +{s3.Tc_PG_continua_C-base.Tc_PG_continua_C:.1f} °C (3 %) y +{s4.Tc_PG_continua_C-base.Tc_PG_continua_C:.1f} °C (4 %). Esto queda cerca del salto de un grado PG que reportan Bhat & Mir (2019) y
Fini et al. (2016), pero no lo alcanza con el valor de control central (1.1 kPa). Con la cota superior publicada
(1.2 kPa), la dosis de 3 % alcanza {temperatura_critica(s3.Razon_G, 1.2):.1f} °C. La simulación MSCR del Burgers reproduce
Jnr3.2 ({s3['Jnr3.2_MSCR_sim_61C']:.2f} kPa⁻¹ a 3 %) y muestra un aumento de la recuperación %R de
{base['%R_MSCR_sim_61C']:.1f} % a {s3['%R_MSCR_sim_61C']:.1f} %, cualitativamente coherente con Sukhija et al. (2021).

**Efecto de nanoescala.** Con la misma dosis de 3 %, la SiO2 micrométrica (1 µm, S = {mic.S_m2_g:.1f} m²/g)
solo aumenta G*/sen δ en +{100*(mic.Razon_G-1):.1f} %, frente a +{100*(s3.Razon_G-1):.0f} % para 15 nm (S = {s3.S_m2_g:.0f} m²/g). Casi toda la
mejora proviene del término interfacial (área superficial), no del volumétrico. El máximo de desempeño
se ubica en {dosis_pico(K_G, W_AGL):.2f} %; entre 3 % y 4 % la ganancia adicional es de solo {100*(s4.Razon_G-s3.Razon_G):.0f} puntos. Con 6 % la fracción aglomerada llega a {s6['Frac_aglomerada_%']:.0f} % y la mejora cae a
+{100*(s6.Razon_G-1):.0f} % en G*/sen δ y {100*(s6.Razon_Jnr-1):.0f} % en Jnr3.2.

**Ahuellamiento a 61 °C.** Para el mismo tránsito de referencia (10⁶ ESAL), la profundidad de rodera
disminuye {s3['Reduccion_rodera_%']:.0f} % con 3 % de nano-SiO2, {s4['Reduccion_rodera_%']:.0f} % con 4 %, {mic['Reduccion_rodera_%']:.0f} % con SiO2 micrométrica
y solo {s6['Reduccion_rodera_%']:.0f} % con 6 % aglomerado. La vida útil relativa por criterio de ahuellamiento
es de {s3['Vida_relativa_b0.40']:.1f}× (3 %) y {s4['Vida_relativa_b0.40']:.1f}× (4 %) con b = {B_EXP}, y de {s3['Vida_relativa_lineal_b1']:.2f}× y {s4['Vida_relativa_lineal_b1']:.2f}× con la
cota lineal conservadora (b = 1). La predicción de reducción de rodera para las condiciones de Chen et al. (2021)
(4 %, 20 nm) es {tabla_val[tabla_val.ID=='E02'].Predicho_pct.iloc[0]:.0f} %, frente al −38 % medido en la rueda de Hamburgo.
Es decir, el escalamiento directo ligante→mezcla sobrestima ligeramente el beneficio en mezcla.

**Validación.** Validación independiente (n = {int((tabla_val.Uso=='Validación independiente').sum())}): MAPE = {m_hold[0]:.1f} %,
R² = {m_hold[1]:.3f}, RMSE = {m_hold[2]:.1f} puntos porcentuales. Validación cruzada LOO (n = {len(loo)}): MAPE = {m_loo[0]:.1f} %,
R² = {m_loo[1]:.3f}, RMSE = {m_loo[2]:.1f} pp. El R² está inflado porque los datos combinan cambios positivos (G*/sen δ)
y negativos (Jnr, rodera); el MAPE es la métrica más informativa.

**Costo.** Con un precio base de {REGISTRO_ECON['precio_sio2']:.0f} USD/kg, la dosis de 3 % requiere {econ3.kg_SiO2_por_t.iloc[0]:.2f} kg de SiO2 por tonelada
de mezcla. El sobrecosto es de {econ3.Sobrecosto_USD_t.iloc[0]:.1f} USD/t (+{econ3.Sobrecosto_pct.iloc[0]:.0f} %), unos {econ3.Sobrecosto_USD_km_carril.iloc[0]:,.0f} USD por km-carril de carpeta de
50 mm ({t_km:.0f} t/km). Con 4 % el sobrecosto es de {econ4.Sobrecosto_USD_t.iloc[0]:.1f} USD/t (+{econ4.Sobrecosto_pct.iloc[0]:.0f} %). El costo por ESAL relativo es
{econ3.Costo_por_ESAL_relativo.iloc[0]:.2f} (3 %, b = {B_EXP}) y {econ3.Costo_por_ESAL_relativo.iloc[1]:.2f} con la cota lineal: en ambos casos es menor que 1, así que la modificación
resulta costo-efectiva frente al criterio de ahuellamiento. El precio de equilibrio de la SiO2 (cota lineal, 3 %) es de
{econ3.Precio_equilibrio_USD_kg.iloc[1]:.0f} USD/kg.

**Limitaciones.** (1) β, los parámetros de Burgers de la mezcla, b y los costos son supuestos de diseño: deben
calibrarse con DSR/MSCR y ensayos de carga repetida del AC-30 local. (2) Se supone que la mejora relativa
es independiente de la temperatura y del envejecimiento (no se simula RTFO/PAV; el umbral de 2.2 kPa se
muestra solo como referencia). (3) La vida útil relativa considera solo el ahuellamiento; la fatiga y el
envejecimiento la limitarán. (4) Los puntos de validación son pocos (n = 4 a 6).

## 3. Tablas numéricas — escenarios a 61 °C

{md_tabla(df_esc[t_cols])}

### Sensibilidad de la vida útil relativa al exponente b

{md_tabla(sens_b)}

## 4. Validación

{md_tabla(val_md)}

**Validación cruzada LOO**

{md_tabla(loo.round(1))}

## 4b. Análisis técnico-económico (precio base de SiO2)

{md_tabla(econ_md[econ_md.Precio_SiO2 == 'base'])}

Sensibilidad completa al precio (bajo/base/alto): `resultados_simulacion/analisis_economico.csv`.

## 5. Tabla de trazabilidad de parámetros

{md_tabla(traz)}

## 6. Archivos generados

- `resultados_simulacion/fig1_reologia_temperatura_dosis.png`
- `resultados_simulacion/fig2_efecto_nanoescala_aglomeracion.png`
- `resultados_simulacion/fig3_ahuellamiento_burgers.png`
- `resultados_simulacion/fig4_validacion_experimental.png`
- `tablas_resultados.csv` (escenarios), `resultados_simulacion/trazabilidad_parametros.csv`,
  `resultados_simulacion/validacion.csv`, `resultados_simulacion/analisis_economico.csv`
"""
    with open(os.path.join(BASE_DIR, "resumen_tecnico_fase3.md"), "w", encoding="utf-8") as f:
        f.write(texto)


# =============================================================================
# PROGRAMA PRINCIPAL
# =============================================================================
def main():
    try:  # consolas de Windows (cp1252) no imprimen letras griegas
        import sys
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print("=" * 78)
    print(" Simulación AC-30 + nano-SiO2 — corredor NIC-12 (León-Chinandega)")
    print("=" * 78)
    print(f"Calibración: k_G = {K_G:.4e}, k_J = {K_J:.4e}, w_agl = {W_AGL:.4f} %, η1,mix = {ETA1_MIX0:.2f} MPa·s")

    df_esc, modelos = evaluar_escenarios()
    tabla_val, m_hold, loo, m_loo = validar()
    df_econ, t_km = analisis_economico(df_esc)

    sens_b = pd.DataFrame([
        {"b": b, **{r.Escenario: round(float(vida_relativa(r.Razon_Jnr, b)), 2) for r in df_esc.iloc[1:].itertuples()}}
        for b in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 1.00)])

    # --- Salidas tabulares -----------------------------------------------------
    df_out = df_esc.copy()
    df_out["a_ley_potencial"] = df_out["a_ley_potencial"].map(lambda v: f"{v:.4e}")
    df_out.to_csv(os.path.join(BASE_DIR, "tablas_resultados.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(TRAZABILIDAD).to_csv(os.path.join(OUT_DIR, "trazabilidad_parametros.csv"), index=False, encoding="utf-8-sig")
    tabla_val.to_csv(os.path.join(OUT_DIR, "validacion.csv"), index=False, encoding="utf-8-sig")
    df_econ.to_csv(os.path.join(OUT_DIR, "analisis_economico.csv"), index=False, encoding="utf-8-sig")
    sens_b.to_csv(os.path.join(OUT_DIR, "sensibilidad_exponente_b.csv"), index=False, encoding="utf-8-sig")

    # --- Figuras ---------------------------------------------------------------
    fig1_reologia()
    fig2_nanoescala()
    fig3_ahuellamiento(df_esc, modelos)
    fig4_validacion(tabla_val, m_hold, loo, m_loo)
    escribir_resumen(df_esc, tabla_val, m_hold, loo, m_loo, df_econ, t_km, sens_b)

    # --- Consola -------------------------------------------------------------
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\nEscenarios a 61 °C:")
    print(df_esc[["Escenario", "Razon_G", "Razon_Jnr", "G*/senδ_61C_kPa", "Jnr3.2_61C_1/kPa", "Jnr3.2_MSCR_sim_61C",
                  "%R_MSCR_sim_61C", "Tc_PG_continua_C", "Rodera_Nref_mm", "Reduccion_rodera_%",
                  "Vida_relativa_b0.40"]].to_string(index=False))
    print("\nValidación:")
    print(tabla_val[["ID", "Propiedad", "Observado_pct", "Predicho_pct", "Error_rel_pct", "Uso"]].to_string(index=False))
    print(f"\nHold-out: MAPE={m_hold[0]:.1f} %  R²={m_hold[1]:.3f}  RMSE={m_hold[2]:.1f} pp")
    print(f"LOO     : MAPE={m_loo[0]:.1f} %  R²={m_loo[1]:.3f}  RMSE={m_loo[2]:.1f} pp")
    print(f"\nArchivos escritos en: {BASE_DIR}")


if __name__ == "__main__":
    main()
