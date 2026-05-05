"""
=============================================================================
SISTEMA EXPERTO DIFUSO PARA LA EVALUACIÓN DEL RIESGO DE BURNOUT
Y BIENESTAR LABORAL EN ENTORNOS DIGITALES
=============================================================================
Basado en el Inventario de Burnout de Maslach (MBI)
Implementado con lógica difusa (scikit-fuzzy)
=============================================================================
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

# ===========================================================================
# 1. DEFINICIÓN DE VARIABLES DIFUSAS
# ===========================================================================

# ---- VARIABLES DE ENTRADA ----

# 1. Carga de Trabajo Percibida (0-10)
carga_trabajo = ctrl.Antecedent(np.arange(0, 11, 0.1), 'carga_trabajo')

# 2. Calidad del Sueño (0-10)
calidad_sueno = ctrl.Antecedent(np.arange(0, 11, 0.1), 'calidad_sueno')

# 3. Horas de Conexión Digital (0-16 horas)
horas_conexion = ctrl.Antecedent(np.arange(0, 17, 0.1), 'horas_conexion')

# 4. Apoyo Social / Clima Organizacional (0-10)
apoyo_social = ctrl.Antecedent(np.arange(0, 11, 0.1), 'apoyo_social')

# 5. Frecuencia de Pausas Activas (pausas por jornada, 0-10)
pausas_activas = ctrl.Antecedent(np.arange(0, 11, 0.1), 'pausas_activas')

# ---- VARIABLE DE SALIDA ----

# Nivel de Riesgo de Burnout (0-100)
riesgo_burnout = ctrl.Consequent(np.arange(0, 101, 1), 'riesgo_burnout')

# ===========================================================================
# 2. FUNCIONES DE PERTENENCIA (MEMBERSHIP FUNCTIONS)
# ===========================================================================

# ---- Carga de Trabajo (0-10) ----
# Ligera: 0-3, Manejable: 2-6, Abrumadora: 5-10
carga_trabajo['ligera']      = fuzz.trimf(carga_trabajo.universe, [0, 0, 4])
carga_trabajo['manejable']   = fuzz.trimf(carga_trabajo.universe, [2, 5, 7])
carga_trabajo['abrumadora']  = fuzz.trimf(carga_trabajo.universe, [5, 10, 10])

# ---- Calidad del Sueño (0-10) ----
# Insuficiente: 0-3, Pobre: 2-5, Aceptable: 4-7, Excelente: 6-10
calidad_sueno['insuficiente'] = fuzz.trimf(calidad_sueno.universe, [0, 0, 3])
calidad_sueno['pobre']        = fuzz.trimf(calidad_sueno.universe, [2, 4, 6])
calidad_sueno['aceptable']    = fuzz.trimf(calidad_sueno.universe, [4, 6, 8])
calidad_sueno['excelente']    = fuzz.trimf(calidad_sueno.universe, [7, 10, 10])

# ---- Horas de Conexión Digital (0-16h) ----
# Reducida: <4h, Estándar: 4-8h, Excesiva: >10h
horas_conexion['reducida']   = fuzz.trimf(horas_conexion.universe, [0, 0, 5])
horas_conexion['estandar']   = fuzz.trimf(horas_conexion.universe, [3, 7, 10])
horas_conexion['excesiva']   = fuzz.trimf(horas_conexion.universe, [8, 16, 16])

# ---- Apoyo Social (0-10) ----
# Hostil: 0-3, Neutro: 2-6, Colaborativo: 5-10
apoyo_social['hostil']        = fuzz.trimf(apoyo_social.universe, [0, 0, 4])
apoyo_social['neutro']        = fuzz.trimf(apoyo_social.universe, [2, 5, 8])
apoyo_social['colaborativo']  = fuzz.trimf(apoyo_social.universe, [6, 10, 10])

# ---- Pausas Activas (número de pausas por jornada, 0-10) ----
# Nula: 0-2, Esporádica: 1-5, Frecuente: 4-10
pausas_activas['nula']        = fuzz.trimf(pausas_activas.universe, [0, 0, 3])
pausas_activas['esporadica']  = fuzz.trimf(pausas_activas.universe, [1, 4, 7])
pausas_activas['frecuente']   = fuzz.trimf(pausas_activas.universe, [5, 10, 10])

# ---- Riesgo de Burnout (0-100) ----
# Bajo: 0-25, Moderado: 20-50, Alto: 45-75, Crítico: 70-100
riesgo_burnout['bajo']     = fuzz.trimf(riesgo_burnout.universe, [0, 0, 30])
riesgo_burnout['moderado'] = fuzz.trimf(riesgo_burnout.universe, [20, 40, 60])
riesgo_burnout['alto']     = fuzz.trimf(riesgo_burnout.universe, [50, 70, 85])
riesgo_burnout['critico']  = fuzz.trimf(riesgo_burnout.universe, [75, 100, 100])

# ===========================================================================
# 3. REGLAS DE INFERENCIA IF-THEN
# ===========================================================================

reglas = [
    # --- RIESGO CRÍTICO ---
    ctrl.Rule(
        carga_trabajo['abrumadora'] & calidad_sueno['insuficiente'] & horas_conexion['excesiva'],
        riesgo_burnout['critico']
    ),
    ctrl.Rule(
        carga_trabajo['abrumadora'] & apoyo_social['hostil'] & pausas_activas['nula'],
        riesgo_burnout['critico']
    ),
    ctrl.Rule(
        carga_trabajo['abrumadora'] & calidad_sueno['pobre'] & apoyo_social['hostil'],
        riesgo_burnout['critico']
    ),
    ctrl.Rule(
        horas_conexion['excesiva'] & calidad_sueno['insuficiente'] & apoyo_social['hostil'],
        riesgo_burnout['critico']
    ),

    # --- RIESGO ALTO ---
    ctrl.Rule(
        carga_trabajo['abrumadora'] & calidad_sueno['insuficiente'],
        riesgo_burnout['alto']
    ),
    ctrl.Rule(
        carga_trabajo['abrumadora'] & horas_conexion['excesiva'],
        riesgo_burnout['alto']
    ),
    ctrl.Rule(
        carga_trabajo['abrumadora'] & pausas_activas['nula'],
        riesgo_burnout['alto']
    ),
    ctrl.Rule(
        calidad_sueno['insuficiente'] & apoyo_social['hostil'],
        riesgo_burnout['alto']
    ),
    ctrl.Rule(
        horas_conexion['excesiva'] & apoyo_social['hostil'],
        riesgo_burnout['alto']
    ),
    ctrl.Rule(
        carga_trabajo['manejable'] & calidad_sueno['insuficiente'] & apoyo_social['hostil'],
        riesgo_burnout['alto']
    ),
    ctrl.Rule(
        horas_conexion['excesiva'] & pausas_activas['nula'],
        riesgo_burnout['alto']
    ),

    # --- RIESGO MODERADO ---
    ctrl.Rule(
        carga_trabajo['manejable'] & calidad_sueno['pobre'],
        riesgo_burnout['moderado']
    ),
    ctrl.Rule(
        carga_trabajo['manejable'] & horas_conexion['excesiva'],
        riesgo_burnout['moderado']
    ),
    ctrl.Rule(
        carga_trabajo['abrumadora'] & apoyo_social['neutro'],
        riesgo_burnout['moderado']
    ),
    ctrl.Rule(
        calidad_sueno['pobre'] & horas_conexion['estandar'],
        riesgo_burnout['moderado']
    ),
    ctrl.Rule(
        carga_trabajo['manejable'] & apoyo_social['hostil'],
        riesgo_burnout['moderado']
    ),
    ctrl.Rule(
        horas_conexion['estandar'] & pausas_activas['nula'] & apoyo_social['neutro'],
        riesgo_burnout['moderado']
    ),
    ctrl.Rule(
        carga_trabajo['abrumadora'] & pausas_activas['frecuente'] & apoyo_social['colaborativo'],
        riesgo_burnout['moderado']
    ),

    # --- RIESGO BAJO ---
    ctrl.Rule(
        carga_trabajo['ligera'] & calidad_sueno['excelente'],
        riesgo_burnout['bajo']
    ),
    ctrl.Rule(
        carga_trabajo['ligera'] & apoyo_social['colaborativo'],
        riesgo_burnout['bajo']
    ),
    ctrl.Rule(
        calidad_sueno['excelente'] & horas_conexion['reducida'],
        riesgo_burnout['bajo']
    ),
    ctrl.Rule(
        pausas_activas['frecuente'] & apoyo_social['colaborativo'] & calidad_sueno['aceptable'],
        riesgo_burnout['bajo']
    ),
    ctrl.Rule(
        carga_trabajo['manejable'] & calidad_sueno['excelente'] & apoyo_social['colaborativo'],
        riesgo_burnout['bajo']
    ),
    ctrl.Rule(
        horas_conexion['reducida'] & pausas_activas['frecuente'] & apoyo_social['colaborativo'],
        riesgo_burnout['bajo']
    ),
    ctrl.Rule(
        carga_trabajo['ligera'] & horas_conexion['reducida'] & pausas_activas['frecuente'],
        riesgo_burnout['bajo']
    ),

    # --- REGLAS DE COBERTURA GENERAL (casos intermedios) ---
    ctrl.Rule(
        carga_trabajo['manejable'] & calidad_sueno['aceptable'] & horas_conexion['estandar'],
        riesgo_burnout['moderado']
    ),
    ctrl.Rule(
        carga_trabajo['manejable'] & calidad_sueno['aceptable'] & apoyo_social['neutro'],
        riesgo_burnout['moderado']
    ),
    ctrl.Rule(
        carga_trabajo['ligera'] & calidad_sueno['aceptable'],
        riesgo_burnout['bajo']
    ),
    ctrl.Rule(
        carga_trabajo['manejable'] & pausas_activas['esporadica'],
        riesgo_burnout['moderado']
    ),
    ctrl.Rule(
        horas_conexion['estandar'] & calidad_sueno['aceptable'],
        riesgo_burnout['moderado']
    ),
    ctrl.Rule(
        calidad_sueno['pobre'] & pausas_activas['esporadica'],
        riesgo_burnout['moderado']
    ),
    ctrl.Rule(
        apoyo_social['neutro'] & horas_conexion['estandar'],
        riesgo_burnout['moderado']
    ),
    ctrl.Rule(
        carga_trabajo['abrumadora'] & calidad_sueno['aceptable'] & apoyo_social['neutro'],
        riesgo_burnout['alto']
    ),
    ctrl.Rule(
        horas_conexion['excesiva'] & calidad_sueno['pobre'],
        riesgo_burnout['alto']
    ),
    ctrl.Rule(
        calidad_sueno['insuficiente'] & pausas_activas['esporadica'],
        riesgo_burnout['alto']
    ),
    ctrl.Rule(
        carga_trabajo['manejable'] & horas_conexion['estandar'] & apoyo_social['colaborativo'],
        riesgo_burnout['bajo']
    ),
]

# ===========================================================================
# 4. SISTEMA DE CONTROL DIFUSO
# ===========================================================================

sistema_ctrl = ctrl.ControlSystem(reglas)

# ===========================================================================
# 5. FUNCIÓN PRINCIPAL DE EVALUACIÓN
# ===========================================================================

def evaluar_burnout(carga, sueno, conexion, apoyo, pausas, verbose=True):
    """
    Evalúa el riesgo de burnout dado un perfil de entradas.
    
    Parámetros:
        carga    : Carga de trabajo percibida (0-10)
        sueno    : Calidad del sueño (0-10)
        conexion : Horas de conexión digital (0-16)
        apoyo    : Apoyo social/organizacional (0-10)
        pausas   : Frecuencia de pausas activas (0-10)
        verbose  : Mostrar interpretación textual
    
    Retorna:
        float: Nivel de riesgo de burnout (0-100)
    """
    sim = ctrl.ControlSystemSimulation(sistema_ctrl)
    sim.input['carga_trabajo']   = carga
    sim.input['calidad_sueno']   = sueno
    sim.input['horas_conexion']  = conexion
    sim.input['apoyo_social']    = apoyo
    sim.input['pausas_activas']  = pausas

    sim.compute()
    resultado = sim.output['riesgo_burnout']

    if verbose:
        nivel, color, emoji, recomendacion = interpretar_resultado(resultado)
        print(f"\n{'='*60}")
        print(f"  EVALUACIÓN DE RIESGO DE BURNOUT")
        print(f"{'='*60}")
        print(f"  Carga de trabajo     : {carga}/10")
        print(f"  Calidad del sueño    : {sueno}/10")
        print(f"  Horas de conexión    : {conexion}h/día")
        print(f"  Apoyo social         : {apoyo}/10")
        print(f"  Pausas activas       : {pausas}/10")
        print(f"{'─'*60}")
        print(f"  {emoji} Nivel de riesgo    : {resultado:.1f}/100")
        print(f"  📊 Clasificación      : {nivel}")
        print(f"{'─'*60}")
        print(f"  💡 Recomendación:\n  {recomendacion}")
        print(f"{'='*60}\n")

    return resultado


def interpretar_resultado(valor):
    """Interpreta el valor numérico de riesgo en categoría y recomendación."""
    if valor < 25:
        return ("BAJO", "green", "🟢",
                "Situación saludable. Mantén tus hábitos actuales y sigue\n  "
                "priorizando el descanso y el equilibrio digital.")
    elif valor < 50:
        return ("MODERADO", "orange", "🟡",
                "Señales de alerta temprana. Revisa tu carga de trabajo,\n  "
                "introduce pausas activas y limita la exposición a pantallas\n  "
                "fuera del horario laboral.")
    elif valor < 75:
        return ("ALTO", "darkorange", "🟠",
                "Riesgo elevado de burnout. Es urgente implementar un plan\n  "
                "de desconexión digital, mejorar la higiene del sueño y buscar\n  "
                "apoyo en tu entorno social o profesional.")
    else:
        return ("CRÍTICO", "red", "🔴",
                "¡Burnout inminente! Se recomienda consultar con un profesional\n  "
                "de salud mental, solicitar una reducción temporal de carga y\n  "
                "desconexión digital completa fuera del trabajo.")


# ===========================================================================
# 6. VISUALIZACIÓN DE FUNCIONES DE PERTENENCIA
# ===========================================================================

def graficar_funciones_pertenencia():
    """Genera gráficas de todas las funciones de pertenencia."""
    
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle('Funciones de Pertenencia – Sistema Experto Difuso de Burnout',
                 fontsize=14, fontweight='bold', y=0.98)

    colores = ['#2196F3', '#4CAF50', '#FF9800', '#F44336']

    # -- Carga de Trabajo --
    ax = axes[0, 0]
    ax.plot(carga_trabajo.universe,
            fuzz.trimf(carga_trabajo.universe, [0, 0, 4]), 'b-', linewidth=2, label='Ligera')
    ax.plot(carga_trabajo.universe,
            fuzz.trimf(carga_trabajo.universe, [2, 5, 7]), 'g-', linewidth=2, label='Manejable')
    ax.plot(carga_trabajo.universe,
            fuzz.trimf(carga_trabajo.universe, [5, 10, 10]), 'r-', linewidth=2, label='Abrumadora')
    ax.set_title('Carga de Trabajo Percibida', fontweight='bold')
    ax.set_xlabel('Nivel (0-10)'); ax.set_ylabel('Grado de pertenencia')
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(0, 1.1)

    # -- Calidad del Sueño --
    ax = axes[0, 1]
    ax.plot(calidad_sueno.universe,
            fuzz.trimf(calidad_sueno.universe, [0, 0, 3]), 'r-', linewidth=2, label='Insuficiente')
    ax.plot(calidad_sueno.universe,
            fuzz.trimf(calidad_sueno.universe, [2, 4, 6]), color='#FF9800', linewidth=2, label='Pobre')
    ax.plot(calidad_sueno.universe,
            fuzz.trimf(calidad_sueno.universe, [4, 6, 8]), 'g-', linewidth=2, label='Aceptable')
    ax.plot(calidad_sueno.universe,
            fuzz.trimf(calidad_sueno.universe, [7, 10, 10]), 'b-', linewidth=2, label='Excelente')
    ax.set_title('Calidad del Sueño', fontweight='bold')
    ax.set_xlabel('Nivel (0-10)'); ax.set_ylabel('Grado de pertenencia')
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(0, 1.1)

    # -- Horas de Conexión --
    ax = axes[1, 0]
    ax.plot(horas_conexion.universe,
            fuzz.trimf(horas_conexion.universe, [0, 0, 5]), 'g-', linewidth=2, label='Reducida (<4h)')
    ax.plot(horas_conexion.universe,
            fuzz.trimf(horas_conexion.universe, [3, 7, 10]), color='#FF9800', linewidth=2, label='Estándar (6-8h)')
    ax.plot(horas_conexion.universe,
            fuzz.trimf(horas_conexion.universe, [8, 16, 16]), 'r-', linewidth=2, label='Excesiva (>10h)')
    ax.set_title('Horas de Conexión Digital', fontweight='bold')
    ax.set_xlabel('Horas/día (0-16)'); ax.set_ylabel('Grado de pertenencia')
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(0, 1.1)

    # -- Apoyo Social --
    ax = axes[1, 1]
    ax.plot(apoyo_social.universe,
            fuzz.trimf(apoyo_social.universe, [0, 0, 4]), 'r-', linewidth=2, label='Hostil')
    ax.plot(apoyo_social.universe,
            fuzz.trimf(apoyo_social.universe, [2, 5, 8]), color='#FF9800', linewidth=2, label='Neutro')
    ax.plot(apoyo_social.universe,
            fuzz.trimf(apoyo_social.universe, [6, 10, 10]), 'g-', linewidth=2, label='Colaborativo')
    ax.set_title('Apoyo Social / Clima Organizacional', fontweight='bold')
    ax.set_xlabel('Nivel (0-10)'); ax.set_ylabel('Grado de pertenencia')
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(0, 1.1)

    # -- Pausas Activas --
    ax = axes[2, 0]
    ax.plot(pausas_activas.universe,
            fuzz.trimf(pausas_activas.universe, [0, 0, 3]), 'r-', linewidth=2, label='Nula')
    ax.plot(pausas_activas.universe,
            fuzz.trimf(pausas_activas.universe, [1, 4, 7]), color='#FF9800', linewidth=2, label='Esporádica')
    ax.plot(pausas_activas.universe,
            fuzz.trimf(pausas_activas.universe, [5, 10, 10]), 'g-', linewidth=2, label='Frecuente')
    ax.set_title('Frecuencia de Pausas Activas', fontweight='bold')
    ax.set_xlabel('Pausas por jornada (0-10)'); ax.set_ylabel('Grado de pertenencia')
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(0, 1.1)

    # -- Riesgo de Burnout (salida) --
    ax = axes[2, 1]
    ax.plot(riesgo_burnout.universe,
            fuzz.trimf(riesgo_burnout.universe, [0, 0, 30]), 'g-', linewidth=2, label='Bajo')
    ax.plot(riesgo_burnout.universe,
            fuzz.trimf(riesgo_burnout.universe, [20, 40, 60]), color='#FF9800', linewidth=2, label='Moderado')
    ax.plot(riesgo_burnout.universe,
            fuzz.trimf(riesgo_burnout.universe, [50, 70, 85]), color='darkorange', linewidth=2, label='Alto')
    ax.plot(riesgo_burnout.universe,
            fuzz.trimf(riesgo_burnout.universe, [75, 100, 100]), 'r-', linewidth=2, label='Crítico')
    ax.set_title('⚡ Riesgo de Burnout (SALIDA)', fontweight='bold')
    ax.set_xlabel('Nivel de riesgo (0-100)'); ax.set_ylabel('Grado de pertenencia')
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(0, 1.1)

    plt.tight_layout()
    plt.savefig('/home/claude/funciones_pertenencia.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Gráfica de funciones de pertenencia guardada.")


# ===========================================================================
# 7. PRUEBAS DEL SISTEMA
# ===========================================================================

def ejecutar_pruebas():
    """Ejecuta una batería de pruebas con perfiles representativos."""

    print("\n" + "="*60)
    print("  BATERÍA DE PRUEBAS – SISTEMA EXPERTO DIFUSO DE BURNOUT")
    print("="*60)

    casos = [
        {
            "nombre": "Perfil 1: Trabajador en estado óptimo",
            "params": (2, 9, 4, 9, 8),
        },
        {
            "nombre": "Perfil 2: Empleado con carga moderada",
            "params": (5, 6, 7, 6, 4),
        },
        {
            "nombre": "Perfil 3: Profesional en riesgo alto",
            "params": (8, 3, 12, 3, 1),
        },
        {
            "nombre": "Perfil 4: Burnout crítico inminente",
            "params": (9, 1, 14, 1, 0),
        },
        {
            "nombre": "Perfil 5: Estudiante universitario típico",
            "params": (6, 5, 9, 5, 3),
        },
    ]

    resultados = []
    for caso in casos:
        print(f"\n>>> {caso['nombre']}")
        c, s, h, a, p = caso['params']
        r = evaluar_burnout(c, s, h, a, p, verbose=True)
        resultados.append((caso['nombre'], r))

    return resultados


def graficar_comparativa(resultados):
    """Gráfico de barras comparando los resultados de las pruebas."""

    nombres = [r[0].replace("Perfil ", "P").split(":")[0] + "\n" + r[0].split(": ")[1]
               for r in resultados]
    valores = [r[1] for r in resultados]
    colores_barra = []
    for v in valores:
        if v < 25:   colores_barra.append('#4CAF50')
        elif v < 50: colores_barra.append('#FF9800')
        elif v < 75: colores_barra.append('#FF5722')
        else:        colores_barra.append('#F44336')

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(len(nombres)), valores, color=colores_barra, width=0.6,
                  edgecolor='white', linewidth=1.5)

    ax.axhline(y=25, color='#4CAF50', linestyle='--', alpha=0.7, linewidth=1.5, label='Umbral Bajo (25)')
    ax.axhline(y=50, color='#FF9800', linestyle='--', alpha=0.7, linewidth=1.5, label='Umbral Moderado (50)')
    ax.axhline(y=75, color='#F44336', linestyle='--', alpha=0.7, linewidth=1.5, label='Umbral Alto (75)')

    for bar, val in zip(bars, valores):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                f'{val:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

    ax.set_xticks(range(len(nombres)))
    ax.set_xticklabels(nombres, fontsize=9)
    ax.set_ylabel('Nivel de Riesgo de Burnout (0-100)', fontsize=11)
    ax.set_title('Comparativa de Riesgo de Burnout por Perfil', fontsize=13, fontweight='bold')
    ax.set_ylim(0, 110)
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(axis='y', alpha=0.3)

    leyenda = [
        mpatches.Patch(color='#4CAF50', label='🟢 Bajo (0-25)'),
        mpatches.Patch(color='#FF9800', label='🟡 Moderado (25-50)'),
        mpatches.Patch(color='#FF5722', label='🟠 Alto (50-75)'),
        mpatches.Patch(color='#F44336', label='🔴 Crítico (75-100)'),
    ]
    ax.legend(handles=leyenda, loc='upper left', fontsize=9)

    plt.tight_layout()
    plt.savefig('/home/claude/comparativa_pruebas.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n✅ Gráfica comparativa guardada.")


# ===========================================================================
# 8. ENTRADA INTERACTIVA (modo usuario)
# ===========================================================================

def modo_interactivo():
    """Permite al usuario introducir sus propios valores."""
    print("\n" + "="*60)
    print("  EVALUACIÓN PERSONALIZADA DE RIESGO DE BURNOUT")
    print("="*60)
    print("  Introduce tus datos (0 = mínimo, 10 = máximo)\n")

    try:
        carga    = float(input("  Carga de trabajo percibida (0-10): "))
        sueno    = float(input("  Calidad del sueño          (0-10): "))
        conexion = float(input("  Horas de conexión digital  (0-16): "))
        apoyo    = float(input("  Apoyo social/organizacional (0-10): "))
        pausas   = float(input("  Frecuencia pausas activas  (0-10): "))
        evaluar_burnout(carga, sueno, conexion, apoyo, pausas)
    except (ValueError, KeyboardInterrupt):
        print("\n  Entrada cancelada o valor inválido.")


# ===========================================================================
# MAIN
# ===========================================================================

if __name__ == '__main__':
    print("\n🧠 Cargando Sistema Experto Difuso de Burnout...")
    print("   Generando funciones de pertenencia...")
    graficar_funciones_pertenencia()

    print("   Ejecutando pruebas con perfiles representativos...")
    resultados = ejecutar_pruebas()
    graficar_comparativa(resultados)

    print("\n¿Deseas realizar una evaluación personalizada? (s/n): ", end="")
    respuesta = input().strip().lower()
    if respuesta == 's':
        modo_interactivo()

    print("\n✅ Sistema experto ejecutado correctamente.")
    print("   Archivos generados:")
    print("   - funciones_pertenencia.png")
    print("   - comparativa_pruebas.png")