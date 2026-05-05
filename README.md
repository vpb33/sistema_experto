# Sistema Experto Difuso para la Evaluación del Burnout

## 1. Descripción

Este proyecto consiste en el desarrollo de un sistema experto basado en lógica difusa para evaluar el nivel de burnout (agotamiento) y el bienestar laboral en entornos digitales.

El sistema modela variables subjetivas mediante conjuntos difusos, permitiendo representar situaciones donde no existen límites claramente definidos entre estados (por ejemplo, entre estrés moderado y alto).

---

## 2. Objetivos

* Evaluar el nivel de burnout de un usuario.
* Analizar el bienestar laboral en función de múltiples variables.
* Generar recomendaciones personalizadas.
* Aplicar técnicas de lógica difusa en un problema real.

---

## 3. Variables del sistema

### Variables de entrada

* Carga de trabajo percibida
* Calidad del sueño
* Horas de exposición a pantallas
* Apoyo social

Estas variables se modelan mediante etiquetas lingüísticas (por ejemplo: baja, media, alta).

### Variable de salida

* Nivel de burnout (bajo, medio, alto)

---

## 4. Metodología

El desarrollo del sistema se basa en las siguientes fases:

1. Definición de variables de entrada y salida.
2. Diseño de funciones de pertenencia para cada variable.
3. Definición de reglas de inferencia tipo IF-THEN.
4. Implementación del sistema en Python.
5. Evaluación mediante casos de prueba.

---

## 5. Estructura del proyecto

```
sistema-experto-burnout/
│
├── src/        # Código fuente del sistema
├── data/       # Datos y encuestas
├── docs/       # Documentación y memoria
└── README.md
```

---

## 6. Tecnologías utilizadas

* Python
* Librerías de lógica difusa (por ejemplo, scikit-fuzzy)
* Git y GitHub para control de versiones

---

## 7. Uso

1. Clonar el repositorio.
2. Instalar las dependencias necesarias.
3. Ejecutar el sistema desde el directorio `src/`.

---

## 8. Autores

Proyecto realizado por el grupo correspondiente de la asignatura.

---

## 9. Notas

Este proyecto se desarrolla con fines académicos como parte de la asignatura.
