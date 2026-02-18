# Contexto del proyecto (resumen propio)

## Tema y objetivo

- Tema: religion declarada y apoyo a bloques ideologicos en Chile (presidencial 2025, primera vuelta).
- Objetivo: describir asociaciones comunales entre religiosidad declarada (y religiones especificas) y apoyo a candidatos/grupos de derecha.
- Alcance: inferencia ecologica; se reportan asociaciones agregadas, no causalidad individual.

## Pregunta central

- ¿Las comunas con mayor porcentaje de poblacion que declara una religion muestran mayor apoyo
  a candidatos de derecha?
- ¿Que religiones se asocian con mayor apoyo a candidatos o bloques ideologicos, y cual es la que
  mas se vincula con la derecha extrema?

## Unidad de analisis

- Comuna (Chile), N ~345.
- Razon: disponibilidad de datos censales y electorales comparables a nivel comunal.

## Fuentes de datos

- Censo 2024: religion, migracion, escolaridad (18+), pueblos originarios.
- SERVEL 2025: resultados presidenciales por comuna, votos validos, nulos/blancos, turnout.
- INE: ruralidad comunal; denuncias 2024.
- Observatorio Social: pobreza multidimensional (H, 2022).

## Variables clave

- Dependientes: shares de voto por candidato y por bloques ideologicos (izquierda, centro, derecha
  tradicional, derecha populista, derecha extrema).
- Explicativas: % que declara religion, % sin religion, y shares por religion especifica
  (catolica, evangelica, etc.).
- Controles: migracion, pueblos originarios, escolaridad, pobreza H, ruralidad, denuncias,
  turnout 2025.

## Estrategia metodologica

- Descriptivos univariados y bivariados entre religion declarada y apoyo a bloques ideologicos.
- Modelos para proporciones: fractional logit o binomial/quasi-binomial.
- Secuencia: base (religion declarada), controles, por candidato/bloque, interacciones contextuales
  (religion x ruralidad/pobreza/denuncias).
- Robustez espacial: Moran's I y modelos espaciales o efectos regionales con errores robustos.
- Opcional: ecological inference como complemento.

## Limites y producto

- Limite central: riesgo de falacia ecologica; conclusiones en terminos agregados.
- Producto esperado: articulo 8k-12k palabras con contribucion empirica al debate regional.
