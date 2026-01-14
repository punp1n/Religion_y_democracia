# Contexto del proyecto (resumen propio)

## Tema y objetivo

- Tema: religion y voto de derecha radical en Chile (presidencial 2025, primera vuelta).
- Objetivo: estimar asociaciones a nivel comunal entre composicion religiosa y apoyo a Kast/Kaiser.
- Alcance: inferencia ecologica; se reportan asociaciones agregadas, no causalidad individual.

## Pregunta central

¿La composicion religiosa comunal (en especial el % evangelica) se asocia con mayor apoyo a la
derecha radical, controlando por factores socioeconomicos, demograficos, territoriales y de
seguridad?

## Unidad de analisis

- Comuna (Chile), N ~345.
- Razon: disponibilidad de datos censales y electorales comparables a nivel comunal.

## Fuentes de datos

- Censo 2024: religion, migracion, escolaridad (18+), pueblos originarios.
- SERVEL 2025: resultados presidenciales por comuna, votos validos, nulos/blancos, turnout.
- INE: ruralidad comunal; denuncias 2024.
- Observatorio Social: pobreza multidimensional (H, 2022).

## Variables clave

- Dependientes: ExtRightShare, KastShare, KaiserShare (proporciones sobre votos validos).
- Explicativa principal: % evangelica (alternativas: % catolica, % sin religion).
- Controles: migracion, pueblos originarios, escolaridad, pobreza H, ruralidad, denuncias,
  turnout 2025.

## Estrategia metodologica

- Modelos para proporciones: fractional logit o binomial/quasi-binomial.
- Secuencia: base (religion), controles, por candidato, interacciones contextuales
  (% evangelica x ruralidad/pobreza/denuncias).
- Robustez espacial: Moran's I y modelos espaciales o efectos regionales con errores robustos.
- Opcional: ecological inference como complemento.

## Limites y producto

- Limite central: riesgo de falacia ecologica; conclusiones en terminos agregados.
- Producto esperado: articulo 8k-12k palabras con contribucion empirica al debate regional.
