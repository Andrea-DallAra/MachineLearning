# MachineLearning

Se realizó un análisis exploratorio de datos (EDA) en el conjunto de datos cardiovascular. Se identificaron varios problemas:
- valores faltantes en 4 columnas: colesterol_ldl (135 valores), glucosa_ayunas (112 valores), horas_sueno_diarias (180 valores) y proteina_c_reactiva (157 valores) -> 533 pacientes se ven afectados por estos valores faltantes.
- valores negativos en 3 columnas: colesterol_hdl (4 valores), trigliceridos (4 valores), consumo_alcohol_semanal (177 valores)
- 1 paciente con anos_fumador > edad
- 44 pacientes con presion_sistolica <= presion_diastolica
- 559 pacientes con colesterol_ldl + colesterol_hdl > colesterol_total
- 4 pacientes que no son adultas

