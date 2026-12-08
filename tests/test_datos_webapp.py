"""Pruebas de los datos ligeros que consume la webapp del Proyecto #3.

Lo que se vigila aqui es la **cobertura de las traducciones** y el calendario.
Son dos cosas que fallan en silencio: una categoria sin traducir aparece como
nulo en un filtro, y un mes desplazado por uno hace que todo el dashboard
hable del mes equivocado sin que nada reviente.

Ejecutar con:  pytest tests/ -v
"""

import pandas as pd
import pytest

from predict_future_sales.datos_webapp import (
    CATEGORIAS_ES,
    SUCURSAL_CANONICA,
    TIENDAS_ES,
    construir_categorias,
    construir_meses,
    construir_panel,
    construir_tiendas,
)


# ------------------------------------------------------------- traducciones
def test_estan_traducidas_las_84_categorias():
    """Ninguna categoria del catalogo puede quedarse sin nombre en espanol."""
    assert len(CATEGORIAS_ES) == 84
    assert set(CATEGORIAS_ES) == set(range(84))
    assert all(es and grupo for es, grupo in CATEGORIAS_ES.values())


def test_estan_traducidas_las_60_tiendas():
    """Lo mismo para las tiendas, con su ciudad y su tipo de local."""
    assert len(TIENDAS_ES) == 60
    assert set(TIENDAS_ES) == set(range(60))
    assert all(len(v) == 3 and all(v) for v in TIENDAS_ES.values())


def test_ninguna_traduccion_conserva_cirilico():
    """Si quedara cirilico en un nombre, la traduccion estaria a medias."""
    textos = [t for v in CATEGORIAS_ES.values() for t in v]
    textos += [t for v in TIENDAS_ES.values() for t in v]
    assert not [t for t in textos if any("\u0400" <= c <= "\u04ff" for c in t)]


def test_los_pares_de_sucursal_son_los_cuatro_del_eda():
    """El hallazgo 2.4 del EDA se conserva, no se vuelve a descubrir.

    Cuatro pares de tiendas son la misma sucursal con dos identificadores. El
    canonico es el que sobrevive en `test.csv`, salvo el par 10/11, donde el
    activo es el 10.
    """
    assert SUCURSAL_CANONICA == {0: 57, 1: 58, 11: 10, 40: 39}
    assert set(SUCURSAL_CANONICA) <= set(TIENDAS_ES)
    assert set(SUCURSAL_CANONICA.values()) <= set(TIENDAS_ES)


def test_las_tiendas_duplicadas_no_se_fusionan(tmp_path):
    """Se marcan con `shop_id_canonico`, pero siguen siendo 60 filas.

    Fusionarlas rompería la prediccion: el modelo predice por `shop_id`.
    """
    ruta = tmp_path / "shops.csv"
    pd.DataFrame({
        "shop_name": [f"t{i}" for i in range(60)],
        "shop_id": range(60),
    }).to_csv(ruta, index=False, encoding="utf-8")

    tiendas = construir_tiendas(ruta, en_test={57, 58})
    assert len(tiendas) == 60
    assert tiendas.loc[tiendas.shop_id == 0, "shop_id_canonico"].item() == 57
    assert tiendas.loc[tiendas.shop_id == 2, "shop_id_canonico"].item() == 2
    assert tiendas.loc[tiendas.shop_id == 57, "en_test"].item()
    assert not tiendas.loc[tiendas.shop_id == 0, "en_test"].item()


def test_una_categoria_sin_traduccion_es_un_error(tmp_path):
    """Mejor fallar al generar que publicar un filtro con un hueco."""
    ruta = tmp_path / "item_categories.csv"
    pd.DataFrame({
        "item_category_name": ["x", "y"],
        "item_category_id": [0, 999],
    }).to_csv(ruta, index=False, encoding="utf-8")

    with pytest.raises(ValueError, match="sin traduccion"):
        construir_categorias(ruta)


# ---------------------------------------------------------------- calendario
def test_el_mes_cero_es_enero_de_2013():
    """El origen del calendario, que es de donde salen todos los demas."""
    meses = construir_meses()
    primero = meses.iloc[0]
    assert primero.date_block_num == 0
    assert (primero.anio, primero.mes) == (2013, 1)
    assert primero.etiqueta == "ene 2013"


def test_el_mes_34_es_noviembre_de_2015():
    """Es el mes que se predice: si este se desplaza, se predice otro mes."""
    meses = construir_meses()
    assert len(meses) == 35
    ultimo = meses.iloc[-1]
    assert ultimo.date_block_num == 34
    assert (ultimo.anio, ultimo.mes) == (2015, 11)
    assert ultimo.nombre_mes == "noviembre"


# --------------------------------------------------------------------- panel
def test_el_panel_suma_unidades_e_ingresos(tmp_path):
    """Dos ventas del mismo par en el mismo mes son una sola fila."""
    ruta = tmp_path / "sales_train.csv"
    pd.DataFrame({
        "date_block_num": [0, 0, 1],
        "shop_id": [5, 5, 5],
        "item_id": [100, 100, 100],
        "item_price": [10.0, 10.0, 20.0],
        "item_cnt_day": [2.0, 3.0, 1.0],
    }).to_csv(ruta, index=False)

    panel = construir_panel(ruta)
    assert len(panel) == 2
    mes_0 = panel[panel.date_block_num == 0].iloc[0]
    assert mes_0.unidades == pytest.approx(5.0)
    assert mes_0.ingresos == pytest.approx(50.0)


def test_el_panel_conserva_las_devoluciones(tmp_path):
    """Una devolucion es una unidad negativa y no se recorta a cero.

    Son 7 356 registros reales del dataset. Recortarlos inflaria las ventas.
    """
    ruta = tmp_path / "sales_train.csv"
    pd.DataFrame({
        "date_block_num": [0],
        "shop_id": [5],
        "item_id": [100],
        "item_price": [10.0],
        "item_cnt_day": [-1.0],
    }).to_csv(ruta, index=False)

    panel = construir_panel(ruta)
    assert panel.iloc[0].unidades == pytest.approx(-1.0)
    assert panel.iloc[0].ingresos == pytest.approx(-10.0)
