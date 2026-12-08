"""Genera los datos ligeros que consume la webapp del Proyecto #3.

`sales_train.csv` pesa 94.6 MB y no puede subirse a GitHub. Este script lo
agrega a un panel mensual y traduce los catalogos, produciendo cinco archivos
que si caben en un repositorio y que la webapp carga con cache.

Es el unico sitio donde puede correr: la webapp no tiene los datos crudos.

Salidas (en `data/processed/webapp/` por defecto):

    panel_mensual.parquet   mes x tienda x producto, con unidades e ingresos
    tiendas.csv             las 60 tiendas, con nombre en espanol y sucursal
    categorias.csv          las 84 categorias, con nombre y grupo en espanol
    productos.csv           los 22 170 productos (nombre original y categoria)
    meses.csv               los 35 meses, con anio, mes y etiqueta legible

Uso:

    conda run -n env_predict_future_sales --no-capture-output \
        python -X utf8 scripts/generar_datos_webapp.py

Este archivo es solo el adaptador de consola: la logica vive en
`predict_future_sales.datos_webapp`, para que pueda probarse sin ejecutarlo.
"""

from pathlib import Path

import pandas as pd
import typer

from predict_future_sales.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from predict_future_sales.datos_webapp import (
    construir_categorias,
    construir_meses,
    construir_panel,
    construir_productos,
    construir_tiendas,
    verificar,
)

app = typer.Typer(add_completion=False)


@app.command()
def main(
    destino: Path = typer.Option(
        PROCESSED_DATA_DIR / "webapp",
        help="Carpeta donde escribir los cinco archivos.",
    ),
) -> None:
    """Genera los datos ligeros de la webapp a partir de `data/raw/`."""
    destino.mkdir(parents=True, exist_ok=True)
    typer.echo(f"Leyendo de  : {RAW_DATA_DIR}")
    typer.echo(f"Escribiendo : {destino}\n")

    test = pd.read_csv(RAW_DATA_DIR / "test.csv", usecols=["shop_id"])
    en_test = set(test["shop_id"].unique())

    typer.echo("Agregando sales_train.csv ...")
    panel = construir_panel(RAW_DATA_DIR / "sales_train.csv")
    tiendas = construir_tiendas(RAW_DATA_DIR / "shops.csv", en_test)
    categorias = construir_categorias(RAW_DATA_DIR / "item_categories.csv")
    productos = construir_productos(RAW_DATA_DIR / "items.csv")
    meses = construir_meses()

    verificar(panel, tiendas, categorias, productos)

    salidas = {
        "panel_mensual.parquet": panel,
        "tiendas.csv": tiendas,
        "categorias.csv": categorias,
        "productos.csv": productos,
        "meses.csv": meses,
    }
    for nombre, tabla in salidas.items():
        ruta = destino / nombre
        if ruta.suffix == ".parquet":
            tabla.to_parquet(ruta, index=False)
        else:
            tabla.to_csv(ruta, index=False, encoding="utf-8")
        mb = ruta.stat().st_size / 1e6
        typer.echo(f"  {nombre:<24} {len(tabla):>9,} filas   {mb:>6.2f} MB")

    total = sum((destino / n).stat().st_size for n in salidas) / 1e6
    typer.echo(f"\nTotal: {total:.2f} MB  (sales_train.csv pesa 94.60 MB)")
    typer.echo(f"Meses {int(panel.date_block_num.min())} a "
               f"{int(panel.date_block_num.max())} | "
               f"tiendas {panel.shop_id.nunique()} | "
               f"productos {panel.item_id.nunique():,}")
    typer.echo(f"Tiendas presentes en test: {int(tiendas.en_test.sum())}")


if __name__ == "__main__":
    app()
