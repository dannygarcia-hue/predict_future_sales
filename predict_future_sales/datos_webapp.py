"""Datos ligeros para la webapp del Proyecto #3.

Traduce los catalogos de Predict Future Sales al espanol y agrega las ventas
diarias a un panel mensual, de modo que la webapp pueda consumirlos sin
`sales_train.csv`, que pesa 94.6 MB y no cabe en un repositorio.

El punto de entrada es `scripts/generar_datos_webapp.py`; aqui vive la logica,
para que pueda probarse sin ejecutar el script.

Decisiones que fija este modulo, explicadas en `PLAN_PROYECTO_3.md`:

- El panel guarda **solo las combinaciones observadas**. Un par que no aparece
  en un mes vendio cero: el cero esta implicito y guardarlo multiplicaria por
  siete el tamano del archivo.
- `unidades` puede ser **negativa**: son las 7 356 devoluciones que el EDA
  documento. No se recortan, porque son ventas reales devueltas.
- Se traducen los nombres de **tienda y categoria**. Los 22 170 productos se
  quedan en su idioma original y se muestran junto a su ID, que es lo que pide
  el inciso 2.d.vi del enunciado.
- `shop_id_canonico` conserva el hallazgo del EDA (seccion 2.4 de
  `ESTADO_PROYECTO.md`): cuatro pares de tiendas son la misma sucursal con dos
  identificadores. **No se fusionan**, porque el modelo predice por `shop_id`;
  se marcan, para que el dashboard pueda agrupar si decide hacerlo.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Primer mes del dataset: date_block_num = 0 es enero de 2013.
ANIO_INICIAL = 2013
MES_INICIAL = 1

MESES_ES = [
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
]
MESES_CORTOS = [
    "ene", "feb", "mar", "abr", "may", "jun",
    "jul", "ago", "sep", "oct", "nov", "dic",
]

# ===========================================================================
# Traducciones
# ===========================================================================
# El nombre en espanol y el grupo de negocio de cada categoria. El grupo es la
# traduccion fiel del tipo ruso (la parte anterior al guion), que es el mismo
# criterio que usa `extraer_tipo_categoria` dentro del pipeline.
CATEGORIAS_ES: dict[int, tuple[str, str]] = {
    0: ("PC - Auriculares", "PC"),
    1: ("Accesorios - PS2", "Accesorios"),
    2: ("Accesorios - PS3", "Accesorios"),
    3: ("Accesorios - PS4", "Accesorios"),
    4: ("Accesorios - PSP", "Accesorios"),
    5: ("Accesorios - PSVita", "Accesorios"),
    6: ("Accesorios - XBOX 360", "Accesorios"),
    7: ("Accesorios - XBOX ONE", "Accesorios"),
    8: ("Entradas (digital)", "Entradas"),
    9: ("Envio de mercancia", "Envio de mercancia"),
    10: ("Consolas - PS2", "Consolas"),
    11: ("Consolas - PS3", "Consolas"),
    12: ("Consolas - PS4", "Consolas"),
    13: ("Consolas - PSP", "Consolas"),
    14: ("Consolas - PSVita", "Consolas"),
    15: ("Consolas - XBOX 360", "Consolas"),
    16: ("Consolas - XBOX ONE", "Consolas"),
    17: ("Consolas - Otras", "Consolas"),
    18: ("Videojuegos - PS2", "Videojuegos"),
    19: ("Videojuegos - PS3", "Videojuegos"),
    20: ("Videojuegos - PS4", "Videojuegos"),
    21: ("Videojuegos - PSP", "Videojuegos"),
    22: ("Videojuegos - PSVita", "Videojuegos"),
    23: ("Videojuegos - XBOX 360", "Videojuegos"),
    24: ("Videojuegos - XBOX ONE", "Videojuegos"),
    25: ("Videojuegos - Accesorios para juegos", "Videojuegos"),
    26: ("Videojuegos Android - Digital", "Videojuegos Android"),
    27: ("Videojuegos MAC - Digital", "Videojuegos MAC"),
    28: ("Videojuegos PC - Ediciones adicionales", "Videojuegos PC"),
    29: ("Videojuegos PC - Ediciones de coleccionista", "Videojuegos PC"),
    30: ("Videojuegos PC - Ediciones estandar", "Videojuegos PC"),
    31: ("Videojuegos PC - Digital", "Videojuegos PC"),
    32: ("Tarjetas de pago (Cine, Musica, Videojuegos)", "Tarjetas de pago"),
    33: ("Tarjetas de pago - Live!", "Tarjetas de pago"),
    34: ("Tarjetas de pago - Live! (Digital)", "Tarjetas de pago"),
    35: ("Tarjetas de pago - PSN", "Tarjetas de pago"),
    36: ("Tarjetas de pago - Windows (Digital)", "Tarjetas de pago"),
    37: ("Cine - Blu-Ray", "Cine"),
    38: ("Cine - Blu-Ray 3D", "Cine"),
    39: ("Cine - Blu-Ray 4K", "Cine"),
    40: ("Cine - DVD", "Cine"),
    41: ("Cine - Edicion de coleccionista", "Cine"),
    42: ("Libros - Artbooks y enciclopedias", "Libros"),
    43: ("Libros - Audiolibros", "Libros"),
    44: ("Libros - Audiolibros (Digital)", "Libros"),
    45: ("Libros - Audiolibros 1C", "Libros"),
    46: ("Libros - Literatura de negocios", "Libros"),
    47: ("Libros - Comics y manga", "Libros"),
    48: ("Libros - Literatura informatica", "Libros"),
    49: ("Libros - Material didactico 1C", "Libros"),
    50: ("Libros - Postales", "Libros"),
    51: ("Libros - Literatura divulgativa", "Libros"),
    52: ("Libros - Guias de viaje", "Libros"),
    53: ("Libros - Literatura de ficcion", "Libros"),
    54: ("Libros - Digital", "Libros"),
    55: ("Musica - CD de produccion local", "Musica"),
    56: ("Musica - CD de edicion oficial", "Musica"),
    57: ("Musica - MP3", "Musica"),
    58: ("Musica - Vinilo", "Musica"),
    59: ("Musica - Video musical", "Musica"),
    60: ("Musica - Ediciones de regalo", "Musica"),
    61: ("Regalos - Merchandising", "Regalos"),
    62: ("Regalos - Gadgets, robots y deporte", "Regalos"),
    63: ("Regalos - Peluches", "Regalos"),
    64: ("Regalos - Juegos de mesa", "Regalos"),
    65: ("Regalos - Juegos de mesa (compactos)", "Regalos"),
    66: ("Regalos - Postales y pegatinas", "Regalos"),
    67: ("Regalos - Juguetes educativos", "Regalos"),
    68: ("Regalos - Certificados y servicios", "Regalos"),
    69: ("Regalos - Souvenirs", "Regalos"),
    70: ("Regalos - Souvenirs (de colgar)", "Regalos"),
    71: ("Regalos - Bolsos, albumes y alfombrillas", "Regalos"),
    72: ("Regalos - Figuras", "Regalos"),
    73: ("Software - 1C:Empresa 8", "Software"),
    74: ("Software - MAC (Digital)", "Software"),
    75: ("Software - Hogar y oficina", "Software"),
    76: ("Software - Hogar y oficina (Digital)", "Software"),
    77: ("Software - Educativo", "Software"),
    78: ("Software - Educativo (Digital)", "Software"),
    79: ("Servicios internos", "Servicios internos"),
    80: ("Servicios internos - Entradas", "Servicios internos"),
    81: ("Soportes virgenes (torre)", "Soportes virgenes"),
    82: ("Soportes virgenes (unidad)", "Soportes virgenes"),
    83: ("Pilas", "Pilas"),
}

# Nombre en espanol, ciudad y tipo de local de cada tienda.
# CC = centro comercial (ТЦ, ТК) · CCO = centro comercial y de ocio (ТРК, ТРЦ)
TIENDAS_ES: dict[int, tuple[str, str, str]] = {
    0: ("Yakutsk - Ordzhonikidze 56 (franquicia)", "Yakutsk", "Tienda de calle"),
    1: ("Yakutsk - CC Central (franquicia)", "Yakutsk", "Centro comercial"),
    2: ("Adiguesia - CC MEGA", "Adiguesia", "Centro comercial"),
    3: ("Balashija - CCO Oktyabr-Kinomir", "Balashija", "Centro comercial y de ocio"),
    4: ("Volzhski - CC Volga Mall", "Volzhski", "Centro comercial"),
    5: ("Vologda - CCO Marmelad", "Vologda", "Centro comercial y de ocio"),
    6: ("Voronezh - Plejanovskaya 13", "Voronezh", "Tienda de calle"),
    7: ("Voronezh - CCO Maksimir", "Voronezh", "Centro comercial y de ocio"),
    8: ("Voronezh - CCO City Park Grad", "Voronezh", "Centro comercial y de ocio"),
    9: ("Venta ambulante", "(sin sede)", "Venta ambulante"),
    10: ("Zhukovski - calle Chkalova 39 m2", "Zhukovski", "Tienda de calle"),
    11: ("Zhukovski - calle Chkalova 39 m2", "Zhukovski", "Tienda de calle"),
    12: ("Tienda en linea CHS", "(en linea)", "Tienda en linea"),
    13: ("Kazan - CC Behetle", "Kazan", "Centro comercial"),
    14: ("Kazan - CC ParkHouse II", "Kazan", "Centro comercial"),
    15: ("Kaluga - CCO Siglo XXI", "Kaluga", "Centro comercial y de ocio"),
    16: ("Kolomna - CC Rio", "Kolomna", "Centro comercial"),
    17: ("Krasnoyarsk - CC Vzlyotka Plaza", "Krasnoyarsk", "Centro comercial"),
    18: ("Krasnoyarsk - CC Iyun", "Krasnoyarsk", "Centro comercial"),
    19: ("Kursk - CC Pushkinski", "Kursk", "Centro comercial"),
    20: ("Moscu - Liquidacion", "Moscu", "Punto de liquidacion"),
    21: ("Moscu - Gran CCO Afimall", "Moscu", "Gran centro comercial y de ocio"),
    22: ("Moscu - Tienda S21", "Moscu", "Tienda de calle"),
    23: ("Moscu - CC Budionovski (pabellon A2)", "Moscu", "Centro comercial"),
    24: ("Moscu - CC Budionovski (pabellon K7)", "Moscu", "Centro comercial"),
    25: ("Moscu - CCO Atrium", "Moscu", "Centro comercial y de ocio"),
    26: ("Moscu - CC Areal (Beliaevo)", "Moscu", "Centro comercial"),
    27: ("Moscu - CC MEGA Belaya Dacha II", "Moscu", "Centro comercial"),
    28: ("Moscu - CC MEGA Tioply Stan II", "Moscu", "Centro comercial"),
    29: ("Moscu - CC Nuevo Siglo (Novokosino)", "Moscu", "Centro comercial"),
    30: ("Moscu - CC Perlovski", "Moscu", "Centro comercial"),
    31: ("Moscu - CC Semionovski", "Moscu", "Centro comercial"),
    32: ("Moscu - CC Casa de Plata", "Moscu", "Centro comercial"),
    33: ("Mytishchi - CCO XL-3", "Mytishchi", "Centro comercial y de ocio"),
    34: ("Nizhni Novgorod - CCO RIO", "Nizhni Novgorod", "Centro comercial y de ocio"),
    35: ("Nizhni Novgorod - CCO Fantastika", "Nizhni Novgorod", "Centro comercial y de ocio"),
    36: ("Novosibirsk - CCO Galeria Novosibirsk", "Novosibirsk", "Centro comercial y de ocio"),
    37: ("Novosibirsk - CC MEGA", "Novosibirsk", "Centro comercial"),
    38: ("Omsk - CC MEGA", "Omsk", "Centro comercial"),
    39: ("Rostov del Don - CCO Megacentro Horizonte", "Rostov del Don",
         "Centro comercial y de ocio"),
    40: ("Rostov del Don - CCO Megacentro Horizonte Ostrovnoi", "Rostov del Don",
         "Centro comercial y de ocio"),
    41: ("Rostov del Don - CC MEGA", "Rostov del Don", "Centro comercial"),
    42: ("San Petersburgo - CC Nevski Tsentr", "San Petersburgo", "Centro comercial"),
    43: ("San Petersburgo - CC Sennaya", "San Petersburgo", "Centro comercial"),
    44: ("Samara - CC Melodia", "Samara", "Centro comercial"),
    45: ("Samara - CC ParkHouse", "Samara", "Centro comercial"),
    46: ("Serguiev Posad - CC 7Ya", "Serguiev Posad", "Centro comercial"),
    47: ("Surgut - CCO City Mall", "Surgut", "Centro comercial y de ocio"),
    48: ("Tomsk - CCO Ciudad Esmeralda", "Tomsk", "Centro comercial y de ocio"),
    49: ("Tiumen - CCO Kristall", "Tiumen", "Centro comercial y de ocio"),
    50: ("Tiumen - CC Goodwin", "Tiumen", "Centro comercial"),
    51: ("Tiumen - CC Orilla Verde", "Tiumen", "Centro comercial"),
    52: ("Ufa - CC Central", "Ufa", "Centro comercial"),
    53: ("Ufa - CC Familia 2", "Ufa", "Centro comercial"),
    54: ("Jimki - CC MEGA", "Jimki", "Centro comercial"),
    55: ("Almacen digital 1C-Online", "(en linea)", "Almacen digital"),
    56: ("Chejov - CCO Carnaval", "Chejov", "Centro comercial y de ocio"),
    57: ("Yakutsk - Ordzhonikidze 56", "Yakutsk", "Tienda de calle"),
    58: ("Yakutsk - CC Central", "Yakutsk", "Centro comercial"),
    59: ("Yaroslavl - CC Altair", "Yaroslavl", "Centro comercial"),
}

# Los cuatro pares que el EDA identifico como la misma sucursal con dos IDs
# (seccion 2.4 de ESTADO_PROYECTO.md). Se marcan, no se fusionan.
SUCURSAL_CANONICA: dict[int, int] = {0: 57, 1: 58, 11: 10, 40: 39}


# ===========================================================================
# Construccion
# ===========================================================================
def construir_panel(ruta_ventas: Path) -> pd.DataFrame:
    """Agrega las ventas diarias a un panel mensual por tienda y producto.

    Args:
        ruta_ventas: Ruta de `sales_train.csv`.

    Returns:
        DataFrame con `date_block_num`, `shop_id`, `item_id`, `unidades` e
        `ingresos`, una fila por combinacion observada.
    """
    ventas = pd.read_csv(
        ruta_ventas,
        usecols=["date_block_num", "shop_id", "item_id", "item_price",
                 "item_cnt_day"],
    )
    ventas["ingresos"] = ventas["item_price"] * ventas["item_cnt_day"]
    panel = (
        ventas.groupby(["date_block_num", "shop_id", "item_id"], as_index=False)
        .agg(unidades=("item_cnt_day", "sum"), ingresos=("ingresos", "sum"))
    )
    panel["unidades"] = panel["unidades"].round(2)
    panel["ingresos"] = panel["ingresos"].round(2)
    return panel.astype({
        "date_block_num": "int8",
        "shop_id": "int8",
        "item_id": "int16",
        "unidades": "float32",
        "ingresos": "float32",
    })


def construir_tiendas(ruta_tiendas: Path, en_test: set[int]) -> pd.DataFrame:
    """Traduce el catalogo de tiendas y le anade ciudad, tipo y sucursal.

    Args:
        ruta_tiendas: Ruta de `shops.csv`.
        en_test: IDs de tienda presentes en `test.csv`.

    Returns:
        DataFrame con una fila por tienda.
    """
    tiendas = pd.read_csv(ruta_tiendas, encoding="utf-8")
    faltan = set(tiendas["shop_id"]) - set(TIENDAS_ES)
    if faltan:
        raise ValueError(f"Tiendas sin traduccion: {sorted(faltan)}")

    traducido = tiendas["shop_id"].map(TIENDAS_ES)
    tiendas["nombre_es"] = [t[0] for t in traducido]
    tiendas["ciudad"] = [t[1] for t in traducido]
    tiendas["tipo_local"] = [t[2] for t in traducido]
    tiendas["shop_id_canonico"] = (
        tiendas["shop_id"].map(SUCURSAL_CANONICA).fillna(tiendas["shop_id"])
        .astype("int8")
    )
    tiendas["en_test"] = tiendas["shop_id"].isin(en_test)
    tiendas = tiendas.rename(columns={"shop_name": "nombre_original"})
    return tiendas[["shop_id", "nombre_es", "ciudad", "tipo_local",
                    "shop_id_canonico", "en_test", "nombre_original"]]


def construir_categorias(ruta_categorias: Path) -> pd.DataFrame:
    """Traduce el catalogo de categorias y le anade su grupo de negocio.

    Args:
        ruta_categorias: Ruta de `item_categories.csv`.

    Returns:
        DataFrame con una fila por categoria.
    """
    cats = pd.read_csv(ruta_categorias, encoding="utf-8")
    faltan = set(cats["item_category_id"]) - set(CATEGORIAS_ES)
    if faltan:
        raise ValueError(f"Categorias sin traduccion: {sorted(faltan)}")

    traducido = cats["item_category_id"].map(CATEGORIAS_ES)
    cats["nombre_es"] = [c[0] for c in traducido]
    cats["grupo_es"] = [c[1] for c in traducido]
    cats = cats.rename(columns={"item_category_name": "nombre_original"})
    return cats[["item_category_id", "nombre_es", "grupo_es",
                 "nombre_original"]]


def construir_productos(ruta_productos: Path) -> pd.DataFrame:
    """Prepara el catalogo de productos, sin traducir los nombres.

    Son 22 170 nombres en ruso: traducirlos no es viable ni aporta, porque el
    usuario los busca por nombre original o por ID. El inciso 2.d.vi del
    enunciado pide mostrarlos junto a su ID, y eso lo hace la webapp.

    Args:
        ruta_productos: Ruta de `items.csv`.

    Returns:
        DataFrame con `item_id`, `nombre_original` e `item_category_id`.
    """
    items = pd.read_csv(ruta_productos, encoding="utf-8")
    items = items.rename(columns={"item_name": "nombre_original"})
    return items[["item_id", "nombre_original", "item_category_id"]].astype(
        {"item_id": "int16", "item_category_id": "int8"}
    )


def construir_meses(meses: int = 35) -> pd.DataFrame:
    """Traduce `date_block_num` a un mes de calendario legible.

    `date_block_num = 0` es enero de 2013. Se generan 35 filas para incluir el
    mes 34 (noviembre de 2015), que es el que se predice y no esta en train.

    Args:
        meses: Cuantos meses consecutivos generar.

    Returns:
        DataFrame con `date_block_num`, `anio`, `mes`, `nombre_mes` y
        `etiqueta`.
    """
    filas = []
    for n in range(meses):
        total = (MES_INICIAL - 1) + n
        anio = ANIO_INICIAL + total // 12
        mes = total % 12 + 1
        filas.append({
            "date_block_num": n,
            "anio": anio,
            "mes": mes,
            "nombre_mes": MESES_ES[mes - 1],
            "etiqueta": f"{MESES_CORTOS[mes - 1]} {anio}",
        })
    return pd.DataFrame(filas).astype({"date_block_num": "int8",
                                       "anio": "int16", "mes": "int8"})


def verificar(panel: pd.DataFrame, tiendas: pd.DataFrame,
              categorias: pd.DataFrame, productos: pd.DataFrame) -> None:
    """Comprueba que lo generado es coherente antes de escribirlo.

    Args:
        panel: Panel mensual.
        tiendas: Catalogo de tiendas.
        categorias: Catalogo de categorias.
        productos: Catalogo de productos.

    Raises:
        AssertionError: Si alguna comprobacion falla.
    """
    assert len(tiendas) == 60, f"tiendas: {len(tiendas)}"
    assert len(categorias) == 84, f"categorias: {len(categorias)}"
    assert len(productos) == 22170, f"productos: {len(productos)}"
    assert panel.notna().all().all(), "el panel tiene nulos"
    assert tiendas["nombre_es"].notna().all(), "tiendas sin nombre"
    assert categorias["nombre_es"].notna().all(), "categorias sin nombre"

    sin_catalogo = set(panel["shop_id"]) - set(tiendas["shop_id"])
    assert not sin_catalogo, f"tiendas del panel sin catalogo: {sin_catalogo}"
    sin_producto = set(panel["item_id"]) - set(productos["item_id"])
    assert not sin_producto, f"productos del panel sin catalogo: faltan {len(sin_producto)}"
    sin_cat = set(productos["item_category_id"]) - set(categorias["item_category_id"])
    assert not sin_cat, f"productos con categoria desconocida: {sin_cat}"
