"""Taxonomía de clases del detector y mapeo desde los datasets públicos.

La taxonomía es una **propuesta** (ver ``docs/decisions.md``): agrupa las
categorías originales de TACO y SeaClear en clases útiles para el inspector
ambiental de un desembarcadero pesquero.
"""

# Clases finales del detector (el índice es el id YOLO).
CLASSES = [
    "botella_plastico",
    "bolsa_plastico",
    "envase_rigido",
    "fragmento_plastico",
    "red_cabo_pesca",
    "neumatico",
    "madera",
    "otro_residuo",
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

# Palabras clave para mapear la categoría original (TACO / SeaClear) a una clase
# final. Se revisan en orden: la primera coincidencia gana.
KEYWORD_MAP = [
    ("bottle", "botella_plastico"),
    ("botella", "botella_plastico"),
    ("bag", "bolsa_plastico"),
    ("bolsa", "bolsa_plastico"),
    ("film", "bolsa_plastico"),
    ("net", "red_cabo_pesca"),
    ("rope", "red_cabo_pesca"),
    ("fishing", "red_cabo_pesca"),
    ("red", "red_cabo_pesca"),
    ("cabo", "red_cabo_pesca"),
    ("tire", "neumatico"),
    ("tyre", "neumatico"),
    ("neumatico", "neumatico"),
    ("wood", "madera"),
    ("madera", "madera"),
    ("container", "envase_rigido"),
    ("can", "envase_rigido"),
    ("cup", "envase_rigido"),
    ("carton", "envase_rigido"),
    ("lid", "envase_rigido"),
    ("envase", "envase_rigido"),
    ("fragment", "fragmento_plastico"),
    ("piece", "fragmento_plastico"),
    ("styrofoam", "fragmento_plastico"),
    ("plastic", "fragmento_plastico"),
]


# Mapeo explícito de las 28 supercategorías de TACO (las 60 categorías se agrupan así).
TACO_SUPERCATEGORY_MAP = {
    "Bottle": "botella_plastico",
    "Plastic bag & wrapper": "bolsa_plastico",
    "Bottle cap": "envase_rigido",
    "Can": "envase_rigido",
    "Carton": "envase_rigido",
    "Cup": "envase_rigido",
    "Glass jar": "envase_rigido",
    "Lid": "envase_rigido",
    "Plastic container": "envase_rigido",
    "Squeezable tube": "envase_rigido",
    "Blister pack": "envase_rigido",
    "Other plastic": "fragmento_plastico",
    "Styrofoam piece": "fragmento_plastico",
    "Plastic utensils": "fragmento_plastico",
    "Straw": "fragmento_plastico",
    "Plastic glooves": "fragmento_plastico",
    "Rope & strings": "red_cabo_pesca",
}
# Excepciones por nombre de categoría (prevalecen sobre la supercategoría).
TACO_NAME_OVERRIDES = {
    "Glass bottle": "envase_rigido",
    "Paper straw": "otro_residuo",
    "Plastified paper bag": "bolsa_plastico",
}


def map_taco_category(supercategory: str, name: str) -> str:
    """Mapea una categoría de TACO a la taxonomía del proyecto.

    Parameters
    ----------
    supercategory : str
        Supercategoría de TACO (p. ej., ``"Bottle"``).
    name : str
        Nombre de la categoría (p. ej., ``"Glass bottle"``).

    Returns
    -------
    str
        Clase final; ``"otro_residuo"`` para papel, colillas, metal, etc.
    """
    return TACO_NAME_OVERRIDES.get(name, TACO_SUPERCATEGORY_MAP.get(supercategory, "otro_residuo"))


def map_category(original: str) -> str:
    """Mapea una categoría original de un dataset público a la taxonomía final.

    Parameters
    ----------
    original : str
        Nombre de la categoría en el dataset de origen (p. ej., ``"Clear plastic bottle"``).

    Returns
    -------
    str
        Nombre de la clase final; ``"otro_residuo"`` si no hay coincidencia.

    Examples
    --------
    >>> map_category("Clear plastic bottle")
    'botella_plastico'
    >>> map_category("Fishing net")
    'red_cabo_pesca'
    """
    text = original.lower()
    for keyword, target in KEYWORD_MAP:
        if keyword in text.split() or keyword in text.replace("_", " ").replace("-", " ").split():
            return target
    for keyword, target in KEYWORD_MAP:
        if keyword in text:
            return target
    return "otro_residuo"
