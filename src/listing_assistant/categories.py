"""Category list of the marketplace, and the seller labels (ABO product types) behind each one.

Overlapping seller labels are merged: for example, ABO labels some boots BOOT and others SHOES.
Vague labels (HOME, ACCESSORY, KITCHEN, ...) are left out because a photo cannot confirm them.
"""

import re

CATEGORIES = {
    "phone_case": ["CELLULAR_PHONE_CASE"],
    "footwear": ["SHOES", "BOOT", "SANDAL", "TECHNICAL_SPORT_SHOE"],
    "hat": ["HAT"],
    "ring": ["FINERING", "RING", "FASHIONRING"],
    "earrings": ["FINEEARRING", "EARRING", "FASHIONEARRING"],
    "necklace_bracelet": [
        "FINENECKLACEBRACELETANKLET",
        "NECKLACE",
        "BRACELET",
        "FASHIONNECKLACEBRACELETANKLET",
    ],
    "handbag": ["HANDBAG", "TOTE_BAG"],
    "backpack": ["BACKPACK"],
    "suitcase": ["SUITCASE"],
    "food": [
        "GROCERY", "HERB", "COFFEE", "PANTRY", "LEGUME", "TEA", "BREAD", "NOODLE", "SAUCE",
        "SNACK_MIX", "COOKIE", "CRACKER", "BREAKFAST_CEREAL", "DAIRY_BASED_CHEESE",
        "SNACK_CHIP_AND_CRISP", "EDIBLE_OIL_VEGETABLE", "PACKAGED_SOUP_AND_STEW",
    ],
    "supplement": [
        "NUTRITIONAL_SUPPLEMENT", "VITAMIN", "HERBAL_SUPPLEMENT", "MINERAL_SUPPLEMENT",
        "PROTEIN_SUPPLEMENT_POWDER",
    ],
    "drinking_cup": ["DRINKING_CUP"],
    "chair_stool": ["CHAIR", "STOOL_SEATING"],
    "sofa": ["SOFA"],
    "ottoman": ["OTTOMAN"],
    "bed": ["BED", "BED_FRAME", "HEADBOARD"],
    "table_desk": ["TABLE", "DESK"],
    "shelf": ["SHELF"],
    "cabinet_dresser": ["CABINET", "DRESSER"],
    "bed_linen": ["FLAT_SHEET"],
    "pillow_cushion": ["PILLOW"],
    "rug": ["RUG"],
    "wall_art": ["WALL_ART"],
    "planter_vase": ["PLANTER", "VASE"],
    "lamp": ["LAMP"],
    "light_fixture": ["LIGHT_FIXTURE"],
    "light_bulb": ["LIGHT_BULB"],
    "door_cabinet_handle": ["HARDWARE_HANDLE"],
    "battery": ["BATTERY"],
}  # fmt: skip

# Products that do not belong to any category above. They test if the model knows its limits.
OUT_OF_SCOPE = [
    "SPORTING_GOODS", "OFFICE_PRODUCTS", "TOOLS", "HEADPHONES", "SAUTE_FRY_PAN", "UMBRELLA",
    "JANITORIAL_SUPPLY", "WRITING_INSTRUMENT", "ELECTRIC_FAN", "CLOCK",
]  # fmt: skip

LABEL_TO_CATEGORY = {label: cat for cat, labels in CATEGORIES.items() for label in labels}
LABEL_TO_CATEGORY |= dict.fromkeys(OUT_OF_SCOPE, "out_of_scope")

# Furniture listings that sell a fabric sample, and face masks that sellers labelled HAT.
WRONG_PRODUCT = {
    "swatch": re.compile(r"\bswatch", re.IGNORECASE),
    "face mask": re.compile(r"face (?:mask|cover)|bandana|gaiter|balaclava", re.IGNORECASE),
}

# Translated titles hide some fabric samples ("swatch" became "Reloj", a watch, in Spanish).
# In these categories we also remove photos that show only a flat piece of fabric.
MAY_BE_FABRIC_SAMPLE = ["sofa", "ottoman", "chair_stool", "bed"]
