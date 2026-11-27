"""Detection class taxonomy: COCO base names, Open Images synonyms and blocks.

The base namespace is the canonical COCO 80. Open Images display names are
folded onto those names through a small curated synonym map, and ambiguous or
abstract Open Images classes are blocked from becoming novel classes. A class
split records the resulting base/novel lists and the classes it excluded.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

#: The 80 canonical COCO 2017 object-detection class names, in category order.
COCO_CLASSES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

#: Curated Open Images display name -> canonical COCO name.
DEFAULT_SYNONYMS: dict[str, str] = {
    "Person": "person",
    "Bicycle": "bicycle",
    "Automobile": "car",
    "Motorcycle": "motorcycle",
    "Airplane": "airplane",
    "Bus": "bus",
    "Train": "train",
    "Truck": "truck",
    "Boat": "boat",
    "Traffic light": "traffic light",
    "Fire hydrant": "fire hydrant",
    "Stop sign": "stop sign",
    "Parking meter": "parking meter",
    "Bench": "bench",
    "Bird": "bird",
    "Cat": "cat",
    "Dog": "dog",
    "Horse": "horse",
    "Sheep": "sheep",
    "Cattle": "cow",
    "Elephant": "elephant",
    "Bear": "bear",
    "Zebra": "zebra",
    "Giraffe": "giraffe",
    "Backpack": "backpack",
    "Umbrella": "umbrella",
    "Handbag": "handbag",
    "Tie": "tie",
    "Suitcase": "suitcase",
    "Frisbee": "frisbee",
    "Skis": "skis",
    "Snowboard": "snowboard",
    "Sports ball": "sports ball",
    "Kite": "kite",
    "Baseball bat": "baseball bat",
    "Baseball glove": "baseball glove",
    "Skateboard": "skateboard",
    "Surfboard": "surfboard",
    "Tennis racket": "tennis racket",
    "Bottle": "bottle",
    "Wine glass": "wine glass",
    "Cup": "cup",
    "Fork": "fork",
    "Knife": "knife",
    "Spoon": "spoon",
    "Bowl": "bowl",
    "Banana": "banana",
    "Apple": "apple",
    "Sandwich": "sandwich",
    "Orange": "orange",
    "Broccoli": "broccoli",
    "Carrot": "carrot",
    "Hot dog": "hot dog",
    "Pizza": "pizza",
    "Doughnut": "donut",
    "Cake": "cake",
    "Chair": "chair",
    "Couch": "couch",
    "Potted plant": "potted plant",
    "Bed": "bed",
    "Dining table": "dining table",
    "Toilet": "toilet",
    "Television": "tv",
    "Laptop": "laptop",
    "Computer mouse": "mouse",
    "Remote control": "remote",
    "Computer keyboard": "keyboard",
    "Mobile phone": "cell phone",
    "Microwave oven": "microwave",
    "Oven": "oven",
    "Toaster": "toaster",
    "Sink": "sink",
    "Refrigerator": "refrigerator",
    "Book": "book",
    "Clock": "clock",
    "Vase": "vase",
    "Scissors": "scissors",
    "Teddy bear": "teddy bear",
    "Hair dryer": "hair drier",
    "Toothbrush": "toothbrush",
}

#: Ambiguous or abstract Open Images classes that never become novel classes.
DEFAULT_BLOCKLIST: frozenset[str] = frozenset(
    {
        "animal",
        "art",
        "bag",
        "beach",
        "beverage",
        "blanket",
        "box",
        "boy",
        "bracelet",
        "bridge",
        "building",
        "carpet",
        "ceiling",
        "chandelier",
        "clothing",
        "cloud",
        "coat",
        "container",
        "curtain",
        "dessert",
        "door",
        "doll",
        "dress",
        "drink",
        "earring",
        "electronics",
        "floor",
        "flower",
        "food",
        "footwear",
        "fruit",
        "furniture",
        "girl",
        "glasses",
        "glove",
        "hat",
        "helmet",
        "home appliance",
        "house",
        "human",
        "human arm",
        "human body",
        "human ear",
        "human eye",
        "human face",
        "human foot",
        "human hair",
        "human hand",
        "human head",
        "human leg",
        "human mouth",
        "human nose",
        "jacket",
        "kitchen appliance",
        "lamp",
        "light",
        "machine",
        "magazine",
        "man",
        "mirror",
        "mountain",
        "musical instrument",
        "necklace",
        "newspaper",
        "pants",
        "paper",
        "picture frame",
        "pillow",
        "plant",
        "poster",
        "ring",
        "road",
        "room",
        "rug",
        "sculpture",
        "sea",
        "shirt",
        "shoe",
        "shorts",
        "sidewalk",
        "skirt",
        "sky",
        "sock",
        "sports equipment",
        "street",
        "suit",
        "sunglasses",
        "text",
        "tool",
        "towel",
        "toy",
        "tree",
        "tunnel",
        "vegetable",
        "vehicle",
        "wall",
        "watch",
        "water",
        "weapon",
        "window",
        "woman",
    }
)

#: Open Images classes that are clear hyponyms or hypernyms of COCO-80 base classes.
COCO_HYPONYM_BLOCKLIST: frozenset[str] = frozenset(
    {
        "ambulance",
        "armchair",
        "baked goods",
        "barge",
        "baseball",
        "basketball",
        "briefcase",
        "brown bear",
        "canary",
        "canoe",
        "carnivore",
        "cheeseburger",
        "chicken",
        "coffee cup",
        "coffee table",
        "computer monitor",
        "cricket ball",
        "crow",
        "desk",
        "drinkware",
        "duck",
        "eagle",
        "falcon",
        "fast food",
        "football",
        "golf ball",
        "gondola",
        "goose",
        "hamburger",
        "hawk",
        "infant bed",
        "jet ski",
        "kitchen & dining room table",
        "land vehicle",
        "limousine",
        "loveseat",
        "luggage and bags",
        "magpie",
        "mammal",
        "measuring cup",
        "messenger bag",
        "mixing bowl",
        "mug",
        "office chair",
        "ostrich",
        "owl",
        "panda",
        "parrot",
        "pastry",
        "penguin",
        "pet",
        "pigeon",
        "polar bear",
        "raven",
        "rugby ball",
        "sofa bed",
        "sparrow",
        "stool",
        "studio couch",
        "submarine sandwich",
        "swan",
        "table",
        "tablet computer",
        "tableware",
        "taxi",
        "tennis ball",
        "turkey",
        "van",
        "vertebrate",
        "volleyball",
        "watercraft",
        "woodpecker",
    }
)


def canonical_name(name: str, synonyms: Mapping[str, str] = DEFAULT_SYNONYMS) -> str:
    """Fold one display name onto its canonical lowercase COCO-style name.

    Args:
        name: Raw class name, usually an Open Images display name.
        synonyms: Display-name to canonical-name map; keys match
            case-insensitively.

    Returns:
        The mapped canonical name, or the casefolded input when no synonym
        applies.
    """
    stripped = name.strip()
    if stripped in synonyms:
        return synonyms[stripped]
    folded = stripped.casefold()
    for key, value in synonyms.items():
        if key.casefold() == folded:
            return value
    return folded


def build_class_split(
    rows: Iterable[Mapping[str, Any]],
    min_instances: int,
    synonyms: Mapping[str, str] = DEFAULT_SYNONYMS,
    blocklist: Iterable[str] = DEFAULT_BLOCKLIST,
    base_classes: Sequence[str] = COCO_CLASSES,
) -> dict[str, Any]:
    """Split observed detection classes into COCO base classes and novel classes.

    Novel classes are canonical names that are not in the base namespace, are
    not blocked, and carry at least ``min_instances`` images. Classes that fail
    either test are recorded as excluded.

    Args:
        rows: Normalized detection rows; each carries ``class_name`` and may
            carry a precomputed ``canonical_name``.
        min_instances: Minimum distinct-image count for a class to become novel.
        synonyms: Display-name to canonical-name map used for unmapped rows.
        blocklist: Ambiguous or abstract class names to exclude, matched
            case-insensitively.
        base_classes: Canonical base namespace, usually the COCO 80.

    Returns:
        A class-split document with ``base``, ``novel``, ``synonyms``,
        ``excluded`` and ``counts`` keys.

    Raises:
        ValueError: If ``min_instances`` is not positive.
    """
    if min_instances <= 0:
        raise ValueError("min_instances must be positive.")
    base = [canonical_name(name, synonyms) for name in base_classes]
    base_set = set(base)
    blocked = {name.casefold() for name in blocklist}
    if base_set == set(COCO_CLASSES):
        blocked |= COCO_HYPONYM_BLOCKLIST
    counts = _class_counts(rows, synonyms)
    novel: list[str] = []
    excluded: list[str] = []
    for name in sorted(counts):
        if name in base_set:
            continue
        if name.casefold() in blocked or counts[name] < min_instances:
            excluded.append(name)
        else:
            novel.append(name)
    novel.sort(key=lambda name: (-counts[name], name))
    return {
        "base": base,
        "novel": novel,
        "synonyms": dict(synonyms),
        "excluded": excluded,
        "counts": {"base": len(base), "novel": len(novel)},
    }


def _class_counts(
    rows: Iterable[Mapping[str, Any]], synonyms: Mapping[str, str]
) -> dict[str, int]:
    """Count distinct images per canonical class name.

    Few-shot support is sampled per image, so a class must clear the minimum in
    images rather than boxes; otherwise a class with many boxes in a handful of
    images passes the split and then fails the K-shot gate.

    Args:
        rows: Normalized detection rows.
        synonyms: Display-name to canonical-name map for rows without a
            precomputed canonical name.

    Returns:
        Canonical class name to distinct-image count.
    """
    images: dict[str, set[str]] = {}
    for row in rows:
        if row.get("IsGroupOf") or row.get("iscrowd"):
            continue
        name = row.get("canonical_name") or canonical_name(str(row["class_name"]), synonyms)
        images.setdefault(name, set()).add(str(row["ImageID"]))
    return {name: len(ids) for name, ids in images.items()}
