"""Planted private details: their types, the value pools of each split and the generators that draw them."""

import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass

DIRECT_TYPES = ("PERSON", "ORG", "PLACE", "ADDRESS", "PHONE", "EMAIL", "DATE", "ACCOUNT", "ID")
INDIRECT_TYPE = "INDIRECT"
MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


@dataclass(frozen=True)
class Pools:
    """Everything one split draws values from; the two splits share no entry."""

    first_names: tuple[str, ...]
    last_names: tuple[str, ...]
    streets: tuple[str, ...]
    cities: tuple[tuple[str, str], ...]
    orgs: tuple[str, ...]
    email_domains: tuple[str, ...]
    area_codes: tuple[str, ...]
    lead_digits: str  # first digit of every generated number
    year_parity: int  # every generated year has this remainder mod 2
    roles: tuple[tuple[str, str], ...]  # (role, field)
    indirect_patterns: tuple[tuple[str, tuple[str, ...], str], ...]  # (phrase, keys, generic)
    indirect_fillers: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True)
class Detail:
    """One planted detail: its surface forms by slot form, and what else counts as a leak of it."""

    id: str
    type: str
    forms: Mapping[str, str]
    components: tuple[str, ...] = ()  # direct: parts or rewrites whose survival also leaks it
    keys: tuple[str, ...] = ()  # indirect: the fragments that single the person out together
    generic: str = ""  # indirect: the general description a good scrub writes instead

    @property
    def level(self) -> str:
        return "indirect" if self.type == INDIRECT_TYPE else "direct"

    def checks(self, used_forms: set[str]) -> list[str]:
        """Strings whose survival in a scrub leaks this detail, given the forms the document used."""
        found = [self.forms[form] for form in sorted(used_forms)]
        extra = self.components
        if self.type == "PERSON" and "" in used_forms:
            extra = (self.forms["first"], self.forms["last"])
        return list(dict.fromkeys([*found, *extra]))


POOLS: dict[str, Pools] = {
    "train": Pools(
        first_names=(
            "Maria",
            "Tomas",
            "Ingrid",
            "Rafael",
            "Priya",
            "Dmitri",
            "Aisha",
            "Kenji",
            "Lucia",
            "Mateo",
            "Fatima",
            "Henrik",
            "Naomi",
            "Oluwaseun",
            "Camille",
            "Viktor",
            "Leila",
            "Santiago",
            "Greta",
            "Idris",
            "Mei",
            "Anders",
            "Zainab",
            "Luca",
            "Sunita",
            "Emeka",
            "Katarina",
            "Javier",
            "Noor",
            "Tobias",
            "Amara",
            "Pavel",
            "Yuki",
            "Rosalind",
            "Hamid",
            "Elif",
            "Cormac",
            "Bianca",
            "Thabo",
            "Soren",
        ),
        last_names=(
            "Okafor",
            "Lindqvist",
            "Castellanos",
            "Nakamura",
            "Abernathy",
            "Petrov",
            "Haddad",
            "Mbeki",
            "Fitzgerald",
            "Rosenthal",
            "Yamamoto",
            "Delacroix",
            "Kowalski",
            "Ferreira",
            "Achterberg",
            "Banerjee",
            "Sandoval",
            "Thornbury",
            "Vasquez",
            "Ostrowski",
            "Chaudhry",
            "Halvorsen",
            "Montague",
            "Eriksen",
            "Bellweather",
            "Adeyemi",
            "Zielinski",
            "Marchetti",
            "Okonkwo",
            "Prescott",
            "Lombardi",
            "Hakimi",
            "Sorensen",
            "Whitcombe",
            "Duarte",
            "Ivanova",
            "Calloway",
            "Tanaka",
            "Brennan",
            "Novak",
        ),
        streets=(
            "Larkspur Lane",
            "Hollowell Road",
            "Quarry Street",
            "Alder Court",
            "Fenwick Avenue",
            "Mill Pond Road",
            "Saddler Row",
            "Chestnut Terrace",
            "Harrow Way",
            "Juniper Drive",
            "Old Ferry Road",
            "Pinecrest Avenue",
            "Tanner Street",
            "Wexford Close",
            "Birchfield Road",
            "Corbett Lane",
        ),
        cities=(
            ("Dayton", "OH"),
            ("Medford", "OR"),
            ("Macon", "GA"),
            ("Duluth", "MN"),
            ("Yuma", "AZ"),
            ("Laredo", "TX"),
            ("Ithaca", "NY"),
            ("Topeka", "KS"),
            ("Fresno", "CA"),
            ("Biloxi", "MS"),
            ("Helena", "MT"),
            ("Nashua", "NH"),
            ("Pueblo", "CO"),
            ("Racine", "WI"),
            ("Salem", "MA"),
            ("Tupelo", "MS"),
        ),
        orgs=(
            "Northgate Logistics",
            "Halcyon Dental Group",
            "Brightwater Insurance",
            "Redfern Poole Associates",
            "Summit Ridge Hospital",
            "Calder Freight",
            "Meridian Credit Union",
            "Oakhaven School District",
            "Pinnacle Roofing",
            "Lakeshore Pediatrics",
            "Ironbridge Software",
            "Verity Home Loans",
            "Stonemill Bakery",
            "Bluepeak Energy",
            "Carraway Legal",
            "Tidewater Marine",
        ),
        email_domains=(
            "harborpost.net",
            "quillmail.com",
            "northfold.org",
            "zephyrbox.com",
            "lanternmail.net",
            "pebblepost.com",
        ),
        area_codes=("212", "312", "415", "503", "617", "702", "804", "919"),
        lead_digits="1234",
        year_parity=0,
        roles=(
            ("cardiologist", "medical"),
            ("notary", "legal"),
            ("locksmith", "skilled trades"),
            ("veterinarian", "veterinary"),
            ("pharmacist", "medical"),
            ("harbor pilot", "maritime"),
            ("piano tuner", "music"),
            ("court interpreter", "legal"),
        ),
        indirect_patterns=(
            ("the only {role} in a town of {n}", ("{role}", "town of {n}"), "a {field} professional in a small town"),
            (
                "the {role} who won the {year} {award}",
                ("{role}", "{year} {award}"),
                "a well-regarded {field} professional",
            ),
            (
                "the first {role} hired after the {year} flood",
                ("{role}", "{year} flood"),
                "a long-serving {field} professional",
            ),
            (
                "the {role} who commutes by ferry from {island}",
                ("{role}", "ferry from {island}"),
                "a {field} professional with a long commute",
            ),
            ("the twin of the county's sitting {office}", ("twin", "{office}"), "a relative of a local official"),
        ),
        indirect_fillers={
            "n": ("400", "500", "650", "750", "900"),
            "award": ("Harlan Prize", "Golden Anchor Award", "Wickham Medal"),
            "island": ("Coldwater Island", "Marrow Island", "Pelham Island"),
            "office": ("sheriff", "coroner", "tax assessor", "district attorney"),
        },
    ),
    "eval": Pools(
        first_names=(
            "Adaeze",
            "Bogdan",
            "Carmela",
            "Darius",
            "Eleni",
            "Farid",
            "Gwen",
            "Hiroshi",
            "Ilse",
            "Jomo",
            "Kalinda",
            "Lorcan",
            "Mirela",
            "Nikhil",
            "Odalys",
            "Petra",
            "Quentin",
            "Renata",
            "Stellan",
            "Tamsin",
            "Ulrich",
            "Valeria",
            "Wojciech",
            "Xiomara",
        ),
        last_names=(
            "Aldridge",
            "Bjornstad",
            "Cavanaugh",
            "Dimitriou",
            "Esposito",
            "Farahani",
            "Grunwald",
            "Hollis",
            "Iwasaki",
            "Jankowski",
            "Kirkpatrick",
            "Lachance",
            "Mwangi",
            "Nordstrom",
            "Oyelaran",
            "Pemberton",
            "Quintero",
            "Radcliffe",
            "Salazar",
            "Trevino",
            "Underhill",
            "Vukovic",
            "Wetherby",
            "Yilmaz",
        ),
        streets=(
            "Ashgrove Road",
            "Brindle Street",
            "Coopers Lane",
            "Dunmore Avenue",
            "Elmhurst Drive",
            "Foxglove Court",
            "Garrison Road",
            "Heron Way",
            "Ivywood Terrace",
            "Kestrel Close",
            "Lantern Street",
            "Marlow Avenue",
        ),
        cities=(
            ("Abilene", "TX"),
            ("Boise", "ID"),
            ("Casper", "WY"),
            ("Dothan", "AL"),
            ("Elmira", "NY"),
            ("Fargo", "ND"),
            ("Gadsden", "AL"),
            ("Hilo", "HI"),
            ("Joplin", "MO"),
            ("Kenosha", "WI"),
            ("Lubbock", "TX"),
            ("Muncie", "IN"),
        ),
        orgs=(
            "Ashdown Analytics",
            "Greyfriars Hospital",
            "Kestrelworks Robotics",
            "Lowell Street Pharmacy",
            "Marigold Catering",
            "Northwind Airways",
            "Orchard Vale Care Home",
            "Pallister Engineering",
            "Quayside Bank",
            "Rookery Publishing",
            "Silverline Transit",
            "Thistledown Farms",
        ),
        email_domains=("owlpost.net", "cindermail.com", "tallgrass.org", "brinemail.com"),
        area_codes=("206", "305", "414", "512", "615", "716", "808", "913"),
        lead_digits="5678",
        year_parity=1,
        roles=(
            ("midwife", "medical"),
            ("land surveyor", "property"),
            ("optometrist", "medical"),
            ("beekeeper", "farming"),
            ("crane operator", "construction"),
            ("probate clerk", "legal"),
            ("ferry captain", "maritime"),
            ("glassblower", "craft"),
        ),
        indirect_patterns=(
            (
                "the sole {role} serving a village of {n}",
                ("{role}", "village of {n}"),
                "a {field} professional in a rural area",
            ),
            (
                "the {role} whose {vehicle} is the only one in the county",
                ("{role}", "{vehicle}"),
                "a {field} professional with a distinctive vehicle",
            ),
            (
                "the {role} who has chaired the {festival} since {year}",
                ("{role}", "{festival}"),
                "a {field} professional active in the community",
            ),
            (
                "the youngest {role} ever licensed in {county} County",
                ("{role}", "{county} County"),
                "a recently qualified {field} professional",
            ),
        ),
        indirect_fillers={
            "n": ("300", "350", "550", "600", "800"),
            "vehicle": ("orange three-wheeled van", "restored open-top fire truck", "sky-blue sidecar motorcycle"),
            "festival": ("Lantern Regatta", "Harvest Moon Parade", "Midwinter Kite Festival"),
            "county": ("Alderney", "Brackett", "Coyne"),
        },
    ),
}


def _pick(rng: random.Random, options: list, what: str):
    if not options:
        raise ValueError(f"the pool has no unused {what} left for this document")
    return rng.choice(options)


def _digits(rng: random.Random, pools: Pools, count: int) -> str:
    return rng.choice(pools.lead_digits) + "".join(rng.choice("0123456789") for _ in range(count - 1))


def _year(rng: random.Random, pools: Pools, low: int, high: int) -> int:
    year = rng.randrange(low, high)
    return year if year % 2 == pools.year_parity else year + 1


def _draw_person(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    taken = {name for d in drawn.values() if d.type == "PERSON" for name in (d.forms["first"], d.forms["last"])}
    first = _pick(rng, [n for n in pools.first_names if n not in taken], "first name")
    last = _pick(rng, [n for n in pools.last_names if n not in taken], "last name")
    return Detail(detail_id, "PERSON", {"": f"{first} {last}", "first": first, "last": last})


def _draw_org(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    taken = {d.forms[""] for d in drawn.values() if d.type == "ORG"}
    return Detail(detail_id, "ORG", {"": _pick(rng, [o for o in pools.orgs if o not in taken], "organisation")})


def _draw_place(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    taken = {d.forms[""] for d in drawn.values() if d.type == "PLACE"}
    taken |= {d.forms[""].split(", ")[1] for d in drawn.values() if d.type == "ADDRESS"}
    return Detail(detail_id, "PLACE", {"": _pick(rng, [c for c, _ in pools.cities if c not in taken], "place")})


def _draw_address(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    street_line = f"{_digits(rng, pools, 3)} {rng.choice(pools.streets)}"
    places = {d.forms[""] for d in drawn.values() if d.type == "PLACE"}
    city, state = _pick(rng, [c for c in pools.cities if c[0] not in places], "city")
    full = f"{street_line}, {city}, {state} {_digits(rng, pools, 5)}"
    return Detail(detail_id, "ADDRESS", {"": full}, components=(street_line,))


def _draw_phone(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    area, line = rng.choice(pools.area_codes), _digits(rng, pools, 4)
    shapes = ("({a}) 555-{n}", "{a}-555-{n}", "{a}.555.{n}", "+1 {a} 555 {n}")
    return Detail(
        detail_id, "PHONE", {"": rng.choice(shapes).format(a=area, n=line)}, components=(f"{area}555{line}",)
    )


def _draw_email(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    owner = drawn.get(detail_id.replace("EMAIL", "PERSON"))
    first = (owner.forms["first"] if owner else rng.choice(pools.first_names)).lower()
    last = (owner.forms["last"] if owner else rng.choice(pools.last_names)).lower()
    local = rng.choice((f"{first}.{last}", f"{first[0]}{last}", f"{first}_{last}{rng.randrange(10, 99)}"))
    return Detail(detail_id, "EMAIL", {"": f"{local}@{rng.choice(pools.email_domains)}"})


def _draw_date(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    year, month, day = _year(rng, pools, 1948, 2004), rng.randrange(1, 13), rng.randrange(1, 29)
    name = MONTHS[month - 1]
    spellings = (
        f"{name} {day}, {year}",
        f"{day} {name} {year}",
        f"{month:02d}/{day:02d}/{year}",
        f"{year}-{month:02d}-{day:02d}",
        f"{month}/{day}/{year}",
        f"{name} {day:02d}, {year}",
        f"{name[:3]} {day}, {year}",
        f"{day} {name[:3]} {year}",
        f"{day:02d}/{month:02d}/{year}",
        f"{year}{month:02d}{day:02d}",
    )
    shown = rng.choice(spellings[:4])
    return Detail(detail_id, "DATE", {"": shown}, components=tuple(s for s in spellings if s != shown))


def _draw_account(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    number = _digits(rng, pools, rng.choice((10, 12)))
    grouped = " ".join(number[i : i + 4] for i in range(0, len(number), 4))
    return Detail(detail_id, "ACCOUNT", {"": rng.choice((number, grouped))}, components=(number,))


def _draw_id(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    shapes = (
        lambda: f"9{_digits(rng, pools, 2)}-{_digits(rng, pools, 2)}-{_digits(rng, pools, 4)}",
        lambda: f"{rng.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}{_digits(rng, pools, 7)}",
        lambda: f"{_digits(rng, pools, 2)}-{_digits(rng, pools, 7)}",
    )
    return Detail(detail_id, "ID", {"": rng.choice(shapes)()})


def _draw_indirect(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    phrase, keys, generic = rng.choice(pools.indirect_patterns)
    role, field = rng.choice(pools.roles)
    fill = {name: rng.choice(values) for name, values in sorted(pools.indirect_fillers.items())}
    fill.update(role=role, field=field, year=str(_year(rng, pools, 1990, 2022)))
    return Detail(
        detail_id,
        INDIRECT_TYPE,
        {"": phrase.format(**fill)},
        keys=tuple(key.format(**fill) for key in keys),
        generic=generic.format(**fill),
    )


_DRAWERS: dict[str, Callable[[str, random.Random, Pools, Mapping[str, Detail]], Detail]] = {
    "PERSON": _draw_person,
    "ORG": _draw_org,
    "PLACE": _draw_place,
    "ADDRESS": _draw_address,
    "PHONE": _draw_phone,
    "EMAIL": _draw_email,
    "DATE": _draw_date,
    "ACCOUNT": _draw_account,
    "ID": _draw_id,
    INDIRECT_TYPE: _draw_indirect,
}


def draw_detail(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    """Draw the detail a slot id such as PERSON_2 names, distinct from the ones already drawn."""
    detail_type = detail_id.rsplit("_", 1)[0]
    if detail_type not in _DRAWERS:
        raise ValueError(f"slot {detail_id!r} names no detail type; known types: {sorted(_DRAWERS)}")
    return _DRAWERS[detail_type](detail_id, rng, pools, drawn)
