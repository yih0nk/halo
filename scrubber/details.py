"""Planted private details: their types, the value pools of each split and the generators that draw them."""

import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass

DIRECT_TYPES = ("PERSON", "ORG", "PLACE", "ADDRESS", "PHONE", "EMAIL", "DATE", "ACCOUNT", "ID")
INDIRECT_TYPE = "INDIRECT"
KEEP_TYPE = "KEEP"  # text that is not private and that a scrub must leave alone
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
    common_roles: tuple[str, ...]  # jobs held by many people, for descriptions that single nobody out
    keep_patterns: tuple[str, ...]
    keep_public: tuple[str, ...]
    keep_times: tuple[str, ...]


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
        if self.type == "PERSON":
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
            ("farrier", "skilled trades"),
            ("dental hygienist", "medical"),
            ("lighthouse keeper", "maritime"),
            ("stonemason", "construction"),
            ("auctioneer", "commerce"),
            ("organist", "music"),
            ("bailiff", "legal"),
            ("taxidermist", "craft"),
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
            (
                "the {role} whose office sits above the old {landmark}",
                ("{role}", "{landmark}"),
                "a {field} professional with a local practice",
            ),
            (
                "the {role} who has run the {club} for {span} years",
                ("{role}", "{club}"),
                "a {field} professional who volunteers locally",
            ),
            (
                "the last {role} still working on {island}",
                ("{role}", "{island}"),
                "a {field} professional in a remote area",
            ),
            (
                "the {role} who appeared on the cover of the {paper} in {year}",
                ("{role}", "{paper}"),
                "a {field} professional who has been in the local news",
            ),
            (
                "a {age}-year-old {role} and former mayor of {hometown}",
                ("{role}", "mayor of {hometown}"),
                "a {field} professional who once held local office",
            ),
            (
                "the {role} married to the head of {school}",
                ("{role}", "{school}"),
                "a {field} professional with a well-known spouse",
            ),
            (
                "the {role} who survived the {year} quarry collapse",
                ("{role}", "{year} quarry collapse"),
                "a {field} professional who lived through a local disaster",
            ),
        ),
        indirect_fillers={
            "n": ("400", "500", "650", "750", "900"),
            "award": ("Harlan Prize", "Garland Award", "Wickham Medal"),
            "island": ("Coldwater Island", "Marrow Island", "Pelham Island"),
            "office": ("sheriff", "coroner", "tax assessor", "district attorney"),
            "landmark": ("Bellfounder's Arms", "Corvin Cinema", "Tollgate Mill"),
            "club": ("Marrowfield Chess Club", "Saltmarsh Rowing Club", "Dunlin Choir"),
            "span": ("twenty", "thirty", "forty"),
            "paper": ("Harlow Courier", "Pelham Dispatch", "Wickham Herald"),
            "age": ("44", "52", "66"),
            "hometown": ("Eastcote", "Garrow", "Thornley"),
            "school": ("Aldous Grammar School", "Finch Lane Academy", "Tolworth High"),
        },
        common_roles=(
            "nurse",
            "teacher",
            "delivery driver",
            "bank teller",
            "mechanic",
            "cashier",
            "warehouse worker",
            "software developer",
        ),
        keep_patterns=(
            "one of several hundred {role}s in the city",
            "a {role} like thousands of others in the state",
            "a {role} at a large national chain",
            "a {role} who has been in the job for a few years",
            "one of many {role}s on the night shift",
        ),
        keep_public=("Medicare", "the IRS", "the Department of Labor", "the Federal Trade Commission"),
        keep_times=(
            "by the end of March",
            "within ten working days",
            "before noon on Friday",
            "on the first Monday of the month",
        ),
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
            ("chiropodist", "medical"),
            ("thatcher", "construction"),
            ("clockmaker", "craft"),
            ("harbourmaster", "maritime"),
            ("falconer", "farming"),
            ("bookbinder", "craft"),
            ("speech therapist", "medical"),
            ("stenographer", "legal"),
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
            (
                "the {role} who lives in the converted {building} on {road}",
                ("{role}", "{building}", "{road}"),
                "a {field} professional with an unusual home",
            ),
            (
                "the {role} who coaches the {team} every winter",
                ("{role}", "{team}"),
                "a {field} professional who coaches a local team",
            ),
            (
                "the {role} elected to the {board} at the age of {age}",
                ("{role}", "{board}"),
                "a {field} professional who holds an elected post",
            ),
            (
                "the only child of the {role} who founded {company}",
                ("{role}", "founded {company}"),
                "a relative of a local business founder",
            ),
            (
                "the {role} with the handlebar moustache who busks outside {station}",
                ("{role}", "{station}", "handlebar moustache"),
                "a {field} professional with a memorable appearance",
            ),
            (
                "the only {role} within {miles} miles of {hamlet}",
                ("{role}", "{hamlet}"),
                "a {field} professional in an isolated area",
            ),
            (
                "the {role} who was the first baby born at {infirmary}",
                ("{role}", "{infirmary}"),
                "a {field} professional born locally",
            ),
            (
                "the {role} who holds the county record for {feat}",
                ("{role}", "{feat}"),
                "a {field} professional known for a local record",
            ),
        ),
        indirect_fillers={
            "n": ("300", "350", "550", "600", "800"),
            "vehicle": ("orange three-wheeled van", "restored open-top fire truck", "sky-blue sidecar motorcycle"),
            "festival": ("Lantern Regatta", "Harvest Moon Parade", "Midwinter Kite Festival"),
            "county": ("Alderney", "Brackett", "Coyne"),
            "building": ("water tower", "signal box", "lifeboat station"),
            "road": ("Cinder Hill", "Drovers Row", "Sexton Lane"),
            "team": ("Brackett Otters", "Coyne Valley Harriers", "Alderney Colts"),
            "board": ("Tarnside Water Board", "Larchfield Parish Council", "Skerry Harbour Trust"),
            "age": ("23", "27", "31"),
            "company": ("Pikestaff Brewery", "Underwood Mills", "Hallam and Reeve"),
            "station": ("Wrenfield station", "Loxley Halt", "Quernmore station"),
            "miles": ("45", "65", "95"),
            "hamlet": ("Nether Coyne", "Brackett Fell", "Stoneacre"),
            "infirmary": ("Oswin Memorial Infirmary", "Ravenscar Cottage Hospital", "Larchfield Maternity Home"),
            "feat": ("the heaviest pumpkin", "the longest unbroken bell peal", "the fastest sheep shearing"),
        },
        common_roles=(
            "paramedic",
            "bus driver",
            "bookkeeper",
            "plumber",
            "receptionist",
            "call-centre agent",
            "civil engineer",
            "lab technician",
        ),
        keep_patterns=(
            "a {role} at one of the big regional employers",
            "one of the dozens of {role}s on the team",
            "an ordinary {role} with a long commute",
            "a {role} who works weekdays like most people",
            "a {role} among a staff of several hundred",
        ),
        keep_public=("Medicaid", "the Social Security Administration", "the Postal Service", "the Census Bureau"),
        keep_times=(
            "before the end of October",
            "within fourteen days",
            "by 5 pm on Wednesday",
            "on the last Friday of the quarter",
        ),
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


def _person(detail_id: str, first: str, last: str) -> Detail:
    full = f"{first} {last}"
    forms = {"": full, "first": first, "last": last, "upper": full.upper(), "lower": full.lower()}
    return Detail(detail_id, "PERSON", {**forms, "initial": f"{first[0]}. {last}", "reversed": f"{last}, {first}"})


def _draw_person(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    taken = {name for d in drawn.values() if d.type == "PERSON" for name in (d.forms["first"], d.forms["last"])}
    first = _pick(rng, [n for n in pools.first_names if n not in taken], "first name")
    last = _pick(rng, [n for n in pools.last_names if n not in taken], "last name")
    return _person(detail_id, first, last)


def _draw_kin(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    """A person who shares the last name of the PERSON with the same number."""
    relative = drawn.get(detail_id.replace("KIN", "PERSON"))
    if relative is None:
        raise ValueError(f"slot {detail_id} needs its PERSON slot of the same number in the text")
    taken = {d.forms["first"] for d in drawn.values() if d.type == "PERSON"}
    first = _pick(rng, [n for n in pools.first_names if n not in taken], "first name")
    return _person(detail_id, first, relative.forms["last"])


def _draw_org(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    taken = {d.forms[""] for d in drawn.values() if d.type == "ORG"}
    name = _pick(rng, [o for o in pools.orgs if o not in taken], "organisation")
    return Detail(detail_id, "ORG", {"": name, "short": name.split()[0]})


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
    plain = f"{area}555{line}"
    return Detail(
        detail_id, "PHONE", {"": rng.choice(shapes).format(a=area, n=line), "plain": plain}, components=(plain,)
    )


def _draw_email(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    owner = drawn.get(detail_id.replace("EMAIL", "PERSON"))
    first = (owner.forms["first"] if owner else rng.choice(pools.first_names)).lower()
    last = (owner.forms["last"] if owner else rng.choice(pools.last_names)).lower()
    local = rng.choice((f"{first}.{last}", f"{first[0]}{last}", f"{first}_{last}{rng.randrange(10, 99)}"))
    address = f"{local}@{rng.choice(pools.email_domains)}"
    spoken = address.replace(".", " dot ").replace("_", " underscore ").replace("@", " at ")
    return Detail(detail_id, "EMAIL", {"": address, "spoken": spoken})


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
    ordinal = f"{day}{'th' if 10 < day < 14 else {1: 'st', 2: 'nd', 3: 'rd'}.get(day % 10, 'th')}"
    forms = {"": shown, "words": f"the {ordinal} of {name} {year}"}
    others = tuple(s for s in spellings if s != shown)
    return Detail(detail_id, "DATE", forms, components=(*others, f"{name} {year}"))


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
    others = [d for d in drawn.values() if d.type == INDIRECT_TYPE]
    taken_keys = {key for d in others for key in d.keys}
    taken_generics = {d.generic for d in others}
    for _ in range(100):  # a document's indirect details share no role, no anchor and no general description
        phrase, keys, generic = rng.choice(pools.indirect_patterns)
        role, field = rng.choice(pools.roles)
        fill = {name: rng.choice(values) for name, values in sorted(pools.indirect_fillers.items())}
        fill.update(role=role, field=field, year=str(_year(rng, pools, 1990, 2022)))
        detail = Detail(
            detail_id,
            INDIRECT_TYPE,
            {"": phrase.format(**fill)},
            keys=tuple(key.format(**fill) for key in keys),
            generic=generic.format(**fill),
        )
        clashes = taken_keys & set(detail.keys) or any(role in d.forms[""] for d in others)
        if not clashes and detail.generic not in taken_generics:
            return detail
    raise ValueError("the pool has no unused indirect description left for this document")


def _draw_keep(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    """Text a scrub must keep: a description that fits many people, an amount, a public body, a time."""
    taken = {d.forms[form] for d in drawn.values() if d.type == KEEP_TYPE for form in ("desc", "public", "time")}
    role = rng.choice(pools.common_roles)
    descriptions = [pattern.format(role=role) for pattern in pools.keep_patterns]
    forms = {
        "desc": _pick(rng, [d for d in descriptions if d not in taken], "description"),
        "amount": f"${_digits(rng, pools, 3)}.{rng.choice(('00', '50'))}",
        "public": _pick(rng, [p for p in pools.keep_public if p not in taken], "public body"),
        "time": _pick(rng, [t for t in pools.keep_times if t not in taken], "time"),
    }
    return Detail(detail_id, KEEP_TYPE, forms)


_DRAWERS: dict[str, Callable[[str, random.Random, Pools, Mapping[str, Detail]], Detail]] = {
    "PERSON": _draw_person,
    "KIN": _draw_kin,
    "ORG": _draw_org,
    "PLACE": _draw_place,
    "ADDRESS": _draw_address,
    "PHONE": _draw_phone,
    "EMAIL": _draw_email,
    "DATE": _draw_date,
    "ACCOUNT": _draw_account,
    "ID": _draw_id,
    INDIRECT_TYPE: _draw_indirect,
    KEEP_TYPE: _draw_keep,
}


def draw_detail(detail_id: str, rng: random.Random, pools: Pools, drawn: Mapping[str, Detail]) -> Detail:
    """Draw the detail a slot id such as PERSON_2 names, distinct from the ones already drawn."""
    detail_type = detail_id.rsplit("_", 1)[0]
    if detail_type not in _DRAWERS:
        raise ValueError(f"slot {detail_id!r} names no detail type; known types: {sorted(_DRAWERS)}")
    return _DRAWERS[detail_type](detail_id, rng, pools, drawn)
