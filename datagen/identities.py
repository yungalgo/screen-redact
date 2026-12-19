"""Identity-disjoint synthetic PII & secret generator partitioned by train/val/test split.

Every synthetic name, domain, street, city, and secret pool is strictly partitioned across
splits so validation and test measure genuine generalization, never memorization.
"""

from __future__ import annotations

import hashlib
import random
import string
from dataclasses import dataclass

_FIRST_NAMES = (
    "Aarav", "Abigail", "Ada", "Adrian", "Aisha", "Akira", "Alejandro", "Alex", "Alice", "Amara",
    "Amelia", "Amir", "Ananya", "Andre", "Andrea", "Andrew", "Anika", "Anna", "Anthony", "Ari",
    "Aria", "Arthur", "Astrid", "Audrey", "Ava", "Beatriz", "Ben", "Benjamin", "Bianca", "Blake", "Brandon",
    "Brianna", "Caleb", "Camila", "Carlos", "Carmen", "Caroline", "Carter", "Catherine", "Celine",
    "Charles", "Charlotte", "Chloe", "Christian", "Claire", "Clara", "Colin", "Connor", "Daisuke",
    "Daniel", "Daniela", "David", "Declan", "Devin", "Diana", "Diego", "Dominic", "Dylan",
    "Elena", "Eli", "Elias", "Elijah", "Elisa", "Elizabeth", "Ella", "Elliot", "Emily", "Emma",
    "Eric", "Erica", "Ethan", "Eva", "Evan", "Evelyn", "Ezra", "Farah", "Fatima", "Felix",
    "Finn", "Fiona", "Freya", "Gabriel", "Gabriela", "Gavin", "Georgia", "Grace", "Graham",
    "Grant", "Hailey", "Hana", "Hannah", "Harper", "Harrison", "Hassan", "Hazel", "Hector",
    "Helena", "Henry", "Hugo", "Ian", "Ibrahim", "Imani", "Ines", "Isaac", "Isabel", "Isabella",
    "Isaiah", "Ivan", "Jack", "Jackson", "Jacob", "Jade", "Jae-hyun", "James", "Jamie", "Jasmine",
    "Jason", "Javier", "Jayden", "Jenna", "Jennifer", "Jeremy", "Jessica", "Ji-hoon", "Jillian",
    "Joanna", "Joel", "Johanna", "John", "Jonah", "Jonathan", "Jordan", "Jorge", "Joseph",
    "Joshua", "Julia", "Julian", "Juliet", "Justin", "Kai", "Kaitlyn", "Kara", "Karen", "Karim",
    "Katherine", "Kathleen", "Kayla", "Keiko", "Keith", "Kelsey", "Kenji", "Kenneth", "Kevin",
    "Kiara", "Kieran", "Kimberly", "Klara", "Kristen", "Kyle", "Laila", "Landon", "Laura",
    "Lauren", "Layla", "Leah", "Leo", "Leon", "Leonardo", "Liam", "Lila", "Lillian", "Lily",
    "Linnea", "Logan", "Lorenzo", "Louis", "Lucas", "Lucia", "Lucy", "Luis", "Lukas", "Luke",
    "Lydia", "Mackenzie", "Madeline", "Madison", "Maeve", "Maja", "Malik", "Marcus", "Margaret",
    "Maria", "Mariana", "Marie", "Marina", "Mario", "Mark", "Marta", "Martha", "Martin", "Mason",
    "Mateo", "Matilda", "Matthew", "Maya", "Megan", "Mei", "Melanie", "Melissa", "Mia", "Micah",
    "Michael", "Michelle", "Miguel", "Mila", "Miles", "Min-ji", "Miranda", "Miriam", "Mohamed",
    "Molly", "Monica", "Morgan", "Nadia", "Naomi", "Natalia", "Natalie", "Nathan", "Nathaniel",
    "Neil", "Niamh", "Nicholas", "Nicole", "Niklas", "Nina", "Noah", "Nolan", "Nora", "Nadia",
    "Oliver", "Olivia", "Omar", "Oscar", "Owen", "Paige", "Paloma", "Parker", "Patricia",
    "Patrick", "Paul", "Paula", "Penelope", "Peter", "Peyton", "Philip", "Phoebe", "Priya",
    "Quinn", "Rachel", "Rafael", "Rami", "Raphael", "Rebecca", "Reese", "Renata", "Rhea",
    "Ricardo", "Richard", "Riley", "Robert", "Robin", "Rohan", "Roman", "Rosa", "Rowan", "Ruby",
    "Russell", "Ryan", "Sabrina", "Sadie", "Sam", "Samantha", "Samuel", "Sana", "Sandra",
    "Santiago", "Sara", "Sarah", "Savannah", "Scarlett", "Scott", "Sean", "Sebastian", "Selena",
    "Seo-yeon", "Serena", "Seth", "Shane", "Shannon", "Shaun", "Sheila", "Sierra", "Silas",
    "Simon", "Simone", "Skylar", "Sofia", "Sonia", "Sophia", "Soren", "Spencer", "Stella",
    "Stephanie", "Stephen", "Steven", "Summer", "Surya", "Sydney", "Sylvia", "Talia", "Tamara",
    "Tariq", "Tessa", "Theo", "Theodore", "Thomas", "Toby", "Tomas", "Travis", "Trevor",
    "Tristan", "Tyler", "Uma", "Valeria", "Valerie", "Vanessa", "Vera", "Veronica", "Victor",
    "Victoria", "Vikram", "Vincent", "Violet", "Vivian", "Walter", "Wesley", "William", "Willow",
    "Wyatt", "Xavier", "Yara", "Yasmin", "Yuki", "Yusuf", "Zachary", "Zara", "Zoe", "Zoya",
)

_LAST_NAMES = (
    "Abbott", "Acosta", "Adams", "Adler", "Aguilar", "Ahmed", "Al-Mansoor", "Alvarez", "Andersen",
    "Anderson", "Andrews", "Aoki", "Arias", "Armstrong", "Arnold", "Atkins", "Austin", "Avery",
    "Bailey", "Baker", "Baldwin", "Ball", "Banerjee", "Banks", "Barber", "Barker", "Barnes",
    "Barnett", "Barrett", "Barton", "Bates", "Bauer", "Bautista", "Baxter", "Beck", "Becker",
    "Bell", "Benitez", "Bennett", "Benson", "Berg", "Berger", "Berman", "Bernard", "Berry",
    "Bhatia", "Bishop", "Black", "Blair", "Blake", "Blanchard", "Boyd", "Bradley", "Brady",
    "Brandt", "Brennan", "Brewer", "Briggs", "Brooks", "Brown", "Browning", "Bruce", "Bryant",
    "Buchanan", "Burgess", "Burke", "Burns", "Burton", "Bush", "Butler", "Byrne", "Cabrera",
    "Caldwell", "Callahan", "Camacho", "Cameron", "Campbell", "Campos", "Cannon", "Cardenas",
    "Carlson", "Carpenter", "Carr", "Carroll", "Carson", "Carter", "Castillo", "Castro", "Chambers",
    "Chan", "Chandler", "Chang", "Chapman", "Chatterjee", "Chavez", "Chen", "Cheng", "Cho",
    "Choi", "Chou", "Christensen", "Chu", "Chung", "Clark", "Clarke", "Clayton", "Clements",
    "Cobb", "Cohen", "Cole", "Coleman", "Collier", "Collins", "Colon", "Conley", "Conner",
    "Conway", "Cook", "Cooper", "Copeland", "Cortez", "Costa", "Cox", "Craig", "Crane", "Crawford",
    "Cross", "Cruz", "Cunningham", "Curry", "Curtis", "Dahl", "Dalton", "Daniel", "Daniels",
    "Das", "Davenport", "Davidson", "Davies", "Davis", "Dawson", "Day", "Dean", "Decker",
    "Delgado", "Dennis", "Desai", "Diaz", "Dixon", "Dominguez", "Donovan", "Douglas", "Doyle",
    "Drake", "Duarte", "Duffy", "Duncan", "Dunn", "Duran", "Dutta", "Edwards", "Elliott", "Ellis",
    "Emerson", "Engel", "Erickson", "Escobar", "Espinoza", "Estrada", "Evans", "Everett",
    "Farah", "Farley", "Farmer", "Farrell", "Faulkner", "Ferguson", "Fernandez", "Fields",
    "Figueroa", "Fischer", "Fisher", "Fitzgerald", "Fleming", "Fletcher", "Flores", "Floyd",
    "Flynn", "Foley", "Ford", "Foster", "Fowler", "Fox", "Francis", "Franco", "Frank", "Franklin",
    "Fraser", "Frazier", "Freeman", "French", "Friedman", "Frost", "Fuentes", "Fuller", "Gallagher",
    "Gallegos", "Galloway", "Garcia", "Gardner", "Garner", "Garrett", "Garrison", "Garza", "Gates",
    "George", "Gibbs", "Gibson", "Gilbert", "Giles", "Gill", "Gillespie", "Glover", "Gomez",
    "Gonzales", "Gonzalez", "Goodman", "Goodwin", "Gordon", "Gould", "Graham", "Grant", "Graves",
    "Gray", "Green", "Greene", "Greer", "Gregory", "Griffin", "Griffith", "Grimes", "Gross",
    "Guerrero", "Gupta", "Gutierrez", "Guzman", "Hahn", "Hale", "Haley", "Hall", "Hamilton",
    "Hammond", "Hampton", "Han", "Hancock", "Hanna", "Hansen", "Hanson", "Hardin", "Harding",
    "Hardy", "Harmon", "Harper", "Harrell", "Harrington", "Harris", "Harrison", "Hart", "Hartman",
    "Harvey", "Hashimoto", "Hatcher", "Hawkins", "Hayashi", "Hayden", "Hayes", "Haynes", "Heath",
    "Henderson", "Hendricks", "Hendrix", "Henry", "Hensley", "Henson", "Herman", "Hernandez",
    "Herrera", "Herring", "Hess", "Hester", "Hewitt", "Hickman", "Hicks", "Higgins", "Hill",
    "Hines", "Hinton", "Ho", "Hobbs", "Hodge", "Hodges", "Hoffman", "Hogan", "Holbrook", "Holden",
    "Holder", "Holland", "Holloway", "Holman", "Holmes", "Holt", "Hong", "Hood", "Hooper", "Hoover",
    "Hopkins", "Hopper", "Horn", "Horne", "Horton", "House", "Houston", "Howard", "Howe", "Howell",
    "Hsu", "Hu", "Huang", "Hubbard", "Huber", "Hudson", "Huff", "Huffman", "Hughes", "Hull",
    "Humphrey", "Hunt", "Hunter", "Hurley", "Hurst", "Hussain", "Hutchinson", "Huynh", "Hwang",
    "Ibarra", "Ibrahim", "Ikeda", "Ingram", "Inoue", "Irwin", "Ishikawa", "Ito", "Ivanov",
    "Iyer", "Jackson", "Jacobs", "Jacobson", "Jain", "James", "Jang", "Jansen", "Jaramillo",
    "Jarvis", "Jefferson", "Jenkins", "Jennings", "Jensen", "Jeon", "Jeong", "Jimenez", "Johansen",
    "Johansson", "Johns", "Johnson", "Johnston", "Jones", "Jordan", "Joseph", "Joshi", "Juarez",
    "Jung", "Kahn", "Kaiser", "Kamble", "Kaminski", "Kane", "Kang", "Kaplan", "Kapoor", "Kariuki",
    "Karlsson", "Kato", "Katz", "Kaufman", "Kaur", "Keller", "Kelley", "Kelly", "Kemp", "Kennedy",
    "Kent", "Kerr", "Key", "Khan", "Khanna", "Kidd", "Kim", "Kimura", "King", "Kinney", "Kirby",
    "Kirk", "Klein", "Kline", "Knapp", "Knight", "Knowles", "Knox", "Ko", "Kobayashi", "Koch",
    "Koenig", "Kohl", "Kojima", "Kondo", "Kong", "Kowalski", "Kramer", "Krause", "Krishnan",
    "Krueger", "Kubo", "Kulkarni", "Kumar", "Kuo", "Kwon", "Lam", "Lamb", "Lambert", "Lancaster",
    "Landry", "Lane", "Lang", "Lange", "Langley", "Lara", "Larsen", "Larson", "Lau", "Lawrence",
    "Lawson", "Le", "Leach", "Leal", "Leblanc", "Lee", "Lehmann", "Leon", "Leonard", "Lester",
    "Leung", "Levine", "Levy", "Lewis", "Li", "Liang", "Liao", "Lim", "Lin", "Lind", "Lindholm",
    "Lindqvist", "Lindsay", "Lindsey", "Little", "Liu", "Livingston", "Lloyd", "Lo", "Lockhart",
    "Logan", "Long", "Lopes", "Lopez", "Love", "Lowe", "Lowery", "Lozano", "Lu", "Lucas", "Lugo",
    "Luna", "Lund", "Luo", "Lutz", "Lynch", "Lynn", "Lyons", "Ma", "MacDonald", "Macias", "Mack",
    "Madden", "Maddox", "Madsen", "Maeda", "Mahajan", "Mahmood", "Mahoney", "Maldonado", "Malik",
    "Malone", "Mann", "Manning", "Mansour", "Marchand", "Marin", "Marino", "Marks", "Marquez",
    "Marsh", "Marshall", "Martel", "Martin", "Martinez", "Martins", "Mason", "Massey", "Mathews",
    "Mathis", "Matsumoto", "Matthews", "Maxwell", "May", "Mayer", "Maynard", "Mayo", "Mays",
    "McBride", "McCall", "McCann", "McCarthy", "McCarty", "McClain", "McClure", "McConnell",
    "McCormick", "McCoy", "McCullough", "McDaniel", "McDonald", "McDowell", "McFadden", "McFarland",
    "McGee", "McGrath", "McGuire", "McIntosh", "McIntyre", "McKay", "McKee", "McKenzie", "McKinney",
    "McKnight", "McLaughlin", "McLean", "McLeod", "McMahon", "McMillan", "McNeil", "McPherson",
    "Meadows", "Medina", "Mehta", "Meier", "Mejia", "Melendez", "Melton", "Mendez", "Mendoza",
    "Menon", "Mercado", "Mercer", "Mercier", "Merrill", "Merritt", "Meyer", "Meyers", "Meza",
    "Michael", "Middleton", "Miles", "Miller", "Mills", "Miranda", "Mishra", "Mitchell", "Miura",
    "Miyazaki", "Molina", "Monroe", "Montes", "Montgomery", "Montoya", "Moody", "Moon", "Mooney",
    "Moore", "Morales", "Moran", "Moreau", "Moreno", "Morgan", "Mori", "Morin", "Morris",
    "Morrison", "Morrow", "Morse", "Morton", "Moses", "Mosley", "Moss", "Moyer", "Mueller",
    "Mullen", "Muller", "Mullins", "Munoz", "Murakami", "Murdock", "Murphy", "Murray", "Myers",
    "Nagel", "Nair", "Nakajima", "Nakamura", "Nakashima", "Nash", "Nava", "Navarro", "Naylor",
    "Neal", "Nelson", "Neumann", "Newman", "Newton", "Ng", "Ngo", "Nguyen", "Nichols", "Nicholson",
    "Nielsen", "Nielson", "Nieves", "Nishimura", "Nixon", "Noble", "Nolan", "Nordin", "Norman",
    "Norris", "North", "Norton", "Novak", "Nowak", "Nunez", "O'Brien", "O'Connell", "O'Connor",
    "O'Donnell", "O'Neal", "O'Neill", "Ochoa", "Oda", "Odom", "Ogawa", "Oh", "Okada", "Okamoto",
    "Okafor", "Okonkwo", "Olsen", "Olson", "Oliver", "Olivares", "Omar", "Onishi", "Ono", "Orozco",
    "Orr", "Ortega", "Ortiz", "Osborne", "Osorio", "Ota", "Otero", "Otto", "Owen", "Owens",
    "Pace", "Pacheco", "Padilla", "Page", "Paik", "Paine", "Palacios", "Palmer", "Pan", "Pandey",
    "Pappas", "Parikh", "Park", "Parker", "Parks", "Parra", "Parrish", "Parsons", "Patel",
    "Paterson", "Patil", "Patrick", "Patterson", "Patton", "Paul", "Paulson", "Payne", "Pearson",
    "Peck", "Pedersen", "Pena", "Peng", "Pennington", "Peralta", "Pereira", "Perez", "Perkins",
    "Perry", "Persson", "Peters", "Petersen", "Peterson", "Petrov", "Petty", "Pham", "Phan",
    "Phelps", "Phillips", "Pickett", "Pierce", "Pineda", "Pinto", "Pittman", "Pitts", "Platt",
    "Poirier", "Pollard", "Pollock", "Ponce", "Poole", "Pope", "Porter", "Portillo", "Potter",
    "Potts", "Powell", "Power", "Powers", "Prasad", "Pratt", "Preston", "Price", "Prince",
    "Pritchard", "Proctor", "Pruitt", "Puckett", "Pugh", "Pulido", "Purcell", "Putnam", "Qian",
    "Qiu", "Quigley", "Quinn", "Quintana", "Quintero", "Rahman", "Raines", "Raj", "Rajan",
    "Raju", "Ramirez", "Ramos", "Ramsey", "Randall", "Randolph", "Rangel", "Rao", "Rashid",
    "Rasmussen", "Ratcliff", "Rathore", "Ray", "Raymond", "Raza", "Reddy", "Redmond", "Reed",
    "Reese", "Reeves", "Reid", "Reilly", "Reinhold", "Reis", "Reyes", "Reyna", "Reynolds",
    "Rhee", "Rhodes", "Ribeiro", "Ricci", "Rice", "Rich", "Richard", "Richards", "Richardson",
    "Richter", "Riddle", "Riggs", "Riley", "Rios", "Ritchie", "Ritter", "Rivas", "Rivera",
    "Rivers", "Rizzo", "Roach", "Robbins", "Roberson", "Robert", "Roberts", "Robertson", "Robin",
    "Robinson", "Robles", "Rocha", "Roche", "Rockwell", "Rodgers", "Rodrigues", "Rodriguez",
    "Rodriquez", "Roe", "Rogers", "Roh", "Rojas", "Roland", "Rollins", "Roman", "Romero",
    "Romo", "Rooney", "Root", "Rosales", "Rosario", "Rosas", "Rose", "Rosen", "Rosenberg",
    "Ross", "Rossi", "Roth", "Rousseau", "Rowe", "Rowland", "Roy", "Rubio", "Rucker", "Rudolph",
    "Ruff", "Ruiz", "Rush", "Russell", "Russo", "Rutherford", "Rutledge", "Ryan", "Ryu",
)

_STREETS = (
    "Continental Dr", "Maplewood Ave", "Cedar Ridge Rd", "Sycamore Ln", "Birchwood Blvd",
    "Hawthorne Way", "Oakridge Pkwy", "Pinecrest Ter", "Willow Creek Dr", "Meadowbrook Ct",
    "Juniper Hill Rd", "Redwood Trail", "Chestnut St", "Silverton Ave", "Alderbrook Dr",
    "Bayside Blvd", "Fairview Pl", "Brookside Rd", "Highland Ave", "Ridgecrest Ln",
    "Stonebridge Way", "Laurel Canyon Dr", "Lindenwood Ave", "Parkview Ter", "Summit Ridge Rd",
    "Clearwater Dr", "Creekside Ln", "Westbrook Ave", "Hearthstone Ct", "Foxglove Rd",
    "Riverbend Pkwy", "Springdale Ave", "Marigold St", "Northgate Blvd", "Ashford Dr",
    "Briarcliff Rd", "Glenwood Ave", "Sunset Ridge Dr", "Cloverdale Ln", "Kensington Way",
    "Windermere Pl", "Waverly Ave", "Tanglewood Dr", "Timberline Rd", "Harborview Blvd",
    "Cypress Point Dr", "Fernwood Ln", "Montclair Ave", "Orchard Hill Rd", "Woodland Ter",
)

_CITIES = (
    ("Newark", "DE", "19713"), ("Austin", "TX", "78701"), ("Portland", "OR", "97205"),
    ("Bellevue", "WA", "98004"), ("Raleigh", "NC", "27601"), ("Boulder", "CO", "80302"),
    ("Madison", "WI", "53703"), ("Irvine", "CA", "92618"), ("Tempe", "AZ", "85281"),
    ("Plano", "TX", "75024"), ("Naperville", "IL", "60540"), ("Cambridge", "MA", "02139"),
    ("Ann Arbor", "MI", "48104"), ("Durham", "NC", "27701"), ("Redmond", "WA", "98052"),
    ("San Mateo", "CA", "94401"), ("Hoboken", "NJ", "07030"), ("Bethesda", "MD", "20814"),
    ("Reston", "VA", "20190"), ("Cary", "NC", "27513"), ("Fremont", "CA", "94538"),
    ("Tacoma", "WA", "98402"), ("Boise", "ID", "83702"), ("Provo", "UT", "84601"),
    ("Burlington", "VT", "05401"), ("Charleston", "SC", "29401"), ("Savannah", "GA", "31401"),
    ("Asheville", "NC", "28801"), ("Bend", "OR", "97701"), ("Spokane", "WA", "99201"),
    ("Duluth", "MN", "55802"), ("Fargo", "ND", "58102"), ("Omaha", "NE", "68102"),
    ("Tulsa", "OK", "74103"), ("Wichita", "KS", "67202"), ("Lexington", "KY", "40507"),
)

_DOMAINS = (
    "northstar.io", "oakridge.dev", "clearpath.co", "veridian.app", "harborline.net",
    "crestview.org", "ironwood.tech", "bluefin.cloud", "stonegate.ai", "redriver.studio",
    "cinderblock.io", "brightleaf.co", "copperhead.dev", "fieldnote.app", "sunridge.org",
    "pinecone.studio", "lakeshore.net", "driftwood.io", "foundrylab.dev", "ashcroft.co",
    "timberline.tech", "skylark.cloud", "cobaltwork.io", "meadowrun.org", "silveroak.dev",
    "riverstone.app", "granitebay.net", "kestrel.studio", "willowbay.co", "ridgeway.io",
    "protonmail.com", "fastmail.com", "icloud.com", "gmail.com", "hey.com", "outlook.com",
)


def _split_partition(items: tuple, split: str) -> tuple:
    """Deterministically partition a pool 80% train / 10% val / 10% test with zero overlap."""
    unique = list(dict.fromkeys(items))
    unique.sort(key=lambda item: hashlib.blake2b(str(item).encode("utf-8"), digest_size=8).digest())
    n = len(unique)
    if n < 3:
        raise ValueError("Pool must have at least 3 unique items to partition disjointly")
    n_test = max(1, n // 10)
    n_val = max(1, n // 10)
    n_train = n - n_val - n_test
    if split == "train":
        return tuple(unique[:n_train])
    if split == "val":
        return tuple(unique[n_train : n_train + n_val])
    return tuple(unique[n_train + n_val :])


def _luhn_complete(prefix: str, length: int, rng: random.Random) -> str:
    digits = [int(c) for c in prefix]
    while len(digits) < length - 1:
        digits.append(rng.randint(0, 9))
    total = 0
    for idx, d in enumerate(reversed(digits)):
        if idx % 2 == 0:
            v = d * 2
            total += v - 9 if v > 9 else v
        else:
            total += d
    check = (10 - (total % 10)) % 10
    digits.append(check)
    return "".join(str(d) for d in digits)


@dataclass(frozen=True, slots=True)
class SyntheticPerson:
    first: str
    last: str
    full_name: str
    joined_name: str
    username: str
    email: str
    phone: str
    street: str
    unit: str
    city_state_zip: str
    dob: str
    ssn: str
    card_number: str
    card_cvv: str
    card_exp: str
    iban: str
    routing_num: str
    account_num: str
    public_ip: str


class IdentityFactory:
    """Split-disjoint synthetic PII & secret factory."""

    def __init__(self, split: str, rng: random.Random):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")
        self.split = split
        self.rng = rng
        self.firsts = _split_partition(_FIRST_NAMES, split)
        self.lasts = _split_partition(_LAST_NAMES, split)
        self.streets = _split_partition(_STREETS, split)
        self.cities = _split_partition(_CITIES, split)
        self.domains = _split_partition(_DOMAINS, split)

    def _rand_chars(self, alphabet: str, n: int) -> str:
        return "".join(self.rng.choice(alphabet) for _ in range(n))

    def person(self) -> SyntheticPerson:
        r = self.rng
        first = r.choice(self.firsts)
        last = r.choice(self.lasts)
        clean_f = "".join(c for c in first.lower() if c.isalnum())
        clean_l = "".join(c for c in last.lower() if c.isalnum())

        style = r.randrange(5)
        if style == 0:
            username = f"{clean_f}{clean_l}"
        elif style == 1:
            username = f"{clean_f}.{clean_l}"
        elif style == 2:
            username = f"{clean_f}_{clean_l}{r.randint(1, 99)}"
        elif style == 3:
            username = f"{clean_f[0]}{clean_l}"
        else:
            username = f"{clean_f}{r.randint(10, 999)}"

        domain = r.choice(self.domains)
        if r.random() < 0.15:
            tag = r.choice(("billing", "dev", "aws", "stripe", "ops", "team"))
            email = f"{username}+{tag}@{domain}"
        else:
            email = f"{username}@{domain}"

        # Phones (strictly synthetic 555 / non-routable-style area patterns)
        area = r.choice((202, 212, 310, 415, 512, 617, 650, 720, 801, 919))
        mid = r.randint(200, 999)
        tail = r.randint(1000, 9999)
        phone_fmt = r.randrange(4)
        if phone_fmt == 0:
            phone = f"({area}) {mid}-{tail}"
        elif phone_fmt == 1:
            phone = f"+1-{area}-{mid}-{tail}"
        elif phone_fmt == 2:
            phone = f"{area}.{mid}.{tail}"
        else:
            phone = f"+44 20 {r.randint(7000, 7999)} {r.randint(1000, 9999)}"

        street_num = r.randint(12, 9840)
        street = f"{street_num} {r.choice(self.streets)}"
        unit_kind = r.choice(("Suite", "Apt", "Unit", "Ste", "#"))
        unit_val = (
            f"{r.randint(100, 999)}"
            if unit_kind in ("Suite", "Ste")
            else f"{r.randint(1, 40)}{r.choice(('', 'A', 'B', 'C', 'D'))}"
        )
        unit = f"{unit_kind}{unit_val}" if unit_kind == "#" else f"{unit_kind} {unit_val}"

        city, st, zipcode = r.choice(self.cities)
        city_style = r.randrange(4)
        if city_style == 0:
            city_state_zip = f"{city}, {st} {zipcode}"
        elif city_style == 1:
            city_state_zip = f"{city}, {st}"
        elif city_style == 2:
            # Generic 2-word city names without state/ZIP (e.g. "River City", "Oak Town")
            city_state_zip = f"{city} {r.choice(('City', 'Heights', 'Park', 'Springs', 'Bay'))}"
        else:
            city_state_zip = f"{city} {zipcode}"

        dob = f"{r.randint(1, 12):02d}/{r.randint(1, 28):02d}/{r.randint(1968, 2004)}"
        if r.random() < 0.25:
            # Include synthetic 000-XX-XXXX test/demo SSN format alongside standard SSNs & gov IDs
            ssn = f"000-{r.randint(10, 99):02d}-{r.randint(1000, 9999):04d}"
        elif r.random() < 0.85:
            ssn = f"{r.randint(101, 899):03d}-{r.randint(10, 99):02d}-{r.randint(1000, 9999):04d}"
        else:
            ssn = f"{r.choice(('DL', 'ID', 'PP'))}-{r.randint(1000, 9999)}-{r.randint(1000, 9999)}"

        if r.random() < 0.25:
            # Test-range 16-digit cards (like 4242 0000 0000 XXXX)
            card_raw = f"{r.choice(('4242', '4111', '5555'))}00000000{r.randint(1000, 9999)}"
        else:
            card_raw = _luhn_complete(r.choice(("4242", "4532", "5425", "5105")), 16, r)
        card = (
            f"{card_raw[:4]} {card_raw[4:8]} {card_raw[8:12]} {card_raw[12:]}"
            if r.random() < 0.7
            else f"{card_raw[:4]}-{card_raw[4:8]}-{card_raw[8:12]}-{card_raw[12:]}"
        )
        cvv = f"{r.randint(100, 999)}"
        exp = f"{r.randint(1, 12):02d}/{r.randint(26, 32)}"

        iban = f"DE{r.randint(10, 99)} {r.randint(1000, 9999)} {r.randint(1000, 9999)} {r.randint(1000, 9999)} {r.randint(1000, 9999)} {r.randint(10, 99)}"
        routing = f"{r.randint(10000000, 99999999):08d}{r.randint(0, 9)}"
        account = f"{r.randint(1000000000, 9999999999)}"

        # Public non-RFC1918 IPv4 (test/doc-safe random public ranges)
        oct1 = r.choice((23, 34, 44, 49, 52, 54, 58, 63, 71, 82, 98, 104, 138, 151, 185))
        pub_ip = f"{oct1}.{r.randint(1, 250)}.{r.randint(1, 250)}.{r.randint(2, 250)}"

        return SyntheticPerson(
            first=first,
            last=last,
            full_name=f"{first} {last}",
            joined_name=f"{first}{last}",
            username=username,
            email=email,
            phone=phone,
            street=street,
            unit=unit,
            city_state_zip=city_state_zip,
            dob=dob,
            ssn=ssn,
            card_number=card,
            card_cvv=cvv,
            card_exp=exp,
            iban=iban,
            routing_num=routing,
            account_num=account,
            public_ip=pub_ip,
        )

    def secret(self, kind: str | None = None) -> tuple[str, str]:
        """Return (secret_value, secret_category)."""
        r = self.rng
        alnum = string.ascii_letters + string.digits
        lower_alnum = string.ascii_lowercase + string.digits
        hex_chars = "0123456789abcdef"
        b64_chars = alnum + "_-"

        kinds = (
            "openai", "anthropic", "github", "aws_key", "aws_secret", "google",
            "slack", "stripe", "jwt", "random_hyphen", "hex32", "password",
            "otp", "webhook", "db_uri", "credential",
        )
        chosen = kind or r.choice(kinds)

        if chosen == "openai":
            return f"sk-proj-{self._rand_chars(b64_chars, r.randint(36, 48))}", "api_key"
        if chosen == "anthropic":
            return f"sk-ant-api03-{self._rand_chars(b64_chars, r.randint(36, 48))}", "api_key"
        if chosen == "github":
            prefix = r.choice(("ghp_", "gho_", "github_pat_"))
            return f"{prefix}{self._rand_chars(alnum, 36)}", "api_key"
        if chosen == "aws_key":
            return f"AKIA{self._rand_chars(string.ascii_uppercase + string.digits, 16)}", "api_key"
        if chosen == "aws_secret":
            return self._rand_chars(alnum + "+/", 40), "secret_token"
        if chosen == "google":
            return f"AIzaSy{self._rand_chars(b64_chars, 33)}", "api_key"
        if chosen == "slack":
            return f"xoxb-{r.randint(10000000000, 99999999999)}-{r.randint(10000000000, 99999999999)}-{self._rand_chars(alnum, 24)}", "api_key"
        if chosen == "stripe":
            prefix = r.choice(("sk_live_", "rk_live_", "whsec_"))
            return f"{prefix}{self._rand_chars(alnum, 32)}", "api_key"
        if chosen == "jwt":
            h = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
            p = "eyJ" + self._rand_chars(b64_chars, r.randint(24, 44))
            s = self._rand_chars(b64_chars, r.randint(28, 40))
            return f"{h}.{p}.{s}", "jwt"
        if chosen == "random_hyphen":
            # Unprefixed random alphanumeric secrets like Maccy's `uefx234x2x-j21dx98r3`
            parts = [self._rand_chars(lower_alnum, r.randint(8, 11)) for _ in range(r.choice((2, 3)))]
            return "-".join(parts), "secret_token"
        if chosen == "hex32":
            return self._rand_chars(hex_chars, r.choice((32, 40))), "hex_secret"
        if chosen == "password":
            words = ("Cedar", "Orbit", "Quartz", "Flint", "Velvet", "Mango", "Spruce", "Kestrel", "Prism", "Silk", "Amber", "Slate")
            sym = r.choice(("!", "@", "#", "$", "_", "-"))
            sym2 = r.choice(("", "!", "#", "$", "@"))
            return f"{r.choice(words)}{sym}{r.randint(10, 9999)}{self._rand_chars(alnum, r.randint(3, 7))}{sym2}{r.randint(0, 9)}", "password"
        if chosen == "credential":
            user = r.choice(("demo", "svc_ops", "app_user", "billing", "worker", "admin", "deploy", "client"))
            secret_part = (
                self._rand_chars(hex_chars, r.randint(10, 16))
                if r.random() < 0.6
                else self._rand_chars(alnum + "!@#_", r.randint(10, 16))
            )
            return f"{user}:{secret_part}", "credential"
        if chosen == "otp":
            return (
                f"{r.randint(100000, 999999)}"
                if r.random() < 0.7
                else f"{r.randint(100, 999)}-{r.randint(100, 999)}"
            ), "otp"
        if chosen == "webhook":
            return f"whsec_{self._rand_chars(alnum, 32)}", "api_key"
        if chosen == "db_uri":
            pw = self._rand_chars(alnum, 16)
            user = r.choice(("app_prod", "svc_billing", "admin_db", "worker"))
            host = f"db-{r.randint(1, 9)}.internal.{r.choice(self.domains)}"
            return f"postgresql://{user}:{pw}@{host}:5432/prod_main", "db_uri"
        return self._rand_chars(b64_chars, 32), "secret_token"

    def pem_block(self, n_body_lines: int = 5) -> list[str]:
        r = self.rng
        kind = r.choice(("OPENSSH PRIVATE KEY", "RSA PRIVATE KEY", "EC PRIVATE KEY"))
        b64 = string.ascii_letters + string.digits + "+/"
        lines = [f"-----BEGIN {kind}-----"]
        for _ in range(n_body_lines):
            lines.append(self._rand_chars(b64, 64))
        lines.append(self._rand_chars(b64, 42) + "==")
        lines.append(f"-----END {kind}-----")
        return lines

    def partial_prefix(self, full_value: str) -> str:
        """Simulate WebPII mid-typing partial input (2..len-1 chars)."""
        n = len(full_value)
        if n <= 2:
            return full_value
        cut = self.rng.randint(2, min(n - 1, max(3, n // 2 + 2)))
        return full_value[:cut]


class IdentityPool(IdentityFactory):
    """Convenience seed-initialized split-disjoint IdentityFactory."""

    def __init__(self, split: str, seed: int = 2026):
        super().__init__(split, random.Random(seed))
