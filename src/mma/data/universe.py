"""Fictional investment universe: 5 sectors x 4 issuers. Names are invented."""

SECTORS = {
    "ENERGY":   {"name": "Energy",      "index": "SEC_ENERGY",   "beta": 1.10},
    "BANKS":    {"name": "Banks",       "index": "SEC_BANKS",    "beta": 1.20},
    "TECH":     {"name": "Technology",  "index": "SEC_TECH",     "beta": 1.15},
    "HEALTH":   {"name": "Healthcare",  "index": "SEC_HEALTH",   "beta": 0.75},
    "CONSUMER": {"name": "Consumer",    "index": "SEC_CONSUMER", "beta": 0.90},
}

MARKET_INDEX = "MKT"  # "Fictia Composite"

# ticker, name, sector, held in portfolio
ISSUERS = [
    ("HELN", "Helion Energy",        "ENERGY",   True),
    ("BORP", "Borealis Petroleum",   "ENERGY",   True),
    ("VNTR", "Vantor Power",         "ENERGY",   True),
    ("KSTG", "Kestrel Gas",          "ENERGY",   False),
    ("ARDB", "Arden Bank",           "BANKS",    True),
    ("CLDF", "Caldera Financial",    "BANKS",    True),
    ("MRDC", "Meridian Credit",      "BANKS",    True),
    ("SOLB", "Solace Bancorp",       "BANKS",    False),
    ("QBIT", "Quobit Systems",       "TECH",     True),
    ("NIMB", "Nimbra Software",      "TECH",     True),
    ("LUMX", "Lumexa Semiconductors","TECH",     True),
    ("PIXL", "Pixelon Networks",     "TECH",     False),
    ("CURA", "Curavia Pharma",       "HEALTH",   True),
    ("MEDV", "Medivane Devices",     "HEALTH",   True),
    ("GENO", "Genora Bio",           "HEALTH",   True),
    ("VITL", "Vitalis Labs",         "HEALTH",   False),
    ("MAIS", "Maison Verde",         "CONSUMER", True),
    ("TRVL", "Travelia Group",       "CONSUMER", True),
    ("BRSK", "Brisk Foods",          "CONSUMER", True),
    ("OKRA", "Okra Retail",          "CONSUMER", False),
]
