"""Reference data: crop requirements, fertilizer doses and water-use values.

These are general planning values from commonly published agronomy tables. They
vary by variety, region and season, so the app always tells the user to confirm
them with a soil test and the local agriculture office.
"""

# Ranges used to generate the simulated training data and to explain a result.
# N, P, K in kg/ha; T in °C; H in %; R (rainfall) in mm.
CROP_PROFILES = {
    "Rice":        dict(N=(60, 100), P=(40, 60),   K=(30, 50),   T=(20, 35), H=(70, 90), ph=(5.5, 7.0), R=(150, 300)),
    "Wheat":       dict(N=(80, 120), P=(30, 60),   K=(20, 50),   T=(10, 25), H=(40, 60), ph=(6.0, 7.5), R=(50, 120)),
    "Maize":       dict(N=(80, 120), P=(40, 70),   K=(20, 50),   T=(18, 35), H=(50, 70), ph=(5.8, 7.0), R=(50, 100)),
    "Chickpea":    dict(N=(30, 60),  P=(50, 80),   K=(20, 40),   T=(15, 30), H=(40, 60), ph=(5.5, 7.0), R=(40, 90)),
    "KidneyBeans": dict(N=(10, 40),  P=(50, 80),   K=(20, 50),   T=(18, 30), H=(50, 70), ph=(6.0, 7.5), R=(50, 100)),
    "PigeonPeas":  dict(N=(10, 40),  P=(50, 80),   K=(20, 50),   T=(20, 35), H=(50, 70), ph=(6.0, 7.5), R=(60, 120)),
    "MothBeans":   dict(N=(10, 30),  P=(30, 60),   K=(20, 40),   T=(25, 40), H=(20, 40), ph=(6.0, 7.5), R=(20, 60)),
    "MungBean":    dict(N=(20, 40),  P=(40, 60),   K=(20, 40),   T=(25, 35), H=(60, 80), ph=(6.0, 7.5), R=(50, 100)),
    "Blackgram":   dict(N=(20, 40),  P=(40, 60),   K=(20, 40),   T=(25, 35), H=(60, 80), ph=(6.0, 7.5), R=(60, 110)),
    "Lentil":      dict(N=(10, 30),  P=(50, 80),   K=(20, 40),   T=(15, 30), H=(40, 60), ph=(6.0, 7.5), R=(40, 80)),
    "Pomegranate": dict(N=(10, 30),  P=(10, 30),   K=(30, 60),   T=(18, 38), H=(40, 65), ph=(5.5, 7.0), R=(50, 100)),
    "Banana":      dict(N=(80, 120), P=(60, 90),   K=(80, 120),  T=(25, 40), H=(70, 90), ph=(5.0, 6.5), R=(100, 200)),
    "Mango":       dict(N=(10, 30),  P=(10, 30),   K=(20, 50),   T=(24, 42), H=(50, 70), ph=(5.5, 7.5), R=(60, 120)),
    "Grapes":      dict(N=(10, 30),  P=(10, 30),   K=(20, 50),   T=(15, 35), H=(60, 80), ph=(5.5, 7.5), R=(50, 100)),
    "Watermelon":  dict(N=(80, 120), P=(60, 90),   K=(50, 80),   T=(24, 40), H=(65, 80), ph=(6.0, 7.0), R=(40, 100)),
    "Muskmelon":   dict(N=(80, 120), P=(60, 90),   K=(50, 80),   T=(28, 42), H=(60, 75), ph=(6.0, 7.0), R=(20, 60)),
    "Apple":       dict(N=(10, 20),  P=(100, 150), K=(100, 150), T=(5, 20),  H=(50, 70), ph=(5.5, 7.0), R=(100, 200)),
    "Orange":      dict(N=(10, 20),  P=(10, 30),   K=(10, 30),   T=(15, 35), H=(60, 80), ph=(5.5, 7.5), R=(90, 150)),
    "Papaya":      dict(N=(40, 70),  P=(30, 60),   K=(40, 70),   T=(25, 40), H=(70, 90), ph=(5.5, 7.0), R=(100, 200)),
    "Coconut":     dict(N=(10, 30),  P=(10, 30),   K=(30, 60),   T=(25, 40), H=(70, 90), ph=(5.0, 7.0), R=(100, 200)),
    "Cotton":      dict(N=(80, 120), P=(30, 60),   K=(20, 40),   T=(22, 38), H=(50, 70), ph=(5.8, 7.0), R=(60, 120)),
    "Jute":        dict(N=(60, 100), P=(30, 60),   K=(20, 40),   T=(24, 38), H=(70, 90), ph=(5.5, 7.0), R=(150, 250)),
    "Coffee":      dict(N=(80, 120), P=(40, 70),   K=(30, 60),   T=(15, 28), H=(70, 90), ph=(5.0, 6.5), R=(100, 200)),
}

DISPLAY_NAMES = {
    "KidneyBeans": "Kidney beans", "PigeonPeas": "Pigeon peas",
    "MothBeans": "Moth beans", "MungBean": "Mung bean", "Blackgram": "Black gram",
}

# Simulated yield curve per crop: attainable yield (t/ha), best seasonal
# rainfall (mm) and best mean temperature (°C).
YIELD_PROFILES = {
    "Rice":      dict(max=6.0,  rain=1200, temp=28),
    "Wheat":     dict(max=5.0,  rain=550,  temp=20),
    "Maize":     dict(max=6.5,  rain=700,  temp=26),
    "Cotton":    dict(max=2.6,  rain=800,  temp=28),
    "Sugarcane": dict(max=95.0, rain=1600, temp=30),
    "Soybean":   dict(max=2.6,  rain=750,  temp=26),
    "Sunflower": dict(max=2.2,  rain=600,  temp=25),
    "Groundnut": dict(max=2.8,  rain=650,  temp=28),
}

# N, P2O5, K2O (kg/ha): general recommended dose at medium soil fertility.
FERTILIZER_DOSE = {
    "Rice": (120, 60, 40), "Wheat": (120, 60, 40), "Maize": (120, 60, 40),
    "Cotton": (100, 50, 50), "Sugarcane": (250, 115, 115), "Soybean": (20, 60, 20),
    "Sunflower": (60, 60, 40), "Groundnut": (25, 50, 45), "Pulses": (20, 50, 20),
    "Potato": (150, 80, 100), "Tomato": (120, 60, 60), "Onion": (100, 50, 50),
}

# FAO-56 style values. kc: initial, mid-season, late. root: mature depth (m).
# p: share of available water a crop can use before it is stressed.
WATER_PROFILES = {
    "Rice":      dict(kc=(1.05, 1.20, 0.75), root=0.5, p=0.20),
    "Wheat":     dict(kc=(0.30, 1.15, 0.35), root=1.2, p=0.55),
    "Maize":     dict(kc=(0.30, 1.20, 0.50), root=1.2, p=0.55),
    "Cotton":    dict(kc=(0.35, 1.18, 0.60), root=1.2, p=0.65),
    "Sugarcane": dict(kc=(0.40, 1.25, 0.75), root=1.5, p=0.65),
    "Soybean":   dict(kc=(0.40, 1.15, 0.50), root=0.8, p=0.50),
    "Sunflower": dict(kc=(0.35, 1.10, 0.35), root=1.0, p=0.45),
    "Groundnut": dict(kc=(0.40, 1.15, 0.60), root=0.7, p=0.50),
    "Potato":    dict(kc=(0.50, 1.15, 0.75), root=0.5, p=0.35),
    "Tomato":    dict(kc=(0.60, 1.15, 0.80), root=0.9, p=0.40),
    "Onion":     dict(kc=(0.70, 1.05, 0.75), root=0.4, p=0.30),
}

STAGES = {
    "Initial (just sown)": dict(root=0.35),
    "Development (leafy growth)": dict(root=0.70),
    "Mid-season (flowering, fruiting)": dict(root=1.0),
    "Late (ripening)": dict(root=1.0),
}

# Water a soil can hold for plants, mm per metre of root depth.
SOIL_WATER = {"Sandy": 80, "Red (sandy loam)": 120, "Loamy": 160, "Clayey": 170, "Black (clay)": 190}

IRRIGATION_METHODS = {"Drip": 0.90, "Sprinkler": 0.75, "Surface / flood": 0.60}


def display_name(crop: str) -> str:
    return DISPLAY_NAMES.get(crop, crop)
