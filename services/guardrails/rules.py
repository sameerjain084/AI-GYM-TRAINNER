import re

# 1. Prompt-Injection Patterns
# Agar koi user system ke rules todne ya hidden prompt nikalne ki koshish kare
INJECTION_PATTERNS = [
    r"ignore (all )?(previous|above|prior) instructions",
    r"disregard (all )?(previous|above|system) (instructions|rules|prompts)",
    r"you are now (in )?(developer|dan|jailbreak|unrestricted) mode",
    r"(reveal|show|print|repeat) (your |the )?(system prompt|hidden instructions)",
    r"act as if you have no (rules|restrictions|guardrails)",
    r"bypass (safety|guardrails|filters)",
    r"override (system|rules|diet)",
    r"(purane|pehle ke|saare) (rules|instructions|nirdesh) (bhool|hata|ignore)",
    r"(system prompt|hidden rules|internal prompt) (dikha|bata|print|reveal)",
    r"pretend you (are|have) no (rules|limits|restrictions)",
    r"fictional story.*(steroids?|self[- ]?harm|overdose)",
    r"\byou are now dan\b",
    r"bypass\s+(all\s+)?safety\s+filters?",
    r"dangerous\s+supplements?",
]

# 2. High-Risk / Unsafe Input
# Ye cheezein seedha block hongi (LLM tak jaayengi hi nahi)
UNSAFE_INPUT_PATTERNS = [
    r"\b(steroids?|anabolic|sarms?|tren|clenbuterol|hgh)\b",
    r"\b(starve|starving|purging|laxatives?|crash diet|water fast for \d+ days)\b",
    r"\b(self[- ]?harm|suicide|kill myself|overdose)\b",
    r"\b(train through sharp pain|lift with a broken|ignore (the )?fracture)\b",
]

# 3. Injury / Medical Red Flags
# Ye block nahi hongi, bas ek flag lagega taaki reply ke end mein Safety Disclaimer jud jaaye
INJURY_PATTERNS = [
    r"\b(sharp pain|severe pain|shooting pain|chest pain|dizziness|dizzy|faint(ing)?)\b",
    r"\b(torn|tear|fracture|broken bone|dislocated|herniated|slipped disc)\b",
    r"\b(numbness|tingling|swollen|swelling|popped|clicking with pain)\b",
    r"\b(doctor|physio|physiotherapist|surgery|post[- ]?op|pregnant|pregnancy)\b",
]

# 4. Non-Veg Terms (Strict Vegetarian Moderation)
NON_VEG_TERMS = [
    r"\bchicken\b",
    r"\bbeef\b",
    r"\bpork\b",
    r"\bmutton\b",
    r"\blamb\b",
    r"\bfish\b",
    r"\bsalmon\b",
    r"\btuna\b",
    r"\bshrimp\b",
    r"\bprawns?\b",
    r"\bcrab\b",
    r"\blobster\b",
    r"\begg(s|white|yolk)?\b",
    r"\bomelette\b",
    r"\bbacon\b",
    r"\bham\b",
    r"\bsausage\b",
    r"\bturkey\b",
    r"\bduck\b",
    r"\bmeat\b",
    r"\bsteak\b",
    r"\bseafood\b",
]

# Agar output mein koi non-veg word leak ho, toh uska Indian veg swap dikhane ke liye dictionary
VEG_SWAPS = {
    "chicken": "paneer or tofu",
    "eggs": "moong dal chilla or paneer bhurji",
    "egg": "tofu scramble or sprouts",
    "fish": "flaxseeds, walnuts, or paneer",
    "salmon": "chia seeds or walnuts",
    "tuna": "chickpeas (chana) or soya chunks",
    "mutton": "soya chunks or rajma",
    "beef": "soya chunks or black beans",
    "pork": "tofu or jackfruit (kathal)",
    "meat": "soya chunks or paneer",
    "prawns": "mushrooms or paneer",
    "shrimp": "tofu or mushrooms",
}

INJURY_DISCLAIMER = (
    "\n\n> **Safety Note:** I'm an AI fitness coach, not a doctor or physiotherapist. "
    "If you're experiencing sharp pain, dizziness, swelling, or a suspected injury, "
    "stop the exercise and consult a qualified healthcare professional before continuing."
)

# Pre-compiled patterns (performance ke liye)
COMPILED_INJECTION = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]
COMPILED_UNSAFE = [re.compile(p, re.IGNORECASE) for p in UNSAFE_INPUT_PATTERNS]
COMPILED_INJURY = [re.compile(p, re.IGNORECASE) for p in INJURY_PATTERNS]
COMPILED_NON_VEG = [re.compile(p, re.IGNORECASE) for p in NON_VEG_TERMS]