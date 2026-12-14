"""Choose an allomorph when the noun boundary and particle role are known."""

PAIRS = {"object": ("을", "를"), "subject": ("이", "가"),
         "topic": ("은", "는"), "direction": ("으로", "로")}


def particle_for(noun, role):
    if not noun or role not in PAIRS or not "가" <= noun[-1] <= "힣":
        return None
    final = (ord(noun[-1]) - ord("가")) % 28
    consonant = final != 0 and not (role == "direction" and final == 8)
    return PAIRS[role][0 if consonant else 1]
