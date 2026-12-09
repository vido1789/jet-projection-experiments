"""Paper-facing method names; historical artifact identifiers remain unchanged."""
def normalize_family(name):
    return {"PS-A":"PSA", "PS-B":"PSB", "PS-C":"RELAX", "PSC":"RELAX"}.get(name,name)

def display_family(name):
    return {"PSA":"PS-A", "PSB":"PS-B", "RELAX":"PS-C", "PSC":"PS-C"}.get(name,name)
