"""Colours and land-use families used throughout the app.

The project palette has four colours. Ten classes cannot get ten distinguishable colours from four, so classes are
grouped into four families that share a colour. Classes inside a family are told apart by name (labels, tooltips,
legend) and by highlighting, never by colour alone. Water has no palette colour, so it uses a neutral slate.
"""
GREEN, YELLOW, AMBER, RED = "#4F7D32", "#FFD16A", "#F5B52E", "#D9361E"
SLATE = "#2F3E4C"        # neutral, for water
INK, MUTED, GRID = "#1F2420", "#5B6259", "#E6E2D6"
SURFACE, SURFACE_2 = "#FFFFFF", "#F7F4EA"

FAMILIES = {
    "Vegetation": {"colour": GREEN, "classes": ["Forest", "Pasture", "HerbaceousVegetation"]},
    "Farmland": {"colour": AMBER, "classes": ["AnnualCrop", "PermanentCrop"]},
    "Built-up": {"colour": RED, "classes": ["Residential", "Industrial", "Highway"]},
    "Water": {"colour": SLATE, "classes": ["River", "SeaLake"]},
}
FAMILY_OF = {c: fam for fam, info in FAMILIES.items() for c in info["classes"]}
CLASS_COLOUR = {c: FAMILIES[FAMILY_OF[c]]["colour"] for c in FAMILY_OF}

# The three approaches compared in the app
METHODS = {
    "finetuned": {"label": "Fine-tuned (assignment recipe)", "short": "Fine-tuned", "colour": GREEN},
    "frozen": {"label": "Frozen ImageNet features", "short": "Frozen", "colour": AMBER},
    "scratch": {"label": "Trained from scratch", "short": "From scratch", "colour": RED},
}

CSS = f"""
<style>
.block-container {{ padding-top: 2.2rem; max-width: 1200px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
.hero {{ background: linear-gradient(120deg, {GREEN} 0%, #3B5F25 100%); color: #fff; border-radius: 14px;
        padding: 1.4rem 1.6rem 1.2rem; margin-bottom: 1rem; }}
.hero h1 {{ color: #fff; margin: 0 0 .3rem; font-size: 2.1rem; padding: 0; }}
.hero p {{ color: #F2F5EE; margin: 0; font-size: 1.05rem; max-width: 60rem; }}
.hero .tag {{ display: inline-block; background: {YELLOW}; color: {INK}; border-radius: 999px; padding: .1rem .6rem;
             font-size: .78rem; font-weight: 600; margin-bottom: .5rem; }}
.stat {{ background: {SURFACE_2}; border-radius: 12px; padding: .8rem 1rem; border-left: 5px solid var(--c); height: 100%; }}
.stat .v {{ font-size: 1.7rem; font-weight: 700; color: {INK}; line-height: 1.1; }}
.stat .l {{ font-size: .86rem; color: {MUTED}; }}
.verdict {{ border-radius: 12px; padding: .9rem 1.1rem; background: {SURFACE_2}; border-left: 6px solid var(--c); }}
.verdict .name {{ font-size: 1.5rem; font-weight: 700; color: {INK}; }}
.verdict .sub {{ color: {MUTED}; font-size: .9rem; }}
.chip {{ display: inline-block; border-radius: 999px; padding: .15rem .65rem; margin: 0 .3rem .3rem 0; font-size: .85rem;
        background: #fff; border: 1px solid {GRID}; color: {INK}; }}
.chip b {{ color: {INK}; }}
.swatch {{ display: inline-block; width: .8rem; height: .8rem; border-radius: 3px; margin-right: .35rem;
          vertical-align: -1px; }}
.small {{ font-size: .85rem; color: {MUTED}; }}
div[data-testid="stTabs"] button p {{ font-size: 1rem; font-weight: 600; }}
</style>
"""
