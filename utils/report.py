"""Builds the downloadable farm plan."""

from html import escape


def farm_report(place, crop, area, date, fert, water, dates, alerts) -> str:
    """A self-contained HTML page that prints cleanly."""
    def table(head, rows):
        cells = "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
        return "<table><tr>" + "".join(f"<th>{escape(h)}</th>" for h in head) + f"</tr>{cells}</table>"

    items = [(p["product"], f"{p['kg_per_ha']:g}", f"{p['total_kg']:g}", f"{p['bags']:g} × {p['bag_kg']} kg") for p in fert["products"]]
    if water:
        plan = table(("Day", "Crop use (mm)", "Useful rain (mm)", "Irrigate (mm)"),
                     [(d, p["crop_use_mm"], p["useful_rain_mm"], p["irrigate_mm"] or "–") for d, p in zip(dates, water["days"])])
        plan += f"<p>Total to apply: {water['total_mm']:g} mm, or {water['total_litres'] / 1000:,.0f} m³ for the farm.</p>"
    else:
        plan = "<p>No forecast was available when this plan was made.</p>"
    notes = "".join(f"<li>{escape(a)}</li>" for a in alerts) or "<li>No weather alerts in this forecast.</li>"
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Farm plan: {escape(crop)}</title><style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#191919}}
table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccc;padding:.4rem .6rem;text-align:left}}th{{background:#eef5ee}}
small{{color:#555}}</style></head><body><h1>Farm plan: {escape(crop)}</h1>
<p>{escape(place)} · {area:g} ha · made on {escape(date)}</p>
<h2>Fertilizer</h2>{table(("Fertilizer", "Per hectare (kg)", "Total (kg)", "Bags"), items)}<p>{escape(fert['ph_note'])}</p>
<h2>Watering this week</h2>{plan}<h2>Weather alerts</h2><ul>{notes}</ul>
<p><small>General guidance from AgroIntel. Confirm doses with your Soil Health Card or agriculture office.</small></p></body></html>"""
