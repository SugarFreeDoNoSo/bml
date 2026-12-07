"""Build a dependency-free GitHub Pages dashboard from OpenSpec task lists."""

import argparse
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/SugarFreeDoNoSo/bml"


def number(value, decimals):
    return f"{value:,.{decimals}f}".translate(str.maketrans(",.", ".,"))


def bar_chart(title, rows, unit, decimals):
    maximum = max(value for _, value in rows)
    bars = []
    for label, value in rows:
        width = 100 * value / maximum if maximum else 0
        bars.append(f'<div class="bar-label"><span>{escape(label)}</span>'
                    f'<strong>{number(value, decimals)} {escape(unit)}</strong></div>'
                    f'<div class="bar-track" aria-hidden="true"><i style="width:{width:.4f}%"></i></div>')
    return f'<figure class="card chart"><figcaption>{escape(title)}</figcaption>{"".join(bars)}</figure>'


def build_results(output, ref):
    directory = ROOT / "openspec/changes/pilot-distributed-bmlx"
    data = json.loads((directory / "container-projection-results.json").read_text())
    modes = [("Tanda de bloques", data["modes"]["batch"]), ("Asignación directa", data["modes"]["resident"])]
    charts = [
        bar_chart(title, [(name, mode[key] / 1e6) for name, mode in modes], "ms", 3)
        for title, key in (("Mediana de ida y vuelta", "median_wall_ns"),
                           ("Mediana dentro del worker", "median_worker_ns"))
    ]
    charts.append(bar_chart("Pico RSS del proceso", [
        (name, max(s["peak_rss_kib"] for s in mode["samples"])) for name, mode in modes], "KiB", 0))
    charts.append(bar_chart("Lectura media por petición", [
        (name, sum(s["weight_read_bytes"] + s["index_read_bytes"] for s in mode["samples"]) / len(mode["samples"]))
        for name, mode in modes], "B", 0))
    layer = json.loads((directory / "ec2-local-results.json").read_text())["median_s"]
    prices = json.loads((directory / "ec2-price-comparison.json").read_text())
    rates = [(name + " · " + prices[key]["instance"], prices[key]["usd_per_hour"])
             for name, key in (("CPU", "cpu"), ("GPU L4", "gpu"))]
    cpu = prices["cpu"]["usd_per_hour"]
    values = {
        "SOURCE": escape(f"{REPO}/blob/{ref}/{directory.relative_to(ROOT).as_posix()}"),
        "PROJECTION": "".join(charts),
        "ERROR": format(max(s["max_abs_error"] for _, mode in modes for s in mode["samples"]), ".6g").replace(".", ","),
        "LAYER": bar_chart("Mediana de la subcapa residente", [(label, layer[key]) for label, key
                           in (("A repetida", "A"), ("B repetida", "B"), ("A/B alternando", "AB"))], "s", 3),
        "COST": bar_chart("Tarifa por hora", rates, "USD/h", 4)
                + bar_chart(f"Tiempo por {number(cpu, 3)} USD", [(name, 60 * cpu / rate) for name, rate in rates], "min", 2),
        "RATIO": number(prices["gpu"]["usd_per_hour"] / cpu, 4),
        "EFFECTIVE_DATE": escape(prices["effective_date"]),
    }
    template = (ROOT / "dashboard/resultados.html").read_text()
    (output / "resultados.html").write_text(re.sub(r"{{(\w+)}}", lambda m: values[m[1]], template))


def build(output, ref="master"):
    cards = []
    totals = {"done": 0, "pending": 0, "deferred": 0}
    for path in sorted((ROOT / "openspec/changes").glob("*/tasks.md")):
        tasks = []
        counts = dict.fromkeys(totals, 0)
        section = ""
        for line in path.read_text().splitlines():
            if line.startswith("## "):
                section = line[3:]
            match = re.match(r"\s*- \[([ xX])\]\s+(.+)", line)
            if not match:
                continue
            checked, label = match.groups()
            state = "done" if checked.lower() == "x" else (
                "deferred" if "deferred" in label.lower() else "pending"
            )
            counts[state] += 1
            title = {"done": "Completada", "pending": "Pendiente", "deferred": "Diferida"}[state]
            tasks.append(f'<li data-state="{state}"><span class="badge {state}">{title}</span>'
                         f'<span>{escape(label)}<small>{escape(section)}</small></span></li>')
        total = sum(counts.values())
        for key in totals:
            totals[key] += counts[key]
        percent = round(100 * counts["done"] / total) if total else 0
        name = path.parent.name
        link = f"{REPO}/blob/{ref}/{path.relative_to(ROOT).as_posix()}"
        cards.append(f'''<article class="card" data-name="{escape(name)}">
<div class="card-heading"><h2>{escape(name.replace('-', ' '))}</h2><strong>{percent}%</strong></div>
<progress max="{total or 1}" value="{counts['done']}" aria-label="Avance de {escape(name)}"></progress>
<p class="muted">{counts['done']} de {total} completadas · {counts['pending']} pendientes · {counts['deferred']} diferidas</p>
<a href="{escape(link)}">Ver plan en GitHub ↗</a>
<details><summary>Consultar tareas ({total})</summary><ul>{''.join(tasks)}</ul><p class="empty" hidden>Sin tareas para este filtro.</p></details></article>''')
    template = (ROOT / "dashboard/index.html").read_text()
    substitutions = {"CARDS": "\n".join(cards), "DONE": str(totals["done"]),
                     "PENDING": str(totals["pending"]), "DEFERRED": str(totals["deferred"]),
                     "PLANS": str(len(cards)), "UPDATED": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                     "REF": escape(ref)}
    for key, value in substitutions.items():
        template = template.replace("{{" + key + "}}", value)
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.html").write_text(template)
    build_results(output, ref)
    for name in ("style.css", "charts.css", "app.js"):
        shutil.copyfile(ROOT / "dashboard" / name, output / name)
    (output / ".nojekyll").write_text("")
    print(f"Built {len(cards)} plans in {output}: {totals}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "target/dashboard")
    parser.add_argument("--ref", default="master")
    args = parser.parse_args()
    build(args.output, args.ref)
