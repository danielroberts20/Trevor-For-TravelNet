"""
Tool: create_figure

Executes a SELECT query against travel.db and returns results.
The LLM generates the SQL; this module enforces SELECT-only at the code layer.

Security: dual-layer enforcement
  Layer 1 — system prompt instructs LLM to only write SELECT statements.
  Layer 2 — db_client.query() rejects anything that isn't SELECT before execution.
"""

from retrieval.db_client import query


TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "create_figure",
        "description": (
            "Generates a data-driven chart from the TravelNet database. "
            "The tool executes a SELECT-only SQL query, then transforms the resulting data "
            "into a chart that is shown to the user under your reply.\n\n"

            "Use this tool when the user requests trends, comparisons, distributions, time series, "
            "or any form of data visualisation (e.g. spending over time, location heat, activity breakdown).\n\n"

            "Trevor is responsible for generating a valid SQLite SELECT query that returns "
            "aggregated and chart-ready data (e.g. grouped or time-bucketed results), at most 200 rows. "
            "The y column must be numeric. For a histogram, y_column holds the values to bin. "
            "Do not repeat the chart's data as a table in your reply unless asked.\n\n"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "chart_type": {
                    "type": "string",
                    "description": (
                        "Type of chart to generate. Must be one of: "
                        "'bar', 'line', 'scatter', 'pie', 'histogram'."
                    ),
                },
                "sql": {
                    "type": "string",
                    "description": (
                        "A valid SQLite SELECT statement that returns chart-ready data. "
                        "Must include aggregation where appropriate (e.g. GROUP BY for bar/pie, "
                        "time bucketing for line charts)."
                    ),
                },
                "x_column": {
                    "type": "string",
                    "description": "Column name used for x-axis (categorical or time).",
                },
                "y_column": {
                    "type": "string",
                    "description": "Column name used for y-axis (numeric metric).",
                },
                "series_column": {
                    "type": "string",
                    "description": (
                        "Optional column for grouping multiple series (used in multi-line or grouped bar charts)."
                    ),
                },
                "title": {
                    "type": "string",
                    "description": "Human-readable title for the chart.",
                }
            },
            "required": ["chart_type", "sql", "x_column", "y_column", "title"],
        },
    },
}

CHART_TYPES = ("bar", "line", "scatter", "pie", "histogram")
MAX_POINTS = 200


def _scalar(v):
    return v if v is None or isinstance(v, (int, float, str)) else str(v)


def run(chart_type: str,
        sql: str,
        x_column: str,
        y_column: str,
        title: str,
        series_column: str = None) -> dict:
    """Run the chart's SQL and return {"figure": spec, "summary": text}, or {"error": text}.

    spec = {type, title, x, y, series, points: [{x, y, series?}], truncated}. Rows with a missing or non-numeric
    y are left out and counted. db_client.query() enforces SELECT-only and raises ValueError otherwise.
    """
    if chart_type not in CHART_TYPES:
        return {"error": f"chart_type must be one of: {', '.join(CHART_TYPES)}"}
    try:
        data = query(sql, row_limit=MAX_POINTS)
    except ValueError as e:
        return {"error": str(e)}
    if data.get("error"):
        return {"error": data["error"]}
    cols = data.get("columns") or []
    wanted = [c for c in (x_column, y_column, series_column) if c]
    missing = [c for c in wanted if c not in cols]
    if missing:
        return {"error": f"Column(s) not in the query result: {', '.join(missing)}. The query returned: {', '.join(cols)}"}
    xi, yi = cols.index(x_column), cols.index(y_column)
    si = cols.index(series_column) if series_column else None
    points, skipped = [], 0
    for row in data["rows"]:
        y = row[yi]
        if isinstance(y, bool) or not isinstance(y, (int, float)):
            skipped += 1
            continue
        p = {"x": _scalar(row[xi]), "y": y}
        if si is not None:
            p["series"] = _scalar(row[si])
        points.append(p)
    if not points:
        return {"error": f"No numeric values in {y_column}; nothing to draw."}
    figure = {"type": chart_type, "title": str(title or "")[:120], "x": x_column, "y": y_column,
              "series": series_column or None, "points": points, "truncated": bool(data.get("truncated"))}
    note = f"Chart ready: {len(points)} points"
    if figure["truncated"]:
        note += f" (cut to the first {MAX_POINTS} rows: aggregate more if that matters)"
    if skipped:
        note += f"; {skipped} row(s) without a numeric {y_column} were left out"
    return {"figure": figure, "summary": note + ". It is shown to the user under your reply."}
