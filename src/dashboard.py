"""Dashboard Display Agent for generating interactive HTML engineering reports (Ericsson MAS-inspired)."""

import html
from pathlib import Path
from typing import Any, Dict, List


class DashboardDisplayAgent:
    """Generates a standalone HTML report summarizing MAS diagnostics, KG paths, and MLflow metrics."""

    @staticmethod
    def render_html_report(
        records: List[Dict[str, Any]],
        output_path: Path,
    ) -> Path:
        """Build a clean, self-contained HTML dashboard for human-in-the-loop (HITL) review."""
        rows_html = []
        cards_html = []

        for rec in records:
            case_id = html.escape(str(rec["case_id"]))
            run_id = html.escape(str(rec["mlflow_run_id"]))
            metrics = rec["metrics"]
            latencies = rec["latencies"]
            pruned_paths = rec.get("pruned_paths", [])
            rca_text = html.escape(str(rec.get("rca_report", "")))
            plan_text = html.escape(str(rec.get("remediation_plan", "")))

            rows_html.append(
                f"""
                <tr>
                    <td><strong>{case_id}</strong></td>
                    <td><code>{run_id[:12]}...</code></td>
                    <td>{int(metrics.get('raw_paths_count', 0))} &rarr; {int(metrics.get('pruned_paths_count', 0))}</td>
                    <td>{metrics.get('pruning_reduction_ratio', 0.0):.2%}</td>
                    <td><span class="badge">{metrics.get('entity_grounding_score', 0.0):.4f}</span></td>
                    <td>{latencies.get('total_pipeline', 0.0):.3f} s</td>
                </tr>
                """
            )

            paths_list_items = "".join(
                f"<li><code>{html.escape(p)}</code></li>" for p in pruned_paths
            )
            cards_html.append(
                f"""
                <div class="case-card">
                    <div class="case-header">
                        <h3>{case_id}</h3>
                        <span class="run-tag">MLflow Run: {run_id}</span>
                    </div>
                    <div class="section-block">
                        <h4>Verified Knowledge Graph Reasoning Paths</h4>
                        <ul class="path-list">{paths_list_items}</ul>
                    </div>
                    <div class="grid-two">
                        <div class="section-block">
                            <h4>Root Cause Analysis (RCA Agent)</h4>
                            <pre class="report-box">{rca_text}</pre>
                        </div>
                        <div class="section-block">
                            <h4>Maintenance Action Plan (Solution Planner Agent)</h4>
                            <pre class="report-box">{plan_text}</pre>
                        </div>
                    </div>
                </div>
                """
            )

        html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MAS-KG Fault Diagnostic Reasoning Dashboard</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: #f4f6f9;
            color: #1f2937;
            margin: 0;
            padding: 24px;
            line-height: 1.55;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        .header {{
            background: #0f172a;
            color: #ffffff;
            padding: 24px 28px;
            border-radius: 8px;
            margin-bottom: 24px;
        }}
        .header h1 {{
            margin: 0 0 6px 0;
            font-size: 22px;
        }}
        .header p {{
            margin: 0;
            color: #cbd5e1;
            font-size: 14px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: #ffffff;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08);
            margin-bottom: 28px;
        }}
        th, td {{
            padding: 12px 16px;
            text-align: left;
            border-bottom: 1px solid #e5e7eb;
            font-size: 14px;
        }}
        th {{
            background-color: #f8fafc;
            font-weight: 600;
            color: #334155;
        }}
        .badge {{
            background-color: #dbeafe;
            color: #1e40af;
            padding: 3px 8px;
            border-radius: 4px;
            font-weight: 600;
        }}
        .case-card {{
            background: #ffffff;
            border-radius: 8px;
            padding: 20px 24px;
            margin-bottom: 24px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        }}
        .case-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid #e5e7eb;
            padding-bottom: 10px;
            margin-bottom: 14px;
        }}
        .case-header h3 {{
            margin: 0;
            color: #0f172a;
        }}
        .run-tag {{
            font-size: 12px;
            color: #475569;
            background: #f1f5f9;
            padding: 4px 10px;
            border-radius: 4px;
        }}
        .path-list {{
            margin: 6px 0 14px 0;
            padding-left: 20px;
        }}
        .path-list li {{
            margin-bottom: 4px;
            font-size: 13px;
        }}
        .grid-two {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
        }}
        @media (max-width: 900px) {{
            .grid-two {{
                grid-template-columns: 1fr;
            }}
        }}
        h4 {{
            margin: 0 0 8px 0;
            font-size: 14px;
            color: #334155;
        }}
        .report-box {{
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 6px;
            padding: 12px;
            white-space: pre-wrap;
            font-family: inherit;
            font-size: 13px;
            margin: 0;
            max-height: 360px;
            overflow-y: auto;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Multi-Agent Knowledge-Graph Fault Diagnostic Reasoning Dashboard</h1>
            <p>On-Premise Industrial Predictive Maintenance Pipeline (Qwen2.5-3B + Knowledge Graph + MLflow)</p>
        </div>

        <table>
            <thead>
                <tr>
                    <th>Diagnostic Scenario</th>
                    <th>MLflow Run ID</th>
                    <th>KG Paths (Raw &rarr; Pruned)</th>
                    <th>Pruning Ratio</th>
                    <th>Entity Grounding Score</th>
                    <th>Total Latency</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows_html)}
            </tbody>
        </table>

        {''.join(cards_html)}
    </div>
</body>
</html>
"""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html_doc, encoding="utf-8")
        return output_path
