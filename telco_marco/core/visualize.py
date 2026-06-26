"""TACG visualization with graceful backend fallbacks.

Renders the Topology-Aware Causal Graph (network elements + anchored symptoms),
highlighting:
  * symptom-bearing nodes (observed alarms/KPIs/logs)
  * the chosen root-cause node (verdict)
  * causal/dependency edges

Backends, tried in order:
  1. Graphviz `dot`  -> PNG/SVG (best layout)
  2. matplotlib      -> PNG
  3. pure-stdlib SVG -> SVG (always works, no deps)

Public API:
  render_tacg(bb, path=None, fmt="svg") -> str (file path or inline SVG string)
  tacg_to_dot(bb)  -> Graphviz DOT source (str)
  tacg_to_svg(bb)  -> standalone SVG (str)
"""
from __future__ import annotations

import os
import shutil
import subprocess
from typing import Dict, List, Optional, Tuple

from telco_marco.core.blackboard import Blackboard
from telco_marco.core.schemas import Domain

# domain -> fill colour
_DOMAIN_COLOR = {
    Domain.CORE: "#6a8cc7",
    Domain.TRANSPORT: "#c79a6a",
    Domain.RAN: "#6ac79a",
    Domain.SERVICE: "#b06ac7",
    Domain.UNKNOWN: "#999999",
}


def _chosen_root(bb: Blackboard) -> Optional[str]:
    if bb.verdict and bb.verdict.chosen_hypothesis_id and bb.verdict.accepted:
        h = bb.hypotheses.get(bb.verdict.chosen_hypothesis_id)
        return h.root_node if h else None
    return None


def _node_meta(bb: Blackboard) -> Dict[str, dict]:
    """Per-node rendering metadata."""
    topo = bb.tacg.topology
    sym = bb.tacg.symptom_nodes() if bb.tacg else set()
    root = _chosen_root(bb)
    meta = {}
    for nid, ne in topo.elements.items():
        labels = bb.tacg.symptoms.get(nid, []) if bb.tacg else []
        meta[nid] = {
            "name": ne.name,
            "type": ne.ne_type,
            "domain": ne.domain,
            "color": _DOMAIN_COLOR.get(ne.domain, "#999999"),
            "is_symptom": nid in sym,
            "is_root": nid == root,
            "n_symptoms": len(labels),
            "labels": labels,
        }
    return meta


def _edges(bb: Blackboard) -> List[Tuple[str, str]]:
    topo = bb.tacg.topology
    out = []
    for nid, ne in topo.elements.items():
        for p in ne.parents:
            out.append((p, nid))   # parent -> child (causal/dependency direction)
    return out


# --------------------------------------------------------------------------- #
# Graphviz DOT
# --------------------------------------------------------------------------- #
def tacg_to_dot(bb: Blackboard) -> str:
    meta = _node_meta(bb)
    lines = ["digraph TACG {", '  rankdir=LR;',
             '  bgcolor="#0f1419";',
             '  node [style="filled,rounded", shape=box, fontname="Helvetica", '
             'fontcolor="#101010", penwidth=1.5];',
             '  edge [color="#5a6473", arrowsize=0.7];']
    for nid, m in meta.items():
        border = "#f1c40f" if m["is_root"] else ("#e74c3c" if m["is_symptom"] else "#2a2f3a")
        pen = 4 if m["is_root"] else (2.5 if m["is_symptom"] else 1.0)
        badge = ""
        if m["is_root"]:
            badge = "🎯 "
        elif m["is_symptom"]:
            badge = "⚠ "
        sym = f"\\n({m['n_symptoms']} symptom"+("s" if m['n_symptoms'] != 1 else "")+")" if m["is_symptom"] else ""
        label = f"{badge}{nid}\\n{m['domain'].value}/{m['type']}{sym}"
        lines.append(f'  "{nid}" [label="{label}", fillcolor="{m["color"]}", '
                     f'color="{border}", penwidth={pen}];')
    for a, b in _edges(bb):
        lines.append(f'  "{a}" -> "{b}";')
    lines.append("}")
    return "\n".join(lines)


def _render_with_graphviz(dot: str, path: str, fmt: str) -> Optional[str]:
    exe = shutil.which("dot")
    if not exe:
        return None
    try:
        proc = subprocess.run([exe, f"-T{fmt}", "-o", path],
                              input=dot.encode(), capture_output=True, timeout=20)
        if proc.returncode == 0 and os.path.exists(path):
            return path
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------- #
# matplotlib
# --------------------------------------------------------------------------- #
def _render_with_matplotlib(bb: Blackboard, path: str) -> Optional[str]:
    try:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_telco")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import networkx as nx
    except Exception:
        return None
    try:
        meta = _node_meta(bb)
        G = nx.DiGraph()
        for nid in meta:
            G.add_node(nid)
        G.add_edges_from(_edges(bb))
        # layered layout by domain order
        order = {Domain.CORE: 0, Domain.TRANSPORT: 1, Domain.RAN: 2,
                 Domain.SERVICE: 3, Domain.UNKNOWN: 4}
        layers: Dict[int, List[str]] = {}
        for nid, m in meta.items():
            layers.setdefault(order[m["domain"]], []).append(nid)
        pos = {}
        for x, nids in sorted(layers.items()):
            for i, nid in enumerate(sorted(nids)):
                pos[nid] = (x, -i)
        fig, ax = plt.subplots(figsize=(11, 6))
        fig.patch.set_facecolor("#0f1419")
        ax.set_facecolor("#0f1419")
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#5a6473",
                               arrows=True, arrowsize=12, node_size=2200)
        for nid, m in meta.items():
            ec = "#f1c40f" if m["is_root"] else ("#e74c3c" if m["is_symptom"] else "#2a2f3a")
            lw = 3.5 if m["is_root"] else (2.0 if m["is_symptom"] else 0.8)
            nx.draw_networkx_nodes(G, pos, nodelist=[nid], node_color=m["color"],
                                   edgecolors=ec, linewidths=lw, node_size=2200,
                                   node_shape="s", ax=ax)
        labels = {nid: (("🎯" if m["is_root"] else ("⚠" if m["is_symptom"] else "")) + nid)
                  for nid, m in meta.items()}
        nx.draw_networkx_labels(G, pos, labels, font_size=7, font_color="#101010", ax=ax)
        ax.set_title("Topology-Aware Causal Graph (TACG)", color="#dcdcaa")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(path, dpi=130, facecolor=fig.get_facecolor())
        plt.close(fig)
        return path if os.path.exists(path) else None
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# pure-stdlib SVG (always available)
# --------------------------------------------------------------------------- #
def tacg_to_svg(bb: Blackboard) -> str:
    meta = _node_meta(bb)
    order = {Domain.CORE: 0, Domain.TRANSPORT: 1, Domain.RAN: 2,
             Domain.SERVICE: 3, Domain.UNKNOWN: 4}
    layers: Dict[int, List[str]] = {}
    for nid, m in meta.items():
        layers.setdefault(order[m["domain"]], []).append(nid)

    col_w, row_h, box_w, box_h = 230, 70, 150, 44
    max_rows = max((len(v) for v in layers.values()), default=1)
    width = (max(layers) + 1) * col_w + 60 if layers else 300
    height = max_rows * row_h + 80

    pos = {}
    for x, nids in layers.items():
        for i, nid in enumerate(sorted(nids)):
            cx = 40 + x * col_w + box_w / 2
            cy = 50 + i * row_h + box_h / 2
            pos[nid] = (cx, cy)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
             f'height="{height}" viewBox="0 0 {width} {height}">',
             f'<rect width="{width}" height="{height}" fill="#0f1419"/>',
             '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" '
             'refY="3" orient="auto"><path d="M0,0 L7,3 L0,6 Z" fill="#5a6473"/>'
             '</marker></defs>',
             f'<text x="12" y="22" fill="#dcdcaa" font-family="Helvetica" '
             f'font-size="15">Topology-Aware Causal Graph (TACG)</text>']
    # edges
    for a, b in _edges(bb):
        if a in pos and b in pos:
            (x1, y1), (x2, y2) = pos[a], pos[b]
            parts.append(f'<line x1="{x1+box_w/2}" y1="{y1}" x2="{x2-box_w/2}" '
                         f'y2="{y2}" stroke="#5a6473" stroke-width="1.5" '
                         f'marker-end="url(#arrow)"/>')
    # nodes
    for nid, m in meta.items():
        cx, cy = pos[nid]
        x, y = cx - box_w / 2, cy - box_h / 2
        border = "#f1c40f" if m["is_root"] else ("#e74c3c" if m["is_symptom"] else "#2a2f3a")
        bw = 4 if m["is_root"] else (2.5 if m["is_symptom"] else 1)
        badge = "🎯 " if m["is_root"] else ("⚠ " if m["is_symptom"] else "")
        parts.append(f'<rect x="{x}" y="{y}" rx="7" width="{box_w}" height="{box_h}" '
                     f'fill="{m["color"]}" stroke="{border}" stroke-width="{bw}"/>')
        parts.append(f'<text x="{cx}" y="{cy-3}" fill="#101010" font-family="Helvetica" '
                     f'font-size="11" font-weight="bold" text-anchor="middle">{badge}{nid}</text>')
        sub = f"{m['domain'].value}/{m['type']}"
        if m["is_symptom"]:
            sub += f" · {m['n_symptoms']} sym"
        parts.append(f'<text x="{cx}" y="{cy+12}" fill="#202020" font-family="Helvetica" '
                     f'font-size="9" text-anchor="middle">{sub}</text>')
    parts.append("</svg>")
    return "".join(parts)


# --------------------------------------------------------------------------- #
# Public entrypoint
# --------------------------------------------------------------------------- #
def render_tacg(bb: Blackboard, path: Optional[str] = None,
                fmt: str = "svg") -> str:
    """Render the TACG. Returns a file path (if `path` given) or inline SVG.

    If `path` ends in .png it tries Graphviz then matplotlib; .svg tries Graphviz
    then the stdlib SVG renderer. With no path, returns inline SVG markup.
    """
    if path is None:
        return tacg_to_svg(bb)

    fmt = (os.path.splitext(path)[1].lstrip(".") or fmt).lower()
    if fmt == "png":
        out = _render_with_graphviz(tacg_to_dot(bb), path, "png") \
            or _render_with_matplotlib(bb, path)
        if out:
            return out
        # fall back to svg next to requested path
        path = os.path.splitext(path)[0] + ".svg"
        fmt = "svg"

    if fmt == "svg":
        out = _render_with_graphviz(tacg_to_dot(bb), path, "svg")
        if out:
            return out
        with open(path, "w") as f:
            f.write(tacg_to_svg(bb))
        return path

    # unknown format -> svg string
    return tacg_to_svg(bb)
