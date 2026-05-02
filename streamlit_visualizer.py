from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import random

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import streamlit as st


st.set_page_config(page_title="Data Structure Visualizer", layout="wide")


@dataclass
class LLNode:
    value: Any
    next: Optional["LLNode"] = None


class LinkedListModel:
    def __init__(self) -> None:
        self.head: Optional[LLNode] = None
        self.tail: Optional[LLNode] = None
        self.size = 0

    def to_list(self) -> list[Any]:
        values: list[Any] = []
        cur = self.head
        while cur is not None:
            values.append(cur.value)
            cur = cur.next
        return values

    def append(self, value: Any) -> None:
        node = LLNode(value)
        if self.head is None:
            self.head = self.tail = node
        else:
            assert self.tail is not None
            self.tail.next = node
            self.tail = node
        self.size += 1

    def prepend(self, value: Any) -> None:
        node = LLNode(value, next=self.head)
        self.head = node
        if self.tail is None:
            self.tail = node
        self.size += 1

    def delete_head(self) -> Optional[Any]:
        if self.head is None:
            return None
        removed = self.head.value
        self.head = self.head.next
        if self.head is None:
            self.tail = None
        self.size -= 1
        return removed

    def delete_all(self, target: Any) -> int:
        dummy = LLNode(None, self.head)
        prev = dummy
        removed = 0
        while prev.next is not None:
            if prev.next.value == target:
                victim = prev.next
                prev.next = victim.next
                removed += 1
                self.size -= 1
            else:
                prev = prev.next
        self.head = dummy.next
        self.tail = None
        cur = self.head
        while cur is not None:
            self.tail = cur
            cur = cur.next
        return removed

    def search(self, target: Any) -> int:
        idx = 0
        cur = self.head
        while cur is not None:
            if cur.value == target:
                return idx
            cur = cur.next
            idx += 1
        return -1


@dataclass(frozen=True)
class Point2D:
    x: float
    y: float
    group: str


@dataclass(frozen=True)
class Rect:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def contains(self, p: Point2D) -> bool:
        return self.x_min <= p.x < self.x_max and self.y_min <= p.y < self.y_max

    def intersects(self, other: "Rect") -> bool:
        return not (
            self.x_max <= other.x_min
            or self.x_min >= other.x_max
            or self.y_max <= other.y_min
            or self.y_min >= other.y_max
        )


@dataclass
class QuadtreeNode:
    boundary: Rect
    capacity: int
    points: list[Point2D] = field(default_factory=list)
    nw: Optional["QuadtreeNode"] = None
    ne: Optional["QuadtreeNode"] = None
    sw: Optional["QuadtreeNode"] = None
    se: Optional["QuadtreeNode"] = None

    def is_leaf(self) -> bool:
        return self.nw is None

    def subdivide(self) -> None:
        x_mid = (self.boundary.x_min + self.boundary.x_max) / 2
        y_mid = (self.boundary.y_min + self.boundary.y_max) / 2
        self.nw = QuadtreeNode(Rect(self.boundary.x_min, y_mid, x_mid, self.boundary.y_max), self.capacity)
        self.ne = QuadtreeNode(Rect(x_mid, y_mid, self.boundary.x_max, self.boundary.y_max), self.capacity)
        self.sw = QuadtreeNode(Rect(self.boundary.x_min, self.boundary.y_min, x_mid, y_mid), self.capacity)
        self.se = QuadtreeNode(Rect(x_mid, self.boundary.y_min, self.boundary.x_max, y_mid), self.capacity)
        old_points = self.points
        self.points = []
        for point in old_points:
            self._insert_into_child(point)

    def _insert_into_child(self, point: Point2D) -> bool:
        for child in [self.nw, self.ne, self.sw, self.se]:
            if child is not None and child.boundary.contains(point):
                return child.insert(point)
        return False

    def insert(self, point: Point2D) -> bool:
        if not self.boundary.contains(point):
            return False
        if self.is_leaf() and len(self.points) < self.capacity:
            self.points.append(point)
            return True
        if self.is_leaf():
            self.subdivide()
        return self._insert_into_child(point)

    def query(self, rect: Rect) -> list[Point2D]:
        if not self.boundary.intersects(rect):
            return []
        found = [p for p in self.points if rect.contains(p)]
        if self.is_leaf():
            return found
        for child in [self.nw, self.ne, self.sw, self.se]:
            if child is not None:
                found.extend(child.query(rect))
        return found

    def leaf_count(self) -> int:
        if self.is_leaf():
            return 1
        return sum(child.leaf_count() for child in [self.nw, self.ne, self.sw, self.se] if child is not None)


def draw_linked_list(values: list[Any], title: str, action: str = "", highlight_index: Optional[int] = None):
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.axis("off")
    ax.set_title(title, fontsize=16, weight="bold", pad=12)

    if not values:
        ax.text(0.5, 0.55, "Empty List", ha="center", va="center", fontsize=18, weight="bold")
        ax.text(0.5, 0.25, action or "Create a node to begin.", ha="center", va="center", fontsize=12, color="#444")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        return fig

    radius = 0.38
    gap = 1.35
    xs = [i * gap for i in range(len(values))]
    y = 0

    for i, value in enumerate(values):
        if highlight_index == i:
            face = "#fbbf24"
            text_color = "#111"
        elif i == len(values) - 1:
            face = "#59c36a"
            text_color = "white"
        else:
            face = "#f3f4f6"
            text_color = "#333"

        node = Circle((xs[i], y), radius=radius, facecolor=face, edgecolor="#3a3a3a", linewidth=3)
        ax.add_patch(node)
        ax.text(xs[i], y, str(value), ha="center", va="center", fontsize=15, weight="bold", color=text_color)

        if i < len(values) - 1:
            arrow = FancyArrowPatch(
                (xs[i] + radius, y),
                (xs[i + 1] - radius, y),
                arrowstyle="simple",
                mutation_scale=18,
                color="#333333",
            )
            ax.add_patch(arrow)

    if len(values) == 1:
        ax.text(xs[0], -0.78, "head/tail/0", color="red", fontsize=15, weight="bold", ha="center")
    else:
        ax.text(xs[0], -0.78, "head/0", color="red", fontsize=16, weight="bold", ha="center")
        ax.text(xs[-1], -0.78, f"tail/{len(values) - 1}", color="red", fontsize=16, weight="bold", ha="center")

    if action:
        ax.text((xs[0] + xs[-1]) / 2, 0.72, action, ha="center", va="center", fontsize=12, color="#14532d", weight="bold")

    ax.text(-0.4, 0.95, f"size = {len(values)}", fontsize=12, color="#374151")
    ax.set_xlim(-0.9, xs[-1] + 1.1)
    ax.set_ylim(-1.05, 1.05)
    return fig


GROUP_STYLES = {
    "A": {"label": "A: Gas Station", "color": "#e64b35"},
    "B": {"label": "B: Police", "color": "#1f4ed8"},
    "C": {"label": "C: Hospital", "color": "#ffeb3b"},
}


def draw_quadtree_node(ax, node: QuadtreeNode) -> None:
    rect = Rectangle(
        (node.boundary.x_min, node.boundary.y_min),
        node.boundary.x_max - node.boundary.x_min,
        node.boundary.y_max - node.boundary.y_min,
        fill=False,
        edgecolor="#2f2f2f",
        linewidth=1.0,
    )
    ax.add_patch(rect)

    if node.points:
        for group, style in GROUP_STYLES.items():
            points = [p for p in node.points if p.group == group]
            if points:
                ax.scatter(
                    [p.x for p in points],
                    [p.y for p in points],
                    s=28,
                    c=style["color"],
                    edgecolor="white",
                    linewidth=0.3,
                    zorder=3,
                )

    for child in [node.nw, node.ne, node.sw, node.se]:
        if child is not None:
            draw_quadtree_node(ax, child)


def draw_quadtree(tree: QuadtreeNode, query: Rect):
    fig, ax = plt.subplots(figsize=(8, 6))
    draw_quadtree_node(ax, tree)
    query_rect = Rectangle(
        (query.x_min, query.y_min),
        query.x_max - query.x_min,
        query.y_max - query.y_min,
        fill=False,
        edgecolor="#f59e0b",
        linewidth=2.2,
        linestyle="--",
        zorder=4,
    )
    ax.add_patch(query_rect)
    matches = tree.query(query)
    if matches:
        ax.scatter(
            [p.x for p in matches],
            [p.y for p in matches],
            s=82,
            facecolor="none",
            edgecolor="#f59e0b",
            linewidth=1.8,
            zorder=5,
        )

    ax.set_title("Quadtree with Highlighted Range Query", fontsize=15, weight="bold")
    ax.set_xlim(tree.boundary.x_min, tree.boundary.x_max)
    ax.set_ylim(tree.boundary.y_min, tree.boundary.y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    handles = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=style["color"], markersize=8, label=style["label"])
        for style in GROUP_STYLES.values()
    ]
    ax.legend(handles=handles, loc="upper left", frameon=True, fontsize=9)
    return fig, matches


def build_random_quadtree(seed: int, count_a: int, count_b: int, count_c: int, capacity: int) -> QuadtreeNode:
    rng = random.Random(seed)
    root = QuadtreeNode(Rect(0, 0, 10, 10), capacity=capacity)
    for group, count in [("A", count_a), ("B", count_b), ("C", count_c)]:
        for _ in range(count):
            root.insert(Point2D(rng.uniform(0.05, 9.95), rng.uniform(0.05, 9.95), group))
    return root


def push_ll_snapshot(message: str, highlight_index: Optional[int] = None) -> None:
    model: LinkedListModel = st.session_state.ll_model
    st.session_state.ll_history.append(
        {
            "values": model.to_list(),
            "message": message,
            "highlight_index": highlight_index,
        }
    )


if "ll_model" not in st.session_state:
    st.session_state.ll_model = LinkedListModel()
    st.session_state.ll_history = []
    push_ll_snapshot("Start with an empty linked list.")


st.title("Streamlit Data Structure Visualizer")
st.caption(
    "Inspired by VisuAlgo's linked-list walkthrough and D3's quadtree API style: step-by-step list state, plus incremental spatial partitioning."
)

tab_ll, tab_qt = st.tabs(["Linked List Explorer", "Quadtree Explorer"])


with tab_ll:
    st.subheader("Linked List Explorer")
    st.write("Use the controls to append, prepend, delete, and search while watching the list update like a teaching animation.")

    col_controls, col_vis = st.columns([1, 2], gap="large")

    with col_controls:
        value_input = st.text_input("Node value", value="32")
        delete_target = st.text_input("Delete all matching value", value="B")
        search_target = st.text_input("Search for value", value="32")

        if st.button("Append Node", use_container_width=True):
            st.session_state.ll_model.append(value_input)
            push_ll_snapshot(f"Appended {value_input} at the tail.")

        if st.button("Prepend Node", use_container_width=True):
            st.session_state.ll_model.prepend(value_input)
            push_ll_snapshot(f"Prepended {value_input} at the head.")

        if st.button("Delete Head", use_container_width=True):
            removed = st.session_state.ll_model.delete_head()
            push_ll_snapshot("Deleted the head node." if removed is not None else "Delete skipped because the list is empty.")

        if st.button("Delete All Matches", use_container_width=True):
            removed = st.session_state.ll_model.delete_all(delete_target)
            push_ll_snapshot(f"Removed {removed} node(s) with value {delete_target}.")

        if st.button("Search Value", use_container_width=True):
            idx = st.session_state.ll_model.search(search_target)
            if idx >= 0:
                push_ll_snapshot(f"Found {search_target} at index {idx}.", highlight_index=idx)
            else:
                push_ll_snapshot(f"Value {search_target} was not found.")

        if st.button("Load Demo Sequence", use_container_width=True):
            st.session_state.ll_model = LinkedListModel()
            st.session_state.ll_history = []
            push_ll_snapshot("Start with an empty linked list.")
            for value in [32, -84, 44, 4, 85]:
                st.session_state.ll_model.append(value)
                push_ll_snapshot(f"Appended {value} at the tail.")

        if st.button("Reset List", use_container_width=True):
            st.session_state.ll_model = LinkedListModel()
            st.session_state.ll_history = []
            push_ll_snapshot("Reset to an empty linked list.")

    with col_vis:
        history = st.session_state.ll_history
        if len(history) == 1:
            step = 0
            st.caption("History step: 0")
        else:
            step = st.slider("History step", min_value=0, max_value=len(history) - 1, value=len(history) - 1)
        snap = history[step]
        fig = draw_linked_list(
            snap["values"],
            title=f"Step {step}: Linked List State",
            action=snap["message"],
            highlight_index=snap.get("highlight_index"),
        )
        st.pyplot(fig, clear_figure=True)
        st.info(snap["message"])
        st.code(str(snap["values"]), language="python")


with tab_qt:
    st.subheader("Quadtree Explorer")
    st.write("Generate many A/B/C facilities, then use the orange query window to see how a quadtree prunes the 2D search space.")

    col_controls, col_vis = st.columns([1, 2], gap="large")

    with col_controls:
        seed = st.number_input("Random seed", min_value=0, value=5500, step=1)
        capacity = st.slider("Node capacity before subdivision", min_value=1, max_value=8, value=3)
        count_a = st.slider("Count of A points", min_value=5, max_value=120, value=60)
        count_b = st.slider("Count of B points", min_value=5, max_value=120, value=60)
        count_c = st.slider("Count of C points", min_value=5, max_value=120, value=60)

        st.markdown("**Query rectangle**")
        qx0 = st.slider("x_min", 0.0, 9.0, 4.0, 0.1)
        qy0 = st.slider("y_min", 0.0, 9.0, 4.0, 0.1)
        qx1 = st.slider("x_max", qx0 + 0.1, 10.0, 9.0, 0.1)
        qy1 = st.slider("y_max", qy0 + 0.1, 10.0, 9.0, 0.1)

    with col_vis:
        tree = build_random_quadtree(seed, count_a, count_b, count_c, capacity)
        query = Rect(qx0, qy0, qx1, qy1)
        fig, matches = draw_quadtree(tree, query)
        st.pyplot(fig, clear_figure=True)

        counts = {"A": 0, "B": 0, "C": 0}
        for point in matches:
            counts[point.group] += 1

        st.markdown(
            f"""
**Detailed explanation**

This scene contains **{count_a + count_b + count_c} total points** inside a fixed 10x10 spatial extent.
Each point is categorized as **A (Gas Station)**, **B (Police)**, or **C (Hospital)**.
The quadtree stores up to **{capacity} point(s)** per leaf before subdividing into four children.

The orange dashed rectangle marks the current range query: `Rect({qx0:.1f}, {qy0:.1f}, {qx1:.1f}, {qy1:.1f})`.
Instead of scanning every point uniformly, the quadtree first checks which rectangles intersect the query window.
Subtrees outside that window are skipped, while only intersecting regions are explored.

For this query, the tree returned **{len(matches)} matching points**:
- **{counts['A']} A-points**
- **{counts['B']} B-points**
- **{counts['C']} C-points**

The current tree has **{tree.leaf_count()} leaf region(s)**, which gives a direct visual sense of how the 2D plane has been partitioned.
"""
        )
        st.code(str([(round(p.x, 2), round(p.y, 2), p.group) for p in matches[:25]]), language="python")
