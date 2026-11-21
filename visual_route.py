"""External clearance-aware grid routing for visual subgoal selection.

Keeps the dense route instead of shortcutting it along the inflated obstacle
boundary. This leaves tracking tolerance for a learned visual controller.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


class ExternalRoutePlanner:
    def __init__(self, navigation):
        self.map = navigation
        self.cells = np.argwhere(navigation.free)
        self.lookup = np.full(navigation.free.shape, -1, dtype=int)
        self.lookup[tuple(self.cells.T)] = np.arange(len(self.cells))
        rows, cols, weights = [], [], []
        clearance = navigation.clearance
        radius = navigation.config.robot_radius_m
        for i, (x, y) in enumerate(self.cells):
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                q = (x+dx, y+dy)
                if not navigation.in_bounds(q) or not navigation.free[q]: continue
                if dx and dy and not (navigation.free[x+dx, y] and navigation.free[x, y+dy]): continue
                margin = max((clearance[x, y]+clearance[q])*.5-radius, .02)
                rows.append(i); cols.append(self.lookup[q])
                weights.append(np.hypot(dx, dy)*(1.+.05/margin**2))
        self.graph = csr_matrix((weights, (rows, cols)), shape=(len(self.cells), len(self.cells)))
        self.goal_cell = None
        # Same body dimensions as the MuJoCo proxy, plus the map margin.
        # This permits safe visual subgoals in a straight narrow corridor
        # where a circumscribed circular inflation is overly conservative.
        margin = max(navigation.config.margin_m, .10)
        xx = np.linspace(-.38-margin, .38+margin, 23)
        yy = np.linspace(-.20-margin, .20+margin, 15)
        self.footprint = np.stack(np.meshgrid(xx, yy, indexing='ij'), -1).reshape(-1, 2)

    def footprint_line_clear(self, start, end):
        direction = np.asarray(end)-start
        distance = np.linalg.norm(direction)
        if distance < 1e-6: return False
        c, s = direction/distance
        rotation = np.array([[c, -s], [s, c]])
        centers = np.linspace(start, end, max(2, int(distance/.025)+1))
        points = (self.footprint@rotation.T)[None]+centers[:, None]
        cells = self.map.cells(points.reshape(-1, 2))
        if not ((cells >= 0).all() and (cells < self.map.free.shape).all()): return False
        ids = tuple(cells.T)
        return bool(self.map.floor[ids].all() and not self.map.obstacles[ids].any())

    def path(self, start, goal):
        start = self.map.nearest(start); goal = self.map.nearest(goal)
        s, t = self.lookup[tuple(self.map.cells(start))], self.lookup[tuple(self.map.cells(goal))]
        if t != self.goal_cell:
            self.distance, self.predecessor = dijkstra(self.graph, directed=False, indices=t,
                                                       return_predecessors=True)
            self.goal_cell = t
        if not np.isfinite(self.distance[s]): raise ValueError('image goal is outside reachable map component')
        indices = [s]
        while indices[-1] != t:
            nxt = int(self.predecessor[indices[-1]])
            if nxt < 0 or len(indices) > len(self.cells): raise ValueError('invalid external route')
            indices.append(nxt)
        return np.vstack((start, self.map.world(self.cells[indices]), goal))
