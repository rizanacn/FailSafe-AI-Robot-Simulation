"""FailSafe core: grid world, A*, virtual telemetry, failure prediction, recovery engine, simulation."""
import random
import numpy as np
import pandas as pd
import joblib
from heapq import heappush, heappop

LABELS = ["Normal", "Path blocked", "Stuck", "Looping", "Dead end"]
# 12 original features + 4 virtual-sensor (telemetry) features
FEATS = ["x", "y", "prev_x", "prev_y", "dist_goal", "dist_travelled", "repeat_pos",
         "blocked_moves", "progress", "route_changes", "obstacle_prox", "obstacle_ahead",
         "front_clear", "motor_current", "slip_ratio", "heading_err"]
SCENARIOS = ["none", "block", "dynamic", "deadend", "slip", "loop"]
WIN, MOVES, WIDTH, HEIGHT, END = 6, [(1, 0), (-1, 0), (0, 1), (0, -1)], 15, 9, ("done", "fail", "stop")
START, GOAL = (0, 4), (14, 4)
MAP = ["...............", "....#.....#....", "....#.....#....", "....#..#..#....",
       "......#........", "....#..#..#....", "....#.....#....", "....#.....#....", "..............."]
MODEL_PATH = "models/failsafe_rf.joblib"        # diagnosis model: what failure is happening NOW
RISK_PATH = "models/failsafe_risk.joblib"       # prediction model: will a failure happen in the next HORIZON steps
RANGE = 4        # forward range sensor reach (cells)
LEAD = 4         # steps of telemetry drift before a slip/loop fault becomes real
HORIZON = 3      # prediction horizon (steps)
RISK_T = 0.6     # risk threshold that triggers preventive action


def default_grid():
    return np.array([[c == "#" for c in r] for r in MAP], dtype=bool)  # grid[y, x]


def random_grid(rng):
    while True:
        g = np.random.RandomState(rng.randint(0, 10**6)).rand(HEIGHT, WIDTH) < rng.uniform(0.08, 0.2)
        g[START[1], START[0]] = g[GOAL[1], GOAL[0]] = False
        if astar(g, START, GOAL):
            return g


def astar(grid, s, g, pen=None):
    """A* pathfinding. Returns list of cells (excluding start) or None."""
    pen, q, best, par = pen or {}, [(0, 0, s)], {s: 0}, {}
    while q:
        _, c, cur = heappop(q)
        if cur == g:
            path = []
            while cur != s:
                path.append(cur); cur = par[cur]
            return path[::-1]
        if c > best.get(cur, 1e9):
            continue
        for dx, dy in MOVES:
            n = (cur[0] + dx, cur[1] + dy)
            if 0 <= n[0] < WIDTH and 0 <= n[1] < HEIGHT and not grid[n[1], n[0]]:
                nc = c + 1 + pen.get(n, 0)
                if nc < best.get(n, 1e9):
                    best[n], par[n] = nc, cur
                    heappush(q, (nc + abs(n[0] - g[0]) + abs(n[1] - g[1]), nc, n))
    return None


def _load(path):
    try:
        return joblib.load(path)
    except FileNotFoundError:
        return None


def load_model():
    return _load(MODEL_PATH)


def load_risk_model():
    return _load(RISK_PATH)


class Sim:
    """Virtual robot. `truth` is the real world; `belief` is the robot's own map.
    Virtual IoT sensors (telemetry): front range, motor current, wheel slip ratio, heading error, battery."""

    def __init__(self, grid=None, failsafe=True, model=None, start=START, goal=GOAL,
                 risk_model=None, seed=None, noise=1.0):
        self.truth = default_grid() if grid is None else grid.copy()
        self.belief, self.goal, self.pos, self.prev = self.truth.copy(), goal, start, None
        self.failsafe, self.model, self.risk_model = failsafe, model, risk_model
        self.fault, self.temp, self.hidden, self.pen = None, [], set(), {}
        self.plan = astar(self.belief, self.pos, self.goal) or []
        self.hist, self.step_n, self.travelled, self.attempts, self.collisions = [], 0, 0, 0, 0
        self.route_changes, self.status, self.log, self.label = [], "idle", [], 0
        self.pred, self.fault_step, self.detect_step, self.failed = ("Normal", 0.0), None, None, {}
        self.wait_until, self.best, self.last_prog = 0, self.dist(), 0
        # prediction / telemetry state
        self.rng, self.noise = random.Random(seed), noise
        self.pending, self.onset, self.injected = None, None, False   # slip/loop fault that is still building up
        self.risk, self.health, self.prevented, self.cool = 0.0, 100, 0, 0
        self.battery = 100.0
        self.tele = self._telemetry(); self.battery = 100.0

    # ---------- helpers ----------
    def dist(self):
        return abs(self.pos[0] - self.goal[0]) + abs(self.pos[1] - self.goal[1])

    def prox(self):  # number of blocked neighbouring cells (sensor)
        x, y = self.pos
        return sum(not (0 <= x + dx < WIDTH and 0 <= y + dy < HEIGHT) or bool(self.truth[y + dy, x + dx])
                   for dx, dy in MOVES)

    def _telemetry(self):
        """Virtual sensor readings. Faults leave a drift in the readings BEFORE they hit, which is what the risk model learns."""
        n, r = self.noise, self.rng
        slip, cur, head = 0.03, 1.0, 0.03
        if r.random() < 0.02 * n: slip += 0.25                      # random sensor glitch (false-alarm pressure)
        if self.pending:                                            # fault building up: readings drift
            p = min(1.0, max(0.0, (self.step_n - (self.onset - LEAD)) / LEAD))
            if self.pending == "slip": slip += 0.5 * p; cur += 0.4 * p
            else: head += 0.6 * p
        if self.fault == "slip": slip, cur = 0.9, 1.5
        elif self.fault == "loop": head = 0.9
        ahead = 0
        for c in self.plan[:RANGE]:                                 # forward range sensor reads the REAL world
            if self.truth[c[1], c[0]]: break
            ahead += 1
        else:
            ahead = RANGE
        self.battery = max(0.0, self.battery - (0.25 + (0.4 if self.fault else 0.0)))
        return {"front_clear": ahead, "motor_current": round(cur + r.gauss(0, .05 * n), 3),
                "slip_ratio": round(abs(slip + r.gauss(0, .02 * n)), 3),
                "heading_err": round(abs(head + r.gauss(0, .03 * n)), 3), "battery": round(self.battery, 1)}

    def features(self):
        h, ps = self.hist, [e[0] for e in self.hist]
        px, py = self.prev or self.pos
        rc = sum(self.step_n - s <= 20 for s in self.route_changes)
        ahead = int(bool(self.plan) and bool(self.truth[self.plan[0][1], self.plan[0][0]]))
        t = self.tele
        return [*self.pos, px, py, self.dist(), self.travelled, len(ps) - len(set(ps)),
                sum(not e[1] for e in h), h[0][2] - h[-1][2], rc, self.prox(), ahead,
                t["front_clear"], t["motor_current"], t["slip_ratio"], t["heading_err"]]

    def note(self, m):
        self.log.append(f"[{self.step_n}] {m}")

    def _end(self, status, msg):
        self.status = status; self.note(msg)

    def _risk(self, X):
        p, cl = self.risk_model.predict_proba(X)[0], list(self.risk_model.classes_)
        return float(p[cl.index(1)]) if 1 in cl else 0.0

    def _health(self):
        """0-100 health gauge: drops with predicted risk, recovery attempts and low battery."""
        h = 100 - 70 * self.risk - 6 * self.attempts - max(0.0, 20 - self.battery)
        return int(max(0, min(100, round(h))))

    # ---------- failure injection (hidden from the robot) ----------
    def inject(self, kind):
        p, ok = self.plan, False
        if kind in ("block", "dynamic") and len(p) > 1:
            c = p[3] if len(p) > 4 else p[1]   # a few cells ahead, so the range sensor can see it coming
            if c != self.goal:  # never put an obstacle on the destination itself
                self.truth[c[1], c[0]] = True
                if kind == "block" and astar(self.truth, self.pos, self.goal) is None:
                    self.truth[c[1], c[0]] = False  # would cut off every route: reject
                else:
                    self.hidden.add(c); ok = True
                    if kind == "dynamic": self.temp.append((c, self.step_n + 6))
        elif kind == "deadend" and p and self.prev:
            dx, dy = p[0][0] - self.pos[0], p[0][1] - self.pos[1]
            for c in (p[0], (self.pos[0] + dy, self.pos[1] + dx), (self.pos[0] - dy, self.pos[1] - dx)):
                if c != self.prev and 0 <= c[0] < WIDTH and 0 <= c[1] < HEIGHT and c != self.goal:
                    self.truth[c[1], c[0]] = True; self.hidden.add(c)
            ok = True
        elif kind == "goal":  # the destination cell itself becomes blocked
            self.truth[self.goal[1], self.goal[0]] = True; self.hidden.add(self.goal); ok = True
        elif kind in ("slip", "loop") and (kind == "slip" or self.prev):
            self.pending, self.onset, ok = kind, self.step_n + LEAD, True   # drift first, real fault LEAD steps later
        if ok:
            self.injected = True
            if not self.pending: self.fault_step = self.fault_step or self.step_n
            self.note(f"FAILURE INJECTED: {kind}")
        return ok

    # ---------- main loop ----------
    def step(self):
        if self.status in END: return
        self.status = "running"; self.step_n += 1
        if self.pending and self.step_n >= self.onset:      # building-up fault becomes real
            self.fault, self.pending, self.fault_step = self.pending, None, self.step_n
        for c, t in list(self.temp):
            if self.step_n >= t:
                self.truth[c[1], c[0]] = False; self.temp.remove((c, t)); self.hidden.discard(c)
        if self.step_n < self.wait_until:
            self.hist = []; return
        if self.step_n > 200: return self._end("fail", "Step limit reached")
        if not self.plan: return self._end("stop", "No route available: safe stop")
        nx, ok, lab = self.plan[0], True, 0
        if self.fault == "slip": ok, lab = False, 2
        elif self.fault == "loop" and self.prev: self.pos, self.prev, lab = self.prev, self.pos, 3
        elif self.truth[nx[1], nx[0]]:
            ok, lab = False, (4 if self.prox() >= 3 else 1); self.collisions += 1
        else:
            self.prev, self.pos = self.pos, nx; self.plan.pop(0); self.travelled += 1
        self.label = lab
        self.tele = self._telemetry()
        self.hist = (self.hist + [(self.pos, ok, self.dist())])[-WIN:]
        if self.pos == self.goal: return self._end("done", "Destination reached")
        if self.dist() < self.best: self.best, self.last_prog = self.dist(), self.step_n
        if self.failsafe and len(self.hist) == WIN and (self.model is not None or self.risk_model is not None):
            X, acted = pd.DataFrame([self.features()], columns=FEATS), False
            if self.model is not None:                       # 1) diagnose a failure that is happening now
                p = self.model.predict_proba(X)[0]
                c = int(self.model.classes_[p.argmax()]); self.pred = (LABELS[c], float(p.max()))
                if c != 0 and p.max() >= 0.5:
                    self.note(f"AI diagnosis: {LABELS[c]} ({p.max():.0%})"); self.recover(c); acted = True
            if self.risk_model is not None:                  # 2) predict a failure that is about to happen
                self.risk = self._risk(X)
                if (not acted and self.status not in END and self.risk >= RISK_T
                        and self.step_n >= self.cool and self.preempt()):
                    self.cool = self.step_n + 4
            self.health = self._health()
        elif self.failsafe:                                  # window refilling after an action: risk fades
            self.risk *= 0.7; self.health = self._health()
        if self.status not in END and self.step_n - self.last_prog > 35:
            self._end("stop" if self.failsafe else "fail", "No progress for 35 steps")

    # ---------- preventive action (before the failure hits) ----------
    def preempt(self):
        """Act on a predicted failure: re-scan ahead and re-plan around it, or recalibrate a drifting subsystem."""
        changed = False
        for c in self.plan[:RANGE]:                           # sensor sweep along the planned route
            if self.belief[c[1], c[0]] != self.truth[c[1], c[0]]:
                self.belief[c[1], c[0]] = self.truth[c[1], c[0]]; changed = True
        if changed:
            path = astar(self.belief, self.pos, self.goal, self.pen)
            if path and not self.truth[path[0][1], path[0][0]]:
                self.plan = path; self.route_changes.append(self.step_n); self.prevented += 1; self.hist = []
                self.note(f"AI prediction: collision likely within ~{HORIZON} steps ({self.risk:.0%}). Re-planned BEFORE impact")
                return True
        if self.pending:
            self.note(f"AI prediction: {self.pending} fault developing ({self.risk:.0%}). Preventive recalibration")
            self.pending = self.onset = None; self.prevented += 1; self.hist = []
            return True
        return False

    # ---------- recovery decision engine ----------
    def score(self, a):
        """Rule-constrained scoring: higher is better, None = infeasible."""
        f, n = self.failed.get(a, 0), len(self.plan)
        if a in ("replan", "backtrack", "penalise_replan"):
            path = astar(self.belief, self.pos, self.goal, self._penalty(a))
            return None if path is None else -len(path) - {"replan": 1, "backtrack": 0, "penalise_replan": 2}[a] - 4 * f
        if a == "wait": return -(n + 4) - 8 - 10 * f
        if a == "escape": return -(n + 2) - 3 * f
        if a == "retry": return -(n + 5) - 6 * f

    def _penalty(self, a):
        pen = dict(self.pen)
        if a == "penalise_replan":
            for pos, _, _ in self.hist: pen[pos] = pen.get(pos, 0) + 3
        return pen

    def recover(self, c):
        self.attempts += 1; self.detect_step = self.detect_step or self.step_n
        if self.attempts > 5: return self._end("stop", "Too many recovery attempts: safe stop")
        if self.truth[self.goal[1], self.goal[0]]: return self._goal_blocked()
        allowed = {1: ["replan", "wait"], 4: ["backtrack", "replan"], 2: ["escape", "retry"],
                   3: ["penalise_replan", "replan"]}[c]
        for x, y in [self.pos, *(n for n in self.plan[:1])] + [(self.pos[0] + dx, self.pos[1] + dy) for dx, dy in MOVES]:
            if 0 <= x < WIDTH and 0 <= y < HEIGHT: self.belief[y, x] = self.truth[y, x]  # sensor update
        ranked = sorted(((self.score(a), a) for a in allowed if self.score(a) is not None), reverse=True)
        for s, a in ranked:
            if self.execute(a):
                self.note(f"Recovery action: {a} (score {s})"); return
        self._end("stop", "No safe recovery available: safe stop")

    def _goal_blocked(self):
        """Destination itself is blocked: no route can exist. Get as close as possible, wait, then stop and report."""
        self.goal_waits = getattr(self, "goal_waits", 0) + 1
        if self.goal_waits <= 2:
            self.wait_until = self.step_n + 5; self.hist = []
            self.note(f"Destination is blocked: waiting in case it clears ({self.goal_waits}/2)")
        else:
            self._end("stop", "Destination blocked and unreachable. Safe stop, task cannot be completed (reported to operator)")

    def execute(self, a):
        if a in ("replan", "backtrack", "penalise_replan"):
            path = astar(self.belief, self.pos, self.goal, self._penalty(a))
            if not path or self.truth[path[0][1], path[0][0]]: return False  # SAFETY LAYER
            self.pen = self._penalty(a); self.plan = path; self.route_changes.append(self.step_n)
            if self.fault == "loop": self.fault = None
        elif a == "escape": self.fault = None
        elif a == "wait": self.wait_until = self.step_n + 3
        self.failed[a] = self.failed.get(a, 0) + 1; self.hist = []; return True


def run_episode(seed, scenario, failsafe, model=None, collect=None, risk_model=None):
    rng = random.Random(seed)
    sim, t0 = Sim(random_grid(rng), failsafe, model, risk_model=risk_model, seed=seed), rng.randint(6, 10)
    while sim.status not in END:
        if scenario != "none" and not sim.injected and sim.step_n >= t0: sim.inject(scenario)
        sim.step()
        if collect is not None and len(sim.hist) == WIN: collect.append([*sim.features(), sim.label, seed, sim.step_n])
    return sim
