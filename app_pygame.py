"""FailSafe live scenario builder (Pygame). Build any map, set start/destination, add obstacles live.
Left click: obstacle (before SPACE = known map, after SPACE = hidden live obstacle) | Right click: destination
T: start at cursor | C: clear | N: random map | R: restart same map | SPACE: run/pause | F: AI on/off
Failures: B block, W dynamic, D dead end, S slip, L loop, G block destination"""
import random
import numpy as np
import pygame
from core import *

C, P, HUD = 48, 340, 120


class Builder:
    def __init__(self, model):
        self.model, self.fs = model, True
        self.known = np.zeros((HEIGHT, WIDTH), bool); self.hid = self.known.copy()
        self.start, self.goal = START, GOAL
        self.restart()

    def restart(self):  # same map, robot back at start; hidden obstacles stay hidden
        self.sim = Sim(self.known | self.hid, self.fs, self.model, self.start, self.goal)
        self.sim.belief = self.known.copy()
        self.sim.hidden = {(int(x), int(y)) for y, x in zip(*np.nonzero(self.hid))}
        self.sim.plan = astar(self.sim.belief, self.start, self.goal) or []
        self.run = False

    def toggle(self, c):
        x, y = c; s = self.sim
        if c in (s.pos, self.start, self.goal, s.goal): return
        if s.step_n == 0:  # before start: part of the robot's known map
            self.known[y, x] = not self.known[y, x]; self.hid[y, x] = False; self.restart()
        elif not self.known[y, x]:  # live: hidden obstacle the robot must discover
            self.hid[y, x] = not self.hid[y, x]; s.truth[y, x] = self.hid[y, x]
            (s.hidden.add if self.hid[y, x] else s.hidden.discard)(c)

    def set_goal(self, c):
        x, y = c; s = self.sim
        if self.known[y, x] or self.hid[y, x] or c == s.pos: return
        self.goal = c
        if s.step_n == 0: return self.restart()
        s.goal, s.plan, s.hist = c, astar(s.belief, s.pos, c) or [], []
        s.best, s.last_prog = s.dist(), s.step_n
        if s.status in END: s.status = "running"
        s.note(f"New destination {c}")

    def set_start(self, c):
        if self.sim.step_n == 0 and c != self.goal and not (self.known | self.hid)[c[1], c[0]]:
            self.start = c; self.restart()

    def clear(self):
        self.known[:] = False; self.hid[:] = False; self.restart()

    def randomize(self):
        self.known = np.random.rand(HEIGHT, WIDTH) < 0.18; self.hid[:] = False
        self.known[self.start[1], self.start[0]] = self.known[self.goal[1], self.goal[0]] = False
        self.restart()


def main():
    pygame.init(); scr = pygame.display.set_mode((WIDTH * C + P, HEIGHT * C + HUD)); pygame.display.set_caption("FailSafe")
    f, fb, b, tick, clock = pygame.font.SysFont("arial", 15), pygame.font.SysFont("arial", 20, True), Builder(load_model()), 0, pygame.time.Clock()
    inj = {pygame.K_b: "block", pygame.K_w: "dynamic", pygame.K_d: "deadend", pygame.K_s: "slip", pygame.K_l: "loop", pygame.K_g: "goal"}
    while True:
        cell = lambda p: (p[0] // C, p[1] // C) if p[0] < WIDTH * C and p[1] < HEIGHT * C else None
        for e in pygame.event.get():
            if e.type == pygame.QUIT: return
            if e.type == pygame.MOUSEBUTTONDOWN and cell(e.pos):
                (b.toggle if e.button == 1 else b.set_goal if e.button == 3 else (lambda c: None))(cell(e.pos))
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    if b.sim.status in END: b.restart()
                    b.run = not b.run
                elif e.key == pygame.K_r: b.restart()
                elif e.key == pygame.K_c: b.clear()
                elif e.key == pygame.K_n: b.randomize()
                elif e.key == pygame.K_f: b.fs = b.sim.failsafe = not b.fs
                elif e.key == pygame.K_t and cell(pygame.mouse.get_pos()): b.set_start(cell(pygame.mouse.get_pos()))
                elif e.key in inj: b.sim.inject(inj[e.key])
        sim, tick = b.sim, tick + clock.tick(30)
        if b.run and tick > 250: sim.step(); tick = 0
        scr.fill((246, 247, 249)); ctr = lambda p: (int(p[0]) * C + C // 2, int(p[1]) * C + C // 2)
        for y in range(HEIGHT):
            for x in range(WIDTH):
                r = pygame.Rect(x * C, y * C, C, C); pygame.draw.rect(scr, (226, 230, 236), r, 1)
                if sim.truth[y, x]: pygame.draw.rect(scr, (220, 38, 38) if (x, y) in sim.hidden else (51, 65, 85), r.inflate(-4, -4))
        if sim.plan: pygame.draw.lines(scr, (37, 99, 235), False, [ctr(sim.pos)] + [ctr(p) for p in sim.plan], 3)
        pygame.draw.circle(scr, (148, 163, 184), ctr(b.start), C // 3, 2)
        pygame.draw.circle(scr, (22, 163, 74), ctr(sim.goal), C // 3)
        pygame.draw.circle(scr, (220, 38, 38) if sim.fault else (30, 41, 59), ctr(sim.pos), C // 3)
        pygame.draw.rect(scr, (255, 255, 255), (WIDTH * C, 0, P, HEIGHT * C + HUD))
        lines = [("FailSafe AI Monitor", fb), (f"Robot status: {sim.status}", f), (f"FailSafe AI: {'ON' if b.fs else 'OFF (baseline)'}", f),
                 (f"Prediction: {sim.pred[0]} ({sim.pred[1]:.0%})", f), (f"Recovery attempts: {sim.attempts}", f), ("", f), ("Decision log", fb)]
        lines += [(l[:44], f) for l in sim.log[-12:]]
        for i, (t, fnt) in enumerate(lines): scr.blit(fnt.render(t, True, (28, 36, 48)), (WIDTH * C + 10, 10 + i * 24))
        help_ = ["Left click: obstacle (before SPACE = known, after = hidden live)   Right click: destination",
                 "T: start at cursor   C: clear   N: random map   R: restart same map   SPACE: run / pause   F: AI on/off",
                 "Failures:  B block   W dynamic   D dead end   S slip   L loop   G block destination"]
        for i, t in enumerate(help_): scr.blit(f.render(t, True, (71, 85, 105)), (10, HEIGHT * C + 12 + i * 26))
        pygame.display.flip()


if __name__ == "__main__": main()
