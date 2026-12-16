import { describe, expect, it } from "vitest";
import { autopilot, newGame, safeMoves, seeded, step, turn, type Game } from "./snake";

function gameWith(body: Game["body"], dir: Game["dir"], food = { x: 0, y: 0 }): Game {
  return { width: 10, height: 8, body, dir, food, score: 0, over: false };
}

describe("newGame", () => {
  it("starts with three segments in the middle, heading right", () => {
    const game = newGame(20, 14, seeded(1));
    expect(game.body).toEqual([
      { x: 10, y: 7 },
      { x: 9, y: 7 },
      { x: 8, y: 7 },
    ]);
    expect(game.dir).toBe("right");
    expect(game.body).not.toContainEqual(game.food);
  });
});

describe("step", () => {
  it("moves the head one cell and keeps the length", () => {
    const game = gameWith([{ x: 3, y: 3 }, { x: 2, y: 3 }, { x: 1, y: 3 }], "right");
    step(game, seeded(1));
    expect(game.body).toEqual([{ x: 4, y: 3 }, { x: 3, y: 3 }, { x: 2, y: 3 }]);
  });

  it("grows, scores and moves the food when the head reaches it", () => {
    const game = gameWith([{ x: 3, y: 3 }, { x: 2, y: 3 }, { x: 1, y: 3 }], "right", { x: 4, y: 3 });
    step(game, seeded(1));
    expect(game.body).toHaveLength(4);
    expect(game.score).toBe(1);
    expect(game.body).not.toContainEqual(game.food);
  });

  it("ends the game at a wall", () => {
    const game = gameWith([{ x: 9, y: 3 }, { x: 8, y: 3 }, { x: 7, y: 3 }], "right");
    step(game, seeded(1));
    expect(game.over).toBe(true);
  });

  it("ends the game when the head hits the body", () => {
    const body = [{ x: 3, y: 3 }, { x: 3, y: 4 }, { x: 2, y: 4 }, { x: 2, y: 3 }, { x: 2, y: 2 }];
    const game = gameWith(body, "left");
    step(game, seeded(1));
    expect(game.over).toBe(true);
  });

  it("lets the head move into the cell the tail is leaving", () => {
    const body = [{ x: 3, y: 3 }, { x: 3, y: 4 }, { x: 2, y: 4 }, { x: 2, y: 3 }];
    const game = gameWith(body, "left");
    step(game, seeded(1));
    expect(game.over).toBe(false);
  });

  it("does nothing once the game is over", () => {
    const game = gameWith([{ x: 3, y: 3 }, { x: 2, y: 3 }, { x: 1, y: 3 }], "right");
    game.over = true;
    step(game, seeded(1));
    expect(game.body[0]).toEqual({ x: 3, y: 3 });
  });
});

describe("turn", () => {
  it("changes direction", () => {
    const game = gameWith([{ x: 3, y: 3 }, { x: 2, y: 3 }, { x: 1, y: 3 }], "right");
    turn(game, "up");
    expect(game.dir).toBe("up");
  });

  it("ignores a turn back into the neck", () => {
    const game = gameWith([{ x: 3, y: 3 }, { x: 2, y: 3 }, { x: 1, y: 3 }], "right");
    turn(game, "left");
    expect(game.dir).toBe("right");
  });
});

describe("autopilot", () => {
  it("never picks a deadly move when a safe one exists", () => {
    // Head in the top-right corner going up: only left is safe.
    const game = gameWith([{ x: 9, y: 0 }, { x: 9, y: 1 }, { x: 9, y: 2 }], "up", { x: 9, y: 7 });
    expect(safeMoves(game)).toEqual(["left"]);
    expect(autopilot(game)).toBe("left");
  });

  it("heads for the food when the way is clear", () => {
    const game = gameWith([{ x: 3, y: 3 }, { x: 2, y: 3 }, { x: 1, y: 3 }], "right", { x: 3, y: 0 });
    expect(autopilot(game)).toBe("up");
  });

  it("plays a long, decent game on its own", () => {
    const random = seeded(1);
    const game = newGame(20, 14, random);
    let steps = 0;
    while (!game.over && steps < 600) {
      turn(game, autopilot(game));
      step(game, random);
      steps += 1;
    }
    expect(game.score).toBeGreaterThanOrEqual(10);
  });
});

describe("seeded", () => {
  it("repeats the same numbers for the same seed", () => {
    const a = seeded(7);
    const b = seeded(7);
    expect([a(), a(), a()]).toEqual([b(), b(), b()]);
  });
});
