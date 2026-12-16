// The rules of Snake for the landing page: the same rules as snake/game.py,
// with an autopilot that plays while nobody is at the keyboard.

export type Dir = "up" | "right" | "down" | "left";

export interface Point {
  x: number;
  y: number;
}

export interface Game {
  width: number;
  height: number;
  body: Point[]; // head first
  dir: Dir;
  food: Point;
  score: number;
  over: boolean;
}

const DIRS: Dir[] = ["up", "right", "down", "left"];
const DELTA: Record<Dir, Point> = {
  up: { x: 0, y: -1 },
  right: { x: 1, y: 0 },
  down: { x: 0, y: 1 },
  left: { x: -1, y: 0 },
};
const OPPOSITE: Record<Dir, Dir> = { up: "down", right: "left", down: "up", left: "right" };

/** A small deterministic random generator (mulberry32), for repeatable games. */
export function seeded(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function newGame(width: number, height: number, random: () => number): Game {
  const head = { x: Math.floor(width / 2), y: Math.floor(height / 2) };
  const body = [head, { x: head.x - 1, y: head.y }, { x: head.x - 2, y: head.y }];
  const game: Game = { width, height, body, dir: "right", food: head, score: 0, over: false };
  game.food = placeFood(game, random);
  return game;
}

/** Turn, unless the new direction would go straight back into the neck. */
export function turn(game: Game, dir: Dir): void {
  if (dir !== OPPOSITE[game.dir]) game.dir = dir;
}

/** Move one cell: eat and grow, or end the game at a wall or the body. */
export function step(game: Game, random: () => number): void {
  if (game.over) return;
  const head = next(game.body[0], game.dir);
  const eats = same(head, game.food);
  if (!inside(game, head) || hitsBody(game, head, eats)) {
    game.over = true;
    return;
  }
  game.body.unshift(head);
  if (eats) {
    game.score += 1;
    game.food = placeFood(game, random);
  } else {
    game.body.pop();
  }
}

/** The directions that do not end the game on the next step. */
export function safeMoves(game: Game): Dir[] {
  return DIRS.filter((dir) => {
    if (dir === OPPOSITE[game.dir]) return false;
    const head = next(game.body[0], dir);
    return inside(game, head) && !hitsBody(game, head, same(head, game.food));
  });
}

/**
 * Pick a move: safe first, then one that leaves enough room to keep going,
 * then the one closest to the food. Not clever, but it rarely traps itself.
 */
export function autopilot(game: Game): Dir {
  const moves = safeMoves(game);
  if (moves.length === 0) return game.dir;
  const scored = moves.map((dir) => {
    const head = next(game.body[0], dir);
    const eats = same(head, game.food);
    const body = [head, ...game.body.slice(0, eats ? undefined : -1)];
    const room = roomAround(game, head, body);
    const distance = Math.abs(head.x - game.food.x) + Math.abs(head.y - game.food.y);
    return { dir, roomy: room >= body.length, room, distance };
  });
  scored.sort(
    (a, b) => Number(b.roomy) - Number(a.roomy) || (a.roomy ? a.distance - b.distance : b.room - a.room),
  );
  return scored[0].dir;
}

function next(point: Point, dir: Dir): Point {
  return { x: point.x + DELTA[dir].x, y: point.y + DELTA[dir].y };
}

function same(a: Point, b: Point): boolean {
  return a.x === b.x && a.y === b.y;
}

function inside(game: Game, p: Point): boolean {
  return p.x >= 0 && p.y >= 0 && p.x < game.width && p.y < game.height;
}

/** The tail moves away on this step unless the snake eats, so it is free. */
function hitsBody(game: Game, head: Point, eats: boolean): boolean {
  const solid = eats ? game.body : game.body.slice(0, -1);
  return solid.some((part) => same(part, head));
}

/** How many free cells can be reached from start (flood fill). */
function roomAround(game: Game, start: Point, body: Point[]): number {
  const key = (p: Point) => p.y * game.width + p.x;
  const seen = new Set(body.slice(1).map(key));
  const queue = [start];
  seen.add(key(start));
  let count = 0;
  while (queue.length > 0) {
    const p = queue.pop()!;
    count += 1;
    for (const dir of DIRS) {
      const n = next(p, dir);
      if (inside(game, n) && !seen.has(key(n))) {
        seen.add(key(n));
        queue.push(n);
      }
    }
  }
  return count;
}

function placeFood(game: Game, random: () => number): Point {
  const free: Point[] = [];
  for (let y = 0; y < game.height; y++) {
    for (let x = 0; x < game.width; x++) {
      if (!game.body.some((part) => part.x === x && part.y === y)) free.push({ x, y });
    }
  }
  return free.length > 0 ? free[Math.floor(random() * free.length)] : game.body[0];
}
