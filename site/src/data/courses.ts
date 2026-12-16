// The four courses, in the order they build on one another.

export type Motif = "board" | "tensor" | "network" | "heatmap";

export interface Course {
  slug: string;
  number: number;
  title: string;
  summary: string;
  motif: Motif;
  /** What the reader has at the end, shown on the course page. */
  outcome: string;
}

export const courses: Course[] = [
  {
    slug: "the-game",
    number: 1,
    title: "Build the game",
    summary: "Write Snake in Python with pygame: a grid, a snake, food, and a window to play in.",
    motif: "board",
    outcome: "a Snake you can play with the arrow keys, built so a program can play it too",
  },
  {
    slug: "pytorch-basics",
    number: 2,
    title: "PyTorch from zero",
    summary: "Tensors, gradients and a training loop: how a network learns, on problems small enough to check by hand.",
    motif: "tensor",
    outcome: "a tiny network that learns a curve, and the training loop every later course reuses",
  },
  {
    slug: "a-network-that-plays",
    number: 3,
    title: "A network that plays",
    summary: "Turn the game into 11 numbers and teach a network to choose moves with Deep Q-Learning.",
    motif: "network",
    outcome: "a network that learns Snake on its own and scores in the 20s and 30s",
  },
  {
    slug: "a-network-that-sees",
    number: 4,
    title: "A network that sees",
    summary: "Give the network the whole board as a picture and let convolutions find what matters.",
    motif: "heatmap",
    outcome: "a convolutional network that plays from the picture of the board",
  },
];

export function courseBySlug(slug: string): Course {
  const course = courses.find((c) => c.slug === slug);
  if (!course) throw new Error(`no course called ${slug}`);
  return course;
}
