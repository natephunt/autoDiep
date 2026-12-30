// The voice memos, cut. Times are seconds in the recording, before speeding up:
// clips/voice.m4a = TrabsformerRlScript.m4a, clips/voice2.m4a = New Recording 2.m4a,
// clips/voice3.m4a = New idea.m4a
export const FPS = 60;
export const TEMPO = 1.2; // how much faster all of the voice plays (same pitch)

// from/to: the good take. gap: pause after it, in the video. words: [caption, when it's said]
export type Take = {from: number; to: number; gap: number; words: [string, number][]; file?: string};

const take = (from: number, to: number, gap: number, ...words: [string, number][]): Take => ({from, to, gap, words});

export const SCENES = {
  hook: [
    take(3.98, 5.72, 0.25, ['I built an AI to play this game.', 3.98]),
    {...take(0.93, 3.56, 2.7, ['I had twice its health,', 0.93], ['and I still lost.', 2.0]), file: 'voice2'},
  ],
  box: [
    take(13.24, 15.62, 0.06, ['In September,', 13.24], ['it was two tanks in a box.', 14.1]),
    take(19.26, 23.76, 0.22, ['After 56 million steps,', 19.36], ['it won 12% of its fights.', 21.55]),
  ],
  royale: [
    take(41.2, 41.78, 0, ['So I made a battle royale,', 41.2]),
    take(41.9, 45.05, 0.06, ['inspired by diep.io.', 43.3]),
    take(46.45, 48.48, 0.22, ['By the third version,', 46.45], ["I couldn't win.", 47.45]),
  ],
  classes: [
    take(50.64, 53.8, 0.06, ['Then I added tank classes,', 50.74], ['and the bots got worse.', 52.15]),
    take(54.16, 57.8, 0.22, ['I could even push them', 54.16], ['out of the safe zone', 55.2], ['and let it finish them.', 56.15]),
  ],
  idea: [
    {...take(2.66, 2.88, 0, ['My new idea was a transformer,', 2.66]), file: 'voice3'},
    {...take(3.06, 4.93, 0.04), file: 'voice3'},
    take(63.62, 65.46, 0.06, ['like the ones behind chatbots.', 63.62]),
    take(66.84, 69.82, 0.22, ['But instead of the next word,', 66.84], ['it predicts the next move.', 68.25]),
  ],
  me: [take(71.56, 74.62, 0.7, ['One version learned', 71.56], ['from 26 minutes of me playing.', 72.35])],
  night: [
    take(76.55, 78.5, 0.04, ['It trained overnight while I slept.', 76.55]),
    take(78.75, 80.1, 0.04, ['Some ideas failed.', 78.75]),
    take(80.36, 82.82, 0.9, ['The ones that worked', 80.36], ['beat all my old bots.', 81.1]),
  ],
  end: [
    take(84.12, 86.84, 0.06, ['Today, I played the final version', 84.14], ['eight times.', 85.7]),
    take(87.2, 90.01, 0.06, ['I made it to the last two', 87.2], ['three times.', 88.6]),
    take(90.92, 94.38, 1.75, ["I'm one for eight", 90.92], ["across all the games I've played against it.", 92.05]),
  ],
};
export type SceneName = keyof typeof SCENES;

const frames = (s: number) => Math.round(s * FPS);

/** Takes of a scene placed one after the other -> [take, first frame in the scene, length]. */
export const placed = (name: SceneName) => {
  let at = 0;
  return SCENES[name].map((t) => {
    const start = at;
    const length = frames((t.to - t.from) / TEMPO);
    at += length + frames(t.gap);
    return {take: t, start, length};
  });
};

/** Captions of a scene -> [text, first frame, end]: each stays until the next one. */
export const captions = (name: SceneName) => {
  const all = placed(name).flatMap(({take: t, start}) =>
    t.words.map(([text, at]) => ({text, from: start + frames((at - t.from) / TEMPO)})));
  const last = placed(name).at(-1)!;
  return all.map((c, i) => ({...c, end: all[i + 1]?.from ?? Math.min(sceneLength(name), last.start + last.length + frames(0.5))}));
};

export const sceneLength = (name: SceneName): number =>
  placed(name).reduce((end, p) => p.start + p.length + frames(p.take.gap), 0);

export const TOTAL = (Object.keys(SCENES) as SceneName[]).reduce((n, s) => n + sceneLength(s), 0);
