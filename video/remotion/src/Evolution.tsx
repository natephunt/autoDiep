import {CSSProperties, ReactNode} from 'react';
import {
  AbsoluteFill, Audio, Easing, Freeze, OffthreadVideo, Sequence, Series, interpolate, spring, staticFile, useCurrentFrame,
} from 'remotion';
import hp from './hp.json';
import {FPS, SCENES, SceneName, TEMPO, captions, placed, sceneLength} from './script';

// Colours from game/settings.py
const BG = 'rgb(26,26,26)';
const BLUE = 'rgb(0,178,225)';
const RED = 'rgb(245,66,84)';
const YELLOW = 'rgb(255,200,50)';
const GREEN = 'rgb(90,220,110)';
const FONT = "'Avenir Next', 'Helvetica Neue', sans-serif";
const clamp = {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'} as const;

const useIn = (at = 0) => spring({frame: useCurrentFrame() - at, fps: FPS, config: {damping: 200}, durationInFrames: 18});

// ---------- building blocks ----------

const LENGTHS: Record<string, number> = { // seconds, so that no scene can run past its clip
  me_final_loss: 7.75, s1_circling: 20, s1_vs_scripted: 15, s3_run1: 12, s3_run2: 12, s3_run3: 12, s3_run3_map: 8.85,
  s4_flank_guards: 13, me_zone_push: 14, s6_follow: 13, me_playing: 14, s8_aggro_hunt: 13, s7_new_vs_old_map: 10.25,
  me_final_run: 13,
};

/** Clip `name` for `length` frames. from: seconds into the clip. */
const Clip = ({name, length, from = 0, speed = 1, dim = 0, zoom = 1}: {
  name: string; length: number; from?: number; speed?: number; dim?: number; zoom?: number;
}) => {
  if (from + (length / FPS) * speed > LENGTHS[name] + 0.01) {
    throw new Error(`${name} is too short: needs ${(from + (length / FPS) * speed).toFixed(2)} s`);
  }
  return (
    <AbsoluteFill style={{backgroundColor: BG}}>
      <OffthreadVideo muted src={staticFile(`${name}.mp4`)} trimBefore={Math.round(from * FPS)} playbackRate={speed}
        style={{width: '100%', height: '100%', objectFit: 'cover', transform: `scale(${zoom})`}} />
      <AbsoluteFill style={{backgroundColor: BG, opacity: dim}} />
    </AbsoluteFill>
  );
};

const Tag = ({title, note, color = 'white'}: {title: string; note?: ReactNode; color?: string}) => {
  const s = useIn();
  return (
    <div style={{position: 'absolute', top: 64, left: 64, right: 64, opacity: s, transform: `translateY(${(1 - s) * -24}px)`}}>
      <span style={{...box, color, fontSize: 52, fontWeight: 800}}>{title}</span>
      {note ? <div style={{marginTop: 14}}><span style={{...box, fontSize: 36, fontWeight: 600}}>{note}</span></div> : null}
    </div>
  );
};
const box: CSSProperties = {
  display: 'inline-block', backgroundColor: 'rgba(12,12,12,0.82)', borderRadius: 16, padding: '10px 24px', color: 'white',
};

const Dot = ({color, children}: {color: string; children: ReactNode}) => (
  <span style={{whiteSpace: 'nowrap'}}>
    <span style={{display: 'inline-block', width: 26, height: 26, borderRadius: 13, backgroundColor: color, marginRight: 12, verticalAlign: '-2px'}} />
    {children}
  </span>
);
const Key = ({blue, red}: {blue: string; red: string}) => (
  <span style={{display: 'inline-flex', gap: 36}}><Dot color={BLUE}>{blue}</Dot><Dot color={RED}>{red}</Dot></span>
);

/** The voice and its captions. */
const Voice = ({scene}: {scene: SceneName}) => (
  <>
    {placed(scene).map(({take, start, length}) => (
      <Sequence key={take.from} from={start} durationInFrames={length} layout="none">
        <Audio src={staticFile(`${take.file ?? 'voice'}.m4a`)} playbackRate={TEMPO} trimBefore={Math.round(take.from * FPS)}
          volume={(f) => interpolate(f, [0, 3, length - 4, length - 1], [0, 1, 1, 0], clamp)} />
      </Sequence>
    ))}
    {captions(scene).map(({text, from, end}) => (
      <Sequence key={from} from={from} durationInFrames={end - from}><Caption text={text} /></Sequence>
    ))}
  </>
);

const Caption = ({text}: {text: string}) => {
  const f = useCurrentFrame();
  const s = interpolate(f, [0, 7], [0, 1], {...clamp, easing: Easing.out(Easing.cubic)});
  return (
    <AbsoluteFill style={{justifyContent: 'flex-end', alignItems: 'center', paddingBottom: 96}}>
      <div style={{...box, padding: '16px 34px', borderRadius: 22, maxWidth: 940, textAlign: 'center', textWrap: 'balance',
        fontSize: 64, lineHeight: 1.12, fontWeight: 800, opacity: 0.3 + 0.7 * s, transform: `scale(${0.94 + 0.06 * s})`}}>
        {text}
      </div>
    </AbsoluteFill>
  );
};

/** First frame of the nth take. */
const at = (scene: SceneName, n: number) => placed(scene)[n].start;

// ---------- scenes ----------

/** My health and the bot's in the lost final, from the replay (one sample per 0.1 s of play, then the last frame). */
const Health = ({from, speed}: {from: number; speed: number}) => {
  const i = Math.min(hp.length - 1, Math.floor((from + (useCurrentFrame() / FPS) * speed) * 10));
  const bar = (name: string, value: number, color: string) => (
    <div style={{flex: 1}}>
      <div style={{display: 'flex', justifyContent: 'space-between', fontSize: 40, fontWeight: 800, marginBottom: 8}}>
        <span style={{color}}>{name}</span><span style={{fontVariantNumeric: 'tabular-nums'}}>{Math.round(value * 100)}%</span>
      </div>
      <div style={{height: 26, borderRadius: 13, backgroundColor: 'rgba(255,255,255,0.16)', overflow: 'hidden'}}>
        <div style={{width: `${value * 100}%`, height: '100%', borderRadius: 13, backgroundColor: color}} />
      </div>
    </div>
  );
  return (
    <div style={{...box, position: 'absolute', top: 56, left: 48, right: 48, display: 'flex', gap: 44, padding: '20px 32px 28px'}}>
      {bar('Me', hp[i][0], BLUE)}{bar('My AI', hp[i][1], RED)}
    </div>
  );
};

/** Lost over the last moment, frozen: a wide dark band and big red letters. */
const YouDied = () => {
  const f = useCurrentFrame();
  const band = interpolate(f, [0, 10], [0, 1], clamp);
  const grow = interpolate(f, [4, 110], [1, 1.14], {...clamp, easing: Easing.out(Easing.quad)});
  return (
    <AbsoluteFill style={{justifyContent: 'center'}}>
      <AbsoluteFill style={{backgroundColor: 'black', opacity: 0.5 * band}} />
      <div style={{height: 380, display: 'flex', alignItems: 'center', justifyContent: 'center', opacity: band,
        background: 'linear-gradient(transparent, rgba(0,0,0,0.92) 24%, rgba(0,0,0,0.92) 76%, transparent)'}}>
        <div style={{fontFamily: "'Times New Roman', serif", fontSize: 166, letterSpacing: 8, whiteSpace: 'nowrap', color: 'rgb(190,24,24)',
          textShadow: '0 0 40px rgba(190,24,24,0.55)', opacity: interpolate(f, [4, 18], [0, 1], clamp), transform: `scale(${grow})`}}>
          YOU DIED
        </div>
      </div>
    </AbsoluteFill>
  );
};

const DUEL = {from: 2.3, end: 7.75}; // seconds in me_final_loss: from 99% against 52% to my last moment

/** The lost final, then YOU DIED until the scene ends. */
const LostDuel = ({speed}: {speed: number}) => {
  const length = Math.round(((DUEL.end - DUEL.from) / speed) * FPS);
  const duel = <><Clip name="me_final_loss" length={length} from={DUEL.from} speed={speed} zoom={1.12} /><Health from={DUEL.from} speed={speed} /></>;
  return (
    <>
      <Sequence durationInFrames={length}>{duel}</Sequence>
      <Sequence from={length}>
        <Freeze frame={length - 1}>{duel}</Freeze><Health from={99} speed={0} /><YouDied />
      </Sequence>
    </>
  );
};

const Hook = () => <LostDuel speed={1.1} />;

const Box = () => {
  const f = useCurrentFrame();
  const cut = at('box', 1);
  const n = sceneLength('box');
  const steps = Math.round(interpolate(f, [cut, cut + 1.7 * FPS], [0, 56], {...clamp, easing: Easing.out(Easing.quad)}));
  return (
    <>
      <Sequence durationInFrames={cut}>
        <Clip name="s1_circling" length={cut} speed={1.5} />
        <Tag title="September" note={<Key blue="AI" red="AI" />} />
      </Sequence>
      <Sequence from={cut}>
        <Clip name="s1_vs_scripted" length={n - cut} speed={1.5} />
        <Tag title={`${steps} million steps`} note={<Key blue="AI" red="Simple scripted bot" />} />
      </Sequence>
    </>
  );
};

const Royale = () => {
  const n = sceneLength('royale');
  const each = Math.floor(at('royale', 2) / 3);
  const runs = [['s3_run1', 'Version 1', 'Average level: 5'], ['s3_run2', 'Version 2', 'Average level: 9'],
    ['s3_run3', 'Version 3', 'Average level: 15.6']];
  return (
    <Series>
      {runs.map(([clip, title, note]) => (
        <Series.Sequence key={clip} durationInFrames={each}>
          <Clip name={clip} length={each} from={1} speed={1.3} zoom={1.15} /><Tag title={title} note={note} />
        </Series.Sequence>
      ))}
      <Series.Sequence durationInFrames={n - 3 * each}>
        <Clip name="s3_run3_map" length={n - 3 * each} from={3} speed={2} />
        <Tag title="Version 3" note="10 bots, 1 survivor" />
      </Series.Sequence>
    </Series>
  );
};

const Classes = () => {
  const cut = at('classes', 1);
  const n = sceneLength('classes');
  const length = n - cut;
  return (
    <>
      <Sequence durationInFrames={cut}>
        <Clip name="s4_flank_guards" length={cut} zoom={1.15} />
        <Tag title="Tank classes" note="Every bot picked the same one" />
      </Sequence>
      <Sequence from={cut}>
        <Clip name="me_zone_push" length={length} from={14 - (length / FPS) * 1.6} speed={1.6} />
        <Tag title="The red zone does damage" note={<Key blue="Me" red="Bot" />} />
      </Sequence>
    </>
  );
};

const Chip = ({show, children, color = 'rgba(255,255,255,0.14)', big}: {show: number; children: ReactNode; color?: string; big?: boolean}) => (
  <div style={{backgroundColor: color, borderRadius: 18, padding: big ? '20px 34px' : '18px 24px', fontSize: big ? 60 : 50, fontWeight: 700,
    opacity: show, transform: `scale(${0.7 + 0.3 * show})`}}>{children}</div>
);

const Row = ({label, chips, answer, start, answerAt, color}: {
  label: string; chips: ReactNode[]; answer: ReactNode; start: number; answerAt: number; color: string;
}) => {
  const f = useCurrentFrame();
  const pop = (t: number) => spring({frame: f - t, fps: FPS, config: {damping: 14}, durationInFrames: 24});
  return (
    <div style={{opacity: interpolate(f, [start, start + 12], [0, 1], clamp)}}>
      <div style={{fontSize: 40, fontWeight: 700, color, marginBottom: 20}}>{label}</div>
      <div style={{display: 'flex', gap: 14, alignItems: 'center'}}>
        {chips.map((c, i) => <Chip key={i} show={Math.min(1, pop(start + 6 + i * 6))}>{c}</Chip>)}
        <div style={{fontSize: 60, fontWeight: 800, color}}>→</div>
        <Chip big show={pop(answerAt)} color={color}>{answer}</Chip>
      </div>
    </div>
  );
};

const Idea = () => {
  const n = sceneLength('idea');
  const chat = at('idea', 2);
  const game = at('idea', 3);
  return (
    <>
      <Clip name="s6_follow" length={n} dim={0.8} />
      <Tag title="December: a transformer" />
      <AbsoluteFill style={{padding: '0 64px', top: 300, height: 640, justifyContent: 'space-around'}}>
        <Row label="Chatbot: guesses the next word" chips={['The', 'cat', 'sat', 'on', 'the']} answer="mat" start={chat} answerAt={chat + 55} color={YELLOW} />
        <Row label="My bot: guesses the next move" chips={['↑', '↑', '↗', '→', '→']} answer="↘ + fire" start={game} answerAt={game + 88} color={BLUE} />
      </AbsoluteFill>
    </>
  );
};

const Me = () => {
  const n = sceneLength('me');
  const cut = Math.round(2 * FPS);
  return (
    <>
      <Sequence durationInFrames={cut}>
        <Clip name="me_playing" length={cut} from={1} speed={1.3} zoom={1.15} /><Tag title="Me" color={BLUE} note="26 minutes of recorded play" />
      </Sequence>
      <Sequence from={cut}>
        <Clip name="s8_aggro_hunt" length={n - cut} from={2} speed={1.3} zoom={1.15} /><Tag title="The bot trained on me" color={BLUE} note="In blue: the AI, not me" />
      </Sequence>
    </>
  );
};

const IDEAS: [boolean, string][] = [
  [true, 'Pick a target, then aim'], [false, '4x bigger network'], [true, '4x bigger batches'], [false, 'Twice the memory'],
  [true, 'Less randomness'], [false, 'Tougher opponents'], [true, 'Stay out of the zone'],
];

const Night = () => {
  const f = useCurrentFrame();
  const n = sceneLength('night');
  const cut = at('night', 2);
  return (
    <>
      <Sequence durationInFrames={cut}>
        <AbsoluteFill style={{background: 'linear-gradient(rgb(14,18,38), rgb(26,26,26))'}} />
        <Tag title="One night of experiments" />
        <div style={{position: 'absolute', top: 226, left: 72, right: 72}}>
          {IDEAS.map(([ok, text], i) => {
            const s = interpolate(f, [8 + i * 14, 18 + i * 14], [0, 1], clamp);
            return (
              <div key={text} style={{display: 'flex', gap: 30, alignItems: 'center', height: 112, fontSize: 56, fontWeight: 700,
                opacity: s * (ok ? 1 : 0.62), transform: `translateX(${(1 - s) * 40}px)`}}>
                <span style={{color: ok ? GREEN : RED, fontSize: 66, width: 60}}>{ok ? '✓' : '✗'}</span>{text}
              </div>
            );
          })}
        </div>
      </Sequence>
      <Sequence from={cut}>
        <Clip name="s7_new_vs_old_map" length={n - cut} from={10.25 - ((n - cut) / FPS) * 3} speed={3} />
        <Tag title="5 new vs 5 old: average place" note={<Key blue="New: 4.07 (lower wins)" red="Old: 6.93" />} />
      </Sequence>
    </>
  );
};

const End = () => {
  const cut = at('end', 1); // "I made it to the last two"
  return (
    <>
      <Sequence durationInFrames={cut}>
        <Clip name="me_final_run" length={cut} from={13 - (cut / FPS) * 1.6} speed={1.6} />
        <Tag title="The final version" note={<Key blue="Me" red="My AI" />} />
      </Sequence>
      <Sequence from={cut}><LostDuel speed={1.1} /></Sequence>
    </>
  );
};

const VISUALS: Record<SceneName, () => ReactNode> = {
  hook: Hook, box: Box, royale: Royale, classes: Classes, idea: Idea, me: Me, night: Night, end: End,
};

export const Evolution = () => (
  <AbsoluteFill style={{backgroundColor: BG, color: 'white', fontFamily: FONT}}>
    <Series>
      {(Object.keys(SCENES) as SceneName[]).map((name) => {
        const Visual = VISUALS[name];
        return (
          <Series.Sequence key={name} durationInFrames={sceneLength(name)} name={name}>
            <Visual /><Voice scene={name} />
          </Series.Sequence>
        );
      })}
    </Series>
  </AbsoluteFill>
);
