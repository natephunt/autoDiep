import {Composition} from 'remotion';
import {Evolution} from './Evolution';
import {FPS, TOTAL} from './script';

export const Root = () => (
  <Composition id="Evolution" component={Evolution} width={1080} height={1350} fps={FPS} durationInFrames={TOTAL} />
);
