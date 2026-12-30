import {Config} from '@remotion/cli/config';

Config.setPublicDir('../clips'); // rendered by video/bot_clips.sh; voice.m4a is the cleaned-up memo
Config.setVideoImageFormat('jpeg');
Config.setJpegQuality(95);
Config.setCrf(17);
Config.setOverwriteOutput(true);
