#!/bin/bash
# Opens every game I need to play for the video, one after the other, with
# instructions before each. Every match is saved to video/replays.
#   video/film_me.sh [first shot, 1-5]
cd "$(dirname "$0")/.." || exit 1
P=./venv/bin/python
KEYS="WASD move, mouse aims, hold click to shoot, 1-8 spend points.
Space = new match (once you're out or it's over). Esc = done, next shot."
BUILD="Good build: 6 and 5 in turns, then 7. Class: Twin, Triple Shot, Triplet (Z X C or click)."

shot() { # number, title, what to do, command...
  local n=$1 title=$2 text=$3 answer; shift 3
  [ "$n" -lt "$FIRST" ] && return
  answer=$(osascript - "Shot $n of 5: $title" "$text

$KEYS" <<'E'
on run {t, m}
  activate
  return button returned of (display dialog m with title t buttons {"Stop filming", "Skip", "Play"} default button "Play")
end run
E
  ) || { echo "Could not show the instructions for shot $n"; exit 1; }
  case $answer in
    "Stop filming") echo "Stopped before shot $n. Go on later with: video/film_me.sh $n"; exit ;;
    Skip) echo "Shot $n skipped"; return ;;
  esac
  echo "== Shot $n: $title"
  "$@" || echo "Shot $n: the game ended with an error"
}

FIRST=${1:-1}
shot 1 "Run 3, the small network I couldn't beat" \
"NEEDED: one match where you get knocked out by a bot, ideally late.
Play 2-3 matches and try to win. Losing is the shot, but don't throw it.
No classes in this one.
Upgrades: 6 and 5 in turns, then 7." \
  $P -m video.clips play --no-classes --bots policy --checkpoint checkpoints/br_2026-11-23_11-31-05/latest.pt

shot 2 "The dip: pushing a bot out of the zone" \
"NEEDED: you push a bot into the red by shooting NEAR it, and the zone kills it.
Survive to the last 2-3. Stay on the side of the bot facing the middle and
shoot past it, so that it dodges outward. A win here is perfect.
$BUILD" \
  $P -m video.clips play --bots policy --checkpoint checkpoints/best.pt

shot 3 "Me playing, for 'it learned from me'" \
"NEEDED: 20 seconds of you playing well: weave between bullets, strafe around a
bot, get a kill. The early transformer is the enemy. One good match is enough.
$BUILD" \
  $P -m legacy.film play your-movement

shot 4 "The aggressive bot charges" \
"NEEDED: a bot chases you down. Stay in the open, back away while you shoot, and
let it come. You haven't played this version yet. 2 matches.
$BUILD" \
  $P -m video.clips play --bots transformer --checkpoint checkpoints/transformer_aggro_final.pt

shot 5 "The final bot (opening AND ending of the video)" \
"NEEDED: a loss in the last two. Play to win, 4-5 matches: a close final 1v1 that
you lose is the best shot of the whole video. Wins are useful too.
$BUILD" \
  $P -m video.clips play --bots transformer --checkpoint checkpoints/transformer_closer_final.pt

echo "All shots done"
