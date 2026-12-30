#!/bin/bash
# Renders every clip for the video into video/clips (1080x1350, 60 fps).
#   video/bot_clips.sh [name filter]
# In bot clips that follow one tank, that tank is drawn blue: it's a bot, not me. Say so on screen.
cd "$(dirname "$0")/.." || exit 1
P=./venv/bin/python; mkdir -p video/clips
r() { # name, replay seed, render options
  local f; f=$(ls video/replays/*_"$2".json.gz | tail -1)
  echo "$1|$P -m video.clips render $f video/clips/$1.mp4 ${*:3}"
}
s() { echo "$1|$P -m legacy.film september video/clips/$1.mp4 --size 1080x1350 ${*:2}"; }
g() { echo "$1|$P -m video.clips grab video/clips/$1.mp4 --seconds 12 -- ${*:2}"; }
{
# 1. two tanks in a box
s s1_first_run --run 2026-09-23_14-29-34 --seconds 12
s s1_circling --seconds 20
s s1_vs_scripted --vs scripted --seconds 15
# 2. learning to aim (window size of the old viewer; 2x speed)
g s2_duel rl.watch_versus --run checkpoints/2026-11-22_00-56-23
# 3. battle royale
r s3_run1 103 --camera 2 --start 64 --end 76                               # 3 kills
r s3_run2 203 --camera 5 --start 19 --end 31
r s3_run3_map 303 --camera map --speed 12
r s3_run3 304 --camera 8 --start 42 --end 54                               # 2 kills
r s3_run3_final 302 --camera duel --start 81 --speed 0.7        # won with 2% health
# 4. classes and the dip
r s4_flank_guards 406 --camera 9 --start 32 --end 45                         # 4 kills
r s4_final 402 --camera duel --start 94
r s4_best_ppo_final 505 --camera duel --start 70
# 5. free-for-all
r s5_ffa 1001 --camera 1 --start 25 --end 35 --speed 1.5
# 6. first transformer
r s6_follow 601 --camera 5 --start 64 --end 77                               # 3 kills
r s6_final 605 --camera duel --start 89                          # won with 2% health
# 7. careful transformer; 5 v 5 is new (blue) against the old PPO bot (red)
r s7_follow 705 --camera 9 --start 74 --end 87                               # 3 kills
r s7_new_vs_old_map 1101 --camera map --speed 10
r s7_new_vs_old_fight 1103 --camera 2 --start 60 --end 69
# 8. aggressive (blue) against careful (red), then the final bot
r s8_duel_1 1206 --camera duel --width 800
r s8_duel_2 1205 --camera duel --width 800
r s8_duel_3 1201 --camera duel --width 800
r s8_aggro_hunt 801 --camera 2 --start 22 --end 35 --width 800           # 2 kills
r s8_aggro_final 802 --camera duel --start 95                    # won with 4% health
r s8_closer_spree 903 --camera 2 --start 90 --end 104                        # 2 kills, then it loses
r s8_closer_final 906 --camera duel --start 93 --speed 0.5
r s8_map 902 --camera map --speed 12
# my voice memo, cleaned up and levelled; the cuts and the speed are in video/remotion/src/script.ts
v() { # name, recording (? for a space)
  echo "$1|$($P -c 'import imageio_ffmpeg as i; print(i.get_ffmpeg_exe())') -loglevel error -y -i $2 -af highpass=f=75,acompressor=threshold=-20dB:ratio=2.5:attack=8:release=120,loudnorm=I=-15:TP=-1.5:LRA=7 -ar 48000 -ac 1 -b:a 192k video/clips/$1.m4a"
}
v voice video/TrabsformerRlScript.m4a
v voice2 'video/New?Recording?2.m4a'      # "I had twice its health, and I still lost", again
v voice3 'video/New?idea.m4a'                # "My new idea was a transformer"
# me playing (video/film_me.sh, Dec 29); here the blue tank IS me
r me_run3_win 741721551 --camera duel --start 73.5
r me_zone_push 115221012 --camera duel --start 95
r me_playing 568596954 --camera you --start 48 --end 62          # 2 kills
r me_vs_aggro 1946473006 --camera you --start 62 --end 75        # out 3rd
r me_final_run 201157817 --camera you --start 78 --end 91        # 2 kills, into the final
r me_final_loss 201157817 --camera duel --start 91
r me_final_loss_slow 201157817 --camera duel --start 95.5 --speed 0.5
} | grep "${1:-.}" | sed 's/ *#.*//' | tr '\n' '\0' |
  xargs -0 -P 4 -n 1 bash -c '${1#*|} 2>&1 | grep -v pygame-ce | sed "s/^/${1%%|*}: /"' _
