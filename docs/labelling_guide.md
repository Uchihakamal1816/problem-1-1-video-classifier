# Chunking-class labelling guide

One label per **whole video**, judged from the 8-frame contact sheet
(`results/annotations/sheets_id/<video_id>.jpg`, id printed in the header).
The label decides how the video will be chunked, so classes differ only where the
chunking strategy differs.

## Precedence (apply top-down; the first rule that matches wins)

1. **gameplay** — the frames show video-game graphics (HUD, minimap, game UI, rendered
   game world), including esports broadcasts and sports video games.
2. **performance_stage** — a live performance on a stage or set in front of an audience or
   judges: theatre, concert, dance show, talent show, magic act.
3. **sports_action** — real (filmed) sport: matches, races, practice, highlights.
4. **screen_or_slides** — most frames are slides, screen recordings, charts, maps, or an
   explainer animation built from diagrams / labels / infographics (incl. whiteboard and
   labelled 3-D science animation). Characters acting out a story do NOT count.
5. **talking_head** — one or two people speaking toward the camera (or each other) fill at
   least half the frames: vlog to camera, podcast, interview, presenter-led video.
6. **news_documentary** — factual video mixing sources: anchor/reporter + footage, or
   narration over footage/archive with occasional interview shots (less than half).
7. **film_ad_animation** — fiction or promotion: film/TV scenes, character cartoons,
   commercials, fashion films, music videos, cinematic montages.
8. **egocentric_handheld** — a person doing an activity, filmed handheld or over the hands
   (walking vlog without much talking-to-camera, crafting, cooking, DIY, exercise demo).
9. **static_scene** — a fixed camera on a scene that barely changes (surveillance, webcam,
   long nature shot).

## Notes
- "Explainer" with a presenter on screen in >= half the frames -> talking_head (rule 5),
  otherwise screen_or_slides / news_documentary by rules 4 and 6.
- Travel videos: presenter to camera in >= half the frames -> talking_head; mostly scenery
  with captions/narration -> news_documentary; stylised montage with music -> film_ad_animation.
- These rules were written before relabelling and are applied as written.
