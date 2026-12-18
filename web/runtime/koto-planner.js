/**
 * Koto client-side natural-language prompt -> Scene Graph planner.
 * Runs 100% locally in the browser with zero latency so users can type any SFX prompt
 * on GitHub Pages and hear it synthesized immediately via koto-compiler + koto_dsp_wasm.
 */

const WORD_NUMS = {
  a: 1, an: 1, one: 1, single: 1, two: 2, couple: 2, pair: 2, double: 2,
  three: 3, triple: 3, few: 3, four: 4, five: 5, six: 6, seven: 7,
  eight: 8, nine: 9, ten: 10, several: 5, many: 8, rapid: 6,
};

const CHORDS = {
  "d minor": ["D3", "F3", "A3", "D4", "F4"],
  "c major": ["C3", "E3", "G3", "C4", "E4"],
  "a minor": ["A2", "C3", "E3", "A3", "C4"],
  "e minor": ["E3", "G3", "B3", "E4"],
  "g major": ["G3", "B3", "D4", "G4"],
  "f major": ["F3", "A3", "C4", "F4"],
  "c minor": ["C3", "Eb3", "G3", "C4"],
};

const REFUSAL_PATTERNS = [
  { re: /\b(human\s+speech|talking|speaking|voiceover|narrator|dialogue|whispering\s+words|say\s+"|someone\s+saying|podcast|speech)\b/i, reason: "human_speech", msg: "Human speech is outside Koto's procedural SFX scope." },
  { re: /\b(singing|singer|opera|choir\s+singing|vocalist|lyrics|rap\s+verse)\b/i, reason: "singing", msg: "Singing and vocals are outside Koto's procedural SFX scope." },
  { re: /\b(dog\s+bark|barking|cat\s+meow|meowing|bird\s+sing|rooster|lion\s+roar|wolf\s+howl|cow\s+moo|horse\s+neigh)\b/i, reason: "animal_vocalization", msg: "Animal vocalizations are outside Koto's procedural SFX scope." },
  { re: /\b(full\s+song|pop\s+song|rock\s+track|hip\s*hop\s+beat|symphony|edm\s+track|piano\s+sonata)\b/i, reason: "music_track", msg: "Full music tracks are outside Koto's SFX scope (try a tuned bell or chord stinger instead)." },
];

function extractNumber(text, fallback = null) {
  const digit = /\b(\d+(?:\.\d+)?)\b/.exec(text);
  if (digit) return Number(digit[1]);
  for (const [w, n] of Object.entries(WORD_NUMS)) {
    if (new RegExp(`\\b${w}\\b`, "i").test(text)) return n;
  }
  return fallback;
}

function extractDuration(text) {
  const m = /\b(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b/i.exec(text);
  return m ? Math.max(0.15, Math.min(20, Number(m[1]))) : null;
}

function extractOffset(text) {
  const m = /(?:after|later|wait)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)?\b/i.exec(text)
    || /\b(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\s*(?:later|after)\b/i.exec(text);
  return m ? Math.max(0, Math.min(12, Number(m[1]))) : null;
}

function extractNote(text) {
  const m = /\b([A-G][#b]?[1-7])\b/.exec(text);
  return m ? m[1] : null;
}

function detectRoom(text) {
  const t = text.toLowerCase();
  if (/\b(cathedral|church|basilica)\b/.test(t)) return { rt60_s: 4.2, size: 3.2, wet_db: -9, damping: 0.5, predelay_ms: 35 };
  if (/\b(cave|cavern|tunnel|dungeon)\b/.test(t)) return { rt60_s: 3.1, size: 2.6, wet_db: -10, damping: 0.35, predelay_ms: 28 };
  if (/\b(hall|hallway|corridor|warehouse|gym|arena|large\s+room)\b/.test(t)) return { rt60_s: 1.9, size: 2.1, wet_db: -13, damping: 0.5, predelay_ms: 20 };
  if (/\b(small\s+room|closet|bedroom|office|studio|indoor|indoors)\b/.test(t)) return { rt60_s: 0.55, size: 0.85, wet_db: -18, damping: 0.65, predelay_ms: 8 };
  if (/\b(dry|anechoic|no\s+reverb)\b/.test(t)) return { rt60_s: 0.25, size: 0.5, wet_db: -34, damping: 0.8, predelay_ms: 4 };
  if (/\b(outdoor|outside|open\s+air|street|forest|field)\b/.test(t)) return { rt60_s: 0.6, size: 2.0, wet_db: -22, damping: 0.6, predelay_ms: 15 };
  return { rt60_s: 1.0, size: 1.4, wet_db: -16, damping: 0.55, predelay_ms: 12 };
}

function detectSpatial(text, dur = 2.5) {
  const t = text.toLowerCase();
  if (/\b(left\s+to\s+right|from\s+left\s+to\s+right|passing\s+left\s+to\s+right|flyby|fly\s*by)\b/.test(t)) {
    return { x: [{ t: 0, v: -55 }, { t: dur, v: 55 }], y: 7, z: 2.5 };
  }
  if (/\b(right\s+to\s+left|from\s+right\s+to\s+left)\b/.test(t)) {
    return { x: [{ t: 0, v: 55 }, { t: dur, v: -55 }], y: 7, z: 2.5 };
  }
  if (/\b(approaching|coming\s+closer|walking\s+toward|getting\s+closer)\b/.test(t)) {
    return { az_deg: [{ t: 0, v: -35 }, { t: dur, v: 0 }], dist_m: [{ t: 0, v: 11 }, { t: dur, v: 2.0 }] };
  }
  if (/\b(receding|walking\s+away|moving\s+away|fading\s+into\s+the\s+distance)\b/.test(t)) {
    return { az_deg: [{ t: 0, v: 0 }, { t: dur, v: 35 }], dist_m: [{ t: 0, v: 2.0 }, { t: dur, v: 13 }] };
  }
  if (/\b(far|distant|in\s+the\s+distance)\b/.test(t)) return { az_deg: -12, dist_m: 22 };
  if (/\b(on\s+the\s+left|from\s+the\s+left)\b/.test(t)) return { az_deg: -55, dist_m: 3.5 };
  if (/\b(on\s+the\s+right|from\s+the\s+right)\b/.test(t)) return { az_deg: 55, dist_m: 3.5 };
  if (/\b(close|up\s+close|nearby)\b/.test(t)) return { az_deg: 0, dist_m: 1.4 };
  return null;
}

function parseClause(clause, idx) {
  const t = clause.toLowerCase();
  const ev = { id: `ev${idx + 1}`, sound: "impact", params: {} };
  const dur = extractDuration(t);
  const note = extractNote(clause);
  const heavy = /\b(heavy|massive|huge|giant|big|deep|loud|hard|violent|powerful|intense|strong)\b/.test(t);
  const light = /\b(light|soft|gentle|tiny|small|quiet|subtle|delicate|faint|mild)\b/.test(t);
  const fast = /\b(fast|quick|rapid|brisk|running|sprint|hurried)\b/.test(t);
  const slow = /\b(slow|lazy|leisurely|dragging|creeping|long)\b/.test(t);

  if (/\b(footstep|footsteps|steps|walking|running|boots|stomp|stomping)\b/.test(t)) {
    ev.sound = "footstep";
    const surface = /\b(gravel|pebbles|stones)\b/.test(t) ? "gravel"
      : /\b(snow|slush)\b/.test(t) ? "snow"
      : /\b(grass|meadow|turf|dirt|mud)\b/.test(t) ? "grass"
      : /\b(wood|wooden|floorboard|parquet|deck)\b/.test(t) ? "wood"
      : /\b(metal|grate|steel|iron)\b/.test(t) ? "metal"
      : /\b(tile|ceramic|marble)\b/.test(t) ? "tile"
      : "concrete";
    ev.params = { surface, weight: heavy ? 1.55 : light ? 0.65 : 1.05 };
    const count = extractNumber(t.replace(/\d+(?:\.\d+)?\s*(?:s|sec|seconds?)/gi, ""), /\b(steps|footsteps|walking|running)\b/.test(t) ? 6 : 1);
    if (count > 1) {
      ev.repeat = {
        count: Math.min(16, Math.max(2, Math.round(count))),
        interval_s: fast ? 0.32 : slow ? 0.62 : 0.48,
        jitter: 0.02,
        gain_jitter_db: 1.4,
      };
    }
  } else if (/\b(door|gate|hatch)\b/.test(t) || /\b(creak|creaking|knock|knocking)\b/.test(t)) {
    ev.sound = "door";
    const action = /\b(creak|creaking|squeak|hinge)\b/.test(t) ? "creak"
      : /\b(knock|knocking)\b/.test(t) ? "knock"
      : /\b(close|closing|shut)\b/.test(t) && !/\b(slam|bang)\b/.test(t) ? "close"
      : "slam";
    ev.params = { action, wood: !/\b(metal|steel|iron|vault)\b/.test(t) };
    if (action === "creak") ev.duration_s = dur || (slow ? 1.8 : 1.1);
  } else if (/\b(rain|rainfall|raindrops|drizzle|downpour|storm\s+rain)\b/.test(t)) {
    ev.sound = "rain";
    const surface = /\b(glass|window)\b/.test(t) ? "glass"
      : /\b(leaves|forest|trees|foliage)\b/.test(t) ? "leaves"
      : /\b(water|puddle|pond|lake)\b/.test(t) ? "water"
      : /\b(roof|shingle|plastic|tarp)\b/.test(t) ? "roof"
      : "metal";
    ev.params = { surface, intensity: heavy ? 0.9 : light ? 0.3 : 0.65 };
    ev.duration_s = dur || 6.0;
  } else if (/\b(thunder|thunderstorm|lightning)\b/.test(t)) {
    ev.sound = "thunder";
    ev.params = { distance_m: /\b(close|nearby|loud|crack)\b/.test(t) ? 140 : /\b(far|distant)\b/.test(t) ? 1400 : 450 };
    ev.duration_s = dur || 5.2;
  } else if (/\b(wind|breeze|gust|gale|blizzard|howling\s+air)\b/.test(t)) {
    ev.sound = "wind";
    ev.params = { strength: heavy ? 0.88 : light ? 0.25 : 0.55 };
    ev.duration_s = dur || 6.0;
  } else if (/\b(fire|campfire|fireplace|bonfire|flames|crackle|crackling)\b/.test(t)) {
    ev.sound = "fire";
    ev.params = { intensity: heavy ? 0.88 : light ? 0.28 : 0.55 };
    ev.duration_s = dur || 5.0;
  } else if (/\b(water|drip|dripping|splash|bubbling|bubbles|boil|boiling|stream|brook)\b/.test(t)) {
    ev.sound = "water";
    const kind = /\b(splash|plunge|dive)\b/.test(t) ? "splash"
      : /\b(boil|boiling|kettle)\b/.test(t) ? "boil"
      : /\b(bubbl|stream|brook|underwater)\b/.test(t) ? "bubbling"
      : "drip";
    ev.params = { kind, size: heavy ? 1.7 : light ? 0.6 : 1.0 };
    if (dur) ev.duration_s = dur;
  } else if (/\b(explosion|explode|blast|detonation|bomb|boom)\b/.test(t)) {
    ev.sound = "explosion";
    ev.params = { size: heavy ? 1.8 : light ? 0.55 : 1.0 };
  } else if (/\b(sub\s*drop|bass\s*drop|808|sub\s*boom|drop)\b/.test(t)) {
    ev.sound = "sub_drop";
    ev.params = { start_hz: heavy ? 130 : 105, end_hz: 30 };
    if (dur) ev.duration_s = dur;
  } else if (/\b(riser|build\s*up|swell|trailer\s*rise|tension)\b/.test(t)) {
    ev.sound = "riser";
    ev.params = { octaves: heavy ? 3.2 : 2.4 };
    ev.duration_s = dur || 3.0;
    if (note) ev.pitch = note;
  } else if (/\b(zap|laser|blaster|phaser|plasma|pew)\b/.test(t)) {
    ev.sound = "zap";
    ev.pitch = note || (heavy ? 1800 : 2800);
    const count = extractNumber(t.replace(/\d+(?:\.\d+)?\s*(?:s|sec|seconds?)/gi, ""), 1);
    if (count > 1) ev.repeat = { count: Math.min(12, Math.round(count)), interval_s: 0.22, jitter: 0.01, pitch_jitter_st: 2.5 };
  } else if (/\b(jet|plane|car|vehicle|flyby|fly\s*by)\b/.test(t)) {
    ev.sound = "whoosh";
    ev.params = { speed: fast ? 0.95 : 0.85, tone: 0.48 };
    ev.duration_s = dur || 3.0;
    ev._addEngine = true;
  } else if (/\b(whoosh|swoosh|swish|air\s+rush|pass\s+by)\b/.test(t)) {
    ev.sound = "whoosh";
    ev.params = { speed: fast ? 0.9 : slow ? 0.2 : 0.55, tone: /\b(bright|high|sharp)\b/.test(t) ? 0.85 : /\b(dark|deep|low)\b/.test(t) ? 0.2 : 0.5 };
    if (dur) ev.duration_s = dur;
  } else if (/\b(stinger|chord|arpeggio|chime\s+chord|pad)\b/.test(t)) {
    ev.sound = "stinger";
    let chord = CHORDS["d minor"];
    for (const [name, notes] of Object.entries(CHORDS)) {
      if (t.includes(name)) { chord = notes; break; }
    }
    const timbre = /\b(pad|synth|warm)\b/.test(t) ? "pad"
      : /\b(pluck|harp|guitar|string)\b/.test(t) ? "pluck"
      : /\b(glass|crystal)\b/.test(t) ? "glass"
      : /\b(bar|marimba|vibraphone)\b/.test(t) ? "bar"
      : "bell";
    ev.notes = chord;
    ev.params = { timbre, spread_s: /\b(arpeggio|spread|strum)\b/.test(t) ? 0.11 : 0.03, decay_s: dur || 4.0 };
  } else if (/\b(ui|click|tick|toggle|confirm|notify|notification|alert|error|swipe|hover|button)\b/.test(t)) {
    ev.sound = "ui";
    const kind = /\b(confirm|success|accept|done)\b/.test(t) ? "confirm"
      : /\b(error|fail|reject|wrong|warning)\b/.test(t) ? "error"
      : /\b(notify|notification|alert|ping)\b/.test(t) ? "notify"
      : /\b(toggle|switch)\b/.test(t) ? "toggle"
      : /\b(swipe|slide)\b/.test(t) ? "swipe"
      : /\b(hover)\b/.test(t) ? "hover"
      : "tick";
    ev.params = { kind };
    if (note) ev.pitch = note;
  } else if (/\b(bell|bells|toll|tolling|gong|chime)\b/.test(t)) {
    ev.sound = "bell";
    ev.pitch = note || (/\b(church|cathedral|deep|large)\b/.test(t) ? "D3" : "A4");
    ev.params = { timbre: /\b(glass|crystal)\b/.test(t) ? "glass" : /\b(bar|marimba)\b/.test(t) ? "bar" : "bell" };
    const count = extractNumber(t.replace(/\d+(?:\.\d+)?\s*(?:s|sec|seconds?)/gi, ""), 1);
    if (count > 1) ev.repeat = { count: Math.min(8, Math.round(count)), interval_s: 2.4, jitter: 0.0, gain_jitter_db: 0.5 };
  } else if (/\b(pluck|guitar|harp|string|flute|pipe|whistle)\b/.test(t)) {
    ev.sound = "pluck";
    ev.params = { kind: /\b(pipe|flute|blown|whistle)\b/.test(t) ? "pipe" : "string", decay_s: dur || 2.6, brightness: heavy ? 0.8 : 0.55 };
    ev.pitch = note || "A3";
  } else if (/\b(scrape|scraping|scratch|drag|dragging|grinding)\b/.test(t)) {
    ev.sound = "scrape";
    const material = /\b(glass)\b/.test(t) ? "glass" : /\b(wood)\b/.test(t) ? "wood" : /\b(stone|rock|concrete)\b/.test(t) ? "stone" : /\b(plastic)\b/.test(t) ? "plastic" : "metal";
    ev.params = { material, pressure: heavy ? 0.88 : light ? 0.3 : 0.65, speed: fast ? 1.6 : slow ? 0.5 : 1.0 };
    ev.duration_s = dur || 1.0;
  } else if (/\b(servo|motor|engine|gear|gears|latch|machine|robot|mechanical)\b/.test(t)) {
    ev.sound = "mechanical";
    const kind = /\b(servo|robot)\b/.test(t) ? "servo"
      : /\b(motor|engine)\b/.test(t) ? "motor"
      : /\b(gear|gears|clockwork)\b/.test(t) ? "gear"
      : /\b(latch|lock)\b/.test(t) ? "latch"
      : "click";
    ev.params = { kind };
    if (dur || ["servo", "motor", "gear"].includes(kind)) ev.duration_s = dur || 1.4;
  } else if (/\b(rustle|rustling|cloth|fabric|leaves|paper|bush|foliage)\b/.test(t)) {
    ev.sound = "rustle";
    const material = /\b(leaves|bush|foliage|grass)\b/.test(t) ? "leaves" : /\b(paper|page|cardboard)\b/.test(t) ? "paper" : "cloth";
    ev.params = { material, intensity: heavy ? 0.85 : light ? 0.3 : 0.55 };
    ev.duration_s = dur || 1.0;
  } else {
    // Default physical impact
    ev.sound = "impact";
    const material = /\b(glass|bottle|window|crystal)\b/.test(t) ? "glass"
      : /\b(wood|wooden|plank|crate|table)\b/.test(t) ? "wood"
      : /\b(stone|rock|concrete|brick)\b/.test(t) ? "stone"
      : /\b(plastic|bucket|toy)\b/.test(t) ? "plastic"
      : /\b(drum|membrane|leather|thud|punch)\b/.test(t) ? "membrane"
      : "metal";
    ev.params = { material, size: heavy ? 1.8 : light ? 0.55 : 1.0, hardness: /\b(soft|dull|muffled)\b/.test(t) ? 0.25 : 0.72 };
    if (note) ev.pitch = note;
    const count = extractNumber(t.replace(/\d+(?:\.\d+)?\s*(?:s|sec|seconds?)/gi, ""), 1);
    if (count > 1) ev.repeat = { count: Math.min(10, Math.round(count)), interval_s: fast ? 0.22 : 0.45, jitter: 0.015, gain_jitter_db: 1.5 };
  }

  if (/\b(loud|booming|massive)\b/.test(t)) ev.gain_db = 2;
  else if (/\b(quiet|soft|distant|subtle|faint)\b/.test(t)) ev.gain_db = -6;

  const spatial = detectSpatial(t, ev.duration_s || (ev.repeat ? ev.repeat.count * ev.repeat.interval_s : 2.5));
  if (spatial) ev.spatial = spatial;

  return ev;
}

export function planPrompt(prompt, seed = null) {
  const clean = String(prompt || "").trim();
  if (!clean) throw new Error("Enter a sound prompt first.");

  for (const r of REFUSAL_PATTERNS) {
    if (r.re.test(clean)) {
      return { unsupported: { reason: r.reason, message: r.msg } };
    }
  }

  const chosenSeed = Number.isInteger(seed) ? seed : ((Math.abs([...clean].reduce((h, ch) => ((h * 31) ^ ch.charCodeAt(0)) | 0, 7)) % 9999) + 1);
  const loop = /\b(loop|looping|seamless|continuous)\b/i.test(clean);
  const globalDur = extractDuration(clean);

  // Split into sequential vs concurrent clauses
  const parts = clean
    .split(/\s*(?:,\s*then\b|\band\s+then\b|\bthen\b|\bfollowed\s+by\b|\binto\b|;|\bwith\b|\bwhile\b)\s*/i)
    .map((s) => s.trim())
    .filter(Boolean);

  // Detect connectors between clauses
  const connectors = [];
  const connRe = /\s*(,\s*then\b|\band\s+then\b|\bthen\b|\bfollowed\s+by\b|\binto\b|;|\bwith\b|\bwhile\b)\s*/gi;
  let m;
  while ((m = connRe.exec(clean)) !== null) {
    connectors.push(m[1].toLowerCase().trim());
  }

  const events = [];
  parts.forEach((part, idx) => {
    const ev = parseClause(part, events.length);
    const addEngine = ev._addEngine;
    delete ev._addEngine;

    if (idx === 0) {
      ev.at_s = 0.0;
    } else {
      const conn = connectors[idx - 1] || "then";
      const prev = events[events.length - 1];
      const off = extractOffset(part);
      if (conn === "with" || conn === "while") {
        ev.anchor = { event_id: prev.id, point: "start", offset_s: off !== null ? off : 0.0 };
      } else {
        ev.anchor = { event_id: prev.id, point: "end", offset_s: off !== null ? off : (conn === "into" ? 0.0 : 0.2) };
      }
    }
    events.push(ev);

    if (addEngine) {
      const eng = {
        id: `${ev.id}_engine`,
        sound: "mechanical",
        anchor: { event_id: ev.id, point: "start", offset_s: 0.0 },
        duration_s: ev.duration_s || 3.0,
        pitch: 135,
        params: { kind: "motor" },
        gain_db: -3,
      };
      if (ev.spatial) eng.spatial = ev.spatial;
      else eng.spatial = { x: [{ t: 0, v: -55 }, { t: eng.duration_s, v: 55 }], y: 6.5, z: 2.5 };
      if (!ev.spatial) ev.spatial = eng.spatial;
      events.push(eng);
    }
  });

  const scene = {
    seed: chosenSeed,
    room: detectRoom(clean),
    master: { preset: /\b(cinematic|film|trailer|cathedral|epic)\b/i.test(clean) ? "film" : /\b(ui|app|web)\b/i.test(clean) ? "web" : "game" },
    events,
  };

  if (loop) {
    const dur = globalDur || 6.0;
    scene.loop = true;
    scene.duration_s = dur;
    scene.loop_xfade_s = Math.min(0.6, dur * 0.15);
    for (const ev of scene.events) {
      if (["rain", "wind", "fire", "water", "rustle", "mechanical"].includes(ev.sound)) {
        ev.duration_s = dur + 1.0;
      }
    }
  }

  return scene;
}
