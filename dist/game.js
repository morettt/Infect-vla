"use strict";

const routes = [
  {
    width: 2400, end: 2250, marker: 1240,
    colors: ["#426d65","#d9cf8e","#71977e","#507b67","#29574c","#b4ce68","#395a49","#263f38"],
    land: [[0,570],[669,1115],[1210,1640],[1750,2080],[2180,2400]],
    ledges: [[250,377,137],[432,318,91],[735,367,138],[927,307,105],[1340,369,142],[1545,318,94],[1840,362,142]],
    patrol: [[416,532],[775,980],[1380,1560],[1890,2040]],
  },
  {
    width: 2870, end: 2720, marker: 1380,
    colors: ["#683f53","#eda36d","#ae7470","#875c62","#583e52","#f3b76f","#805048","#4e343e"],
    land: [[0,470],[600,980],[1118,1330],[1370,1735],[2035,2200],[2500,2870]],
    ledges: [[245,373,136],[505,400,57],[685,351,115],[1018,398,62],[1165,376,103],[1495,353,132],[2050,353,105],[2570,371,118]],
    patrol: [[312,426],[720,920],[1155,1280],[1480,1670],[2070,2155],[2575,2680]],
    shuttles: [
      { left:1755, right:1945, y:398, w:84, period:7.4 },
      { left:2220, right:2412, y:391, w:78, period:6.2 },
    ],
  },
  {
    width: 3220, end: 3080, marker: 1575,
    colors: ["#262948","#8085b4","#5d608d","#464a70","#313854","#92d8be","#38465b","#252e47"],
    land: [[0,445],[593,860],[1004,1325],[1485,1820],[2290,2445],[2600,2810],[2950,3220]],
    ledges: [[204,369,104],[485,397,58],[666,344,115],[902,387,62],[1060,369,90],[1370,392,70],[1590,346,110],[2308,350,110],[2491,385,64],[2608,368,56],[2850,396,60]],
    patrol: [[268,395],[665,815],[1070,1270],[1640,1695],[2315,2390],[2630,2695],[2975,3035]],
    spikes: [[352,50],[1190,68],[1740,45],[2705,52]],
    shuttles: [
      { left:1844, right:1910, y:405, w:64, period:5.4 },
      { left:2070, right:2165, y:348, w:62, period:5.4, phase:.5 },
    ],
  },
];
const ui = Object.fromEntries(["game","world","sound","pause","pauseSymbol","fullscreen","hud","route","coins","hearts","panel","title","primary","touch"].map(id => [id, document.getElementById(id)]));
const ctx = ui.world.getContext("2d");
const H = ui.world.height, FLOOR = 447, STEP = 1 / 120;
const BUG_WIDTH = 34;
const BENCHMARK_SEEDS = new Set([2157641518, 3375975319, 573612921, 2636342174, 1622437932, 3284551620, 3650246416, 1735443792, 94912265, 2926455647, 2614840075, 3776573311, 1901204849, 3216419520, 1911981435, 2122249822, 573316981, 4050755725, 3691720236, 3746473574, 2946829694, 3353874359, 960300899, 1253054709, 2758701813, 3675971322, 246543282, 912787927, 2457245147, 1613843416, 3162390213, 85280542, 1311561099, 2844989249, 442866105, 1066262107, 1886589233, 1763716420, 569136363, 3443057619, 1052371735, 4054208904, 1517031885, 3325953694, 789895777]);
const TRAP_KINDS = ["retracting", "sliding", "crusher", "pendulum", "burst", "triggered"];
let W = ui.world.width;
const controls = { ArrowLeft:"left", KeyA:"left", ArrowRight:"right", KeyD:"right", Space:"jump", ArrowUp:"jump", KeyW:"jump" };
const keys = new Set();
const touches = new Map();
const clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));
const overlap = (a,b) => a.x < b.x+b.w && a.x+a.w > b.x && a.y < b.y+b.h && a.y+a.h > b.y;
const held = key => [...keys].some(code => controls[code] === key) || [...touches.values()].includes(key);

let level, player, tiles, shuttles, spikes, traps, gems, enemies, sparks;
let index = 0, score = 0, bank = 0, hearts = 3, checkpoint = false;
let mode = "title", camera = 0, time = 0, queuedJump = 0, action = start;
let layoutSeed = null, layoutRound = 0, layoutVersion = 0;
let modelTest = false, safeReturnX = 69;
let audio, muted = false;

function unlockSound() {
  const Audio = window.AudioContext || window.webkitAudioContext;
  if (!Audio || muted) return;
  try {
    audio ??= new Audio();
    if (audio.state === "suspended") audio.resume().catch(() => {});
  } catch {}
}

function tone(from, to, duration = .12, delay = 0) {
  if (!audio || audio.state !== "running" || muted) return;
  const t = audio.currentTime + delay;
  const osc = audio.createOscillator();
  const volume = audio.createGain();
  osc.type = "triangle";
  osc.frequency.setValueAtTime(from, t);
  osc.frequency.exponentialRampToValueAtTime(to, t + duration);
  volume.gain.setValueAtTime(.07, t);
  volume.gain.exponentialRampToValueAtTime(.001, t + duration);
  osc.connect(volume).connect(audio.destination);
  osc.start(t);
  osc.stop(t + duration);
}

function updateHud() {
  ui.route.textContent = String(index + 1) + " / " + routes.length;
  ui.coins.textContent = String(score).padStart(2, "0");
  ui.hearts.textContent = modelTest ? "∞" : hearts;
}

function cameraTarget(x) {
  return clamp(x - Math.min(260, W * .36), 0, Math.max(0, level.width - W));
}

function resizeViewport() {
  const { clientWidth, clientHeight } = ui.world;
  if (!clientWidth || !clientHeight) return;
  const width = Math.max(1, Math.round(H * clientWidth / clientHeight));
  if (width === W) return;
  ui.world.width = W = width;
  if (player) camera = cameraTarget(player.x);
}

function makePlayer(x) {
  return { x, y:FLOOR-41, w:29, h:41, vx:0, vy:0, dir:1, grounded:true, grace:.09, immune:0, ride:null };
}

function respawn(x) {
  player = makePlayer(x);
  camera = cameraTarget(x);
}

function shuttlePosition(platform) {
  const fraction = (1 - Math.cos(platform.elapsed / platform.period * 2 * Math.PI)) / 2;
  return platform.left + (platform.right - platform.left) * fraction;
}

function chooseSeed(recording = false) {
  const fixed = new URLSearchParams(location.search).get("seed");
  if (!recording && fixed !== null && /^\d+$/.test(fixed) && Number(fixed) <= 0xffffffff && !BENCHMARK_SEEDS.has(Number(fixed))) return Number(fixed);
  const values = new Uint32Array(1);
  function draw() {
    do crypto.getRandomValues(values); while (BENCHMARK_SEEDS.has(values[0]) || (recording && gameRecorder.usedSeed(values[0])));
    return values[0];
  }
  let seed = draw();
  try {
    const key = "mossbound-last-opening-trap";
    const previous = localStorage.getItem(key);
    while (String(seed % TRAP_KINDS.length) === previous) seed = draw();
    localStorage.setItem(key, String(seed % TRAP_KINDS.length));
  } catch {
    // File previews may disable local storage.
  }
  return seed;
}

function varyRoute(route, seed, routeIndex, round) {
  let state = (seed ^ Math.imul(routeIndex + 1, 0x9e3779b9) ^ Math.imul(round, 0x85ebca6b)) >>> 0;
  function next() {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  }
  const shift = () => Math.floor(next() * 49) - 24;
  const land = route.land.map(section => [...section]);
  for (let i = 0; i < land.length - 1; i++) {
    const left = land[i], right = land[i + 1];
    const originalGap = right[0] - left[1];
    // Long gaps use moving platforms, whose travel distances depend on these edges.
    if (originalGap >= 180) continue;
    const checkpointEdge = right[0] <= route.marker && route.marker < right[1] ? route.marker - 8 : Infinity;
    const end = Math.min(left[1] + shift(), checkpointEdge - 35);
    const start = right[0] + shift();
    left[1] = end;
    right[0] = clamp(start, end + 35, Math.min(end + 180, checkpointEdge));
  }
  const patrol = route.patrol.map(([left, right]) => {
    const section = route.land.findIndex(([start, end]) => start <= left && left < end);
    const [start, end] = land[section];
    const from = Math.max(start, left);
    const to = Math.min(end - BUG_WIDTH, right);
    return [from, to, from + (to - from) * (.12 + .76 * next()), next() < .5 ? -1 : 1];
  });
  const offset = next() * 6;
  const shuttles = route.shuttles?.map(spec => ({
    ...spec, phase: ((spec.phase ?? 0) + offset / spec.period) % 1,
  }));
  return { ...route, land, patrol, shuttles };
}

const courseSections = [
  [[0,400,715], [0,715,1280], [0,1280,1800], [0,1800,2400], [1,0,645], [1,1430,1715], [2,635,1040]],
  [[0,715,1280], [0,1280,1800], [1,0,645], [1,645,1430], [1,1430,1715], [1,2540,2870], [2,635,1040]],
  [[0,1800,2400], [1,645,1430], [1,2540,2870], [2,0,635], [2,635,1040], [2,1040,1540], [2,1540,1795], [2,2780,3220]],
];
const bridgeSections = [[1,1715,2540], [2,1795,2780]];

function buildCourse(seed, routeIndex, round) {
  let state = (seed ^ Math.imul(routeIndex + 1, 0x6a09e667) ^ Math.imul(round, 0x85ebca6b)) >>> 0;
  function random() {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  }

  const pool = [...courseSections[routeIndex]];
  const count = 3 + Math.floor(random() * (routeIndex ? 2 : 3));
  const sections = Array.from({ length: count }, () => pool.splice(Math.floor(random() * pool.length), 1)[0]);
  if (routeIndex) {
    const bridge = routeIndex === 1 ? bridgeSections[0] : bridgeSections[Math.floor(random() * bridgeSections.length)];
    sections.splice(Math.floor(random() * (sections.length + 1)), 0, bridge);
  }
  const course = {
    colors: routes[routeIndex].colors,
    land: [], ledges: [], patrol: [], spikes: [], shuttles: [],
  };

  function addGround(from, to) {
    if (from >= to) return;
    const previous = course.land.at(-1);
    if (previous && previous[1] === from) previous[1] = to;
    else course.land.push([from, to]);
  }

  let x = 0;
  for (const [i, [source, from, to]] of sections.entries()) {
    const runway = i === 0 ? 180 : 88 + Math.floor(random() * 71);
    addGround(x, x + runway);
    if (i === Math.floor(sections.length / 2)) course.marker = x + Math.floor(runway / 2);
    x += runway;
    const route = routes[source];
    const offset = x - from;
    for (const [left, right] of route.land) {
      addGround(Math.max(left, from) + offset, Math.min(right, to) + offset);
    }
    for (const [left, y, w] of route.ledges) {
      if (from <= left && left < to) course.ledges.push([left + offset, y, w]);
    }
    for (const [left, right] of route.patrol) {
      if (left < from || left >= to) continue;
      const start = left + (right - left) * (.12 + .76 * random());
      course.patrol.push([left + offset, right + offset, start + offset, random() < .5 ? -1 : 1]);
    }
    for (const [left, w] of route.spikes ?? []) {
      if (from <= left && left < to) course.spikes.push([left + offset, w]);
    }
    const timeOffset = random() * 6;
    for (const platform of route.shuttles ?? []) {
      if (platform.left < from || platform.left >= to) continue;
      course.shuttles.push({
        ...platform,
        left: platform.left + offset,
        right: platform.right + offset,
        phase: ((platform.phase ?? 0) + timeOffset / platform.period) % 1,
      });
    }
    x += to - from;
  }
  course.end = x + 100;
  course.width = x + 250;
  addGround(x, course.width);
  return course;
}

function generateCourse(seed, routeIndex, round, version) {
  const varied = version >= 5;
  const withTraps = version >= 6;
  let state = (seed ^ Math.imul(routeIndex + 1, 0x9e3779b9) ^ Math.imul(round, 0x85ebca6b)) >>> 0;
  function between(min, max) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return min + Math.floor(state / 0x100000000 * (max - min + 1));
  }

  const course = {
    colors: routes[routeIndex].colors,
    land: [[0, varied ? between(155, 795) : between(250, 430)]], ledges: [], patrol: [], spikes: [], shuttles: [],
  };
  const count = varied ? between(3 + routeIndex, 9 + routeIndex) : between(4 + routeIndex, 7 + routeIndex);
  if (varied) scatterHazards(course, 150, course.land[0][1] - 76, routeIndex, between);
  for (let i = 0; i < count; i++) {
    const approach = course.land.at(-1);
    const edge = approach[1];
    const checkpointRun = i === Math.floor(count / 2) - 1;
    const last = i === count - 1;
    let runway;
    if (!varied) runway = between(210, 420);
    else if (withTraps && (last || i === count - 2)) runway = between(320, 450);
    else if (checkpointRun || last) runway = between(220, 450);
    else {
      const size = between(0, 2);
      if (size === 0) runway = between(105, 170);
      else if (size === 1) runway = between(200, 340);
      else runway = between(380, 680);
    }
    let landing, ledge, shuttle, upperLedge;
    for (let attempt = 0; attempt < 10; attempt++) {
      const kind = between(0, varied ? 14 : 9);
      ledge = shuttle = upperLedge = undefined;
      let start = edge + (varied ? between(45, 195) : between(65 + routeIndex * 15, 145 + routeIndex * 17));
      if (varied && kind >= 11) {
        const firstX = edge + between(50, 106);
        const firstWidth = between(76, 115);
        const secondX = firstX + firstWidth + between(47, 102);
        const secondWidth = between(75, 112);
        const lower = FLOOR - between(30, 58);
        const higher = FLOOR - between(65, 93);
        const ascending = between(0, 1);
        ledge = [firstX, ascending ? lower : higher, firstWidth];
        upperLedge = [secondX, ascending ? higher : lower, secondWidth];
        start = secondX + secondWidth + between(54, 106);
      } else if (kind >= 5) {
        const x = edge + between(62, 119);
        const y = FLOOR - between(36, 80 + routeIndex * 6);
        const w = between(75, 116);
        if ((varied || routeIndex > 0) && kind >= 8) {
          const travel = between(16, 40);
          shuttle = { left: x, right: x + travel, y, w, period: between(36, 58) / 10, phase: between(0, 999) / 1000 };
          start = shuttle.right + w + between(48, 105);
        } else {
          ledge = [x, y, w];
          start = x + w + between(52, 123);
        }
      }
      landing = [start, start + runway];
      if (canCross(approach, landing, ledge, shuttle, upperLedge)) break;
      landing = undefined;
    }
    if (!landing) {
      ledge = shuttle = upperLedge = undefined;
      const start = edge + 90;
      landing = [start, start + runway];
      if (!canCross(approach, landing)) throw new Error("Invalid fallback jump");
    }
    course.land.push(landing);
    if (ledge) course.ledges.push(ledge);
    if (upperLedge) course.ledges.push(upperLedge);
    if (shuttle) course.shuttles.push(shuttle);

    if (checkpointRun) {
      course.marker = landing[0] + 75;
    } else if (!last && varied) {
      scatterHazards(course, landing[0] + 65, landing[1] - 70, routeIndex, between);
    } else if (!last) {
      const hazard = between(0, 9);
      if (routeIndex > 0 && hazard <= 1) {
        course.spikes.push([landing[0] + between(76, runway - 114), between(24, 43)]);
      } else if (hazard <= 7) {
        const left = landing[0] + between(62, Math.min(126, runway - 137));
        const right = Math.min(landing[1] - BUG_WIDTH - 62, left + between(40, 95));
        course.patrol.push([left, right, between(left, right), between(0, 1) ? 1 : -1]);
      }
    }
  }

  course.width = course.land.at(-1)[1];
  course.end = course.width - 85;
  if (withTraps) {
    const openingKind = version >= 7 ? TRAP_KINDS[(seed + routeIndex + round) % TRAP_KINDS.length] : undefined;
    placeTraps(course, routeIndex, between, openingKind, version >= 8);
  }
  return course;
}

function scatterHazards(course, start, end, routeIndex, between) {
  for (let x = start; x < end - 86; x += 165) {
    const right = Math.min(x + 145, end);
    const kind = between(0, 9);
    if (routeIndex && kind <= 1) {
      course.spikes.push([between(x + 12, right - 43), between(22, 43)]);
    } else if (kind <= 6) {
      const left = between(x, right - 64);
      const limit = right - BUG_WIDTH;
      course.patrol.push([left, limit, between(left, limit), between(0, 1) ? 1 : -1]);
    }
  }
}

function placeTraps(course, routeIndex, between, openingKind, moreClearance) {
  const slots = [];
  for (const [i, [start, end]] of course.land.entries()) {
    if (start <= course.marker && course.marker < end) continue;
    const margin = moreClearance ? 95 : 65;
    const from = i === 0 ? 150 : start + margin;
    const to = end - (i === course.land.length - 1 ? 115 : margin);
    for (let x = from; x + 90 <= to; x += 170) {
      slots.push([x, Math.min(x + 130, to)]);
    }
  }

  const kinds = openingKind ? TRAP_KINDS : TRAP_KINDS.slice(0, 3);
  const count = between(2, Math.min(slots.length, (openingKind ? 8 : 5) + routeIndex));
  const traps = [];
  const occupied = [];
  let bag = [];
  for (let i = 0; i < count; i++) {
    const available = i === 0 ? Math.min(3, slots.length) : slots.length;
    const first = i === 0 && openingKind;
    const [from, to] = slots.splice(first ? 0 : between(0, available - 1), 1)[0];
    if (!bag.length) bag = [...kinds];
    const kind = bag.splice(first ? bag.indexOf(openingKind) : between(0, bag.length - 1), 1)[0];
    const gentleSwing = moreClearance && kind === "pendulum";
    const w = gentleSwing ? between(24, 32) : between(26, 43);
    const moving = kind === "sliding" || kind === "pendulum";
    const left = between(from + 5, to - w - (moving ? 28 : 6));
    const right = moving ? between(left + 22, gentleSwing ? Math.min(left + 30, to - w) : to - w) : left;
    const period = (gentleSwing ? between(380, 540) :
      between(openingKind ? 185 : 230, openingKind ? 550 : 450)) / 100;
    const trap = { kind, left, right, w, period, phase: between(0, 999) / 1000 };
    if (gentleSwing) {
      trap.clearance = 14;
      trap.arcHeight = 126;
    }
    if (kind === "burst") {
      trap.bursts = between(1, 3);
      trap.peak = between(36, 65);
    }
    if (kind === "triggered") trap.triggerDistance = between(65, 105);
    traps.push(trap);
    occupied.push([from - 18, to + 18]);
  }

  const clear = (left, right) => occupied.every(([from, to]) => right <= from || left >= to);
  course.patrol = course.patrol.filter(([left, right]) => clear(left, right + BUG_WIDTH));
  course.spikes = course.spikes.filter(([left, w]) => clear(left, left + w));
  course.traps = traps;
}

function createTrap(spec) {
  const trap = { ...spec, elapsed: spec.kind === "triggered" ? null : spec.phase * spec.period };
  stepTrap(trap, 0);
  return trap;
}

function stepTrap(trap, dt, player) {
  if (trap.kind === "triggered") {
    const center = player?.x + player?.w / 2;
    const nearby = Number.isFinite(center) && Math.abs(center - trap.left - trap.w / 2) <= trap.triggerDistance;
    if (nearby && !trap.nearby && trap.elapsed === null) trap.elapsed = 0;
    trap.nearby = nearby;
    if (trap.elapsed !== null) {
      trap.elapsed += dt;
      if (trap.elapsed >= trap.period) trap.elapsed = null;
    }
  } else {
    trap.elapsed = (trap.elapsed + dt) % trap.period;
  }
  const phase = (trap.elapsed ?? 0) / trap.period;
  trap.x = trap.left;
  if (trap.kind === "retracting") {
    const rise = clamp(Math.min((phase - .33) / .12, (.84 - phase) / .16), 0, 1);
    trap.h = Math.round(22 * rise);
    trap.y = FLOOR - trap.h;
    trap.warning = phase >= .23 && phase < .45;
  } else if (trap.kind === "sliding") {
    trap.x += (trap.right - trap.left) * (1 - Math.cos(phase * 2 * Math.PI)) / 2;
    trap.h = 18;
    trap.y = FLOOR - trap.h;
  } else if (trap.kind === "pendulum") {
    const angle = 1.1 * Math.sin(phase * Math.PI * 2);
    trap.x += (trap.right - trap.left) * (1 + Math.sin(angle) / Math.sin(1.1)) / 2;
    trap.h = 28;
    trap.y = FLOOR - trap.h - (trap.clearance ?? 0) - Math.round((trap.arcHeight ?? 86) * (1 - Math.cos(angle)));
  } else if (trap.kind === "burst") {
    const pulse = phase * trap.bursts % 1;
    const height = clamp(Math.min((pulse - .27) / .1, (.76 - pulse) / .16), 0, 1);
    trap.h = Math.round(trap.peak * height);
    trap.y = FLOOR - trap.h;
    trap.warning = pulse >= .16 && pulse < .37;
  } else if (trap.kind === "triggered") {
    const fall = clamp(Math.min((phase - .14) / .16, (.78 - phase) / .24), 0, 1);
    trap.h = 40;
    trap.y = FLOOR - 148 + Math.round(108 * fall);
    trap.warning = trap.elapsed !== null && phase < .3;
  } else {
    const fall = clamp(Math.min((phase - .37) / .15, (.93 - phase) / .20), 0, 1);
    trap.h = 40;
    trap.y = FLOOR - 148 + Math.round(108 * fall);
    trap.warning = phase >= .25 && phase < .52;
  }
}

function canCross(approach, landing, ledge, shuttle, upperLedge) {
  const solids = [groundTile(approach), groundTile(landing)];
  if (ledge) solids.push(ledgeTile(ledge));
  if (upperLedge) solids.push(ledgeTile(upperLedge));
  const offsets = [22, 40, 64];
  const phases = shuttle ? [shuttle.phase, 0, 1 / 3, 2 / 3] : [0];

  return phases.every(phase => offsets.some(launch => {
    const platform = shuttle ? createShuttle({ ...shuttle, phase }) : null;
    const moving = platform ? [platform] : [];
    const p = makePlayer(approach[1] - launch);
    p.vx = 307;
    let queued = .12;
    let secondJump = false, thirdJump = false;

    for (let frame = 0; frame < (upperLedge ? 330 : 210); frame++) {
      stepShuttles(moving, STEP);
      const bridgeY = platform?.y ?? ledge?.[1];
      const bridgeRight = platform ? platform.x + platform.w : ledge ? ledge[0] + ledge[2] : 0;
      if (!secondJump && p.grounded && p.y + p.h === bridgeY && p.x >= bridgeRight - 48) {
        queued = .12;
        secondJump = true;
      }
      if (!thirdJump && upperLedge && p.grounded && p.y + p.h === upperLedge[1] &&
          p.x >= upperLedge[0] + upperLedge[2] - 48) {
        queued = .12;
        thirdJump = true;
      }
      ({ queued } = movePlayer(p, solids, moving, landing[1], 1, true, queued, STEP));
      if (p.grounded && p.y + p.h === FLOOR && p.x >= landing[0] + 4) return true;
      if (p.y > H + 35) return false;
    }
    return false;
  }));
}

function groundTile([x, end]) {
  return { x, y: FLOOR, w: end - x, h: H - FLOOR, ground: true };
}

function ledgeTile([x, y, w]) {
  return { x, y, w, h: 17 };
}

function createShuttle(spec) {
  const platform = { ...spec, elapsed: spec.period * (spec.phase ?? 0), dx: 0 };
  platform.x = shuttlePosition(platform);
  return platform;
}

function stepShuttles(platforms, dt) {
  for (const platform of platforms) {
    platform.elapsed = (platform.elapsed + dt) % platform.period;
    const nextX = shuttlePosition(platform);
    platform.dx = nextX - platform.x;
    platform.x = nextX;
  }
}

function load(n) {
  index = n;
  level = routes[n];
  if (layoutVersion === 1) level = varyRoute(level, layoutSeed, n, layoutRound);
  if (layoutVersion === 2 || layoutVersion === 3) level = buildCourse(layoutSeed, n, layoutRound);
  if (layoutVersion >= 4) level = generateCourse(layoutSeed, n, layoutRound, layoutVersion);
  hearts = 3;
  checkpoint = false;
  safeReturnX = 69;
  tiles = [...level.land.map(groundTile), ...level.ledges.map(ledgeTile)];
  shuttles = (level.shuttles ?? []).map(createShuttle);
  spikes = (level.spikes ?? []).map(([x,w]) => ({ x, y:FLOOR-16, w, h:16 }));
  traps = (level.traps ?? []).map(createTrap);
  gems = [];
  for (const tile of tiles) {
    const count = tile.ground ? Math.min(4, Math.floor((tile.w-63)/27)) : Math.floor((tile.w-10)/25);
    for (let i=0; i<count; i++) {
      gems.push({x:tile.x+(tile.ground ? 75 : 12)+i*26, y:tile.y-34, w:15, h:20});
    }
  }
  enemies = level.patrol.map(([left, right, x = (left + right) / 2, dir], i) => ({
    x, y:FLOOR-22, w:BUG_WIDTH, h:22, left, right, dir: dir ?? (i % 2 ? 1 : -1),
  }));
  sparks = [];
  respawn(69);
  updateHud();
}

function show(next, title, button, callback) {
  if (next !== "playing") {
    gameRecorder.pause();
    if (gameRecorder.enabled) keys.clear();
  }
  mode = next;
  action = callback;
  queuedJump = 0;
  touches.clear();
  ui.panel.hidden = next === "playing";
  ui.hud.hidden = false;
  ui.touch.hidden = next !== "playing";
  ui.pause.hidden = next !== "playing" && next !== "paused";
  const paused = next === "paused";
  ui.pauseSymbol.textContent = paused ? "▶" : "Ⅱ";
  ui.pause.setAttribute("aria-label", paused ? "继续" : "暂停");
  ui.pause.title = paused ? "继续" : "暂停";
  if (next === "playing") {
    if (document.activeElement === ui.primary) ui.primary.blur();
    return;
  }
  ui.panel.classList.add("center");
  ui.title.textContent = title;
  ui.primary.textContent = button;
  ui.primary.focus();
}

function enableModelTest() { modelTest = true; }
function play() { show("playing"); }
function start(seed = chooseSeed(gameRecorder.enabled), version = seed === null ? 0 : 8) {
  layoutSeed = seed;
  layoutVersion = version;
  layoutRound = 0;
  score = bank = 0;
  load(0);
  if (gameRecorder.enabled && !BENCHMARK_SEEDS.has(seed)) {
    keys.clear();
    gameRecorder.begin(seed, version);
  }
  play();
}
function nextRecording(reason) {
  gameRecorder.end(reason);
  start();
}
function restart() {
  if (gameRecorder.enabled) return nextRecording("restart");
  score = bank;
  load(index);
  play();
}
function pause() {
  if (mode === "playing") show("paused","已暂停","继续",play);
  else if (mode === "paused") play();
}
function finish() {
  tone(440,550,.16);
  tone(660,880,.24,.13);
  bank = score;
  const { vx, dir } = player;
  const next = (index + 1) % routes.length;
  if (next === 0 && gameRecorder.enabled) return nextRecording("cleared");
  if (next === 0) layoutRound++;
  load(next);
  player.vx = vx;
  player.dir = dir;
}

function burst(x,y,color,count=8) {
  for (let i=0; i<count; i++) {
    const a = Math.PI*2*i/count;
    sparks.push({x,y,color,life:.38,vx:Math.cos(a)*118,vy:Math.sin(a)*95-65});
  }
}

function hurt(fall) {
  tone(155,60,.22);
  if (gameRecorder.enabled && (fall || hearts <= 1)) {
    if (gameRecorder.death(index + 1)) {
      nextRecording("dead");
    } else {
      hearts = Math.max(1, hearts - 1);
      updateHud();
      respawn(checkpoint ? level.marker : 69);
      queuedJump = 0;
      player.immune = 1.25;
    }
    return;
  }
  if (!modelTest) {
    hearts--;
    updateHud();
    if (!hearts) {
      show("lost","游戏结束","重试",restart);
      return;
    }
  }
  if (fall) {
    respawn(modelTest ? safeReturnX : checkpoint ? level.marker : 69);
    if (modelTest) queuedJump = 0;
  } else {
    player.vx = -player.dir*240;
    player.vy = -260;
    player.grounded = false;
    player.grace = 0;
    player.ride = null;
  }
  player.immune = 1.25;
}

function movePlayer(p, solids, platforms, width, move, jumpHeld, queued, dt) {
  p.grace = p.grounded ? .09 : Math.max(0,p.grace-dt);
  queued = Math.max(0,queued-dt);
  const acceleration = (move ? 2300 : 2750)*dt;
  p.vx += clamp(move*307-p.vx,-acceleration,acceleration);
  if (move) p.dir = move;
  const jumped = Boolean(queued && p.grace);
  if (jumped) {
    p.vy = -600;
    p.grace = queued = 0;
    p.grounded = false;
  }
  p.vy = Math.min(900,p.vy + (jumpHeld || p.vy > -255 ? 1570 : 3650)*dt);
  const horizontal = p.vx * dt + (p.ride?.dx ?? 0);
  p.x = clamp(p.x + horizontal, 0, width - p.w);
  p.ride = null;
  for (const tile of solids) {
    if (!overlap(p,tile)) continue;
    p.x = horizontal > 0 ? tile.x-p.w : tile.x+tile.w;
    p.vx = 0;
  }
  const oldBottom = p.y+p.h;
  p.y += p.vy*dt;
  p.grounded = false;
  for (const tile of solids) {
    if (!overlap(p,tile)) continue;
    p.grounded = p.vy > 0;
    p.y = p.grounded ? tile.y-p.h : tile.y+tile.h;
    p.vy = 0;
  }
  // Shuttles support the courier from above and let jumps pass through from below.
  if (p.vy > 0) {
    for (const platform of platforms) {
      const above = oldBottom <= platform.y && p.y + p.h >= platform.y;
      const across = p.x < platform.x + platform.w && p.x + p.w > platform.x;
      if (!above || !across) continue;
      p.y = platform.y - p.h;
      p.vy = 0;
      p.grounded = true;
      p.ride = platform;
      break;
    }
  }
  return { oldBottom, jumped, queued };
}

function rememberSafeLanding(p) {
  if (!p.grounded || p.y + p.h !== FLOOR || p.immune) return;
  const ground = tiles.find(tile => {
    if (!tile.ground) return false;
    const margin = Math.min(40, (tile.w - p.w) / 3);
    return p.x >= tile.x + margin && p.x + p.w <= tile.x + tile.w - margin;
  });
  if (!ground) return;
  const near = (left, right) => p.x < right + 12 && p.x + p.w > left - 12;
  if (spikes.some(spike => near(spike.x, spike.x + spike.w)) ||
      traps.some(trap => near(trap.left, trap.right + trap.w)) ||
      enemies.some(enemy => !enemy.stomped && near(enemy.left, enemy.right + enemy.w))) return;
  safeReturnX = p.x;
}

function tick(dt) {
  const p = player;
  stepShuttles(shuttles, dt);
  for (const trap of traps) stepTrap(trap, dt, p);
  p.immune = Math.max(0, p.immune - dt);
  const move = Number(held("right")) - Number(held("left"));
  const jumpX = p.x + 14, jumpY = p.y + p.h;
  const { oldBottom, jumped, queued } = movePlayer(p, tiles, shuttles, level.width, move, held("jump"), queuedJump, dt);
  queuedJump = queued;
  if (jumped) {
    burst(jumpX, jumpY, "#ead6ab", 5);
    tone(255, 490, .17);
  }
  if (p.y > H+35) {
    hurt(true);
    return;
  }
  for (const gem of gems) {
    if (gem.taken || !overlap(p,gem)) continue;
    gem.taken = true;
    score++;
    updateHud();
    burst(gem.x+7,gem.y+10,"#ffd572",6);
    tone(675,1020);
  }
  if (!p.immune && (spikes.some(spike => overlap(p, spike)) ||
      traps.some(trap => trap.h > 3 && overlap(p, trap)))) {
    hurt(false);
    if (mode !== "playing" || player !== p) return;
  }
  for (const bug of enemies) {
    if (bug.stomped) continue;
    bug.x += bug.dir*(66+index*12)*dt;
    if (bug.x < bug.left || bug.x > bug.right) {
      bug.x = clamp(bug.x,bug.left,bug.right);
      bug.dir *= -1;
    }
    if (!overlap(p,bug)) continue;
    if (p.vy > 0 && oldBottom <= bug.y+4) {
      bug.stomped = true;
      p.vy = -385;
      p.y = bug.y-p.h;
      burst(bug.x+17,bug.y+6,"#e39e70");
      tone(220,440);
    } else if (!p.immune) {
      hurt(false);
      if (mode !== "playing" || player !== p) return;
    }
  }
  if (modelTest) rememberSafeLanding(p);
  if (!checkpoint && Math.abs(p.x-level.marker)<115 && p.grounded && p.y===FLOOR-p.h) {
    checkpoint = true;
    burst(level.marker+10,FLOOR-64,"#baf4a5",13);
    tone(380,710,.23);
  }
  if (p.x >= level.end && p.grounded) {
    finish();
    return;
  }
  camera += (cameraTarget(p.x)-camera)*dt*7;
  for (const spark of sparks) {
    spark.life -= dt;
    spark.x += spark.vx*dt;
    spark.y += spark.vy*dt;
    spark.vy += 340*dt;
  }
  sparks = sparks.filter(spark => spark.life > 0);
}

function rect(x,y,w,h,color) {
  ctx.fillStyle = color;
  ctx.fillRect(Math.round(x),Math.round(y),Math.ceil(w),Math.ceil(h));
}
function poly(color,points) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(...points[0]);
  for (const point of points.slice(1)) ctx.lineTo(...point);
  ctx.closePath();
  ctx.fill();
}
function rand(i) {
  const n = Math.sin(i*127.1+311.7)*43758.5453;
  return n-Math.floor(n);
}
function pine(x,b,s,color) {
  const y = b-s;
  poly(color,[[x,b-s],[x+s*.16,y+s*.35],[x+s*.11,y+s*.35],[x+s*.29,y+s*.65],
    [x+s*.22,y+s*.65],[x+s*.38,b-s*.12],[x+s*.06,b-s*.12],[x+s*.06,b],
    [x-s*.06,b],[x-s*.06,b-s*.12],[x-s*.38,b-s*.12],[x-s*.22,y+s*.65],
    [x-s*.29,y+s*.65],[x-s*.11,y+s*.35],[x-s*.16,y+s*.35]]);
}
function landscape() {
  const colors = routes[0].colors;
  const sky = ctx.createLinearGradient(0, 0, 0, H);
  sky.addColorStop(0, colors[0]);
  sky.addColorStop(1, colors[1]);
  rect(0, 0, W, H, sky);
  const sunX = W * .777;
  for (let y = -56; y < 56; y += 4) {
    const w = Math.floor(Math.sqrt(56 * 56 - y * y) / 4) * 4;
    rect(sunX - w, 137 + y, w * 2, 4, "#fff0ae");
  }
  for (let i = 0; i < 48; i++) {
    const x = rand(i + 13) * (W + 120);
    const size = i % 7 ? 2 : 4;
    rect(x, 24 + rand(i + 213) * 320, size, size, "#fff0b67c");
  }
  for (let i = -1; i < Math.ceil(W / 235) + 2; i++) {
    const x = i * 235;
    const h = rand(i + 30) * 109;
    poly(colors[2], [[x - 75, 490], [x + 96, 198 + h], [x + 164, 256 + h * .75], [x + 322, 490]]);
  }
  for (let i = -1; i < Math.ceil(W / 83) + 2; i++) pine(i * 83, 480, 103 + rand(i + 61) * 139, colors[3]);
  for (let i = -1; i < Math.ceil(W / 95) + 2; i++) pine(i * 95, 515, 87 + rand(i + 91) * 115, colors[4]);
}

function terrain({x,y,w,h,ground},c) {
  rect(x,y,w,h,c[6]);
  rect(x,y,w,ground ? 7 : 5,c[5]);
  rect(x,y+h-3,w,3,c[7]);
  for (let i=0; i<w; i+=14) {
    rect(x+i,y+5,Math.min(w-i,6),4+rand(x+i)*6,c[5]);
    if (!ground) continue;
    rect(x+i,y+13+rand(x+i+5)*(h-18),Math.min(w-i,4+rand(i)*8),3,c[7]);
    if (i%42===0) {
      rect(x+i+2,y-8,2,8,c[5]);
      rect(x+i+5,y-4,3,4,c[5]);
    }
  }
}

function drawSpikes({ x, y, w, h }) {
  const count = Math.round(w / 11);
  const step = w / count;
  for (let i=0; i<count; i++) {
    const left = x + i * step;
    const mid = left + step / 2;
    poly("#f4aba7", [[left,y+h],[mid,y],[left+step,y+h]]);
    poly("#9a576b", [[mid,y],[left+step,y+h],[mid,y+h]]);
  }
  rect(x,y+h-2,w,2,"#703f58");
}

function drawTrap(trap) {
  const { kind, x, y, w, h, left, right, warning } = trap;
  if (kind === "pendulum") {
    const pivot = (left + right + w) / 2;
    poly("#82696f", [[pivot - 2, FLOOR - 156], [pivot + 2, FLOOR - 156],
      [x + w / 2 + 2, y + h / 2], [x + w / 2 - 2, y + h / 2]]);
    poly("#c894a0", [[x + 5, y], [x + w - 5, y], [x + w, y + 6], [x + w, y + h - 6],
      [x + w - 5, y + h], [x + 5, y + h], [x, y + h - 6], [x, y + 6]]);
    rect(x + 6, y + 6, w - 12, 6, "#76465e");
    return;
  }
  if (kind === "burst") {
    rect(left - 3, FLOOR - 4, w + 6, 5, warning ? "#ffd36b" : "#70465a");
    if (h > 3) {
      poly("#ed7b42", [[x, FLOOR], [x + w * .12, y + h * .24], [x + w * .42, y],
        [x + w * .7, y + h * .34], [x + w, FLOOR]]);
      poly("#ffd575", [[x + w * .25, FLOOR], [x + w * .5, y + h * .31], [x + w * .77, FLOOR]]);
    }
    return;
  }
  if (kind === "crusher" || kind === "triggered") {
    rect(x + w / 2 - 2, FLOOR - 172, 4, y - (FLOOR - 172), "#8c6865");
    rect(x, y, w, h, "#654b52");
    rect(x + 3, y + 3, w - 6, 6, "#a88982");
    rect(x + 3, y + 16, w - 6, 5, warning ? "#f8bc62" : kind === "triggered" ? "#79bca1" : "#9b6e65");
    rect(x + 2, y + h - 8, w - 4, 6, "#bf7f7d");
    return;
  }
  rect(left - 3, FLOOR - 3, right - left + w + 6, 4, "#70465a");
  if (warning) rect(left + 3, FLOOR - 5, w - 6, 3, "#ffd36b");
  if (h > 3) drawSpikes(trap);
}

function drawShuttle({ x, y, w, left, right }) {
  const start = left + w / 2;
  const end = right + w / 2;
  rect(start, y + 9, end - start, 2, "#e9e0b269");
  for (const stop of [start, end]) {
    rect(stop - 2, y + 6, 4, 8, "#efdda782");
  }
  rect(x, y, w, 15, "#373441");
  rect(x, y, w, 4, "#ffe099");
  rect(x + 3, y + 4, w - 6, 8, "#aa7759");
  rect(x + 4, y + 5, 3, 5, "#ffe099");
  rect(x + w - 7, y + 5, 3, 5, "#ffe099");
  const center = x + w / 2;
  poly("#ffe7ad", [[center - 16, y + 8], [center - 9, y + 4], [center - 9, y + 12]]);
  poly("#ffe7ad", [[center + 16, y + 8], [center + 9, y + 4], [center + 9, y + 12]]);
}

function amber(x,y,i) {
  const w=3+Math.abs(Math.sin(time*3.5+i*.49))*6;
  x+=7; y+=10+Math.sin(time*4+i*.57)*2;
  poly("#ad682d",[[x,y-10],[x+w,y],[x,y+11],[x-w,y]]);
  poly("#ffd775",[[x,y-9],[x+w-1,y-1],[x,y+7],[x-w+1,y-1]]);
  rect(x-1,y-5,2,5,"#fff2bf");
}

function courier(x,y,dir,scale=1,run=false,air=false) {
  ctx.save();
  ctx.translate(Math.round(x+(dir<0 ? 29*scale : 0)),Math.round(y));
  ctx.scale(dir*scale,scale);
  const ink="#322d38", cloth="#77a96d";
  const stride=run ? Math.round(Math.sin(time*22)*4) : 0;
  rect(4,4,22,16,ink);
  rect(8,1,15,5,ink);
  rect(7,5,17,12,"#ded8a5");
  rect(10,4,13,5,"#fff0c1");
  rect(9,0,9,5,"#529069");
  rect(14,-4,7,5,"#abd180");
  rect(24,12,5,6,ink);
  rect(17,10,4,5,"#4d3a3e");
  rect(20,16,7,3,"#dea382");
  rect(7,18,19,18,ink);
  rect(9,20,14,13,cloth);
  rect(5,18,22,5,"#d87358");
  rect(-6-Math.abs(stride),20,14+Math.abs(stride),4,"#f39d65");
  rect(0,24,10,12,ink);
  rect(1,26,8,8,"#bd8257");
  rect(2,27,6,4,"#efd19b");
  rect(14,25,9,9,"#b98648");
  rect(16,27,6,4,"#f3db9e");
  rect(7+stride,air ? 32 : 35,8,6,ink);
  rect(19-stride,air ? 34 : 36,8,5,ink);
  rect(8+stride,air ? 32 : 35,6,3,"#ead0a1");
  rect(20-stride,air ? 34 : 36,6,3,"#ead0a1");
  ctx.restore();
}

function beetle({x,y,dir}) {
  const stride=Math.floor(time*13+x*.03)%2*3;
  rect(x+1,y+10,32,9,"#43303b");
  rect(x+5,y+4,25,14,"#a76055");
  rect(x+9,y+1,15,6,"#d99872");
  rect(x+15,y+4,4,13,"#80434d");
  rect(x+(dir>0 ? 25 : 6),y+9,4,3,"#fff1bd");
  rect(x+5+stride,y+18,6,4,"#322530");
  rect(x+23-stride,y+18,6,4,"#322530");
}

function office(x,y,s=1) {
  ctx.save();
  ctx.translate(x,y);
  ctx.scale(s,s);
  rect(12,-112,112,112,"#403438");
  rect(17,-107,102,105,"#b77052");
  for (let i=0;i<6;i++) rect(18,-100+i*16,100,2,"#8c534a");
  poly("#483741",[[0,-105],[66,-163],[135,-105]]);
  poly("#d68a62",[[8,-109],[66,-153],[127,-109]]);
  poly("#f2b982",[[12,-114],[66,-153],[115,-118],[65,-139]]);
  rect(49,-64,38,64,"#573e41");
  rect(55,-57,26,55,"#ecb473");
  rect(57,-57,19,32,"#ffda92");
  for (const left of [24,95]) {
    rect(left,-76,16,21,"#663f42");
    rect(left+3,-73,10,15,"#f8d489");
  }
  rect(51,-101,35,23,"#583e41");
  rect(56,-96,25,13,"#ffe2a7");
  poly("#bd8159",[[56,-95],[68,-88],[81,-95],[68,-91]]);
  ctx.restore();
}

function draw() {
  const c=level.colors;
  landscape();
  if (mode==="title") {
    terrain({x:0,y:479,w:W,h:61,ground:true},c);
    const scale = Math.min(1.2, W / 960);
    terrain({x:W*.594,y:397,w:W*.215,h:24},c);
    office(W*.832,479,1.02*scale);
    for (let i=0;i<4;i++) amber(W*.561+i*31*scale,319-i*15*scale,i);
    courier(W*.679,397-(109-Math.sin(time*2.3)*8)*scale,1,2.25*scale,false,true);
    return;
  }
  ctx.save();
  ctx.translate(-Math.round(camera),0);
  const visible=(x,w)=>x+w>=camera && x<=camera+W;
  for (const tile of tiles) if (visible(tile.x,tile.w)) terrain(tile,c);
  for (const platform of shuttles) {
    if (visible(platform.left, platform.right - platform.left + platform.w)) drawShuttle(platform);
  }
  for (const spike of spikes) if (visible(spike.x, spike.w)) drawSpikes(spike);
  for (const trap of traps) if (visible(trap.left, trap.right - trap.left + trap.w)) drawTrap(trap);
  if (visible(level.marker,44)) {
    const x=level.marker, y=FLOOR-79;
    rect(x,y,5,79,"#e4c69f");
    poly(checkpoint ? "#9bdd98" : "#e8a461",[[x+5,y+4],[x+44,y+9],[x+33,y+26],[x+5,y+24]]);
    rect(x+13,y+11,9,6,"#fff0c0");
  }
  if (visible(level.end-52,135)) office(level.end-52,FLOOR);
  gems.forEach((gem,i)=>{ if (!gem.taken && visible(gem.x,gem.w)) amber(gem.x,gem.y,i); });
  for (const bug of enemies) if (!bug.stomped && visible(bug.x,bug.w)) beetle(bug);
  if (!player.immune || Math.floor(player.immune*14)%2===0) {
    courier(player.x,player.y,player.dir,1,player.grounded && Math.abs(player.vx)>15,!player.grounded);
  }
  for (const spark of sparks) {
    ctx.globalAlpha=Math.min(1,spark.life*5);
    rect(spark.x,spark.y,4,4,spark.color);
  }
  ctx.restore();
}

function updateFullscreenControl() {
  const fullscreen = document.fullscreenElement === ui.game;
  ui.fullscreen.hidden = !document.fullscreenEnabled;
  ui.fullscreen.setAttribute("aria-pressed", String(fullscreen));
  ui.fullscreen.setAttribute("aria-label", fullscreen ? "退出全屏" : "全屏");
  ui.fullscreen.title = fullscreen ? "退出全屏 (F)" : "全屏 (F)";
}

async function toggleFullscreen() {
  if (!document.fullscreenEnabled) return;
  try {
    if (document.fullscreenElement === ui.game) await document.exitFullscreen();
    else await ui.game.requestFullscreen();
  } catch {
    updateFullscreenControl();
  }
}

document.addEventListener("fullscreenchange", updateFullscreenControl);
ui.fullscreen.addEventListener("click", toggleFullscreen);
updateFullscreenControl();
ui.primary.addEventListener("click", () => {
  unlockSound();
  if (mode === "title" && location.protocol === "file:") {
    window.alert("直接打开 HTML 不会录制。要保存截图和按键，请双击项目目录里的「启动录制版.bat」，然后点开始。");
  }
  if (mode === "title" && !document.fullscreenElement) toggleFullscreen();
  action();
});
ui.pause.addEventListener("click",pause);
ui.sound.addEventListener("click",()=>{
  muted=!muted;
  ui.sound.setAttribute("aria-label", muted ? "开启音效" : "静音");
  ui.sound.title = muted ? "开启音效" : "静音";
  ui.sound.setAttribute("aria-pressed",String(muted));
  unlockSound();
  tone(350,540);
});
window.addEventListener("keydown",event=>{
  const {code}=event;
  if (event.altKey || event.ctrlKey || event.metaKey) return;
  if (!event.repeat && code==="KeyF") toggleFullscreen();
  if (!event.repeat && (code==="Escape" || code==="KeyP")) pause();
  if (!event.repeat && code==="KeyR" && ["playing","paused","lost"].includes(mode)) restart();
  if (mode !== "playing") return;
  gameRecorder.key(code, true, event.repeat);
  if (gameRecorder.waiting) return;
  if (!Object.hasOwn(controls,code)) return;
  event.preventDefault();
  if (!event.repeat && !keys.has(code) && controls[code]==="jump") queuedJump=.12;
  keys.add(code);
});
window.addEventListener("keyup", ({code}) => {
  gameRecorder.key(code, false);
  keys.delete(code);
});
window.addEventListener("pagehide", () => gameRecorder.end("closed"));
window.addEventListener("resize", resizeViewport);
window.addEventListener("blur",()=>{
  keys.clear();
  touches.clear();
  if (mode==="playing") pause();
});
for (const button of ui.touch.querySelectorAll("button")) {
  button.addEventListener("pointerdown",event=>{
    event.preventDefault();
    button.setPointerCapture(event.pointerId);
    const key=button.dataset.key;
    if (key==="jump") queuedJump=.12;
    touches.set(event.pointerId,key);
  });
  for (const type of ["pointerup","pointercancel","lostpointercapture"]) {
    button.addEventListener(type,({pointerId})=>touches.delete(pointerId));
  }
}

let last=0, lag=0;
function frame(now) {
  const dt=last ? Math.min(.05,(now-last)/1000) : 0;
  last=now;
  if (mode==="title" || (mode==="playing" && !gameRecorder.waiting)) time+=dt;
  if (mode==="playing" && !gameRecorder.waiting) {
    lag+=dt;
    while (lag>=STEP && mode==="playing" && !gameRecorder.waiting) {
      tick(STEP);
      lag-=STEP;
    }
  } else lag=0;
  draw();
  if (mode === "playing" && gameRecorder.capture()) nextRecording("frame_limit");
  requestAnimationFrame(frame);
}
resizeViewport();
load(0);
requestAnimationFrame(frame);
