const fs = require("node:fs");
const path = require("node:path");
const readline = require("node:readline");
const vm = require("node:vm");

const root = path.resolve(__dirname, "../..");
const source = name => fs.readFileSync(path.join(root, name), "utf8");
const width = 640, height = 400;
const nodes = new Map();
function element(id) {
  if (!nodes.has(id)) nodes.set(id, {
    width: 960, height: 540, clientWidth: width, clientHeight: height,
    getContext: () => ({}), setAttribute() {}, addEventListener() {},
    querySelectorAll: () => [], focus() {}, blur() {}, classList: {add() {}},
  });
  return nodes.get(id);
}
const listeners = new Map();
const context = vm.createContext({
  structuredClone,
  document: {getElementById: element, addEventListener() {}},
  requestAnimationFrame() {},
  gameRecorder: {enabled: false, dagger: false, waiting: false, pause() {}, key() {}},
  KeyboardEvent: class { constructor(type, options) { this.type = type; Object.assign(this, options); }
    preventDefault() {} },
  addEventListener(type, handler) {
    if (!listeners.has(type)) listeners.set(type, []);
    listeners.get(type).push(handler);
  },
  dispatchEvent(event) {
    for (const handler of listeners.get(event.type) ?? []) handler(event);
  },
});
context.window = context;
vm.runInContext(source("dist/game.js"), context, {filename: "game.js"});
vm.runInContext("draw = () => {}; muted = true;", context);
const driver = source("benchmark/game_driver.js");
const marker = "  window.benchmark = {";
if (driver.split(marker).length !== 2) throw new Error("Unexpected benchmark driver structure");
vm.runInContext(driver.replace(marker, marker + `
    teacherSnapshot() { return {trial, held}; },
    teacherRestore(snapshot) { ({trial, held} = snapshot); },
    teacherStatus() {
      const stage = trial.stages.at(-1);
      const part = clamp((stage.furthest - stage.start) / (stage.end - stage.start), 0, 1);
      return {score: 100 * Math.min(1, (trial.cleared + part) / routes.length),
        cleared: trial.cleared, damage: trial.falls + trial.hits, ticks: trial.ticks,
        obstacles_passed: trial.stages.reduce((total, stage) =>
          total + stage.obstacles.filter(obstacle => obstacle.passed).length, 0)};
    },`), context, {filename: "game_driver.js"});

vm.runInContext(`
const teacherKeys = ["上", "下", "左", "右"];
function teacherProbe() {
  return {x:player.x, y:player.y, vx:player.vx, vy:player.vy, grounded:player.grounded,
    dir:player.dir, immune:player.immune, ride:player.ride?.x ?? null, queuedJump, grace:player.grace,
    camera, width:W, height:H, hearts, stage:index + 1, coins:score, checkpoint, mode};
}
function teacherView(strict = false) {
  const left = Math.round(camera), right = left + W;
  const entities = [];
  const add = (type, x, y, w, h, vx=0, vy=0, active=0, warning=0) => {
    const x0 = Math.max(left, x), y0 = Math.max(0, y);
    const x1 = Math.min(right, x+w), y1 = Math.min(H, y+h);
    if (x0 >= x1 || y0 >= y1) return;
    const px = clamp(player.x + player.w/2, left, right);
    const py = clamp(player.y + player.h/2, 0, H);
    const dx = (x0+x1)/2 - px, dy = (y0+y1)/2 - py;
    entities.push({distance: dx*dx + dy*dy,
      fields:[type, dx/W, dy/H, (x1-x0)/W, (y1-y0)/H, vx/900, vy/900, +active, +warning]});
  };
  for (const t of tiles) add(t.ground ? 0 : 1, t.x,t.y,t.w,t.h);
  for (let i=1; i<level.land.length; i++) {
    const from = level.land[i-1][1], to = level.land[i][0];
    add(2, from,FLOOR,to-from,H-FLOOR);
  }
  for (const p of shuttles) {
    add(3,p.x,p.y,p.w,15,p.dx/STEP);
    if (!strict) add(13,p.left+p.w/2,p.y+9,p.right-p.left,2);
  }
  for (const s of spikes) add(4,s.x,s.y,s.w,s.h,0,0,1);
  for (const e of enemies) if (!e.stomped) add(5,e.x,e.y,e.w,e.h,e.dir*(66+index*12));
  for (let i=0; i<traps.length; i++) {
    const t = traps[i], kind = TRAP_KINDS.indexOf(t.kind) + 6, last = teacherPreviousTraps[i];
    const vx = last ? (t.x-last.x)/last.dt : 0;
    const vy = last ? (t.y-last.y)/last.dt : 0;
    if (t.h > 3) add(kind,t.x,t.y,t.w,t.h,vx,vy,1,t.warning);
    if (!strict && t.kind === "burst") add(13,t.left-3,FLOOR-4,t.w+6,5,0,0,0,t.warning);
    if (!strict && (t.kind === "retracting" || t.kind === "sliding")) {
      add(13,t.left-3,FLOOR-5,t.right-t.left+t.w+6,6,0,0,0,t.warning);
    }
  }
  add(12,level.marker,FLOOR-79,44,79,0,0,checkpoint);
  add(14,level.end-52,FLOOR-163,135,163);
  entities.sort((a,b) => a.distance-b.distance);
  const state = {player:[(player.x+player.w/2-left)/W,(player.y+player.h/2)/H,
    player.vx/900,player.vy/900,+player.grounded,+(!player.grounded && player.vy<0),
    +(!player.grounded && player.vy>=0),player.dir,hearts/3,+Boolean(player.immune)],
    entities:entities.slice(0,32).map(e => e.fields)};
  if (strict) state.motion = [player.immune, player.grace, +Boolean(player.ride), queuedJump];
  return state;
}
let teacherPreviousTraps = [], teacherLastHit = null;
const teacherHurt = hurt;
hurt = function (fall) {
  teacherLastHit = fall ? "pit" : "collision";
  return teacherHurt(fall);
};
function teacherAdvance(mask, strict = false) {
  const stage = index;
  const left = Math.round(camera);
  const previous = traps.map(t => !strict ||
    (t.h > 3 && t.x < left+W && t.x+t.w > left && t.y < H && t.y+t.h > 0)
    ? {x:t.x,y:t.y,dt:.1} : null);
  const end = benchmark.advance([teacherKeys.filter((_, i) => (mask & (1 << i)) !== 0)]);
  teacherPreviousTraps = stage === index ? previous : [];
  return end;
}
function teacherReply(end, debug, strict = false) {
  return {state:teacherView(strict), status:benchmark.teacherStatus(), end,
    ...(debug ? {probe:teacherProbe(), ...(strict ? {last_hit:teacherLastHit} : {})} : {})};
}

window.teacher = {
  reset(seed, seconds) {
    benchmark.begin(seed, seconds, true);
    teacherLastHit = null;
    teacherPreviousTraps = [];
    return teacherReply(null, false, true);
  },
  step(action, debug) {
    return teacherReply(teacherAdvance(action, true), debug, true);
  }
};
`, context);
readline.createInterface({input:process.stdin}).on("line", line => {
  try {
    const r = JSON.parse(line);
    if (r.command === "reset") console.log(JSON.stringify(context.teacher.reset(r.seed, r.seconds)));
    else if (r.command === "step" && Number.isInteger(r.action) && r.action >= 0 && r.action < 16)
      console.log(JSON.stringify(context.teacher.step(r.action, r.debug)));
    else throw Error("Invalid request");
  } catch(e) { console.log(JSON.stringify({error:e.stack})); }
});
