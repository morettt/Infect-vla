const gameRecorder = (() => {
  const keys = { ArrowUp: "上", ArrowDown: "下", ArrowLeft: "左", ArrowRight: "右" };
  const stepMs = 100;
  const frameMs = 3 * stepMs;
  const enabled = location.origin === "http://127.0.0.1:37631";
  const held = new Set();
  const maxFrames = 300;
  const usedSeeds = new Set();
  let run, segment, nextAt, queued = Promise.resolve(), failed = false;

  function begin(seed, version) {
    if (!enabled || failed) return;
    usedSeeds.add(seed);
    run = { id: crypto.randomUUID(), seed, version, startedAt: Date.now(), requested: 0, saved: 0, deathsByStage: new Map() };
  }

  function key(code, down, repeat = false) {
    const name = keys[code];
    if (!run || failed || !Object.hasOwn(keys, code)) return;
    if (!segment && down && !repeat) {
      segment = { id: Date.now(), recording: run, initial: new Set(), events: [], frame: null };
      nextAt = 0;
      capture();
    }
    if (!segment || held.has(name) === down) return;
    if (down) held.add(name);
    else held.delete(name);
    segment.events.push({ at: Date.now(), name, down });
  }

  function makeLabel(run, at, until) {
    const steps = [new Set(), new Set(), new Set()];
    const events = [];
    let index = 0;
    const { initial } = run;

    function apply(event) {
      if (event.down) initial.add(event.name);
      else initial.delete(event.name);
    }

    function mark(from, to) {
      for (const [i, step] of steps.entries()) {
        const start = at + i * stepMs;
        const end = i === 2 ? until : start + stepMs;
        if (Math.max(start, from) < Math.min(end, to)) {
          for (const key of initial) step.add(key);
        }
      }
    }

    while (index < run.events.length && run.events[index].at < at) apply(run.events[index++]);
    const initialKeys = [...initial].sort();
    let cursor = at;
    while (index < run.events.length && run.events[index].at < until) {
      const event = run.events[index++];
      mark(cursor, event.at);
      apply(event);
      cursor = event.at;
      events.push({ "相对毫秒": event.at - at, "键名": event.name, "动作": event.down ? "按下" : "松开" });
    }
    mark(cursor, until);
    run.events.splice(0, index);

    return {
      "时间戳": at,
      "录制段": run.id,
      "关卡种子": run.recording.seed,
      "关卡版本": run.recording.version,
      "录制局": run.recording.id,
      "时长毫秒": until - at,
      "截图来源": "屏幕",
      "截图时按住": initialKeys,
      "按键分段": steps.map(step => [...step].sort()),
      "按键": events,
    };
  }

  async function request(url, headers) {
    const response = await fetch(url, { method: "POST", keepalive: true, headers });
    if (!response.ok) throw new Error(await response.text());
    return response;
  }

  function report(error) {
    if (failed) return;
    failed = true;
    console.error(error);
    window.alert("屏幕录制失败。请检查启动窗口，然后重新打开录制版。");
  }

  function saveFrame(run, frame, nextFrame, stopAt) {
    if (!frame) return;
    queued = queued.then(async () => {
      if (failed) return;
      const [shot, next] = await Promise.all([frame, nextFrame]);
      if (!shot || (nextFrame && !next)) return;
      const until = Math.min(next?.at ?? stopAt, run.stoppedAt ?? Infinity);
      if (until <= shot.at) return;
      const label = makeLabel(run, shot.at, until);
      await request("/record-frame", {
        "X-Capture-Id": String(shot.id),
        "X-Frame-Data": encodeURIComponent(JSON.stringify(label)),
      });
      run.recording.saved++;
    }).catch(report);
  }

  function capture(now = performance.now()) {
    if (!segment || failed || now < nextAt || document.hidden) return;
    nextAt = !nextAt || now - nextAt >= frameMs ? now + frameMs : nextAt + frameMs;
    if (run.requested === maxFrames) return true;
    run.requested++;
    const frame = request("/capture-screen").then(response => response.json()).catch(report);
    saveFrame(segment, segment.frame, frame);
    segment.frame = frame;
  }

  function pause() {
    if (!segment) return;
    segment.stoppedAt = Date.now();
    saveFrame(segment, segment.frame, null, segment.stoppedAt);
    segment = undefined;
    held.clear();
  }

  function death(stage) {
    if (!run) return false;
    const count = (run.deathsByStage.get(stage) ?? 0) + 1;
    run.deathsByStage.set(stage, count);
    const event = {
      event: "death", id: run.id, seed: run.seed, stage, count,
      at: Date.now(), respawned: count === 1,
    };
    queued = queued.then(() => request("/record-run", {
      "X-Run-Data": encodeURIComponent(JSON.stringify(event)),
    })).catch(report);
    return count >= 2;
  }

  function end(reason) {
    if (!run) return;
    const finished = run;
    const endedAt = Date.now();
    pause();
    run = undefined;
    queued = queued.then(() => request("/record-run", {
      "X-Run-Data": encodeURIComponent(JSON.stringify({
        id: finished.id, seed: finished.seed, version: finished.version,
        started_at: finished.startedAt, ended_at: endedAt,
        frames: finished.saved, reason, dead: reason === "dead",
      })),
    })).catch(report);
  }

  return {
    begin, key, capture, pause, death, end,
    get enabled() { return enabled && !failed; },
    get waiting() { return Boolean(run && !failed && !segment); },
    usedSeed: seed => usedSeeds.has(seed),
  };
})();
